"""Jeu de nœuds, encodage : latent par cellule (décodeur + goulot), sources en coordonnées carte, invariances."""
from datetime import datetime

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cell_delimitation import segment
from cell_latent import (LatentSpec, NonFiniteOutput, capture_features, encode_batch, masked_pool, to_frame)
from node_crops import bucket_batches, crop_tracked
from source_encoder import EncoderConfig, SourceEncoder
from tracking_synth import rain_frame

CFG = EncoderConfig(base_ch=8, depth=2, cap=8)
SHAPE = (60, 80)
T0 = datetime(2016, 1, 1, 12, 0)
CPU = torch.device("cpu")
ATOL = 1e-5
THRESHOLD_ON = 0.01  # > 0 : NMS appliquée ; l'encodeur aléatoire donne alors des sources


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return SourceEncoder(CFG).eval()


def _crops(R: np.ndarray):
    labels, n, _ = segment(R)
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n + 1)[1:]
    yy, xx = np.indices(labels.shape)
    cy = np.bincount(flat, weights=yy.ravel(), minlength=n + 1)[1:] / area
    cx = np.bincount(flat, weights=xx.ravel(), minlength=n + 1)[1:] / area
    ids = np.arange(1, n + 1)
    return crop_tracked(R, T0, ids, ids + 100, area, cy, cx)


def _frame() -> np.ndarray:
    return rain_frame(SHAPE, [(10, 10, 2.6, 5, 40), (40, 15, 4.5, 8.5, 60), (30, 55, 11, 17, 80)],
                      missing=(0, 4, 70, 80))


def _batches(crops, batch_px=10 ** 6):
    return bucket_batches(crops, SHAPE, CFG.pad_multiple, batch_px)


@pytest.mark.unit
def test_spec_dimensions_follow_the_encoder_config():
    spec = LatentSpec.from_config(CFG)
    assert (spec.decoder_dim, spec.bottleneck_dim, spec.dim) == (8, 32, 40)
    assert spec.as_dict()["dim"] == 40


@pytest.mark.unit
def test_hooks_are_removed_after_use_and_on_error(model):
    with capture_features(model) as feats:
        model(torch.zeros(1, 3, CFG.pad_multiple, CFG.pad_multiple))
    assert set(feats) == {"decoder", "bottleneck"}
    with pytest.raises(RuntimeError):
        with capture_features(model):
            raise RuntimeError("échec")
    assert not model.context._forward_hooks and not model.up[-1]._forward_hooks


@pytest.mark.unit
def test_bottleneck_capture_equals_relu_of_context(model):
    x = _batches(_crops(_frame()))[0].x
    with capture_features(model) as feats, torch.no_grad():
        model(x)
        skips = [model.stem(x)]
        for block in model.down:
            skips.append(block(F.max_pool2d(skips[-1], 2)))
        z = skips[-1]
        expected = F.relu(model.context(torch.cat([z, z.mean((2, 3), keepdim=True).expand_as(z)], 1)))
    assert torch.allclose(feats["bottleneck"], expected)
    assert feats["decoder"].shape[1] == CFG.base_ch and feats["decoder"].shape[2] == x.shape[2] // 2


@pytest.mark.unit
def test_masked_pool_of_constant_feature_is_the_constant():
    feat = torch.full((2, 3, 4, 4), 2.5)
    mask = torch.zeros(2, 8, 8)
    mask[0, :3, :5] = 1
    mask[1, 6:, 6:] = 1
    assert torch.allclose(masked_pool(feat, mask, stride=2), torch.full((2, 3), 2.5))


@pytest.mark.unit
def test_masked_pool_weights_feature_cells_by_cell_fraction():
    feat = torch.tensor([[[[1.0, 3.0]]]])  # (1, 1, 1, 2), cellules de 2x2 px
    mask = torch.zeros(1, 2, 4)
    mask[0, :, :2] = 1  # 4 px dans la 1re cellule
    mask[0, 0, 2] = 1  # 1 px dans la 2e
    assert torch.allclose(masked_pool(feat, mask, stride=2), torch.tensor([[(4 * 1.0 + 1 * 3.0) / 5]]))


@pytest.mark.unit
def test_masked_pool_rejects_empty_mask():
    with pytest.raises(ValueError):
        masked_pool(torch.ones(1, 1, 2, 2), torch.zeros(1, 4, 4), stride=2)


@pytest.mark.unit
def test_encode_batch_shapes_and_frame_coordinates(model):
    crops = _crops(_frame())
    spec = LatentSpec.from_config(CFG)
    for batch in _batches(crops):
        enc = encode_batch(model, CFG, spec, batch, CPU, threshold=0.0)
        B = len(batch.local_id)
        assert enc.latent.shape == (B, spec.dim) and enc.latent.dtype == np.float16
        assert enc.K.shape == (B,) and enc.K.sum() == len(enc.sources) and enc.sources.dtype == np.float32
        offsets = np.concatenate([[0], np.cumsum(enc.K)])
        for i in range(B):
            src = enc.sources[offsets[i]:offsets[i + 1]]
            assert (src[:, 0] >= batch.x0[i]).all() and (src[:, 0] <= batch.x0[i] + batch.w[i] - 1).all()
            assert (src[:, 1] >= batch.y0[i]).all() and (src[:, 1] <= batch.y0[i] + batch.h[i] - 1).all()


@pytest.mark.unit
def test_encoding_is_deterministic(model):
    batch = _batches(_crops(_frame()))[0]
    spec = LatentSpec.from_config(CFG)
    a = encode_batch(model, CFG, spec, batch, CPU, threshold=0.0)
    b = encode_batch(model, CFG, spec, batch, CPU, threshold=0.0)
    assert np.array_equal(a.latent, b.latent) and np.array_equal(a.K, b.K) and np.array_equal(a.sources, b.sources)


@pytest.mark.unit
def test_a_cell_encodes_the_same_alone_or_in_a_batch_of_its_shape(model):
    # Arrange : cinq copies décalées de la même cellule -> même forme complétée
    R = rain_frame((60, 200), [(30, 20 + 35 * k, 8, 12, 70) for k in range(5)])
    crops = _crops(R)
    spec = LatentSpec.from_config(CFG)
    together = bucket_batches(crops, R.shape, CFG.pad_multiple, 10 ** 6)
    assert len(together) == 1 and len(together[0].local_id) == 5
    # Act
    joint = encode_batch(model, CFG, spec, together[0], CPU, threshold=0.0)
    alone = [encode_batch(model, CFG, spec, bucket_batches([c], R.shape, CFG.pad_multiple, 10 ** 6)[0], CPU,
                          threshold=0.0) for c in crops]
    # Assert
    offsets = np.concatenate([[0], np.cumsum(joint.K)])
    for i, single in enumerate(alone):
        assert np.allclose(joint.latent[i].astype(np.float32), single.latent[0].astype(np.float32), atol=1e-3)
        assert joint.K[i] == single.K[0]
        assert np.allclose(joint.sources[offsets[i]:offsets[i + 1]], single.sources, atol=ATOL)


@pytest.mark.unit
def test_to_frame_shifts_positions_only():
    params = np.arange(16, dtype=np.float32).reshape(2, 8)
    out = to_frame(params, y0=10, x0=20)
    assert np.array_equal(out[:, 0], params[:, 0] + 20) and np.array_equal(out[:, 1], params[:, 1] + 10)
    assert np.array_equal(out[:, 2:], params[:, 2:]) and not np.shares_memory(out, params)


@pytest.mark.unit
def test_non_finite_output_raises():
    torch.manual_seed(0)
    broken = SourceEncoder(CFG).eval()
    with torch.no_grad():
        broken.context.bias.fill_(float("nan"))
    batch = _batches(_crops(_frame()))[0]
    with pytest.raises(NonFiniteOutput):
        encode_batch(broken, CFG, LatentSpec.from_config(CFG), batch, CPU, threshold=0.0)


@pytest.mark.unit
def test_kept_sources_are_taken_by_mask_not_by_prefix(model, monkeypatch):
    import cell_latent
    batch = _batches(_crops(_frame()))[0]
    B = len(batch.local_id)
    params = torch.arange(B * 4 * 8, dtype=torch.float32).reshape(B, 4, 8) / 100
    active = torch.zeros(B, 4)
    active[:, 0] = 1
    active[:, 2] = 1  # trou en place 1
    monkeypatch.setattr(cell_latent, "select_sources", lambda *a, **k: (params, active))
    enc = encode_batch(model, CFG, LatentSpec.from_config(CFG), batch, CPU, threshold=0.0)
    assert enc.K.tolist() == [2] * B
    first = to_frame(params[0, [0, 2]].numpy(), int(batch.y0[0]), int(batch.x0[0]))
    assert np.array_equal(enc.sources[:2], first)


@pytest.mark.unit
def test_sources_at_real_threshold_equal_selected_sources_shifted(model):
    from encoder_step import encode
    from source_encoder import select_sources
    R = np.zeros((90, 120), dtype=np.int16)
    R[:] = rain_frame((90, 120), [(60, 30, 9, 14, 90)])  # cellule loin de l'origine : y0 != x0
    batch = _batches(_crops(R))[0]
    assert batch.y0[0] != batch.x0[0]
    with torch.no_grad():
        params, active = select_sources(encode(model, batch.x), batch.area.tolist(),
                                        list(zip(batch.h.tolist(), batch.w.tolist())), CFG, THRESHOLD_ON)
    keep = (active[0] > 0).numpy()
    enc = encode_batch(model, CFG, LatentSpec.from_config(CFG), batch, CPU, threshold=THRESHOLD_ON)
    expected = params[0].numpy()[keep].copy()
    expected[:, 0] += batch.x0[0]
    expected[:, 1] += batch.y0[0]
    assert 0 < enc.K[0] == keep.sum() and np.array_equal(enc.sources, expected)


@pytest.mark.unit
def test_training_mode_is_refused():
    torch.manual_seed(0)
    train_model = SourceEncoder(CFG).train()
    with pytest.raises(ValueError):
        encode_batch(train_model, CFG, LatentSpec.from_config(CFG), _batches(_crops(_frame()))[0], CPU, 0.5)


@pytest.mark.unit
def test_spec_mismatch_with_captured_features_is_refused(model):
    wrong = LatentSpec(decoder_dim=5, bottleneck_dim=32, bottleneck_stride=CFG.pad_multiple)
    with pytest.raises(ValueError):
        encode_batch(model, CFG, wrong, _batches(_crops(_frame()))[0], CPU, 0.5)
