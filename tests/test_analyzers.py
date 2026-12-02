import numpy as np
import pytest

from modeldive.analyzers.preview import PreviewAnalyzer
from modeldive.analyzers.scan import CheckpointDiff, HealthScan
from modeldive.analyzers.spectral import SpectralAnalyzer, fit_power_law, singular_values
from modeldive.analyzers.stats import StatsAnalyzer
from modeldive.core import Cancelled, Progress, TensorInfo, default_registry
from modeldive.core.numeric import clean

registry = default_registry(load_plugins=False)


def info_for(arr, dtype=None):
    return TensorInfo("t", arr.shape, dtype or arr.dtype.name, arr.nbytes)


def test_stats_match_numpy(rng):
    x = rng.standard_t(df=5, size=(300, 70)).astype(np.float32)
    x[0, :10] = 0
    result = StatsAnalyzer().analyze(x, info_for(x))
    x64 = x.astype(np.float64)
    assert result["count"] == x.size
    assert result["mean"] == pytest.approx(x64.mean(), abs=1e-9)
    assert result["std"] == pytest.approx(x64.std(), rel=1e-9)
    assert result["min"] == x64.min() and result["max"] == x64.max()
    assert result["zeros"] == 10
    assert result["l2_norm"] == pytest.approx(np.linalg.norm(x64), rel=1e-9)
    centred = x64 - x64.mean()
    assert result["excess_kurtosis"] == pytest.approx((centred**4).mean() / x64.var() ** 2 - 3, rel=1e-6)
    hist = result["histogram"]
    assert sum(hist["counts"]) == x.size and len(hist["counts"]) == 96
    assert hist["quantiles"]["p50"] == pytest.approx(np.median(x64), abs=(x64.max() - x64.min()) / 1000)


def test_stats_chunking_and_nonfinite(rng, monkeypatch):
    from modeldive.core import numeric

    monkeypatch.setattr(numeric, "CHUNK", 1000)
    monkeypatch.setattr(numeric.iter_chunks, "__defaults__", (1000,))
    x = rng.normal(size=5555)
    x[[3, 4000]] = np.nan
    x[77] = np.inf
    result = StatsAnalyzer().analyze(x, info_for(x))
    good = x[np.isfinite(x)]
    assert (result["nan"], result["inf"], result["count"]) == (2, 1, 5555)
    assert result["mean"] == pytest.approx(good.mean())
    assert sum(result["histogram"]["counts"]) == good.size


def test_stats_constant_and_bool():
    result = clean(StatsAnalyzer().analyze(np.full((4, 4), 2.5), info_for(np.full((4, 4), 2.5))))
    assert result["std"] == 0 and result["histogram"]["counts"] == [16]
    flags = np.array([True, False, True, True])
    assert StatsAnalyzer().analyze(flags, info_for(flags))["mean"] == 0.75


@pytest.mark.parametrize("shape", [(60, 40), (40, 60), (200, 20), (20, 200), (6, 5, 3, 3)])
def test_singular_values_match_numpy(rng, shape):
    x = rng.normal(size=shape).astype(np.float32)
    matrix = x.reshape(shape[0], -1)
    expected = np.linalg.svd(matrix.astype(np.float64), compute_uv=False)
    np.testing.assert_allclose(singular_values(matrix, "float32"), expected, rtol=1e-4)
    result = SpectralAnalyzer().analyze(x, info_for(x))
    assert result["spectral_norm"] == pytest.approx(expected[0], rel=1e-4)
    assert result["stable_rank"] == pytest.approx((expected**2).sum() / expected[0] ** 2, rel=1e-4)
    assert result["full_rank"] == min(matrix.shape)


def test_spectral_detects_low_rank(rng):
    x = (rng.normal(size=(80, 3)) @ rng.normal(size=(3, 50))).astype(np.float32)
    result = SpectralAnalyzer().analyze(x, info_for(x))
    assert result["numerical_rank"] == 3
    assert result["rank_for_90pct_energy"] <= 3


def test_power_law_recovers_alpha(rng):
    alpha = 3.0
    samples = (1 - rng.random(20000)) ** (-1 / (alpha - 1))  # Pareto with density ~ x^-alpha
    fit = fit_power_law(samples)
    assert fit["alpha"] == pytest.approx(alpha, abs=0.15)
    assert fit_power_law(np.ones(5)) is None


def test_spectral_skips_what_it_cannot_do():
    assert "skipped" in SpectralAnalyzer().analyze(
        np.zeros((8, 8), np.float32), info_for(np.zeros((8, 8), np.float32))
    )
    assert not SpectralAnalyzer().applicable(TensorInfo("b", (16,), "float32", 64))


def test_preview_small_is_exact_and_large_is_block_mean(rng):
    small = rng.normal(size=(5, 7)).astype(np.float32)
    result = PreviewAnalyzer().analyze(small, info_for(small))
    assert result["mode"] == "values" and (result["rows"], result["cols"]) == (5, 7)
    np.testing.assert_allclose(result["values"], small.ravel(), atol=1e-6)

    big = rng.normal(size=(512, 300)).astype(np.float32)
    result = PreviewAnalyzer().analyze(big, info_for(big))
    assert result["mode"] == "mean_abs" and result["rows"] <= 128 and result["cols"] <= 128
    grid = np.array(result["values"]).reshape(result["rows"], result["cols"])
    assert grid[0, 0] == pytest.approx(np.abs(big[:4, :3]).mean(), abs=1e-5)
    weights = np.outer(np.full(128, 4), np.diff(np.append(np.arange(0, 300, 3), 300)))
    assert (grid * weights).sum() / weights.sum() == pytest.approx(np.abs(big).mean(), rel=1e-5)


def test_health_scan_flags_problems(tmp_path, rng):
    from safetensors.numpy import save_file

    bad = rng.normal(size=(8, 8)).astype(np.float32)
    bad[0, 0] = np.nan
    save_file(
        {
            "ok": rng.normal(size=(8, 8)).astype(np.float32),
            "bad": bad,
            "dead": np.zeros((8, 8), np.float32),
            "const": np.full((4,), 3.0, np.float32),
        },
        str(tmp_path / "m.safetensors"),
    )
    seen = []
    result = HealthScan().analyze(
        [registry.open(tmp_path / "m.safetensors")], {}, Progress(lambda f, m: seen.append(m))
    )
    issues = {i["name"]: i for i in result["issues"]}
    assert issues["bad"]["level"] == "error" and "NaN" in issues["bad"]["message"]
    assert issues["dead"]["message"] == "All zeros"
    assert "Constant" in issues["const"]["message"]
    assert "ok" not in issues and len(result["tensors"]) == 4
    assert result["issues"][0]["level"] == "error"
    assert set(seen) == {"ok", "bad", "dead", "const"}


def test_layer_role_groups_the_same_tensor_across_layers():
    from modeldive.analyzers.scan import layer_role

    assert layer_role("model.layers.7.self_attn.q_proj.weight") == (
        7,
        "model.layers.*.self_attn.q_proj.weight",
    )
    assert layer_role("blk.12.attn_q.weight") == (12, "blk.*.attn_q.weight")
    assert layer_role("unet/down_blocks.2.resnets.1.conv1.weight") == (
        2,
        "unet/down_blocks.*.resnets.1.conv1.weight",
    )
    assert layer_role("model.embed_tokens.weight") == (None, "model.embed_tokens.weight")
    assert layer_role("layer1.conv2.weight") == (
        None,
        "layer1.conv2.weight",
    )  # "layer1" is a name, not an index


def test_scan_thumbnails_show_where_the_magnitude_is(tmp_path, rng):
    import base64

    from safetensors.numpy import save_file

    striped = rng.normal(0, 0.01, (64, 64)).astype(np.float32)
    striped[:16] *= 100  # the top quarter is far larger than the rest
    save_file(
        {
            "h.0.w": striped,
            "h.1.w": striped * 2,
            "bias": np.arange(40, dtype=np.float32),
            "dead": np.zeros((8, 8), np.float32),
        },
        str(tmp_path / "m.safetensors"),
    )
    source = registry.open(tmp_path / "m.safetensors")

    plain = HealthScan().analyze([source], {}, Progress())
    assert all("thumbnail" not in row for row in plain["tensors"])

    rows = {r["name"]: r for r in HealthScan().analyze([source], {"thumbnails": True}, Progress())["tensors"]}
    w = rows["h.0.w"]
    assert (w["layer"], w["role"], w["nbytes"]) == (0, "h.*.w", 64 * 64 * 4) and rows["h.1.w"]["layer"] == 1
    picture = w["thumbnail"]
    pixels = np.frombuffer(base64.b64decode(picture["pixels"]), np.uint8).reshape(
        picture["rows"], picture["cols"]
    )
    assert pixels.shape == (16, 16)
    assert pixels[:4].min() > 60 and pixels[4:].max() < 10 and pixels.max() == 255
    # Scaled against its own maximum, so doubling a tensor does not change its picture.
    assert rows["h.1.w"]["thumbnail"]["pixels"] == picture["pixels"]
    assert (rows["bias"]["thumbnail"]["rows"], rows["bias"]["thumbnail"]["cols"]) == (1, 14)
    assert "thumbnail" not in rows["dead"] and rows["bias"]["layer"] is None


def test_scan_can_be_cancelled(safetensors_file):
    progress = Progress()
    progress.cancel()
    with pytest.raises(Cancelled):
        HealthScan().analyze([registry.open(safetensors_file)], {}, progress)


def test_checkpoint_diff(tmp_path, rng):
    from safetensors.numpy import save_file

    base = rng.normal(size=(16, 16)).astype(np.float32)
    same = rng.normal(size=(4,)).astype(np.float32)
    save_file({"w": base, "same": same, "gone": same, "reshaped": base}, str(tmp_path / "a.safetensors"))
    save_file(
        {
            "w": base * 1.1,
            "same": same.astype(np.float16).astype(np.float32) * 0 + same,
            "new": same,
            "reshaped": base.reshape(8, 32),
        },
        str(tmp_path / "b.safetensors"),
    )
    a, b = registry.open(tmp_path / "a.safetensors"), registry.open(tmp_path / "b.safetensors")
    result = CheckpointDiff().analyze([a, b], {}, Progress())
    rows = {r["name"]: r for r in result["tensors"]}
    assert rows["w"]["relative_change"] == pytest.approx(0.1, rel=1e-5)
    assert rows["w"]["cosine"] == pytest.approx(1.0)
    assert rows["same"]["identical"] and rows["same"]["relative_change"] == 0
    assert result["tensors"][0]["name"] == "w"
    assert (result["only_in_a"], result["only_in_b"]) == (["gone"], ["new"])
    assert result["shape_mismatch"] == [{"name": "reshaped", "a": [16, 16], "b": [8, 32]}]
    assert (result["identical"], result["changed"]) == (1, 1)
