import json

import numpy as np
import pytest

from modeldive.core import default_registry
from modeldive.core.summary import summarize
from modeldive.readers.mlx import dequantize, unpack

registry = default_registry(load_plugins=False)


def pack(values, bits):
    """Reference packer: each row as one little-endian bit stream, written the slow, obvious way."""
    rows = []
    for row in values:
        stream = sum(int(v) << (i * bits) for i, v in enumerate(row))
        words = len(row) * bits // 32
        rows.append([(stream >> (32 * w)) & 0xFFFFFFFF for w in range(words)])
    return np.array(rows, dtype=np.uint32)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_unpack_matches_reference_packing(rng, bits):
    values = rng.integers(0, 1 << bits, size=(5, 64))
    np.testing.assert_array_equal(unpack(pack(values, bits), bits), values)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_dequantize_matches_mlx(bits):
    mx = pytest.importorskip("mlx.core")
    weight = mx.random.normal((16, 256))
    packed, scales, biases = mx.quantize(weight, group_size=64, bits=bits)
    expected = np.array(mx.dequantize(packed, scales, biases, group_size=64, bits=bits))
    ours = dequantize(np.array(packed), np.array(scales), np.array(biases), bits)
    np.testing.assert_allclose(ours, expected, rtol=1e-5, atol=1e-6)


def quantized_layer(rng, bits, group_size, rows=6, cols=128):
    q = rng.integers(0, 1 << bits, size=(rows, cols))
    scales = rng.uniform(0.01, 0.1, size=(rows, cols // group_size)).astype(np.float16)
    biases = rng.uniform(-0.5, 0.0, size=(rows, cols // group_size)).astype(np.float16)
    expected = q * np.repeat(scales.astype(np.float32), group_size, axis=1)
    expected = expected + np.repeat(biases.astype(np.float32), group_size, axis=1)
    return pack(q, bits), scales, biases, expected.astype(np.float32)


def test_mlx_folder_presents_decoded_weights(tmp_path, rng):
    from safetensors.numpy import save_file

    packed, scales, biases, expected = quantized_layer(rng, bits=4, group_size=64)
    norm = np.ones(128, dtype=np.float16)
    # Shards may separate a weight from its scales.
    save_file(
        {"layers.0.proj.weight": packed, "layers.0.norm.weight": norm},
        str(tmp_path / "model-00001-of-00002.safetensors"),
        metadata={"format": "mlx"},
    )
    save_file(
        {"layers.0.proj.scales": scales, "layers.0.proj.biases": biases},
        str(tmp_path / "model-00002-of-00002.safetensors"),
        metadata={"format": "mlx"},
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama", "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}})
    )

    source = registry.open(tmp_path)
    assert source.format == "mlx"
    weight = source.info("layers.0.proj.weight")
    assert (weight.shape, weight.dtype) == ((6, 128), "MLX_Q4")
    assert "4 bits in groups of 64" in weight.note and "4.50 bits per weight" in weight.note
    np.testing.assert_allclose(source.read("layers.0.proj.weight"), expected, rtol=1e-6)
    # Untouched tensors pass straight through, and the helpers stay visible.
    np.testing.assert_array_equal(source.read("layers.0.norm.weight"), norm)
    assert source.info("layers.0.proj.scales").shape == (6, 2)
    summary = summarize(source)
    assert summary["format"] == "mlx" and summary["kind"]["modality"] == "text"
    assert summary["params"] == 6 * 128 + 128 + 2 * 12


def test_mlx_layout_is_inferred_and_overridden_per_layer(tmp_path, rng):
    from safetensors.numpy import save_file

    wide, s8, b8, expected8 = quantized_layer(rng, bits=8, group_size=32)
    narrow, s2, b2, expected2 = quantized_layer(rng, bits=2, group_size=64)
    save_file(
        {
            "a.weight": wide,
            "a.scales": s8,
            "a.biases": b8,
            "b.weight": narrow,
            "b.scales": s2,
            "b.biases": b2,
            "ids.weight": np.arange(8, dtype=np.uint32),
        },  # uint32 but not quantised
        str(tmp_path / "model.safetensors"),
    )
    config = {"quantization": {"group_size": 64, "bits": 4, "a": {"group_size": 32, "bits": 8}}}
    (tmp_path / "config.json").write_text(json.dumps(config))

    source = registry.open(tmp_path / "model.safetensors")
    assert source.format == "mlx"
    assert source.info("a.weight").dtype == "MLX_Q8"
    np.testing.assert_allclose(source.read("a.weight"), expected8, rtol=1e-6)
    # The global 4-bit setting does not fit layer b, so its layout comes from the shapes.
    assert source.info("b.weight").dtype == "MLX_Q2"
    np.testing.assert_allclose(source.read("b.weight"), expected2, rtol=1e-6)
    assert source.info("ids.weight").dtype == "uint32"


def test_plain_safetensors_is_not_mistaken_for_mlx(safetensors_file):
    assert registry.open(safetensors_file).format == "safetensors"


def test_npz(tmp_path, weights):
    plain, compressed = tmp_path / "weights.npz", tmp_path / "small.npz"
    np.savez(plain, **weights)
    np.savez_compressed(compressed, **weights, fortran=np.asfortranarray(np.arange(6.0).reshape(2, 3)))
    for path in (plain, compressed):
        source = registry.open(path)
        assert source.format == "npz"
        for name, expected in weights.items():
            assert (
                source.info(name).shape == expected.shape and source.info(name).dtype == expected.dtype.name
            )
            np.testing.assert_array_equal(source.read(name), expected)
    assert isinstance(registry.open(plain).read("embed.weight"), np.memmap)
    np.testing.assert_array_equal(registry.open(compressed).read("fortran"), np.arange(6.0).reshape(2, 3))


def test_npz_never_loads_pickled_objects(tmp_path):
    path = tmp_path / "objects.npz"
    np.savez(path, numbers=np.arange(3), things=np.array([{"a": 1}, None], dtype=object))
    source = registry.open(path)
    assert not source.info("things").readable
    with pytest.raises(Exception, match="objects"):
        source.read("things")
    np.testing.assert_array_equal(source.read("numbers"), np.arange(3))
