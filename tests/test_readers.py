import json

import numpy as np
import pytest

from modeldive.core import ModelDiveError, default_registry
from modeldive.core.numeric import decode
from modeldive.core.summary import module_tree, summarize

registry = default_registry(load_plugins=False)


def assert_matches(source, weights, atol=0.0):
    assert {t.name for t in source.tensors} == set(weights)
    for name, expected in weights.items():
        info = source.info(name)
        assert info.shape == expected.shape
        assert info.numel == expected.size
        actual = decode(source.read(name), info.dtype)
        np.testing.assert_allclose(np.asarray(actual, dtype=np.float64), expected, atol=atol)


def test_safetensors(safetensors_file, weights):
    source = registry.open(safetensors_file)
    assert source.format == "safetensors"
    assert source.metadata == {"format": "pt"}
    assert_matches(source, weights)
    assert source.info("encoder.layer.1.weight").dtype == "float16"


def test_safetensors_bfloat16(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    tensor = torch.randn(8, 4).to(torch.bfloat16)
    save_file({"w": tensor}, str(tmp_path / "bf16.safetensors"))
    source = registry.open(tmp_path / "bf16.safetensors")
    assert source.info("w").dtype == "bfloat16"
    np.testing.assert_array_equal(decode(source.read("w"), "bfloat16"), tensor.float().numpy())


def test_gguf_plain_and_quantised(tmp_path, weights, rng):
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "model.gguf"
    quantised = rng.normal(0, 0.05, (4, 64)).astype(np.float32)
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_name("tiny")
    writer.add_uint32("llama.block_count", 2)
    writer.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(50)])
    floats = {k: v for k, v in weights.items() if v.dtype.kind == "f"}
    for name, value in floats.items():
        writer.add_tensor(name, value)
    q8 = gguf.quants.quantize(quantised, gguf.GGMLQuantizationType.Q8_0)
    writer.add_tensor("blk.0.q8", q8, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    source = registry.open(path)
    assert source.metadata["general.architecture"] == "llama"
    assert source.metadata["tokenizer.ggml.tokens"]["array_length"] == 50
    q = source.info("blk.0.q8")
    assert q.dtype == "Q8_0" and q.shape == (4, 64) and q.readable
    assert q.nbytes == q8.nbytes
    np.testing.assert_allclose(source.read("blk.0.q8"), quantised, atol=2e-3)
    for name, expected in floats.items():
        np.testing.assert_array_equal(source.read(name), expected)
    assert summarize(source)["kind"]["modality"] == "text"


def test_gguf_block_sizes_match_reference():
    gguf = pytest.importorskip("gguf")
    from modeldive.readers.gguf import _BLOCKS, _PLAIN

    reference = {t.name: size for t, size in gguf.GGML_QUANT_SIZES.items()}
    for name, size in _BLOCKS.items():
        assert reference[name] == size, name
    assert set(_PLAIN) <= set(reference)


def test_torch_checkpoint_without_executing_it(tmp_path, weights):
    torch = pytest.importorskip("torch")
    state = {k: torch.from_numpy(v.copy()) for k, v in weights.items()}
    # A transposed view shares storage and is non-contiguous: strides must be honoured.
    state["view.t"] = state["encoder.layer.0.weight"].t()
    state["param"] = torch.nn.Parameter(torch.arange(6.0).reshape(2, 3))
    path = tmp_path / "ckpt.pt"
    torch.save({"state_dict": state, "epoch": 3}, path)

    source = registry.open(path)
    assert source.format == "pytorch"
    assert source.metadata["epoch"] == 3
    expected = {k: v.detach().numpy() for k, v in state.items()}
    assert_matches(source, expected)


def test_torch_reader_never_runs_pickled_code(tmp_path):
    import pickle
    import zipfile

    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"x": Evil()}))
    source = registry.open(path)
    assert not marker.exists()
    assert list(source.tensors) == []


def test_onnx(tmp_path, rng):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = rng.normal(size=(8, 3, 3, 3)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["pixel_values", "conv.weight"], ["y"]),
            helper.make_node("Relu", ["y"], ["out"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["batch", 3, 32, 32])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, None)],
        initializer=[numpy_helper.from_array(w, "conv.weight")],
    )
    path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph), str(path))

    source = registry.open(path)
    np.testing.assert_array_equal(source.read("conv.weight"), w)
    summary = summarize(source)
    assert summary["extras"]["graph"]["ops"] == [{"op": "Conv", "count": 1}, {"op": "Relu", "count": 1}]
    assert summary["extras"]["graph"]["inputs"][0]["shape"] == ["batch", 3, 32, 32]
    assert summary["kind"]["modality"] == "vision"


def test_onnx_language_model_with_cache_inputs_is_not_vision(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    inputs = [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"])]
    # A key/value cache with three heads looks exactly like a batch of RGB images.
    inputs += [
        helper.make_tensor_value_info(f"past_key_values.{i}.key", TensorProto.FLOAT, ["batch", 3, "past", 64])
        for i in range(4)
    ]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input_ids"], ["logits"])],
        "lm",
        inputs,
        [helper.make_tensor_value_info("logits", TensorProto.INT64, None)],
    )
    onnx.save(helper.make_model(graph), str(tmp_path / "lm.onnx"))
    kind = summarize(registry.open(tmp_path / "lm.onnx"))["kind"]
    assert kind["modality"] == "text"
    assert kind["evidence"] == [
        "ONNX graph inputs input_ids, past_key_values.0.key, past_key_values.1.key and 2 more"
    ]


def test_onnx_external_data(tmp_path, rng):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    w = rng.normal(size=(64, 64)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        "ext",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64])],
        initializer=[numpy_helper.from_array(w, "w")],
    )
    path = tmp_path / "ext.onnx"
    onnx.save(
        helper.make_model(graph), str(path), save_as_external_data=True, location="ext.data", size_threshold=0
    )
    np.testing.assert_array_equal(registry.open(path).read("w"), w)


def test_diffusers_style_folder(tmp_path, rng):
    from safetensors.numpy import save_file

    (tmp_path / "unet").mkdir()
    (tmp_path / "text_encoder").mkdir()
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusionPipeline"}))
    (tmp_path / "unet" / "config.json").write_text(json.dumps({"_class_name": "UNet2DConditionModel"}))
    a = rng.normal(size=(4, 4)).astype(np.float32)
    b = rng.normal(size=(2, 2)).astype(np.float32)
    save_file({"down_blocks.0.weight": a}, str(tmp_path / "unet" / "diffusion_pytorch_model.safetensors"))
    save_file({"embed.weight": b}, str(tmp_path / "text_encoder" / "model.safetensors"))

    source = registry.open(tmp_path)
    assert {t.name for t in source.tensors} == {"unet/down_blocks.0.weight", "text_encoder/embed.weight"}
    np.testing.assert_array_equal(source.read("unet/down_blocks.0.weight"), a)
    summary = summarize(source)
    assert summary["kind"]["modality"] == "image-generation"
    assert summary["config"]["components"]["unet"]["_class_name"] == "UNet2DConditionModel"


def test_sharded_folder_prefers_safetensors(tmp_path, rng):
    torch = pytest.importorskip("torch")
    from safetensors.numpy import save_file

    a = rng.normal(size=(4, 4)).astype(np.float32)
    b = rng.normal(size=(4, 4)).astype(np.float32)
    save_file({"h.0.w": a}, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file({"h.1.w": b}, str(tmp_path / "model-00002-of-00002.safetensors"))
    torch.save({"h.0.w": torch.zeros(4, 4), "h.1.w": torch.zeros(4, 4)}, tmp_path / "pytorch_model.bin")
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "whisper", "architectures": ["WhisperModel"]})
    )

    source = registry.open(tmp_path)
    assert source.format == "safetensors"
    assert [t.name for t in source.tensors] == ["h.0.w", "h.1.w"]
    np.testing.assert_array_equal(source.read("h.1.w"), b)
    kind = summarize(source)["kind"]
    assert (kind["modality"], kind["architecture"]) == ("audio", "WhisperModel")


def test_module_tree(safetensors_file, weights):
    tree = module_tree(registry.open(safetensors_file))
    assert tree["params"] == sum(v.size for v in weights.values())
    encoder = next(c for c in tree["children"] if c["name"] == "encoder")
    assert encoder["tensors"] == 3
    leaf = encoder["children"][0]["children"][0]["children"]
    assert {c.get("tensor") for c in leaf} == {"encoder.layer.0.weight", "encoder.layer.0.bias"}


@pytest.mark.parametrize("content", [b"", b"not a model", b"\xff" * 64])
def test_malformed_files_fail_cleanly(tmp_path, content):
    for suffix in (".safetensors", ".gguf", ".onnx", ".pt"):
        path = tmp_path / f"bad{suffix}"
        path.write_bytes(content)
        with pytest.raises(ModelDiveError):
            registry.open(path)


def test_unknown_format(tmp_path):
    (tmp_path / "notes.txt").write_text("hi")
    with pytest.raises(ModelDiveError, match="Unrecognised"):
        registry.open(tmp_path / "notes.txt")
