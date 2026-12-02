"""The weight-only laboratory, checked against matrices whose answers are known by hand.

No test here trains, loads or runs a model. Everything is matrix algebra on constructed fixtures.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from modeldive.lab import bounds, comparison, composition, fixtures, symmetry, templates
from modeldive.lab.adapters import detect, head_factors, rope_rotation
from modeldive.lab.circuits import head_spectra, token_path
from modeldive.lab.experiments import Config, half_open, load_config, run
from modeldive.lab.io import TensorStore, read_header
from modeldive.lab.numerics import (
    Budget,
    Dense,
    Difference,
    Product,
    Stored,
    plan,
    power_iteration,
    product_singular_values,
    spectral_metrics,
    spectral_norm_upper_bound,
    spectrum,
    streaming_statistics,
)
from modeldive.lab.reporting import load
from modeldive.lab.safety import LabError
from modeldive.lab.schemas import Evidence, Status, dumps

SMALL = Budget(memory_gib=1.0, max_disk_passes=8)


def tiny_chunks(budget_bytes: int = 1 << 20) -> Budget:
    """A budget whose chunks are far smaller than the test tensors, so streaming is really exercised."""
    budget = Budget(memory_gib=budget_bytes * 16 / 1024**3, max_disk_passes=64)
    assert budget.chunk_bytes == 1 << 20
    return budget


def write(path, tensors):
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(path))
    return path


def bf16(values: np.ndarray) -> np.ndarray:
    """float32 values truncated to bfloat16 bit patterns, as stored on disk."""
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def write_bf16(path, name, values):
    """A safetensors file holding one BF16 tensor, written by hand since NumPy has no such dtype."""
    bits = bf16(values)
    header = json.dumps(
        {name: {"dtype": "BF16", "shape": list(values.shape), "data_offsets": [0, bits.nbytes]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + bits.tobytes())
    return (bits.astype(np.uint32) << 16).view(np.float32).reshape(values.shape)


# 1. streaming statistics against dense references, with uneven chunks ---------------------------


def test_streaming_statistics_match_a_dense_calculation(tmp_path, rng):
    values = rng.standard_normal((300, 1237)).astype(np.float32)  # 1237 columns: chunks do not divide evenly
    values[5, 7] = 0.0
    store = TensorStore(write(tmp_path / "m.safetensors", {"w": values}))
    budget = tiny_chunks()
    stats = streaming_statistics(store, "w", budget)
    reference = values.astype(np.float64)
    assert stats["status"] == "ok" and stats["count"] == values.size and budget.passes_used == 1
    assert stats["mean"] == pytest.approx(reference.mean(), rel=1e-12)
    assert stats["variance"] == pytest.approx(reference.var(), rel=1e-10)
    assert stats["frobenius_norm"] == pytest.approx(np.linalg.norm(reference), rel=1e-12)
    assert (stats["min"], stats["max"]) == (reference.min(), reference.max())
    assert stats["exact_zero_fraction"] == pytest.approx(1 / values.size)
    assert stats["induced_inf_norm"] == pytest.approx(np.abs(reference).sum(axis=1).max())
    assert stats["induced_1_norm"] == pytest.approx(np.abs(reference).sum(axis=0).max())
    assert stats["row_norms"]["max"] == pytest.approx(np.linalg.norm(reference, axis=1).max())


def test_nonfinite_values_void_whole_tensor_statistics_instead_of_being_dropped(tmp_path):
    store = TensorStore(fixtures.matrices(tmp_path))
    stats = streaming_statistics(store, "nonfinite", Budget())
    assert stats["status"] == "invalid" and (stats["nan"], stats["positive_infinity"]) == (1, 1)
    assert stats["mean"] is None and stats["frobenius_norm"] is None
    assert stats["finite_values_only"]["mean"] == pytest.approx(14 / 14)  # reported, and labelled as partial


# 2. BF16 / FP16 promotion and subtraction; source bytes unchanged --------------------------------


def test_half_precision_is_promoted_before_arithmetic_and_the_source_is_untouched(tmp_path, rng):
    path = tmp_path / "bf.safetensors"
    values = write_bf16(path, "w", rng.standard_normal((64, 48)) * 1e-3)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    store = TensorStore(path)
    assert store.record("w").dtype == "BF16" and store.record("w").floating
    assert np.array_equal(store.rows("w", 0, 64, "float32"), values)
    stats = streaming_statistics(store, "w", Budget())
    assert stats["stored_dtype"] == "BF16" and stats["frobenius_norm"] == pytest.approx(
        np.linalg.norm(values.astype(np.float64))
    )
    # A difference of two half-precision tensors, cast first: exact in double precision.
    half = (rng.standard_normal((20, 10))).astype(np.float16)
    other = (half.astype(np.float64) + 0.25).astype(np.float16)
    a, b = (
        TensorStore(write(tmp_path / "a.safetensors", {"w": half})),
        TensorStore(write(tmp_path / "b.safetensors", {"w": other})),
    )
    delta = comparison.tensor_delta(a, b, "w", Budget())
    assert delta["delta_frobenius"] == pytest.approx(
        np.linalg.norm(other.astype(np.float64) - half.astype(np.float64)), rel=1e-12
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


# 3. factorised operators against explicit products ------------------------------------------------


def test_operators_agree_with_explicit_matrices(tmp_path, rng):
    a, b = rng.standard_normal((70, 9)).astype(np.float32), rng.standard_normal((9, 40)).astype(np.float32)
    store = TensorStore(write(tmp_path / "m.safetensors", {"a": a, "b": b}))
    budget = tiny_chunks()
    left, right = Stored(store, "a", budget), Stored(store, "b", budget)
    product = Product(left, right)
    probe = rng.standard_normal((40, 3))
    explicit = a.astype(np.float64) @ b.astype(np.float64)
    back = rng.standard_normal((70, 2))
    assert np.allclose(product.matmat(probe), explicit @ probe)
    assert np.allclose(product.rmatmat(back), explicit.T @ back) and np.allclose(
        product.T.matmat(back), explicit.T @ back
    )
    assert np.allclose(product.dense(), explicit) and np.allclose(Difference(left, left).dense(), 0)
    view = Stored(store, "a", budget, rows=(10, 30), cols=(2, 7))
    assert np.allclose(view.dense(), a[10:30, 2:7]) and np.allclose(view.T.dense(), a[10:30, 2:7].T)
    assert np.allclose(product_singular_values(a, b), np.linalg.svd(explicit, compute_uv=False)[:9])
    with pytest.raises(LabError, match="outside its shape"):
        Stored(store, "a", budget, rows=(0, 71))


# 4. spectra: accuracy, residual checks, and honesty about a missing tail --------------------------


def test_exact_spectra_and_the_metric_definitions(tmp_path):
    store = TensorStore(fixtures.matrices(tmp_path))
    repeated = spectrum(Stored(store, "repeated_singular_values", SMALL), SMALL)
    assert repeated["status"] == "ok" and repeated["leading_singular_values"] == pytest.approx([3, 3, 3, 1])
    assert repeated["stable_rank"] == pytest.approx(28 / 9)
    shares = np.array([9, 9, 9, 1]) / 28
    assert repeated["energy_effective_rank"] == pytest.approx(math.exp(-(shares * np.log(shares)).sum()))
    assert repeated["energy_fraction_k"]["1"] == pytest.approx(9 / 28)
    rank_two = spectrum(Stored(store, "rank_two", Budget(memory_gib=1.0)), Budget(memory_gib=1.0))
    assert (
        rank_two["numerical_rank"]["value"] == 2
        and "not an exact algebraic rank" in rank_two["numerical_rank"]["note"]
    )
    zeros = spectrum(Stored(store, "zeros", Budget()), Budget())
    assert zeros["status"] == "undefined" and "stable_rank" not in zeros


def test_a_sketched_spectrum_is_partial_and_says_what_it_missed(tmp_path, rng):
    # Known singular values 1/k, in a matrix too large for the dense path under this budget.
    rows, cols, true = 1200, 800, 1.0 / np.arange(1, 801)
    u, _ = np.linalg.qr(rng.standard_normal((rows, cols)))
    v, _ = np.linalg.qr(rng.standard_normal((cols, cols)))
    store = TensorStore(write(tmp_path / "m.safetensors", {"w": ((u * true) @ v.T).astype(np.float32)}))
    budget = Budget(memory_gib=0.01, max_disk_passes=8)
    assert plan(rows, cols, budget, 16, 8)["mode"] == "streaming_randomized"
    total = float((true**2).sum())
    result = spectrum(
        Stored(store, "w", budget), budget, rank=16, oversampling=8, power_iterations=2, frobenius_sq=total
    )
    assert result["status"] == "approximate" and result["spectrum_complete"] is False
    assert result["leading_singular_values"][:8] == pytest.approx(true[:8], rel=2e-2)
    # The full-spectrum quantity is withheld, not computed from the leading values.
    assert (
        result["energy_effective_rank"] is None
        and "renormalising" in result["energy_effective_rank_explanation"]
    )
    assert result["tail_energy_fraction"] == pytest.approx(float((true[24:] ** 2).sum()) / total, abs=5e-3)
    assert result["captured_energy_fraction"] < 1.0
    # Fixed seed: the same numbers again.
    again = Budget(memory_gib=0.01, max_disk_passes=8)
    assert (
        spectrum(Stored(store, "w", again), again, 16, 8, 2, total)["leading_singular_values"]
        == result["leading_singular_values"]
    )
    # The cap on passes over the data is hard: fewer refinements, reported as partial, or declined.
    capped = Budget(memory_gib=0.01, max_disk_passes=2)
    limited = spectrum(Stored(store, "w", capped), capped, 16, 8, 2, total)
    assert (
        limited["status"] == "partial"
        and limited["settings"]["power_iterations_done"] == 0
        and capped.passes_used == 2
    )
    none = Budget(memory_gib=0.01, max_disk_passes=1)
    assert spectrum(Stored(store, "w", none), none, 16, 8, 2, total)["status"] == "resource_limit"
    # And a matrix that fits neither way is declined outright, never loaded regardless.
    assert plan(10**6, 10**6, Budget(memory_gib=1.0))["mode"] == "resource_limit"


def test_norm_estimates_and_upper_bounds_are_kept_apart(rng):
    matrix = rng.standard_normal((30, 20))
    top = np.linalg.svd(matrix, compute_uv=False)[0]
    assert power_iteration(Dense(matrix), 30, 0) <= top + 1e-9
    stats = {"frobenius_norm": float(np.linalg.norm(matrix)), "induced_1_norm": float(np.abs(matrix).sum(0).max()),
             "induced_inf_norm": float(np.abs(matrix).sum(1).max())}  # fmt: skip
    bound = spectral_norm_upper_bound(stats)
    assert bound["value"] >= top and "not a certificate" in bound["rounding"]
    assert spectral_metrics(np.array([]), 0.0, True, (2, 2))["status"] == "undefined"


# 5. QK / OV orientation, grouped heads, rotary convention, biases, unsupported features ------------


def llama_like(
    folder,
    rng,
    heads=4,
    kv=2,
    d_head=4,
    d_model=16,
    vocab=12,
    layers=2,
    tied=True,
    extra=None,
    config_extra=None,
):
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {"model.embed_tokens.weight": rng.standard_normal((vocab, d_model)).astype(np.float32)}
    for layer in range(layers):
        p = f"model.layers.{layer}.self_attn."
        tensors[p + "q_proj.weight"] = rng.standard_normal((heads * d_head, d_model)).astype(np.float32)
        tensors[p + "k_proj.weight"] = rng.standard_normal((kv * d_head, d_model)).astype(np.float32)
        tensors[p + "v_proj.weight"] = rng.standard_normal((kv * d_head, d_model)).astype(np.float32)
        tensors[p + "o_proj.weight"] = rng.standard_normal((d_model, heads * d_head)).astype(np.float32)
    if not tied:
        tensors["lm_head.weight"] = rng.standard_normal((vocab, d_model)).astype(np.float32)
    tensors.update(extra or {})
    write(folder / "model.safetensors", tensors)
    (folder / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": d_model, "vocab_size": vocab,
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv, "tie_word_embeddings": tied,
        "head_dim": d_head, **(config_extra or {})}))  # fmt: skip
    return {k: v.astype(np.float64) for k, v in tensors.items()}


def test_heads_are_sliced_with_the_declared_orientation_and_sharing(tmp_path, rng):
    w = llama_like(tmp_path / "m", rng)
    store = TensorStore(tmp_path / "m")
    arch = detect(store)
    assert arch.adapter == "llama_dense_decoder" and (
        arch.heads,
        arch.kv_heads,
        arch.head_dim,
        arch.tied,
    ) == (4, 2, 4, True)
    assert "sha256" in arch.revision and any("shapes match" in v for v in arch.verified)
    assert store.record("model.embed_tokens.weight").aliases == ("lm_head.weight",)
    # Query head 3 shares key/value head 1 (two query heads per key/value head).
    f = {r: op.dense() for r, op in head_factors(store, arch, 1, 3, SMALL).items()}
    p = "model.layers.1.self_attn."
    assert np.array_equal(f["q"], w[p + "q_proj.weight"][12:16]) and np.array_equal(
        f["k"], w[p + "k_proj.weight"][4:8]
    )
    assert np.array_equal(f["v"], w[p + "v_proj.weight"][4:8]) and np.array_equal(
        f["o"], w[p + "o_proj.weight"][:, 12:16]
    )
    qk, ov = (e.value for e in head_spectra(store, arch, 1, 3, SMALL))
    assert qk["leading_singular_values"] == pytest.approx(
        np.linalg.svd(f["q"].T @ f["k"], compute_uv=False)[:4]
    )
    assert ov["leading_singular_values"] == pytest.approx(
        np.linalg.svd(f["o"] @ f["v"], compute_uv=False)[:4]
    )
    with pytest.raises(LabError, match="does not exist"):
        head_factors(store, arch, 2, 0, SMALL)


def test_the_rotary_convention_matches_the_reference_definition(tmp_path, rng):
    d, base = 8, 10000.0

    def rotate(x, position):  # the reference: x cos + rotate_half(x) sin, with rotate_half(x) = (-x2, x1)
        angle = np.concatenate([position * base ** (-np.arange(d // 2) * 2.0 / d)] * 2)
        return x * np.cos(angle) + np.concatenate([-x[d // 2 :], x[: d // 2]]) * np.sin(angle)

    q, k = rng.standard_normal(d), rng.standard_normal(d)
    for p, at in ((0, 0), (3, 11), (20, 4)):
        assert rotate(q, p) @ rotate(k, at) == pytest.approx(q @ rope_rotation(d, base, at - p) @ k)
    rotation = rope_rotation(d, base, 5)
    assert np.allclose(rotation @ rotation.T, np.eye(d)) and np.allclose(rope_rotation(d, base, 0), np.eye(d))
    llama_like(tmp_path / "m", rng)
    store = TensorStore(tmp_path / "m")
    by_offset = head_spectra(store, detect(store), 0, 0, SMALL, offsets=(0, 7))[-1]
    assert by_offset.metric_name == "rope_spectrum" and set(by_offset.value) == {"0", "7"}
    plain = head_spectra(store, detect(store), 0, 0, SMALL)[0].value["sigma_max"]
    assert by_offset.value["0"]["sigma_max"] == pytest.approx(
        plain / 2
    )  # offset 0: the plain form over sqrt(head size 4)
    assert (
        abs(by_offset.value["7"]["sigma_max"] - by_offset.value["0"]["sigma_max"]) > 1e-6
    )  # the offset matters


def test_features_the_adapter_does_not_model_stop_the_analysis(tmp_path, rng):
    llama_like(
        tmp_path / "biased",
        rng,
        extra={"model.layers.0.self_attn.q_proj.bias": np.zeros(16, dtype=np.float32)},
    )
    store = TensorStore(tmp_path / "biased")
    arch = detect(store)
    assert any("biases" in u for u in arch.unsupported)
    assert all(e.status == Status.unsupported for e in head_spectra(store, arch, 0, 0, SMALL))
    assert token_path(store, arch, 0, 0, [0], 3, SMALL).status == Status.unsupported
    llama_like(tmp_path / "scaled", rng, config_extra={"rope_scaling": {"type": "yarn"}})
    scaled = TensorStore(tmp_path / "scaled")
    assert head_spectra(scaled, detect(scaled), 0, 0, SMALL, offsets=(1,))[-1].status == Status.unsupported
    # A shape that contradicts the configuration is rejected: names alone are not enough.
    llama_like(tmp_path / "wrong", rng, config_extra={"num_attention_heads": 8, "num_key_value_heads": 8})
    with pytest.raises(LabError, match="configuration implies"):
        detect(TensorStore(tmp_path / "wrong"))
    # An architecture with no adapter is analysed generically and says so.
    write(
        tmp_path / "other.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": np.eye(4, dtype=np.float32)},
    )
    generic = detect(TensorStore(tmp_path / "other.safetensors"))
    assert generic.adapter == "generic" and not generic.semantic


def test_token_paths_through_handmade_heads(tmp_path):
    store = TensorStore(fixtures.reference_model(tmp_path / "ref"))
    arch = detect(store)
    copy = token_path(store, arch, 0, 0, list(range(8)), 3, Budget()).value["per_source"]
    # Head 0 copies tokens 0-3: their own coefficient is 1 and every other is 0. It does nothing for 4-7.
    assert [c["diagonal_margin"] for c in copy[:4]] == [1.0] * 4 and [c["diagonal"] for c in copy[4:]] == [
        0.0
    ] * 4
    assert (
        copy[2]["highest"][0] == {"id": 2, "piece": None, "coefficient": 1.0}
        and copy[5]["top_k_share_of_absolute"] is None
    )
    shift = token_path(store, arch, 0, 1, [4, 5, 7], 2, Budget())
    assert [s["highest"][0]["id"] for s in shift.value["per_source"]] == [
        5,
        6,
        4,
    ]  # each sent to the next, wrapping
    assert all(s["diagonal_margin"] == -1.0 for s in shift.value["per_source"])
    # 14. a scan of some sources never claims the vocabulary, and the reference model's result is not called a proxy.
    assert shift.status == Status.partial and shift.coverage["sources_covered"] == "3 of 8"
    assert shift.coverage["destination_scan"] == "complete" and shift.metric_name == "token_path"
    assert token_path(store, arch, 0, 0, [99], 2, Budget()).status == Status.invalid


def test_a_deep_model_gets_a_proxy_with_what_it_leaves_out(tmp_path, rng):
    w = llama_like(tmp_path / "m", rng)
    store = TensorStore(tmp_path / "m")
    arch = detect(store)
    result = token_path(store, arch, 0, 1, [3, 5], 4, Budget())
    assert (
        result.metric_name == "embedding_unembedding_projection_proxy"
        and result.behavioral_validation == "not_performed_by_design"
    )
    assert any("normalization" in o for o in result.omitted_operations) and any(
        "feed-forward" in o for o in result.omitted_operations
    )
    e = w["model.embed_tokens.weight"]
    p = "model.layers.0.self_attn."
    full = (
        e @ w[p + "o_proj.weight"][:, 4:8] @ w[p + "v_proj.weight"][0:4] @ e.T
    )  # U W_O W_V E with tied U = E
    column = result.value["per_source"][1]
    assert column["diagonal"] == pytest.approx(full[5, 5])
    assert column["diagonal_margin"] == pytest.approx(full[5, 5] - np.delete(full[:, 5], 5).max())
    assert [h["id"] for h in column["highest"]] == np.argsort(-full[:, 5])[:4].tolist()


# 6 and 7. symmetries, and spectra that do not decide a label --------------------------------------


def test_conclusions_survive_valid_symmetries_and_only_those(rng):
    w1, w2, b1 = rng.standard_normal((6, 4)), rng.standard_normal((3, 6)), rng.standard_normal(6)
    x = np.array(
        [[0.3, -1.2, 0.8, 2.0], [1.0, 0.0, -0.5, 0.1]]
    ).T  # two handcrafted vectors, for the fixture network only

    def relu_net(a, c, bias):
        return c @ np.maximum(a @ x + bias[:, None], 0)

    order, scale = rng.permutation(6), np.exp(rng.normal(size=6))
    for a, c, bias in (
        symmetry.permute_hidden(w1, w2, order, b1),
        symmetry.rescale_hidden(w1, w2, scale, "relu", b1),
    ):
        assert np.allclose(relu_net(a, c, bias), relu_net(w1, w2, b1))
    for activation in ("gelu", "silu"):
        with pytest.raises(ValueError, match="does not preserve"):
            symmetry.rescale_hidden(w1, w2, scale, activation)
    with pytest.raises(ValueError, match="positive"):
        symmetry.rescale_hidden(w1, w2, -scale, "relu")
    recovered = symmetry.match_permutation(w1[order], w1)
    assert recovered["one_to_one"] and recovered["mapping"] == order.tolist()
    assert symmetry.match_permutation(np.ones((3, 2)), np.ones((3, 2)))["status"] == "unknown_alignment"
    report = symmetry.audit(w1, w2)
    assert (
        report["report"]["relu_rescaling"]["linear_path_change"]
        < 1e-9
        < report["report"]["relu_rescaling"]["w1_singular_values_change"]
    )
    assert (
        report["declared_behaviour"]["singular_values_of_single_matrix"]["relu_rescaling"]
        == "coordinate_dependent"
    )


def test_the_same_spectrum_does_not_give_the_same_label(tmp_path):
    identity, permutation = np.eye(8), np.eye(8)[[2, 0, 3, 1, 5, 4, 7, 6]]
    rotation, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((8, 8)))
    for matrix in (identity, permutation, rotation):
        assert np.allclose(np.linalg.svd(matrix, compute_uv=False), 1.0)  # identical singular values
    labels = [
        {h.rule_id for h in templates.candidates("m", templates.fit(m))}
        for m in (identity, permutation, rotation)
    ]
    assert (
        "template.identity" in labels[0]
        and "template.permutation" in labels[1]
        and labels[2] == {"template.none"}
    )
    assert templates.candidates("m", templates.fit(rotation))[0].label.value == "unresolved"
    assert templates.relative_residual(np.eye(2), np.zeros((2, 2)))["status"] == "undefined"
    assert templates.relative_residual(np.eye(2) * 2, np.eye(2), basis=np.eye(2))["value"] == pytest.approx(
        1.0
    )
    sparse = TensorStore(fixtures.matrices(tmp_path))
    found = templates.candidates("s", templates.fit(sparse.rows("sparse_association", 0, 6, "float64")))
    assert [h.label.value for h in found] == ["association_like_candidate"] and found[0].counterevidence


# 8. malformed and hostile inputs -----------------------------------------------------------------


def raw_file(path, header: bytes, payload: bytes = b""):
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return path


def test_headers_are_validated_before_they_are_trusted(tmp_path):
    entry = '"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}'
    cases = {
        "duplicate_tensor": (("{" + entry + ", " + entry + "}").encode(), b"\0" * 8),
        "malformed_header": (b"{not json", b""),
        "outside": (b'{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 800]}}', b"\0" * 8),
        "wrong_size": (b'{"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}', b"\0" * 8),
        "overlap": (b'{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}', b"\0" * 12),
        "hole": (b'{"a": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}', b"\0" * 8),
        "negative": (b'{"a": {"dtype": "F32", "shape": [-2], "data_offsets": [0, 8]}}', b"\0" * 8),
    }  # fmt: skip
    for name, (header, payload) in cases.items():
        with pytest.raises(LabError) as caught:
            read_header(raw_file(tmp_path / f"{name}.safetensors", header, payload))
        assert caught.value.code == (
            "duplicate_tensor" if name == "duplicate_tensor" else "malformed_header"
        ), name
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", 2**60) + b"{}")  # a claimed size is not believed
    with pytest.raises(LabError, match="not valid"):
        read_header(huge)
    for suffix in (".pt", ".pth", ".bin"):
        with pytest.raises(LabError) as refused:
            TensorStore(tmp_path.joinpath("model" + suffix).with_suffix(suffix)) if (
                tmp_path / ("model" + suffix)
            ).write_bytes(b"x") else None
        assert refused.value.code == "pickle_refused"


def test_unknown_dtypes_packed_weights_and_shard_problems_are_reported(tmp_path, rng):
    raw_file(
        tmp_path / "odd.safetensors",
        b'{"a": {"dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4]}}',
        b"\0" * 4,
    )
    record = TensorStore(tmp_path / "odd.safetensors").record("a")
    assert not record.known_dtype and record.operations == ()
    packed = TensorStore(write(tmp_path / "q.safetensors", {"layers.0.q_proj.weight": np.ones((4, 4), dtype=np.uint32),
                                                             "layers.0.q_proj.scales": np.ones((4, 1), dtype=np.float32)}))  # fmt: skip
    assert all(r.quantization_suspected and not r.operations for r in packed.records.values())
    folder = tmp_path / "shards"
    folder.mkdir()
    write(folder / "model-00001-of-00002.safetensors", {"a": rng.standard_normal((2, 2)).astype(np.float32)})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))  # fmt: skip
    store = TensorStore(folder)
    assert [p["code"] for p in store.problems] == [
        "missing_shard"
    ] and "b" not in store.records  # absent, never zero
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../outside.safetensors"}})
    )
    with pytest.raises(LabError) as escaped:
        TensorStore(folder)
    assert escaped.value.code == "path_traversal"
    write(folder / "model-00002-of-00002.safetensors", {"a": np.zeros((2, 2), dtype=np.float32)})
    (folder / "model.safetensors.index.json").unlink()
    with pytest.raises(LabError, match="stored in both"):
        TensorStore(folder)


# 9. planted checkpoint differences; unaligned comparisons ----------------------------------------


def test_planted_differences_are_recovered_exactly(tmp_path):
    base_path, variant_path, planted = fixtures.checkpoint_pair(tmp_path)
    base, variant = TensorStore(base_path), TensorStore(variant_path)
    unverified = comparison.compare(base, variant, Budget(max_disk_passes=100))
    assert (
        unverified["alignment"]["status"] == "alignment_unverified"
        and unverified["interpretation_allowed"] is False
    )
    assert comparison.update_contrast(unverified, unverified)["status"] == "unsupported"
    stated = comparison.compare(
        base,
        variant,
        Budget(max_disk_passes=100),
        {"common_base": "fixture", "vocabulary_mapping": "identical"},
    )
    assert (
        stated["alignment"]["status"] == "aligned_by_assertion"
        and "cannot be excluded" in stated["alignment"]["note"]
    )
    rows = {t["name"]: t for t in stated["tensors"]}
    for name, delta in planted.items():
        stored_base = base.rows(name, 0, delta.shape[0], "float64")
        exact = variant.rows(name, 0, delta.shape[0], "float64") - stored_base
        assert rows[name]["delta_frobenius"] == pytest.approx(np.linalg.norm(exact), rel=1e-12)
        assert rows[name]["local_relative_change"] == pytest.approx(
            np.linalg.norm(exact) / np.linalg.norm(stored_base)
        )
    assert rows["untouched.weight"]["identical"] and rows["untouched.weight"]["update_energy_share"] == 0.0
    assert sum(t["update_energy_share"] for t in stated["tensors"]) == pytest.approx(1.0)
    contrast = comparison.update_contrast(stated, stated)
    assert contrast["name"] == "relative_training_update_contrast" and all(
        v["update_contrast"] == 0 for v in contrast["value"]
    )
    # Identical checkpoints: shares are undefined, not zero.
    same = comparison.compare(base, base, Budget(max_disk_passes=100))
    assert same["total_delta_frobenius_squared"] == 0 and all(
        t["update_energy_share"] is None for t in same["tensors"]
    )
    assert "undefined" in same["energy_share_status"]


def test_checkpoints_of_different_shape_are_not_compared(tmp_path, rng):
    a = TensorStore(write(tmp_path / "a.safetensors", {"w": rng.standard_normal((4, 4)).astype(np.float32)}))
    b = TensorStore(write(tmp_path / "b.safetensors", {"w": rng.standard_normal((4, 5)).astype(np.float32)}))
    with pytest.raises(LabError) as rejected:
        comparison.compare(a, b, Budget())
    assert rejected.value.code == "unaligned"
    zero = TensorStore(write(tmp_path / "z.safetensors", {"w": np.zeros((4, 4), dtype=np.float32)}))
    delta = comparison.tensor_delta(zero, a, "w", Budget())
    assert delta["local_relative_change"] is None and "undefined" in delta["local_relative_change_status"]


# 10. undefined values are serialised as null, never as an invented number -------------------------


def test_nothing_nonfinite_or_invented_reaches_json():
    text = dumps({"a": float("nan"), "b": [float("inf"), np.float32(1.5)], "c": np.arange(2)})
    assert (
        json.loads(text) == {"a": None, "b": [None, 1.5], "c": [0, 1]}
        and "NaN" not in text
        and "Infinity" not in text
    )
    evidence = Evidence(component_id="x", metric_name="m", status=Status.undefined, value=float("nan"))
    assert json.loads(evidence.to_json())["value"] is None


# 11. bounds ------------------------------------------------------------------------------------


def test_bounds_hold_on_exact_fixtures_and_refuse_what_they_do_not_cover(rng):
    w1, w2 = rng.standard_normal((6, 4)), rng.standard_normal((3, 6))
    d1, d2 = rng.standard_normal((6, 4)) * 0.1, rng.standard_normal((3, 6)) * 0.1
    norm = lambda m: float(np.linalg.svd(m, compute_uv=False)[0])  # noqa: E731
    radius = 1.5
    both = bounds.two_layer(norm(w1), norm(w2), norm(d1), norm(d2), radius)
    separate = (
        bounds.two_layer(norm(w1), norm(w2), norm(d1), 0, radius)["value"]
        + bounds.two_layer(norm(w1), norm(w2), 0, norm(d2), radius)["value"]
    )
    # The joint term is real: changing both can exceed the sum of the two single-edit bounds.
    assert (
        both["value"] == pytest.approx(separate + radius * norm(d1) * norm(d2))
        and both["terms"]["joint dW2*dW1"] > 0
    )
    # Checked against the fixture network on handcrafted vectors of the domain's radius.
    for x in (
        np.array([1.5, 0, 0, 0]),
        np.array([-0.75, 0.75, 0.75, -0.75]),
        radius * np.linalg.svd(d1)[2][0],
    ):
        change = (w2 + d2) @ np.maximum((w1 + d1) @ x, 0) - w2 @ np.maximum(w1 @ x, 0)
        assert np.linalg.norm(change) <= both["value"]
    assert both["status"] == "ok" and "not a certified" in both["rounding"] and "local" in both["scope"]
    assert bounds.two_layer(1, 1, 1, 1, 1, activation="gelu")["status"] == "unsupported_bound"
    assert bounds.two_layer(1, 1, 1, 1, 1, biases=True)["status"] == "unsupported_bound"
    assert bounds.linear(0.5, 2.0)["value"] == 1.0


# composition -------------------------------------------------------------------------------------


def test_composition_ratios_match_explicit_products_and_report_coverage(tmp_path, rng):
    w = llama_like(tmp_path / "m", rng, heads=2, kv=2)
    store = TensorStore(tmp_path / "m")
    arch = detect(store)
    result = composition.ratios(store, arch, Budget(), range(0, 2), range(0, 2))
    assert result["status"] == "ok" and result["coverage"] == {
        "pairs_possible": 4,
        "pairs_examined": 4,
        "selection": "all",
    }
    a, b = "model.layers.0.self_attn.", "model.layers.1.self_attn."
    ov_a = w[a + "o_proj.weight"][:, 0:4] @ w[a + "v_proj.weight"][0:4]
    ov_b = w[b + "o_proj.weight"][:, 4:8] @ w[b + "v_proj.weight"][4:8]
    qk_b = w[b + "q_proj.weight"][4:8].T @ w[b + "k_proj.weight"][4:8]
    edge = next(e for e in result["edges"] if (e["from"], e["to"]) == ("layer.0.head.0", "layer.1.head.1"))
    fro = np.linalg.norm
    assert edge["ov_to_ov"] == pytest.approx(fro(ov_b @ ov_a) / (fro(ov_b) * fro(ov_a)))
    assert edge["ov_to_key"] == pytest.approx(fro(qk_b @ ov_a) / (fro(qk_b) * fro(ov_a)))
    assert edge["ov_to_query"] == pytest.approx(fro(qk_b.T @ ov_a) / (fro(qk_b) * fro(ov_a)))
    capped = composition.ratios(store, arch, Budget(), range(0, 2), range(0, 2), max_pairs=3)
    assert (
        capped["status"] == "partial"
        and capped["coverage"]["pairs_examined"] == 3
        and "seed" in capped["coverage"]["selection"]
    )


# 12, 13. experiments: reproducibility, budgets, resume, cache invalidation -----------------------


def experiment(tmp_path, model, out, **overrides):
    config = {"model_path": str(model), "output_dir": str(tmp_path / out), "analyses": ["streaming_statistics", "spectral_summary", "template_match"],
              "resources": {"memory_budget_gib": 1.0, "max_disk_passes": 4}, **overrides}  # fmt: skip
    path = tmp_path / f"{out}.yaml"
    path.write_text(yaml.safe_dump(config))
    return load_config(path)


def test_an_experiment_writes_a_complete_static_report(tmp_path):
    model = fixtures.matrices(tmp_path / "fx")
    before = hashlib.sha256(model.read_bytes()).hexdigest()
    out = run(experiment(tmp_path, model, "run"))
    for name in ("manifest.json", "tensor_inventory.json", "metrics.jsonl", "hypotheses.jsonl", "unsupported.jsonl", "resource_usage.json", "report.html"):  # fmt: skip
        assert (out / name).is_file(), name
    data = load(out)
    assert (
        data["manifest"]["behavioral_validation"] == "not_performed_by_design"
        and "No model was instantiated" in data["manifest"]["execution_boundary"]
    )
    by = {(m["component_id"], m["metric_name"]): m for m in data["metrics"]}
    assert (
        by[("zeros", "spectral_summary")]["status"] == "undefined"
        and by[("nonfinite", "streaming_statistics")]["status"] == "invalid"
    )
    assert (
        by[("nonfinite", "template_match")]["status"] == "invalid"
        and by[("half_precision", "streaming_statistics")]["value"]["stored_dtype"] == "F16"
    )
    labels = {(h["component_id"], h["label"]) for h in data["hypotheses"]}
    assert ("permutation", "reusable_operation_candidate") in labels and ("rank_two", "unresolved") in labels
    # Each of the outcomes that must not be confused is kept apart.
    reasons = {(d["component_id"], d["status"]) for d in data["unsupported"]}
    assert ("zeros", "undefined") in reasons and ("nonfinite", "invalid") in reasons
    html = (out / "report.html").read_text()
    assert "was not instantiated or run" in html and "http" not in html.replace(
        "http-equiv", ""
    )  # nothing fetched from anywhere
    assert hashlib.sha256(model.read_bytes()).hexdigest() == before
    with pytest.raises(LabError) as inside_source:
        run(experiment(tmp_path, fixtures.reference_model(tmp_path / "ref"), "ref/out"))
    assert inside_source.value.code == "output_in_source"


def test_results_are_reused_only_for_the_same_content_and_settings(tmp_path, rng):
    model = write(tmp_path / "m.safetensors", {"w": rng.standard_normal((20, 10)).astype(np.float32)})
    first = load(run(experiment(tmp_path, model, "run", content_hash=True)))
    assert first["usage"]["cache_hits"] == 0
    again = load(run(experiment(tmp_path, model, "run", content_hash=True)))
    assert (
        again["usage"]["cache_hits"] == 1
        and again["metrics"][0]["value"]["mean"] == first["metrics"][0]["value"]["mean"]
    )
    other_seed = load(run(experiment(tmp_path, model, "run", content_hash=True, numerics={"seed": 7})))
    assert other_seed["usage"]["cache_hits"] == 0
    write(
        model, {"w": rng.standard_normal((20, 10)).astype(np.float32)}
    )  # same name and shape, different numbers
    changed = load(run(experiment(tmp_path, model, "run", content_hash=True)))
    assert (
        changed["usage"]["cache_hits"] == 0
        and changed["metrics"][0]["value"]["mean"] != first["metrics"][0]["value"]["mean"]
    )
    # A half-written cache entry from an interrupted run is recomputed, not trusted.
    for file in (tmp_path / "run" / "cache").glob("*.json"):
        file.write_text('[{"component_id": "w", "metri')
    assert load(run(experiment(tmp_path, model, "run", content_hash=True)))["usage"]["cache_hits"] == 0


def test_selectors_never_fall_back_to_everything(tmp_path, rng):
    assert list(half_open("0:2", 4, "layers")) == [0, 1] and list(half_open("3", 4, "heads")) == [3]
    for bad in ("2:2", "3:1", "0:9", "a:b", None):
        with pytest.raises(LabError) as caught:
            half_open(bad, 4, "layers")
        assert caught.value.code == "bad_selection"
    model = write(tmp_path / "m.safetensors", {"w": rng.standard_normal((4, 4)).astype(np.float32)})
    with pytest.raises(LabError, match="matches no tensor"):
        run(experiment(tmp_path, model, "run", selection={"tensor_regex": "nothing_like_this"}))
    with pytest.raises(LabError, match="not a valid regular expression"):
        experiment(tmp_path, model, "run2", selection={"tensor_regex": "("})
    with pytest.raises(LabError, match="unknown analyses"):
        experiment(tmp_path, model, "run3", analyses=["intelligence_score"])
    # The example pattern from the documentation: one backslash before the literal dot, after YAML parsing.
    text = "model_path: x\noutput_dir: y\nselection:\n  tensor_regex: '.*(q_proj|k_proj|v_proj|o_proj)\\.weight$'\n"
    (tmp_path / "ex.yaml").write_text(text)
    pattern = load_config(tmp_path / "ex.yaml").selection.tensor_regex
    assert (
        pattern == r".*(q_proj|k_proj|v_proj|o_proj)\.weight$"
        and Config.model_fields["mode"].default == "static_only"
    )
    # Heads of a checkpoint with no adapter are declined, not guessed at.
    out = run(
        experiment(
            tmp_path, model, "heads", analyses=["head_spectra"], selection={"layers": "0:1", "heads": "0:1"}
        )
    )
    assert "no architecture adapter applies" in load(out)["unsupported"][0]["reason"]


# the Lab tab ---------------------------------------------------------------------------------------


def test_the_lab_tab_runs_an_experiment_through_the_app(tmp_path, monkeypatch):
    from modeldive.analyzers.lab_run import LabRun, describe
    from modeldive.core import ModelDiveError, Progress, default_registry

    monkeypatch.setenv("MODELDIVE_HOME", str(tmp_path / "home"))
    registry = default_registry()
    source = registry.open(fixtures.reference_model(tmp_path / "ref"))
    info = describe(source)
    assert (
        info["available"]
        and info["adapter"]["adapter"] == "attention_only_reference"
        and info["analysable"] == 6
    )
    lab = registry.model_analyzers["lab"]
    assert isinstance(lab, LabRun) and lab.available().ok
    result = lab.analyze([source], {"analyses": ["head_spectra", "token_paths"], "layers": "0:1", "heads": "0:2", "source_token_ids": "0:8"}, Progress())  # fmt: skip
    assert result["measurements"] == 6 and str(tmp_path / "home") in result["directory"]
    assert "was not instantiated or run" in result["report_html"]
    with pytest.raises(ModelDiveError, match="outside what exists"):
        lab.analyze([source], {"analyses": ["head_spectra"], "layers": "0:9", "heads": "0:1"}, Progress())
    # A format the laboratory does not read is declined with a reason, not analysed some other way.
    other = tmp_path / "weights.npz"
    np.savez(other, w=np.eye(3))
    assert describe(registry.open(other))["available"] is False


# scratch-backed factors -----------------------------------------------------------------------------


def test_a_sketch_too_large_for_memory_is_kept_on_scratch(tmp_path, rng):
    from modeldive.lab.scratch import Scratch

    rows, cols, true = 6000, 200, 1.0 / np.arange(1, 201)
    u, _ = np.linalg.qr(rng.standard_normal((rows, cols)))
    v, _ = np.linalg.qr(rng.standard_normal((cols, cols)))
    store = TensorStore(
        write(
            tmp_path / "m.safetensors",
            {"w": ((u * true) @ v.T).astype(np.float32), "wide": ((u * true) @ v.T).T.astype(np.float32)},
        )
    )
    budget = Budget(memory_gib=0.0066, scratch_gib=0.01, max_disk_passes=8, scratch_dir=str(tmp_path))
    decided = plan(rows, cols, budget, 16, 8)
    assert decided["mode"] == "streaming_scratch" and decided["scratch_bytes"] == rows * 24 * 8
    total = float((true**2).sum())
    result = spectrum(
        Stored(store, "w", budget), budget, rank=16, oversampling=8, power_iterations=1, frobenius_sq=total
    )
    assert (
        result["status"] == "approximate"
        and "scratch" in result["method"]
        and result["scratch_peak_bytes"] == rows * 24 * 8
    )
    assert result["leading_singular_values"][:8] == pytest.approx(true[:8], rel=2e-2)
    assert result["tail_energy_fraction"] == pytest.approx(float((true[24:] ** 2).sum()) / total, abs=5e-3)
    assert not list(tmp_path.glob("llm-diving-scratch-*"))  # removed afterwards
    # The same matrix lying the other way: the long side is still the one put on disk.
    other = Budget(memory_gib=0.0066, scratch_gib=0.01, max_disk_passes=8, scratch_dir=str(tmp_path))
    wide = spectrum(
        Stored(store, "wide", other), other, rank=16, oversampling=8, power_iterations=1, frobenius_sq=total
    )
    assert wide["leading_singular_values"][:8] == pytest.approx(true[:8], rel=2e-2)
    # Without enough scratch the work is declined, and a scratch array over budget is refused.
    assert plan(rows, cols, Budget(memory_gib=0.0066, scratch_gib=1e-4), 16, 8)["mode"] == "resource_limit"
    with Scratch(1000) as space, pytest.raises(LabError) as over:
        space.array((100, 100))
    assert over.value.code == "resource_limit"


def test_an_accelerated_backend_agrees_with_the_cpu(rng):
    from modeldive.lab import backends

    left, right = rng.standard_normal((1200, 900)), rng.standard_normal((900, 40))
    exact = left @ right
    found = backends.capabilities()
    try:
        chosen = backends.use("auto")
        if chosen["backend"] == "cpu":
            assert not (found["mps"] or found["cuda"]) and "not available" in chosen["note"]
            pytest.skip("no accelerated backend on this machine")
        assert chosen["product_dtype"] == "float32"
        assert np.allclose(backends.matmul(left, right), exact, rtol=1e-3, atol=1e-2)  # float32 products
        assert np.array_equal(
            backends.matmul(left[:4, :4], right[:4, :4]), left[:4, :4] @ right[:4, :4]
        )  # small ones stay on the CPU
    finally:
        backends.use("cpu")
    assert np.array_equal(backends.matmul(left, right), exact)


# certified bounds -------------------------------------------------------------------------------------


def test_certified_bounds_are_never_below_the_exact_value(rng):
    from fractions import Fraction

    from modeldive.lab import certified

    for _ in range(20):
        values = rng.standard_normal(500).astype(np.float32)
        exact_sq = sum(Fraction(float(v)) ** 2 for v in values)  # exact rational arithmetic
        computed = float((values.astype(np.float64) ** 2).sum())
        bound = certified.frobenius_upper(computed, values.size)
        assert bound["certified"] and Fraction(bound["value"]) ** 2 >= exact_sq
        assert bound["value"] <= math.sqrt(computed) * (1 + 1e-9)  # and it costs almost nothing
    a, b, c = 0.1, 0.2, 0.3
    assert Fraction(certified.product(a, b, c)) >= Fraction(a) * Fraction(b) * Fraction(c)
    assert Fraction(certified.total(a, b, c)) >= Fraction(a) + Fraction(b) + Fraction(c)
    assert (
        certified.product(0.0, 5.0) == 0.0
        and certified.frobenius_upper(float("inf"), 3)["status"] == "invalid"
    )
    with pytest.raises(ValueError):
        certified.product(-1.0, 2.0)
    exact = Fraction(1.5) * (
        Fraction(2.0) * Fraction(0.1) + Fraction(0.3) * Fraction(3.0) + Fraction(0.3) * Fraction(0.1)
    )
    sure = bounds.two_layer(3.0, 2.0, 0.1, 0.3, 1.5, certified=True)
    assert sure["certified"] and "certificate" in sure["rounding"] and Fraction(sure["value"]) >= exact
    plain = bounds.two_layer(3.0, 2.0, 0.1, 0.3, 1.5)
    assert not plain["certified"] and sure["value"] >= plain["value"]
    assert bounds.linear(0.5, 2.0, certified=True)["value"] >= 1.0


# packed weights ----------------------------------------------------------------------------------------


def test_mlx_packed_weights_are_decoded_and_labelled_as_such(tmp_path, rng):
    from test_mlx import quantized_layer

    packed, scales, biases, expected = quantized_layer(rng, bits=4, group_size=64)
    folder = tmp_path / "mlx"
    folder.mkdir()
    write(
        folder / "model.safetensors",
        {
            "layers.0.q_proj.weight": packed,
            "layers.0.q_proj.scales": scales,
            "layers.0.q_proj.biases": biases,
        },
    )
    (folder / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}))
    store = TensorStore(folder)
    record = store.record("layers.0.q_proj.weight")
    assert (
        record.dtype == "MLX_Q4"
        and record.shape == (6, 128)
        and "mlx_affine(bits=4, group_size=64)" == record.decoder
    )
    assert np.allclose(store.rows("layers.0.q_proj.weight", 0, 6, "float32"), expected)
    assert np.allclose(store.rows("layers.0.q_proj.weight", 2, 5, "float64"), expected[2:5])
    assert store.record("layers.0.q_proj.scales").operations == ()  # auxiliary: not analysed as a weight
    stats = streaming_statistics(store, "layers.0.q_proj.weight", Budget())
    assert stats["frobenius_norm"] == pytest.approx(np.linalg.norm(expected.astype(np.float64)), rel=1e-6)
    assert "not recovered" in stats["decoder_note"] and stats["stored_dtype"] == "MLX_Q4"
    assert Stored(store, "layers.0.q_proj.weight", Budget()).storage_eps == 2.0**-4
    # A packed weight with no scales beside it is still not treated as ordinary numbers.
    alone = TensorStore(write(tmp_path / "alone.safetensors", {"layers.0.q_proj.weight": packed}))
    assert (
        alone.record("layers.0.q_proj.weight").quantization_suspected
        and not alone.record("layers.0.q_proj.weight").operations
    )


# permutations and the structure of changes ------------------------------------------------------------


def test_declared_permutations_are_undone_before_differencing(tmp_path, rng):
    w1, w2 = rng.standard_normal((6, 5)).astype(np.float32), rng.standard_normal((4, 6)).astype(np.float32)
    order = rng.permutation(6)
    planted = np.zeros_like(w1)
    planted[2] = 0.25
    # The variant is the base with a small change, then with its hidden units shuffled.
    base = TensorStore(write(tmp_path / "base.safetensors", {"w1": w1, "w2": w2}))
    shuffled_w1, shuffled_w2 = np.empty_like(w1), np.empty_like(w2)
    shuffled_w1[order], shuffled_w2[:, order] = w1 + planted, w2
    variant = TensorStore(write(tmp_path / "variant.safetensors", {"w1": shuffled_w1, "w2": shuffled_w2}))
    raw = {t["name"]: t for t in comparison.compare(base, variant, Budget(max_disk_passes=99))["tensors"]}
    assert raw["w2"]["delta_frobenius"] > 1.0  # looks like a large change, but is only a reordering
    manifest = {"common_base": "fixture", "vocabulary_mapping": "identical",
                "known_permutations": [{"order": order.tolist(), "rows_of": ["w1"], "cols_of": ["w2"]}]}  # fmt: skip
    told = comparison.compare(base, variant, Budget(max_disk_passes=99), manifest)
    rows = {t["name"]: t for t in told["tensors"]}
    assert (
        told["permutations_applied_to"] == ["w1", "w2"]
        and rows["w2"]["identical"]
        and rows["w2"]["permutation_applied"] == ["cols"]
    )
    assert (
        rows["w1"]["delta_frobenius"] == pytest.approx(np.linalg.norm(planted))
        and rows["w1"]["update_energy_share"] == 1.0
    )
    assert any("applied to the variant; not verified" in c["detail"] for c in told["alignment"]["checks"])
    for bad in (
        {"order": [0, 0, 1, 2, 3, 4], "rows_of": ["w1"]},
        {"order": [0, 1, 2], "rows_of": ["w1"]},
        {"order": order.tolist(), "rows_of": ["nope"]},
    ):
        with pytest.raises(LabError) as refused:
            comparison.compare(base, variant, Budget(max_disk_passes=99), {"known_permutations": [bad]})
        assert refused.value.code == "bad_provenance"


def test_the_rank_and_subspace_of_a_change_are_measured(tmp_path, rng):
    base_matrix = rng.standard_normal((60, 40))
    _, _, vt = np.linalg.svd(base_matrix, full_matrices=False)
    inside = np.outer(
        rng.standard_normal(60), vt[0]
    )  # a rank-one change along the base's main input direction
    outside = np.outer(rng.standard_normal(60), vt[-1])  # and one along its weakest
    base = TensorStore(write(tmp_path / "b.safetensors", {"w": base_matrix.astype(np.float32)}))
    budget = Budget(max_disk_passes=99)
    results = {}
    for name, change in (("inside", inside), ("outside", outside)):
        variant = TensorStore(
            write(tmp_path / f"{name}.safetensors", {"w": (base_matrix + change).astype(np.float32)})
        )
        results[name] = comparison.delta_structure(base, variant, "w", budget, rank=4)
        assert (
            results[name]["directions_for_90_percent_of_captured_change"] == 1
            and results[name]["status"] == "approximate"
        )
        assert results[name]["leading_singular_values"][0] == pytest.approx(
            np.linalg.svd(change, compute_uv=False)[0], rel=1e-4
        )
    assert results["inside"]["subspace_overlap_with_base"] == pytest.approx(
        1.0, abs=0.06
    )  # wholly in the base's main directions
    assert (
        results["outside"]["subspace_overlap_with_base"]
        < 0.02
        < results["outside"]["unrelated_baseline"] + 0.01
    )
    assert comparison.delta_structure(base, base, "w", budget)["status"] == "undefined"
    full = comparison.compare(base, TensorStore(tmp_path / "inside.safetensors"), budget, structure_of=1)
    assert full["delta_structure"][0]["name"] == "w" and full["delta_structure"][0]["rank_examined"] == 16


# longer paths and the induction template ---------------------------------------------------------------


def test_chains_of_three_heads_match_explicit_products(tmp_path, rng):
    w = llama_like(tmp_path / "m", rng, heads=2, kv=2, layers=3)
    store = TensorStore(tmp_path / "m")
    arch = detect(store)
    result = composition.paths(store, arch, Budget(), range(0, 3), range(0, 2), length=3)
    assert result["coverage"] == {"paths_possible": 8, "paths_examined": 8, "selection": "all"}
    assert result["random_baseline"] == pytest.approx(1 / 16)

    def ov(layer, head):
        p = f"model.layers.{layer}.self_attn."
        return (
            w[p + "o_proj.weight"][:, head * 4 : head * 4 + 4]
            @ w[p + "v_proj.weight"][head * 4 : head * 4 + 4]
        )

    chain = next(
        c for c in result["paths"] if c["path"] == ["layer.0.head.1", "layer.1.head.0", "layer.2.head.1"]
    )
    a, b, c = ov(0, 1), ov(1, 0), ov(2, 1)
    fro = np.linalg.norm
    assert chain["ratio"] == pytest.approx(fro(c @ b @ a) / (fro(a) * fro(b) * fro(c)))
    assert (
        composition.paths(store, arch, Budget(), range(0, 3), range(0, 2), length=3, max_paths=5)["status"]
        == "partial"
    )


def test_the_induction_template_requires_all_three_static_prerequisites(tmp_path):
    from modeldive.lab import induction

    d_model, d, vocab = 32, 4, 8
    select = lambda start: np.eye(d, d_model, k=start)  # noqa: E731  reads coordinates start..start+d
    place = lambda start: np.eye(d_model, d, k=-start)  # noqa: E731  writes into coordinates start..start+d
    folder = tmp_path / "m"
    folder.mkdir()
    tensors = {
        "model.embed_tokens.weight": np.eye(vocab, d_model),
        # Head A: its keys are its queries rotated one step, so the match is strongest one position back; it writes into 4..8.
        "model.layers.0.self_attn.q_proj.weight": select(0), "model.layers.0.self_attn.k_proj.weight": rope_rotation(d, 10000.0, 1) @ select(0),
        "model.layers.0.self_attn.v_proj.weight": select(0), "model.layers.0.self_attn.o_proj.weight": place(4),
        # Head B: its keys read 4..8, where A wrote; its output copies coordinates 0..4.
        "model.layers.1.self_attn.q_proj.weight": select(0), "model.layers.1.self_attn.k_proj.weight": select(4),
        "model.layers.1.self_attn.v_proj.weight": select(0), "model.layers.1.self_attn.o_proj.weight": place(0),
    }  # fmt: skip
    write(folder / "model.safetensors", {k: v.astype(np.float32) for k, v in tensors.items()})
    (folder / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": d_model, "vocab_size": vocab, "num_hidden_layers": 2,
        "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": d, "tie_word_embeddings": True}))  # fmt: skip
    store = TensorStore(folder)
    arch = detect(store)
    found = induction.prerequisites(store, arch, Budget(), range(0, 2), range(0, 1), [0, 1, 2, 3])["pairs"][0]
    assert found["met"] == {
        "P1_previous_position": True,
        "P2_key_composition": True,
        "P3_copying_output": True,
    }
    scores = found["measurements"]["offset_scores"]
    assert max(scores, key=scores.get) == -1 and found["measurements"][
        "key_composition_ratio"
    ] == pytest.approx(0.5)
    hypothesis = found["hypothesis"]
    assert (
        hypothesis.label.value == "reusable_operation_candidate"
        and "not evidence that the model performs induction" in hypothesis.statement
    )
    assert len(hypothesis.counterevidence) == 3
    # Tokens 4..7 are not copied by B: one prerequisite fails and the pair is left unresolved.
    missed = induction.prerequisites(store, arch, Budget(), range(0, 2), range(0, 1), [4, 5, 6, 7])["pairs"][
        0
    ]
    assert missed["met"]["P3_copying_output"] is False and missed["hypothesis"].label.value == "unresolved"
    assert "P3_copying_output" in missed["hypothesis"].statement


# the new experiment types --------------------------------------------------------------------------------


def test_virtual_edits_bounds_and_symmetry_audits_run_as_experiments(tmp_path, rng):
    w1, w2 = rng.standard_normal((6, 4)).astype(np.float32), rng.standard_normal((3, 6)).astype(np.float32)
    model = write(tmp_path / "m.safetensors", {"mlp.w1": w1, "mlp.w2": w2})
    before = hashlib.sha256(model.read_bytes()).hexdigest()
    config = experiment(tmp_path, model, "edit", analyses=["static_perturbation"], domain_radius=2.0,
                        edits=[{"tensor_regex": "w1$", "kind": "scale", "factor": 0.5}],
                        pairs=[{"w1": "mlp.w1", "w2": "mlp.w2", "activation": "relu", "scale_w1": 0.9, "scale_w2": 0.8},
                               {"w1": "mlp.w1", "w2": "mlp.w2", "activation": "silu"}])  # fmt: skip
    data = load(run(config))
    edit, relu, silu = data["metrics"]
    norm1, norm2 = np.linalg.norm(w1.astype(np.float64)), np.linalg.norm(w2.astype(np.float64))
    assert edit["value"]["written_to_disk"] is False and edit["value"]["frobenius_after"] == pytest.approx(
        0.5 * norm1
    )
    assert (
        edit["value"]["spectral_norm_of_change_upper"] >= 0.5 * norm1
        and edit["numerical_error"]["certified"] is True
    )
    assert (
        edit["value"]["bound"]["certified"]
        and edit["value"]["bound"]["value"] >= 2.0 * 0.5 * np.linalg.svd(w1, compute_uv=False)[0]
    )
    assert (
        "not a behavioural ablation" in edit["explanation"]
        and edit["evidence_level"] == "conditional_algebraic_result"
    )
    expected = 2.0 * (norm2 * 0.1 * norm1 + 0.2 * norm2 * norm1 + 0.2 * norm2 * 0.1 * norm1)
    assert (
        relu["status"] == "ok"
        and relu["value"]["value"] == pytest.approx(expected, rel=1e-6)
        and relu["value"]["value"] >= expected
    )
    # The certified bound really does cover the fixture network on vectors of the declared radius.
    for x in (np.array([2.0, 0, 0, 0]), 2.0 * np.linalg.svd(w1)[2][0]):
        change = (0.8 * w2) @ np.maximum((0.9 * w1) @ x, 0) - w2 @ np.maximum(w1 @ x, 0)
        assert np.linalg.norm(change) <= relu["value"]["value"]
    assert silu["status"] == "unsupported" and "silu is not handled" in silu["explanation"]
    assert hashlib.sha256(model.read_bytes()).hexdigest() == before
    with pytest.raises(LabError, match="matches no analysable tensor"):
        run(
            experiment(
                tmp_path, model, "e2", analyses=["static_perturbation"], edits=[{"tensor_regex": "nothing"}]
            )
        )
    with pytest.raises(LabError, match="needs 'edits' or 'pairs'"):
        run(experiment(tmp_path, model, "e3", analyses=["static_perturbation"]))

    heads = load(run(experiment(tmp_path, fixtures.reference_model(tmp_path / "ref"), "sym", analyses=["symmetry_audit", "paths"],
                                selection={"layers": "0:1", "heads": "0:2", "path_length": 2})))  # fmt: skip
    audits = [m for m in heads["metrics"] if m["metric_name"] == "symmetry_audit"]
    assert len(audits) == 2 and all(
        a["status"] == "ok" and a["value"]["ov_spectrum_relative_drift"] < 1e-8 for a in audits
    )
    assert all(
        a["value"]["w_v_singular_value_change"] > 1e-3 for a in audits
    )  # coordinate-dependent, as declared
    paths = next(m for m in heads["metrics"] if m["metric_name"] == "composition_path")
    assert paths["value"]["coverage"]["paths_possible"] == 0  # one layer: no later head to chain to


# adapters for architectures whose heads are only partly linear --------------------------------------


def family(
    folder,
    rng,
    model_type,
    prefix,
    output="o_proj",
    nested=False,
    layer_types=None,
    query_rows=1,
    extra=None,
    tied=True,
):
    """A small checkpoint laid out like one of the supported families: 4 heads, 2 key/value heads, head size 4."""
    d_model, heads, kv, hd, vocab = 16, 4, 2, 4, 12
    layers = len(layer_types) if layer_types else 2
    folder.mkdir(parents=True, exist_ok=True)
    embed = prefix.split("layers")[0] + "embed_tokens.weight"
    tensors = {embed: rng.standard_normal((vocab, d_model)).astype(np.float32)}
    for layer in range(layers):
        if layer_types and "attention" not in layer_types[layer]:
            continue
        p = prefix.format(layer=layer)
        tensors[p + "q_proj.weight"] = rng.standard_normal((heads * hd * query_rows, d_model)).astype(
            np.float32
        )
        tensors[p + "k_proj.weight"] = rng.standard_normal((kv * hd, d_model)).astype(np.float32)
        tensors[p + "v_proj.weight"] = rng.standard_normal((kv * hd, d_model)).astype(np.float32)
        tensors[p + f"{output}.weight"] = rng.standard_normal((d_model, heads * hd)).astype(np.float32)
    tensors.update(extra or {})
    write(folder / "model.safetensors", tensors)
    scope = {"hidden_size": d_model, "vocab_size": vocab, "num_hidden_layers": layers, "num_attention_heads": heads,
             "num_key_value_heads": kv, "head_dim": hd, "tie_word_embeddings": tied, **({"layer_types": layer_types} if layer_types else {})}  # fmt: skip
    config = (
        {"model_type": model_type, "text_config": scope} if nested else {"model_type": model_type, **scope}
    )
    (folder / "config.json").write_text(json.dumps(config))
    return {k: v.astype(np.float64) for k, v in tensors.items()}


def test_an_architecture_with_normalized_queries_and_keys_gets_ov_but_not_qk(tmp_path, rng):
    types = ["conv", "full_attention", "conv", "full_attention"]
    w = family(
        tmp_path / "lfm",
        rng,
        "lfm2_moe",
        "model.layers.{layer}.self_attn.",
        output="out_proj",
        layer_types=types,
    )
    store = TensorStore(tmp_path / "lfm")
    arch = detect(store)
    assert (
        arch.adapter == "lfm2_moe_decoder"
        and arch.attention_layers == [1, 3]
        and "sha256 5dc14133903ba7a0" in arch.revision
    )
    assert "layer normalization" in arch.qk_blocker and arch.ov_blocker is None
    qk, ov = head_spectra(store, arch, 1, 3, SMALL)
    assert qk.status == Status.unsupported and "normalization" in qk.explanation
    p = "model.layers.1.self_attn."
    expected = w[p + "out_proj.weight"][:, 12:16] @ w[p + "v_proj.weight"][4:8]
    assert ov.status == Status.ok and ov.value["leading_singular_values"] == pytest.approx(
        np.linalg.svd(expected, compute_uv=False)[:4]
    )
    assert token_path(store, arch, 3, 0, [1, 2], 3, Budget()).status == Status.partial
    with pytest.raises(LabError, match="has no attention in this architecture"):
        head_factors(store, arch, 0, 0, SMALL)
    edges = composition.ratios(store, arch, Budget(), range(0, 4), range(0, 2))
    assert edges["coverage"]["pairs_possible"] == 4 and set(edges["declined_kinds"]) == {
        "ov_to_key",
        "ov_to_query",
    }
    assert all(e["ov_to_key"] is None and e["ov_to_ov"] is not None for e in edges["edges"])
    # As an experiment: the conv layers are reported, the attention layers analysed.
    data = load(run(experiment(tmp_path, tmp_path / "lfm", "lfm-run", analyses=["head_spectra", "composition", "induction_template"],
                               selection={"layers": "0:4", "heads": "0:1", "source_token_ids": "0:4"})))  # fmt: skip
    assert any("have no attention" in d.get("reason", "") for d in data["unsupported"])
    pair = next(m for m in data["metrics"] if m["metric_name"] == "induction_like_prerequisites")["value"][
        "pairs"
    ][0]
    assert (
        pair["met"]["P1_previous_position"] is None and pair["met"]["P2_key_composition"] is None
    )  # not determinable here
    with pytest.raises(LabError, match="None of the selected layers has attention"):
        run(
            experiment(
                tmp_path,
                tmp_path / "lfm",
                "lfm-none",
                analyses=["head_spectra"],
                selection={"layers": "0:1", "heads": "0:1"},
            )
        )


def test_architectures_that_normalize_or_gate_inside_the_head_get_layout_only(tmp_path, rng):
    cases = {
        "gemma4": dict(prefix="model.language_model.layers.{layer}.self_attn.", nested=True, layer_types=["sliding_attention", "full_attention", "sliding_attention"]),
        "qwen3_5": dict(prefix="model.language_model.layers.{layer}.self_attn.", nested=True, query_rows=2, layer_types=["linear_attention", "full_attention"], tied=False,
                        extra={"lm_head.weight": rng.standard_normal((12, 16)).astype(np.float32)}),
        "muse_glimmer": dict(prefix="model.language_model.layers.{layer}.self_attn.", nested=True, tied=False,
                             extra={"lm_head.weight": rng.standard_normal((12, 16)).astype(np.float32)}),
    }  # fmt: skip
    for kind, options in cases.items():
        w = family(tmp_path / kind, rng, kind, **options)
        store = TensorStore(tmp_path / kind)
        arch = detect(store)
        assert arch.qk_blocker and arch.ov_blocker, kind
        layer = arch.attention_layers[0]
        assert all(e.status == Status.unsupported for e in head_spectra(store, arch, layer, 0, SMALL)), kind
        assert token_path(store, arch, layer, 0, [1], 2, Budget()).status == Status.unsupported, kind
        with pytest.raises(LabError, match="does not describe this architecture"):
            composition.ratios(store, arch, Budget(), range(0, arch.layers), range(0, 1))
        assert any(
            n["node"] in ("normalization_barrier", "nonlinear_gate") and n.get("space") == "head"
            for n in arch.graph()
        ), kind
        if kind == "gemma4":
            assert arch.attention_layers == [0, 2] and any("are not mapped" in u for u in arch.unsupported)
        if kind == "qwen3_5":
            # Each head's rows hold its query and then its gate: the query is the first half.
            rows = head_factors(store, arch, 1, 2, SMALL)["q"].dense()
            assert np.array_equal(rows, w["model.language_model.layers.1.self_attn.q_proj.weight"][16:20])
    # Biases and sinks: declined through the stored-bias check.
    family(tmp_path / "oss", rng, "gpt_oss", "model.layers.{layer}.self_attn.", tied=False,
           extra={"lm_head.weight": rng.standard_normal((12, 16)).astype(np.float32), "model.layers.0.self_attn.q_proj.bias": np.zeros(16, dtype=np.float32)})  # fmt: skip
    oss = TensorStore(tmp_path / "oss")
    assert all(e.status == Status.unsupported for e in head_spectra(oss, detect(oss), 0, 0, SMALL))


# the candidate map and the split proposal ----------------------------------------------------------------


def test_the_candidate_map_labels_components_by_explicit_rules(tmp_path):
    from modeldive.lab import candidates

    store = TensorStore(fixtures.reference_model(tmp_path / "ref"))
    arch = detect(store)
    rows = candidates.heads(store, arch, Budget(), [0], range(0, 2), list(range(8)), {"peak_ratio": 2.0})
    copy, shift = rows
    # Head 0 copies tokens 0-3 (half the sampled tokens); head 1 sends each of 4-7 to another token.
    assert copy["copy_fraction"] == 0.5 and "reusable_operation_candidate" in copy["labels"]
    assert shift["copy_fraction"] == 0.0 and shift["labels"] == [
        "association_like_candidate"
    ]  # judged on its nonzero columns
    focused = candidates.heads(store, arch, Budget(), [0], range(1, 2), [4, 5, 6, 7], {"peak_ratio": 2.0})[0]
    assert focused["labels"] == ["association_like_candidate"] and focused[
        "median_peak_ratio"
    ] == pytest.approx(8**0.5)
    assert (
        focused["hypotheses"][0].rule_id == "map.concentrated_non_copy_mapping"
        and focused["hypotheses"][0].counterevidence
    )
    assert (
        candidates.neurons(store, arch, Budget(), [0])["status"] == "unsupported"
    )  # no feed-forward block in this format
    summary = candidates.summarise(rows, {"layers": []})
    assert summary["heads"]["examined"] == 2 and "not shares" in summary["reading"]
    data = load(run(experiment(tmp_path, tmp_path / "ref", "map", analyses=["candidate_map"],
                               selection={"layers": "0:1", "heads": "0:2", "source_token_ids": "0:8"})))  # fmt: skip
    assert (
        data["metrics"][0]["metric_name"] == "candidate_map"
        and (tmp_path / "map" / "candidate_heads.csv").is_file()
    )
    assert "not a verified division" in data["metrics"][0]["explanation"]


def test_a_split_assigns_units_by_which_update_moved_them_and_exports_without_touching_sources(tmp_path, rng):
    from modeldive.lab import split

    base = {"layer.weight": rng.standard_normal((6, 5)).astype(np.float32), "layer.bias": rng.standard_normal(6).astype(np.float32),
            "other.weight": rng.standard_normal((4, 4)).astype(np.float32)}  # fmt: skip
    delta_a, delta_b = (
        {k: np.zeros_like(v) for k, v in base.items()},
        {k: np.zeros_like(v) for k, v in base.items()},
    )
    delta_a["layer.weight"][:3] = 0.5  # A changes rows 0-2
    delta_b["layer.weight"][3:] = 0.25  # B changes rows 3-5
    delta_b["layer.bias"][:] = 0.1  # and the bias, which is one unit as a whole
    paths = {}
    for name, tensors in (("base", base), ("a", {k: v + delta_a[k] for k, v in base.items()}), ("b", {k: v + delta_b[k] for k, v in base.items()}),
                          ("both", {k: v + delta_a[k] + delta_b[k] for k, v in base.items()})):  # fmt: skip
        (tmp_path / name).mkdir()
        paths[name] = write(tmp_path / name / "model.safetensors", tensors).parent
        (paths[name] / "config.json").write_text(json.dumps({"model_type": "fixture"}))
    before = {n: hashlib.sha256((p / "model.safetensors").read_bytes()).hexdigest() for n, p in paths.items()}
    result = split.export(
        paths["base"],
        paths["a"],
        paths["b"],
        paths["both"],
        tmp_path / "out",
        Budget(),
        labels=("facts", "rule"),
    )
    assert result["energy_on_own_side"] == {"a": 1.0, "b": 1.0}  # these two updates do not overlap at all
    by = {t["name"]: t for t in result["tensors"]}
    assert (
        by["layer.weight"]["assigned_to_a"] == 3
        and by["layer.bias"]["assigned_to_a"] == 0
        and by["other.weight"]["untouched_by_both"] == 4
    )
    without_a = TensorStore(tmp_path / "out" / "without_facts")
    without_b = TensorStore(tmp_path / "out" / "without_rule")
    assert np.array_equal(
        without_a.rows("layer.weight", 0, 6), base["layer.weight"] + delta_b["layer.weight"]
    )  # A's change undone, B's kept
    assert np.array_equal(
        without_b.rows("layer.weight", 0, 6), base["layer.weight"] + delta_a["layer.weight"]
    )
    assert np.array_equal(without_b.rows("layer.bias", 0, 1)[0], base["layer.bias"]) and np.array_equal(
        without_a.rows("layer.bias", 0, 1)[0], base["layer.bias"] + 0.1
    )
    # The two controls together revert every unit exactly once, with as many per tensor as A has.
    one, two = TensorStore(tmp_path / "out" / "control_1"), TensorStore(tmp_path / "out" / "control_2")
    full = base["layer.weight"] + delta_a["layer.weight"] + delta_b["layer.weight"]
    reverted_1 = (one.rows("layer.weight", 0, 6) == base["layer.weight"]).all(axis=1)
    reverted_2 = (two.rows("layer.weight", 0, 6) == base["layer.weight"]).all(axis=1)
    assert reverted_1.sum() == 3 and (reverted_1 ^ reverted_2).all()
    assert all(
        np.array_equal(s.rows("layer.weight", i, i + 1), full[i : i + 1])
        for s, r in ((one, reverted_1), (two, reverted_2))
        for i in range(6)
        if not r[i]
    )
    manifest = json.loads((tmp_path / "out" / "split.json").read_text())
    assert (
        manifest["behavioral_validation"] == "not_performed_by_design"
        and "may refute" in manifest["what_this_is_not"]
    )
    assert {
        n: hashlib.sha256((p / "model.safetensors").read_bytes()).hexdigest() for n, p in paths.items()
    } == before
    with pytest.raises(LabError) as inside:
        split.export(paths["base"], paths["a"], paths["b"], paths["both"], paths["both"] / "x", Budget())
    assert inside.value.code == "output_in_source"
    with pytest.raises(LabError) as nothing:
        split.export(paths["base"], paths["base"], paths["b"], paths["both"], tmp_path / "out2", Budget())
    assert nothing.value.code == "undefined"


def test_updates_as_directions_are_combined_ranked_and_compared(tmp_path, rng):
    from modeldive.lab import split

    base = {"w": rng.standard_normal((8, 6)).astype(np.float32), "ids": np.arange(4, dtype=np.int64)}
    da, db = (
        rng.standard_normal((8, 6)).astype(np.float32) * 0.1,
        rng.standard_normal((8, 6)).astype(np.float32) * 0.1,
    )
    da[4:], db[:4] = 0, 0  # A moves rows 0-3, B moves rows 4-7
    stores = {}
    for name, w in (
        ("base", base["w"]),
        ("a", base["w"] + da),
        ("b", base["w"] + db),
        ("joint", base["w"] + da + db),
    ):
        (tmp_path / name).mkdir()
        stores[name] = TensorStore(
            write(tmp_path / name / "model.safetensors", {"w": w, "ids": base["ids"]}).parent
        )
    budget = Budget()
    # joint - (a - base) is the base plus B's update alone.
    out = split.linear(
        stores["joint"],
        [(stores["joint"], 1.0), (stores["a"], -1.0), (stores["base"], 1.0)],
        tmp_path / "minus_a",
        budget,
    )
    made = TensorStore(out.parent)
    assert np.allclose(made.rows("w", 0, 8, "float64"), (base["w"] + db).astype(np.float64), atol=1e-6)
    assert made.record("ids").dtype == "I64" and np.array_equal(
        made._map(made.record("ids")), base["ids"]
    )  # non-float tensors pass through
    # Projecting B's direction out of the joint displacement leaves A's update, as the two are orthogonal here.
    projected = TensorStore(
        split.linear(
            stores["joint"],
            [(stores["joint"], 1.0)],
            tmp_path / "proj",
            budget,
            project_out=(stores["base"], stores["b"]),
        ).parent
    )
    assert np.allclose(projected.rows("w", 0, 8, "float64"), (base["w"] + da).astype(np.float64), atol=1e-6)
    # The shuffled control subtracts something of exactly the same size and different content.
    control = TensorStore(
        split.linear(
            stores["joint"],
            [(stores["joint"], 1.0)],
            tmp_path / "ctl",
            budget,
            subtract_shuffled=(stores["base"], stores["a"], 3),
        ).parent
    )
    removed = (base["w"] + da + db).astype(np.float64) - control.rows("w", 0, 8, "float64")
    assert np.linalg.norm(removed) == pytest.approx(
        np.linalg.norm(da.astype(np.float64)), rel=1e-5
    ) and not np.allclose(removed, da, atol=1e-3)
    geometry = split.update_geometry(stores["base"], stores["a"], stores["b"], stores["joint"], budget)
    assert geometry["cosine_a_b"] == pytest.approx(0.0, abs=1e-9) and geometry[
        "cosine_joint_sum"
    ] == pytest.approx(1.0)
    shares = split.unit_shares(stores["base"], stores["a"], stores["b"], budget)
    top_a = split.ranked_masks(shares, 0.25, "a")["w"]
    top_b = split.ranked_masks(shares, 0.25, "b")["w"]
    random = split.ranked_masks(shares, 0.25, "random", seed=5)["w"]
    assert (
        top_a.sum() == top_b.sum() == random.sum() == 2 and top_a[:4].sum() == 2 and top_b[4:].sum() == 2
    )  # dose-matched
    reverted = TensorStore(
        split.revert(stores["joint"], stores["base"], {"w": top_a}, tmp_path / "rev", budget).parent
    )
    assert np.array_equal(reverted.rows("w", 0, 8)[top_a], base["w"][top_a]) and np.array_equal(
        reverted.rows("w", 0, 8)[~top_a], (base["w"] + da + db)[~top_a]
    )
