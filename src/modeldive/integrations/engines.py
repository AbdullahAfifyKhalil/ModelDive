"""Engines that run a model without exposing its inside: llama.cpp and Ollama.

Both run GGUF models exactly as stored, quantised, on whatever hardware they
were built for, which makes them the way to try models too large to convert to
PyTorch. They report what the model predicts and can continue text; neither
gives access to layers, so the inside view and the controls need the PyTorch or
MLX engine.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource, Progress
from ..core import ollama as ollama_library

_TOP_K = 10
_CONTEXT = 4096
_lock = threading.Lock()
_llama: tuple[Path, Any] | None = None


def _weights_file(source: ModelSource, suffix: str) -> Path:
    if source.path.is_file():
        return source.path
    files = [source.path / f for f in source.metadata.get("files", []) if str(f).lower().endswith(suffix)]
    if not files:
        raise ModelDiveError(f"No {suffix} file found in this folder.")
    return files[0]


def _pick(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    scaled = (logits - logits.max()) / temperature
    weights = np.exp(scaled)
    return int(rng.choice(scaled.size, p=weights / weights.sum()))


# -- llama.cpp ---------------------------------------------------------------------------------


def llama_cpp_installed() -> bool:
    return find_spec("llama_cpp") is not None


def run_llama_cpp(
    source: ModelSource, text: str, generate: int, temperature: float, limit: int, progress: Progress
) -> dict[str, Any]:
    global _llama
    import llama_cpp

    file = _weights_file(source, ".gguf")
    progress.update(0.05, "Loading the model in llama.cpp")
    with _lock:
        if not (_llama and _llama[0] == file):
            try:
                # n_gpu_layers=-1 puts every layer on the GPU when this build has one (Metal, CUDA, Vulkan...).
                _llama = (file, llama_cpp.Llama(str(file), n_gpu_layers=-1, n_ctx=_CONTEXT, verbose=False))
            except Exception as exc:
                raise ModelDiveError(f"llama.cpp could not load {file.name}: {exc}") from exc
        model = _llama[1]

        def piece(tokens: list[int]) -> str:
            return model.detokenize(tokens).decode("utf-8", "replace")

        def scores() -> np.ndarray:
            # The logits of the token just evaluated, straight from llama.cpp.
            return np.ctypeslib.as_array(
                llama_cpp.llama_get_logits(model.ctx), shape=(model.n_vocab(),)
            ).astype(np.float64)

        add_bos = str(model.metadata.get("tokenizer.ggml.add_bos_token", "true")).lower() != "false"
        tokens = model.tokenize(text.encode("utf-8"), add_bos=add_bos, special=True)[:limit]
        if not tokens:
            tokens = [model.token_bos()]
        prompt_length = len(tokens)
        model.reset()
        model.eval(tokens)
        rng = np.random.default_rng()
        for step in range(generate):
            if len(tokens) >= limit:
                break
            progress.update(0.1 + 0.8 * step / generate, f"Writing token {step + 1} of {generate}")
            choice = _pick(scores(), temperature, rng)
            tokens.append(choice)
            model.eval([choice])
        logits = scores()
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        order = probabilities.argsort()[::-1][:_TOP_K]
        added = piece(tokens[prompt_length:]) if len(tokens) > prompt_length else ""
        shown = tokens[1:] if add_bos else tokens
        gpu = bool(llama_cpp.llama_supports_gpu_offload())
        return {
            "text": text + added,
            "tokens": [piece([t]) for t in shown],
            "added": added,
            "at_limit": len(tokens) >= limit,
            "limit": limit,
            "note": f"Running in llama.cpp {'on the GPU' if gpu else 'on the CPU'}, quantised as stored. llama.cpp does "
            "not expose a model's layers, so the inside view and the controls are not available with this engine.",
            "candidates": [
                {"id": int(i), "token": piece([int(i)]), "prob": float(probabilities[i])} for i in order
            ],
        }


# -- Ollama --------------------------------------------------------------------------------------


def ollama_host() -> str:
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    return host if host.startswith("http") else f"http://{host}"


def ollama_running() -> bool:
    try:
        with urllib.request.urlopen(f"{ollama_host()}/api/version", timeout=0.5) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def _ollama(payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        f"{ollama_host()}/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise ModelDiveError(f"Ollama refused the request: {detail}") from error
    except OSError as error:
        raise ModelDiveError(
            f"Ollama is not answering at {ollama_host()}. Start it with: ollama serve"
        ) from error


def run_ollama(
    source: ModelSource, text: str, generate: int, temperature: float, progress: Progress
) -> dict[str, Any]:
    name = ollama_library.name_for(_weights_file(source, ".gguf") if source.path.is_dir() else source.path)
    if name is None:
        raise ModelDiveError("This file is not in the local Ollama library, so Ollama cannot run it by name.")

    def ask(prompt: str, count: int, heat: float) -> dict[str, Any]:
        # "raw" sends the text exactly as written, with no chat template wrapped around it.
        return _ollama({"model": name, "prompt": prompt, "raw": True, "stream": False, "logprobs": True,
                        "top_logprobs": _TOP_K, "options": {"num_predict": count, "temperature": heat}})  # fmt: skip

    added = ""
    if generate:
        progress.update(0.2, f"Ollama is writing {generate} tokens")
        added = str(ask(text, generate, temperature).get("response") or "")
    progress.update(0.7, "Asking Ollama for the next token")
    answer = ask(text + added, 1, 0.0)
    first = (answer.get("logprobs") or [{}])[0]
    ranked = first.get("top_logprobs") or []
    note = f"Running {name} in Ollama, quantised as stored, on the hardware Ollama is configured for. "
    if not ranked:
        note += "This version of Ollama does not report token probabilities (update Ollama to see them), so only continuing text is available. "
    note += "Ollama does not expose a model's layers, so the inside view and the controls are not available with this engine."
    return {
        "text": text + added,
        "tokens": [],
        "token_count": answer.get("prompt_eval_count"),
        "added": added,
        "at_limit": False,
        "limit": 0,
        "note": note,
        "candidates": [
            {"id": i, "token": str(c.get("token", "")), "prob": float(np.exp(c.get("logprob", -np.inf)))}
            for i, c in enumerate(ranked)
        ],
    }
