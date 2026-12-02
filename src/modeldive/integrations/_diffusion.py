"""Running an image or video generator with diffusers, and recording what happens inside.

A generator does not predict tokens. It starts from noise and, over a number of
steps, removes a little of it each time, guided by the prompt. So what there is
to see is different from a language model:

* the picture forming, step by step;
* which blocks of the generator do the most work at which step;
* which parts of the picture each word of the prompt is drawn into.

Everything is recorded with hooks on the pipeline diffusers builds, found by
shape (a block is whatever contains an attention module), so no architecture
is named here.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import threading
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from ..core import ModelDiveError, ModelSource, Progress
from . import _runtime

_GRID = 24  # prompt-attention maps are stored at this many cells a side
_MAX_WORDS = 40
_MAX_FRAMES = 24
_PREVIEW = 256
_lock = threading.Lock()
_loaded: tuple[tuple[Path, str], Generator] | None = None


def installed() -> bool:
    return find_spec("diffusers") is not None and find_spec("torch") is not None


def describe(source: ModelSource) -> dict[str, Any]:
    """Whether this generator can be run here, and if not, why, in words for the user."""
    folder = source.path if source.path.is_dir() else source.path.parent
    index_file = folder / "model_index.json"
    if not installed():
        return {
            "available": False,
            "reason": "Running a generator needs diffusers: pip install 'modeldive[generate]'",
        }
    if not index_file.is_file():
        return {
            "available": False,
            "reason": "These weights are not laid out as a diffusers pipeline (there is no model_index.json "
            "listing the text encoder, generator and VAE), so the parts cannot be assembled. This is one part "
            "of a generator, or a release in the authors' own layout; a diffusers version of the same model "
            "can be run.",
        }
    import diffusers
    import transformers

    index = json.loads(index_file.read_text(encoding="utf-8"))
    name = index.get("_class_name") or ""
    if not hasattr(diffusers, name):
        return {
            "available": False,
            "reason": f"The installed diffusers ({diffusers.__version__}) has no pipeline called {name}, so it "
            "cannot assemble this model. It may need a newer diffusers, or code that ships only with the model.",
        }
    for part, spec in index.items():
        if part.startswith("_") or not isinstance(spec, list) or len(spec) != 2 or spec[0] is None:
            continue
        library, cls = spec
        home = {"diffusers": diffusers, "transformers": transformers}.get(library)
        if home is None and hasattr(diffusers.pipelines, library):
            continue  # a part that lives inside one of diffusers' own pipelines
        if home is None:
            return {
                "available": False,
                "reason": f"Its {part} is defined by code that ships with the model ({library}), not by a "
                "library. ModelDive does not run code that comes with a model.",
            }
        if not hasattr(home, cls):
            return {
                "available": False,
                "reason": f"The installed {library} has no class called {cls}, which this model's {part} needs.",
            }
        if not (folder / part).exists():
            return {"available": False, "reason": f"The {part} folder is missing from this model."}
    signature = inspect.signature(getattr(diffusers, name).__call__).parameters
    return {
        "available": True,
        "reason": None,
        "pipeline": name,
        "kind": "video" if "num_frames" in signature else "image",
        "devices": _runtime.devices(),
        "options": [o for o in ("height", "width", "num_frames", "guidance_scale", "negative_prompt") if o in signature],
    }  # fmt: skip


def _png(array: np.ndarray, size: int = _PREVIEW) -> str:
    """An RGB array (height x width x 3, values 0 to 255) as a PNG data address, scaled up without blur."""
    from PIL import Image

    image = Image.fromarray(array.astype(np.uint8))
    scale = max(1, size // max(image.size))
    if scale > 1:
        image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
    return _encoded(image)


def _encoded(image: Any, limit: int = 768) -> str:
    if max(image.size) > limit:
        ratio = limit / max(image.size)
        image = image.resize((round(image.width * ratio), round(image.height * ratio)))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _grid(count: int, aspect: float) -> tuple[int, int] | None:
    """Rows and columns for ``count`` patches of a picture whose height / width is ``aspect``."""
    rows = round((count * aspect) ** 0.5)
    for candidate in (rows, rows - 1, rows + 1):
        if candidate > 0 and count % candidate == 0:
            return candidate, count // candidate
    return None


def _pictures(output: Any) -> list[Any]:
    """The pictures a pipeline returned, in order: one for an image, the frames for a video.

    Pipelines name their result differently (images, frames, video) and nest it
    differently (a list, or a list per prompt), so it is found by what it is.
    """
    from PIL import Image

    def flat(value: Any) -> list[Any]:
        if isinstance(value, Image.Image):
            return [value]
        if isinstance(value, (list, tuple)):
            for item in value:
                found = flat(item)
                if found:
                    # A list of pictures is the answer; a list of lists is one answer per prompt.
                    return (
                        found
                        if not isinstance(item, Image.Image)
                        else [v for v in value if isinstance(v, Image.Image)]
                    )
        return []

    values = output.values() if hasattr(output, "values") else [output]
    for value in values:
        found = flat(value)
        if found:
            return found
    return []


class _Recorder:
    """Hooks on the generator that note, for the step in progress, what its blocks and attention do."""

    def __init__(self, denoiser: Any, aspect: float, frames: int):
        import torch

        self.torch = torch
        self.aspect, self.frames = aspect, max(frames, 1)
        self.step = 0
        self.calls = 0  # runs of the generator in this step; only the first is recorded
        self.work: list[dict[int, float]] = [{}]
        self.maps: list[Any] = [None]  # per step: grid x grid x words, summed over attention modules
        self.counted: list[int] = [0]
        self.words = 0
        self.prompt_ids: list[int] | None = None
        self.hooks: list[Any] = []
        self.blocks: list[str] = []

        attentions = [
            (n, m) for n, m in denoiser.named_modules() if hasattr(m, "to_q") and hasattr(m, "to_k")
        ]
        owners: dict[str, Any] = {}
        modules = dict(denoiser.named_modules())
        for name, _ in attentions:
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            if parent and parent not in owners:
                owners[parent] = modules[parent]
        self.blocks = list(owners)
        self.hooks.append(denoiser.register_forward_pre_hook(self._count, with_kwargs=True))
        for index, block in enumerate(owners.values()):
            self.hooks.append(block.register_forward_hook(self._work(index), with_kwargs=True))

        def reads_prompt(attention: Any) -> bool:
            crossing = (
                bool(getattr(attention, "is_cross_attention", False))
                or attention.to_k.in_features != attention.to_q.in_features
            )
            return crossing or getattr(attention, "add_k_proj", None) is not None

        # Some generators have no layer that keeps prompt and picture apart: both run through the same
        # attention as one sequence. Only then are plain attention layers read as well.
        self.single = not any(reads_prompt(a) for _, a in attentions)
        self.text_length = 0
        self.text_keys: dict[int, Any] = {}
        for _, attention in attentions:
            if not (self.single or reads_prompt(attention)):
                continue  # the picture attending to itself: no prompt involved
            held: dict[str, Any] = {}
            for name in ("to_q", "to_k", "add_q_proj", "add_k_proj"):
                layer = getattr(attention, name, None)
                if layer is not None:
                    self.hooks.append(
                        layer.register_forward_hook(
                            lambda m, a, o, held=held, name=name: held.__setitem__(name, o)
                        )
                    )
            self.hooks.append(attention.register_forward_hook(self._attend(attention, held)))

    def _count(self, module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        self.calls += 1
        prompt = kwargs.get("encoder_hidden_states")
        if self.torch.is_tensor(prompt) and prompt.dim() >= 2:
            self.text_length = prompt.shape[-2]
        ids = kwargs.get("input_ids")
        if self.calls == 1 and self.torch.is_tensor(ids):
            # Some generators are handed the prompt's token numbers directly: the exact text they read.
            self.prompt_ids = ids.reshape(-1).tolist()

    def _work(self, index: int):
        torch = self.torch

        def hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            if self.calls != 1:
                return
            before = args[0] if args and torch.is_tensor(args[0]) else kwargs.get("hidden_states")
            if before is None:
                return
            outputs = output if isinstance(output, (tuple, list)) else (output,)
            # A block may return several tensors; the one shaped like its input is the picture's.
            after = next((o for o in outputs if torch.is_tensor(o) and o.shape == before.shape), None)
            if after is None:
                return
            size = before[-1:].float().norm()
            moved = (after[-1:].float() - before[-1:].float()).norm() / (size if size > 0 else 1)
            self.work[self.step][index] = float(moved)

        return hook

    def _picture_grid(self, patches: int) -> tuple[int, tuple[int, int]] | None:
        """(patches per frame, rows and columns) if ``patches`` tokens can be the picture's."""
        per_frame = patches // self.frames if patches % self.frames == 0 else patches
        shape = _grid(per_frame, self.aspect)
        return (per_frame, shape) if shape else None

    def _attend(self, attention: Any, held: dict[str, Any]):
        torch = self.torch

        def heads_of(value: Any, count: int) -> Any:
            """Tokens x features, for the last item of a batch, split into ``count`` heads."""
            value = value[-1] if value.dim() == 3 else value
            return value.float().reshape(value.shape[0], count, -1).transpose(0, 1)

        def hook(module: Any, args: Any, output: Any) -> None:
            seen = dict(held)
            held.clear()
            if "to_q" not in seen:
                return
            if self.single:
                # One sequence holds the prompt and then the picture, or the prompt is read once, kept,
                # and the picture attends to the kept copy afterwards.
                if "to_k" not in seen:
                    return
                length, text = seen["to_q"].shape[-2], self.text_length
                if text and length > text and self._picture_grid(length - text):
                    seen = {"to_q": seen["to_q"][..., text:, :], "to_k": seen["to_k"][..., :text, :]}
                elif self._picture_grid(length) and id(attention) in self.text_keys and length != text:
                    seen = {"to_q": seen["to_q"], "to_k": self.text_keys[id(attention)]}
                else:
                    if not text or length == text:
                        self.text_keys[id(attention)] = seen["to_k"].detach()
                    return
            if self.calls != 1:
                return
            # Three layouts are in use. Cross-attention: the picture asks (to_q), the prompt answers (to_k).
            # Joint attention: the picture is the main stream and the prompt the added one, or the reverse.
            if "add_k_proj" not in seen:
                choices = [("to_q", "to_k", "norm_q", "norm_k")]
            else:
                choices = [("to_q", "add_k_proj", "norm_q", "norm_added_k"), ("add_q_proj", "to_k", "norm_added_q", "norm_k")]  # fmt: skip
            usable = [
                c
                for c in choices
                if c[0] in seen and c[1] in seen and self._picture_grid(seen[c[0]].shape[-2])
            ]
            if not usable:
                return
            # When both streams could be a picture, it is the longer one.
            asks, answers, asks_norm, answers_norm = max(usable, key=lambda c: seen[c[0]].shape[-2])
            count = int(getattr(attention, "heads", 0) or getattr(attention, "num_attention_heads", 0) or 1)
            answering = int(getattr(attention, "num_key_value_heads", 0) or count)
            if seen[asks].shape[-1] % count or seen[answers].shape[-1] % answering:
                return
            q, k = heads_of(seen[asks], count), heads_of(seen[answers], answering)
            for norm, which in ((getattr(attention, asks_norm, None), "q"), (getattr(attention, answers_norm, None), "k")):  # fmt: skip
                if norm is not None:
                    try:
                        q, k = (norm.float()(q), k) if which == "q" else (q, norm.float()(k))
                    except Exception:
                        pass
                    finally:
                        norm.to(seen[asks].dtype)
            if answering != count:  # grouped-query attention: each answering head serves several asking heads
                k = k.repeat_interleave(count // answering, dim=0)
            if q.shape[-1] != k.shape[-1]:
                return
            # For each patch of the picture, how its attention is shared out among the prompt's tokens.
            shares = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, dim=-1).mean(dim=0)
            patches, words = shares.shape
            per_frame, shape = self._picture_grid(patches)
            if per_frame != patches:
                shares = shares.reshape(self.frames, per_frame, words).mean(dim=0)
            image = shares.T.reshape(1, words, *shape)
            small = torch.nn.functional.interpolate(
                image, size=(_GRID, _GRID), mode="bilinear", align_corners=False
            )
            if self.maps[self.step] is None or self.maps[self.step].shape[1] != words:
                self.maps[self.step], self.counted[self.step] = small.cpu(), 1
            else:
                self.maps[self.step] += small.cpu()
                self.counted[self.step] += 1
            self.words = words

        return hook

    def next_step(self) -> None:
        self.step += 1
        self.calls = 0
        self.work.append({})
        self.maps.append(None)
        self.counted.append(0)

    def remove(self) -> None:
        for hook in self.hooks:
            hook.remove()


def _latent_picture(latents: Any, aspect: float, frames: int) -> np.ndarray | None:
    """The latents of one step as channels x height x width, whatever layout the pipeline keeps them in."""
    value = latents[-1].float().cpu().numpy()
    if value.ndim == 4:  # channels x frames x height x width: the middle frame
        return value[:, value.shape[1] // 2]
    if value.ndim == 3:
        return value
    if value.ndim == 2:  # patches x channels, as transformers keep them
        patches, channels = value.shape
        per_frame = patches // frames if frames > 1 and patches % frames == 0 else patches
        shape = _grid(per_frame, aspect)
        if shape is None:
            return None
        middle = value.reshape(-1, per_frame, channels)[(patches // per_frame) // 2]
        return middle.T.reshape(channels, *shape)
    return None


def _previews(pictures: list[np.ndarray | None]) -> list[str | None]:
    """Each step's latents as a small picture, coloured the same way at every step.

    Latents have more than three channels and no fixed meaning as colours, so the
    three directions in which the final latents vary most are shown as red,
    green and blue. It is a view of the latents, not the decoded picture.
    """
    last = next((p for p in reversed(pictures) if p is not None), None)
    if last is None:
        return [None] * len(pictures)
    flat = last.reshape(last.shape[0], -1).T
    centre = flat.mean(axis=0)
    _, _, axes = np.linalg.svd(flat - centre, full_matrices=False)
    axes = axes[:3]
    if axes.shape[0] < 3:
        axes = np.vstack([axes, np.zeros((3 - axes.shape[0], axes.shape[1]))])
    final = (flat - centre) @ axes.T
    low, high = np.percentile(final, 1, axis=0), np.percentile(final, 99, axis=0)
    span = np.where(high > low, high - low, 1.0)
    images = []
    for picture in pictures:
        if picture is None or picture.shape != last.shape:
            images.append(None)
            continue
        colours = (picture.reshape(picture.shape[0], -1).T - centre) @ axes.T
        scaled = np.clip((colours - low) / span, 0, 1) * 255
        images.append(_png(scaled.reshape(*picture.shape[1:], 3)))
    return images


class Generator:
    def __init__(self, folder: Path, device: str, dtype_name: str):
        import diffusers
        import torch

        self.device = device
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype_name, torch.float32)
        if device == "cpu":
            dtype = torch.float32
        self.dtype_name = str(dtype).replace("torch.", "")
        try:
            self.pipe = (
                diffusers.DiffusionPipeline.from_pretrained(
                    str(folder), torch_dtype=dtype, local_files_only=True, safety_checker=None
                )
                if (folder / "safety_checker").is_dir()
                else diffusers.DiffusionPipeline.from_pretrained(
                    str(folder), torch_dtype=dtype, local_files_only=True
                )
            )
            self.pipe.to(device)
        except Exception as exc:
            raise ModelDiveError(f"diffusers could not load {folder.name}: {exc}") from exc
        self.pipe.set_progress_bar_config(disable=True)
        self.denoiser = next(
            (
                getattr(self.pipe, n)
                for n in ("transformer", "unet")
                if getattr(self.pipe, n, None) is not None
            ),
            None,
        )
        if self.denoiser is None:
            raise ModelDiveError("This pipeline has no transformer or U-Net to look inside.")
        self.signature = inspect.signature(self.pipe.__call__).parameters
        self.video = "num_frames" in self.signature

    def _words(self, prompt: str, count: int, given: list[int] | None = None) -> tuple[list[str], list[bool]]:
        """Names for the ``count`` prompt positions the generator attends to, and which of them are real."""
        from ..core.tokens import readable

        found = [
            getattr(self.pipe, n, None) for n in ("tokenizer", "tokenizer_2", "tokenizer_3", "text_tokenizer")
        ]
        found.append(getattr(getattr(self.pipe, "processor", None), "tokenizer", None))
        tokenizers = [t for t in found if t is not None]
        if given is not None and len(given) == count and tokenizers:
            try:
                return [readable(t) for t in tokenizers[-1].convert_ids_to_tokens(given)], [True] * count
            except Exception:
                pass

        def named(tokenizer: Any, length: int) -> tuple[list[str], list[bool]] | None:
            try:
                encoded = tokenizer(prompt, padding="max_length", max_length=length, truncation=True)
                ids, mask = encoded["input_ids"], encoded["attention_mask"]
            except Exception:
                return None
            if len(ids) != length:
                return None
            names = [readable(t.replace("</w>", "")) for t in tokenizer.convert_ids_to_tokens(ids)]
            return names, [bool(m) for m in mask]

        # Pipelines with two kinds of text encoder put the short one's tokens first and the long one's after.
        first = getattr(tokenizers[0], "model_max_length", 0) if tokenizers else 0
        if len(tokenizers) > 1 and 0 < first < count:
            head, tail = named(tokenizers[0], first), named(tokenizers[-1], count - first)
            if head and tail:
                return head[0] + tail[0], head[1] + tail[1]
        # Otherwise the text encoder that conditions the generator is the last one listed.
        for tokenizer in reversed(tokenizers):
            result = named(tokenizer, count)
            if result:
                return result
        return [f"position {i + 1}" for i in range(count)], [True] * count

    def run(self, prompt: str, options: dict[str, Any], progress: Progress, publish) -> dict[str, Any]:
        import torch

        steps = int(options.get("steps") or 12)
        kwargs: dict[str, Any] = {"prompt": prompt, "num_inference_steps": steps}
        for name, key in (("height", "height"), ("width", "width"), ("num_frames", "frames")):
            if name in self.signature and options.get(key):
                kwargs[name] = int(options[key])
        if "guidance_scale" in self.signature and options.get("guidance") not in (None, ""):
            kwargs["guidance_scale"] = float(options["guidance"])
        if "output_type" in self.signature:
            kwargs["output_type"] = "pil"
        seed = int(options.get("seed") or 0)
        kwargs["generator"] = torch.Generator("cpu").manual_seed(seed)
        if "callback_on_step_end" not in self.signature:
            raise ModelDiveError("This pipeline does not report its steps, so they cannot be shown.")

        aspect = (kwargs.get("height") or 1) / (kwargs.get("width") or 1) if "height" in kwargs else 1.0
        latent_frames = 1
        recorder: _Recorder | None = None
        pictures: list[np.ndarray | None] = []
        rows: list[dict[str, Any]] = []
        started = time.time()

        def on_step(pipe: Any, step: int, timestep: Any, state: dict[str, Any]) -> dict[str, Any]:
            nonlocal latent_frames
            latents = state.get("latents")
            if latents is not None:
                if latents.dim() == 5:
                    latent_frames = latents.shape[2]
                    if recorder is not None:
                        recorder.frames = latent_frames
                picture = _latent_picture(latents, aspect, latent_frames)
                pictures.append(picture)
                flat = latents[-1].float()
                rows.append({
                    "step": step + 1,
                    "timestep": float(timestep),
                    "size": float(flat.norm() / flat.numel() ** 0.5),
                    "state": flat.flatten().cpu(),
                })  # fmt: skip
                if picture is not None:
                    publish({"step": step + 1, "steps": steps, "preview": _previews([picture])[0]})
            if recorder is not None:
                recorder.next_step()
            progress.update(0.1 + 0.8 * (step + 1) / steps, f"Removing noise: step {step + 1} of {steps}")
            return {}

        kwargs["callback_on_step_end"] = on_step
        if "callback_on_step_end_tensor_inputs" in self.signature:
            kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
        recorder = _Recorder(self.denoiser, aspect, latent_frames)
        try:
            with torch.no_grad():
                output = self.pipe(**kwargs)
        except ModelDiveError:
            raise
        except Exception as exc:
            if type(exc).__name__ == "Cancelled":
                raise
            raise ModelDiveError(f"The generator stopped: {exc}") from exc
        finally:
            recorder.remove()

        progress.update(0.93, "Putting the record together")
        # How far each step moved the latents, relative to their size.
        moved = [None]
        for before, after in zip(rows, rows[1:]):
            size = float(before["state"].norm())
            moved.append(float((after["state"] - before["state"]).norm()) / (size if size > 0 else 1.0))
        previews = _previews(pictures)
        result: dict[str, Any] = {
            "kind": "video" if self.video else "image",
            "prompt": prompt,
            "steps": [
                {"step": r["step"], "timestep": r["timestep"], "size": r["size"], "moved": m, "preview": p}
                for r, m, p in zip(rows, moved, previews)
            ],
            "blocks": recorder.blocks,
            "work": [
                [step.get(i) for i in range(len(recorder.blocks))] for step in recorder.work[: len(rows)]
            ],
            "seconds": time.time() - started,
            "note": f"Running with diffusers on {_runtime.device_name(self.device)}, as {self.dtype_name}.",
            "settings": {k: v for k, v in kwargs.items() if isinstance(v, (int, float, str))},
        }

        made = _pictures(output)
        if self.video and made:
            sequence = made
            pick = np.linspace(0, len(sequence) - 1, min(len(sequence), _MAX_FRAMES)).round().astype(int)
            result["frames"] = [_encoded(sequence[i], limit=384) for i in pick]
            result["frame_count"] = len(sequence)
        elif made:
            result["image"] = _encoded(made[0])

        maps = [m / c if m is not None and c else None for m, c in zip(recorder.maps, recorder.counted)]
        kept = [m for m in maps[: len(rows)] if m is not None]
        if kept and all(m.shape == kept[0].shape for m in kept):
            words, real = self._words(prompt, recorder.words, recorder.prompt_ids)
            # Words are ranked by how much of the picture's attention they take, padding left out.
            total = torch.stack(kept).mean(dim=0)[0]
            strength = total.flatten(1).mean(dim=1)
            order = [i for i in strength.argsort(descending=True).tolist() if real[i]][:_MAX_WORDS]
            order.sort()

            def scaled(stack: Any) -> list[list[list[int]]]:
                # Whole numbers from 0 to 99, each word's map stretched between its own lowest and highest
                # value: what matters is where a word is used more than elsewhere, not how much in all.
                low = stack.flatten(1).min(dim=1).values[:, None, None]
                span = (stack.flatten(1).max(dim=1).values[:, None, None] - low).clamp_min(1e-9)
                return ((stack - low) / span * 99).round().int().tolist()

            result["attention"] = {
                "words": [{"index": i, "text": words[i], "share": float(strength[i])} for i in order],
                "grid": _GRID,
                "overall": scaled(total[order]),
                "by_step": [scaled(m[0][order]) if m is not None else None for m in maps[: len(rows)]],
            }
        return result


def load(source: ModelSource, device: str | None) -> Generator:
    global _loaded
    folder = source.path if source.path.is_dir() else source.path.parent
    chosen = _runtime.pick_device(device)
    counts: dict[str, int] = {}
    for info in source.tensors:
        counts[info.dtype] = counts.get(info.dtype, 0) + info.numel
    dtype = max(counts, key=counts.get) if counts else "float32"
    with _lock:
        if not (_loaded and _loaded[0] == (folder, chosen)):
            _loaded = None  # let the previous generator go before the next is loaded
            _runtime.forget()
            _loaded = ((folder, chosen), Generator(folder, chosen, dtype))
        return _loaded[1]
