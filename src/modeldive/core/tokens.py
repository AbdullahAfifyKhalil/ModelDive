"""Find the text of each token in a model's vocabulary, so rows of an embedding table can be named."""

from __future__ import annotations

import json
from pathlib import Path

_MAX_BYTES = 64 << 20


def tokens_from_json(path: Path) -> list[str] | None:
    """The vocabulary in a tokenizer.json, as a list indexed by token id."""
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = (data.get("model") or {}).get("vocab")
    tokens: dict[int, str] = {}
    if isinstance(vocab, dict):  # BPE, WordPiece: token -> id
        tokens = {int(index): token for token, index in vocab.items()}
    elif isinstance(vocab, list):  # Unigram: [token, score] in id order
        tokens = {index: item[0] for index, item in enumerate(vocab)}
    for added in data.get("added_tokens") or []:
        if isinstance(added, dict) and "id" in added and "content" in added:
            tokens[int(added["id"])] = added["content"]
    if not tokens:
        return None
    return [tokens.get(index, "") for index in range(max(tokens) + 1)]


def diagnose(folder: Path) -> str | None:
    """Why a folder's vocabulary cannot be read, in words for the user, or ``None`` if it can."""
    tokenizer = folder / "tokenizer.json"
    if tokenizer.is_file():
        try:
            json.loads(tokenizer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            size = tokenizer.stat().st_size
            return (
                f"tokenizer.json in {folder.name} is damaged: it stops partway through, after {size:,} bytes. "
                "That usually means its download was interrupted."
            )
        return None
    if any((folder / name).is_file() for name in ("vocab.json", "vocab.txt")):
        return None
    if (folder / "tokenizer_config.json").is_file():
        return (
            f"{folder.name} has no tokenizer.json, the file that lists the model's tokens. Its "
            "tokenizer_config.json is there, so the download was probably interrupted."
        )
    return f"There are no tokenizer files beside the weights in {folder.name}."


def load_tokens(folder: Path) -> list[str] | None:
    """The vocabulary stored beside a model, as a list indexed by token id, or ``None``."""
    try:
        tokenizer = folder / "tokenizer.json"
        if tokenizer.is_file() and tokenizer.stat().st_size <= _MAX_BYTES:
            return tokens_from_json(tokenizer)
        vocab_json = folder / "vocab.json"
        if vocab_json.is_file() and vocab_json.stat().st_size <= _MAX_BYTES:
            vocab = json.loads(vocab_json.read_text(encoding="utf-8"))
            if isinstance(vocab, dict) and vocab:
                by_id = {int(index): token for token, index in vocab.items()}
                return [by_id.get(index, "") for index in range(max(by_id) + 1)]
        vocab_txt = folder / "vocab.txt"
        if vocab_txt.is_file() and vocab_txt.stat().st_size <= _MAX_BYTES:
            return vocab_txt.read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return None


def _byte_alphabet() -> dict[str, int]:
    """The printable character GPT-2 style tokenizers use for each byte, mapped back to the byte."""
    kept = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    characters = kept[:]
    extra = 0
    for byte in range(256):
        if byte not in kept:
            kept.append(byte)
            characters.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(kept, characters)}


_BYTES = _byte_alphabet()


def _from_bytes(token: str) -> str:
    """Undo byte-level encoding, so a token of non-English text shows as its characters.

    Byte-level vocabularies store every byte as a stand-in character, which
    makes anything outside ASCII look like noise. A token that is not a
    complete character on its own (half of a multi-byte one) is left as it is.
    """
    if token.isascii() or not all(c in _BYTES for c in token):
        return token
    try:
        return bytes(_BYTES[c] for c in token).decode("utf-8")
    except UnicodeDecodeError:
        return token


def readable(token: str) -> str:
    """A token as a person would want to see it: real characters, with spaces shown as a dot."""
    text = _from_bytes(token)
    text = text.replace("Ġ", "·").replace("▁", "·").replace("Ċ", "↵").replace(" ", "·").replace("\n", "↵")
    return text if text else "∅"


def for_rows(tokens: list[str] | None, rows: int) -> list[str] | None:
    """The vocabulary as names for a table of ``rows`` rows, or ``None`` if the table is not one row per token.

    Many models keep a few spare rows at the end of the embedding table (it is
    rounded up to a convenient size, or leaves room for tokens added later), so a
    table may be slightly larger than the vocabulary. Spare rows are named as such.
    """
    if not tokens or not len(tokens) <= rows <= len(tokens) * 1.05:
        return None
    return (
        tokens if len(tokens) == rows else [*tokens, *(f"<unused row {i}>" for i in range(len(tokens), rows))]
    )
