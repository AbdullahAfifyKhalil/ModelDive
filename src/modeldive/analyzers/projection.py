"""Lay the rows of a matrix out in three dimensions, so its structure can be looked at.

For an embedding table each row is one token, so this is the model's embedding
space: tokens it treats alike land close together. PCA is exact and fast. UMAP
(optional, via the ``umap-learn`` package) bends the space to keep neighbours
together, which shows clusters PCA flattens.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import numpy as np

from ..core import ModelAnalyzer, ModelDiveError, ModelSource, Progress
from ..core.numeric import as_matrix, decode
from ..core.tokens import for_rows, readable

_MAX_POINTS = 40_000  # points sent to the browser
_MAX_UMAP_POINTS = 15_000
_MAX_GRAM_SIDE = 4096
_MAX_DENSE_ELEMENTS = 200_000_000
_ROWS_PER_CHUNK = 1 << 22  # elements per chunk, as rows * columns
_UMAP_INPUT_DIMS = 50


def _chunks(matrix: np.ndarray, dtype: str):
    step = max(1, _ROWS_PER_CHUNK // matrix.shape[1])
    for start in range(0, matrix.shape[0], step):
        yield start, decode(matrix[start : start + step], dtype).astype(np.float64)


def principal_axes(matrix: np.ndarray, dtype: str, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean, the top ``count`` principal directions (as rows) and every direction's variance."""
    rows, cols = matrix.shape
    if cols > _MAX_GRAM_SIDE and rows > _MAX_GRAM_SIDE:
        raise ModelDiveError(f"A {rows:,} × {cols:,} matrix is too large to project.")
    if not np.isfinite(np.asarray(next(_chunks(matrix, dtype))[1])).all():
        raise ModelDiveError("The tensor contains NaN or Inf values.")
    mean = np.zeros(cols)
    for _, chunk in _chunks(matrix, dtype):
        mean += chunk.sum(axis=0)
    mean /= rows

    if cols <= _MAX_GRAM_SIDE:
        # Covariance of the columns, accumulated without holding the matrix in memory.
        gram = np.zeros((cols, cols))
        for _, chunk in _chunks(matrix, dtype):
            centred = chunk - mean
            gram += centred.T @ centred
        variance, vectors = np.linalg.eigh(gram / max(rows - 1, 1))
        order = np.argsort(variance)[::-1]
        return mean, vectors[:, order[:count]].T, np.clip(variance[order], 0, None)

    # Few rows, very wide: work with the rows' Gram matrix instead and map back.
    if matrix.size > _MAX_DENSE_ELEMENTS:
        raise ModelDiveError(f"A {rows:,} × {cols:,} matrix is too large to project.")
    centred = decode(matrix, dtype).astype(np.float64) - mean
    variance, left = np.linalg.eigh(centred @ centred.T / max(rows - 1, 1))
    order = np.argsort(variance)[::-1][:count]
    scale = np.sqrt(np.clip(variance[order], 1e-30, None) * max(rows - 1, 1))
    return mean, (centred.T @ left[:, order] / scale).T, np.clip(np.sort(variance)[::-1], 0, None)


def nearest_rows(matrix: np.ndarray, dtype: str, row: int, count: int = 12) -> list[tuple[int, float]]:
    """The rows most similar to ``row`` by cosine similarity, measured in the full space."""
    if not 0 <= row < matrix.shape[0]:
        raise ModelDiveError(f"There is no row {row}.")
    target = decode(matrix[row : row + 1], dtype).astype(np.float64)[0]
    target_norm = float(np.linalg.norm(target)) or 1.0
    similarity = np.empty(matrix.shape[0])
    for start, chunk in _chunks(matrix, dtype):
        norms = np.linalg.norm(chunk, axis=1)
        similarity[start : start + chunk.shape[0]] = (chunk @ target) / (
            np.where(norms > 0, norms, 1.0) * target_norm
        )
    similarity[row] = -np.inf
    count = min(count, matrix.shape[0] - 1)
    top = np.argpartition(similarity, -count)[-count:]
    return [(int(i), float(similarity[i])) for i in top[np.argsort(similarity[top])[::-1]]]


def row_labels(source: ModelSource, rows: int) -> list[str] | None:
    """Token text for each row, when the matrix has one row per vocabulary entry."""
    tokens = for_rows(source.tokens(), rows)
    return [readable(t) for t in tokens] if tokens else None


_PLOT_POINTS = 1024
_TOKENS_SHOWN = 12
_EMBEDDING_HINTS = ("embed_tokens", "wte", "token_embd", "word_embeddings", "tok_embeddings", "embed")


def _vocabulary_tables(source: ModelSource) -> list[Any]:
    """Tensors with one row per token: the embedding table and its relatives, best guess first."""
    tokens = source.tokens()
    if not tokens:
        return []
    tables = [t for t in source.tensors if len(t.shape) == 2 and for_rows(tokens, t.shape[0]) and t.readable]

    def rank(info: Any) -> tuple[int, int]:
        low = info.name.lower()
        hint = next((i for i, h in enumerate(_EMBEDDING_HINTS) if h in low), len(_EMBEDDING_HINTS))
        return hint, len(info.name)

    return sorted(tables, key=rank)


def _ranked(scores: np.ndarray, tokens: list[str], largest: bool) -> list[dict[str, Any]]:
    count = min(_TOKENS_SHOWN, scores.size)
    order = (
        np.argpartition(scores, -count)[-count:] if largest else np.argpartition(scores, count - 1)[:count]
    )
    order = order[np.argsort(scores[order])]
    if largest:
        order = order[::-1]
    return [{"row": int(i), "token": readable(tokens[int(i)]), "score": float(scores[int(i)])} for i in order]


def row_detail(source: ModelSource, name: str, row: int) -> dict[str, Any]:
    """One row of a matrix: its numbers, and what it stands for in terms of the model's tokens.

    How a row is read depends on what it is. A row of the embedding table is a
    token. A row as long as a token embedding is a direction in the model's
    working space, read by the tokens it points toward. A row that is one of
    as many rows as an embedding has numbers is one dimension of that space,
    read by the tokens that carry the most of it.
    """
    info = source.info(name)
    if not info.readable:
        raise ModelDiveError(info.note or f"{name} cannot be read.")
    matrix = as_matrix(source.read(name))
    rows, cols = matrix.shape
    if not 0 <= row < rows:
        raise ModelDiveError(f"There is no row {row}.")
    vector = decode(matrix[row : row + 1], info.dtype).astype(np.float64)[0]

    # For the plot, a long row is reduced to the largest-magnitude value in each stretch, so spikes survive.
    stride = -(-cols // _PLOT_POINTS)
    if stride > 1:
        padded = np.pad(vector, (0, stride * -(-cols // stride) - cols)).reshape(-1, stride)
        plotted = padded[np.arange(padded.shape[0]), np.abs(padded).argmax(axis=1)]
    else:
        plotted = vector
    strongest = np.argsort(np.abs(vector))[::-1][:8]
    tokens = source.tokens()
    tables = _vocabulary_tables(source)
    result: dict[str, Any] = {
        "tensor": name,
        "row": row,
        "length": cols,
        "stride": stride,
        "values": np.round(plotted, 6).tolist(),
        "norm": float(np.linalg.norm(vector)),
        "mean": float(vector.mean()),
        "std": float(vector.std()),
        "min": float(vector.min()),
        "max": float(vector.max()),
        "strongest": [{"column": int(i), "value": float(vector[i])} for i in strongest],
        "meaning": {"kind": "none"},
        # Whether tokens can be named at all; without that no row can be read in tokens.
        "has_vocabulary": bool(tokens),
    }

    named = for_rows(tokens, rows)
    if named:
        result["meaning"] = {"kind": "token", "token": readable(named[row]), "id": row}
        return result
    direction = next((t for t in tables if t.shape[1] == cols), None)
    dimension = next((t for t in tables if t.shape[1] == rows), None)
    if direction is not None and float(np.linalg.norm(vector)) > 0:
        # Cosine similarity between this row and every token's embedding.
        table = as_matrix(source.read(direction.name))
        scores = np.empty(table.shape[0])
        unit = vector / np.linalg.norm(vector)
        for start, chunk in _chunks(table, direction.dtype):
            norms = np.linalg.norm(chunk, axis=1)
            scores[start : start + chunk.shape[0]] = (chunk @ unit) / np.where(norms > 0, norms, 1.0)
        result["meaning"] = {"kind": "direction", "table": direction.name, "toward": _ranked(scores, for_rows(tokens, scores.size), True),
                             "away": _ranked(scores, for_rows(tokens, scores.size), False)}  # fmt: skip
    elif dimension is not None:
        # This row is dimension number ``row`` of the embedding space: read that column of the table.
        table = as_matrix(source.read(dimension.name))
        scores = decode(np.ascontiguousarray(table[:, row]), dimension.dtype).astype(np.float64)
        result["meaning"] = {"kind": "dimension", "table": dimension.name, "toward": _ranked(scores, for_rows(tokens, scores.size), True),
                             "away": _ranked(scores, for_rows(tokens, scores.size), False)}  # fmt: skip
    return result


class Projection(ModelAnalyzer):
    id = "projection"
    knowledge = "chart.embedding_space"
    title = "Embedding space"
    description = "Projects the rows of a matrix to three dimensions with PCA or UMAP."
    arity = 1

    @staticmethod
    def methods() -> list[str]:
        return ["pca"] + (["umap"] if find_spec("umap") is not None else [])

    def analyze(
        self, models: list[ModelSource], params: dict[str, Any], progress: Progress
    ) -> dict[str, Any]:
        source = models[0]
        name = str(params.get("tensor") or "")
        method = str(params.get("method") or "pca")
        info = source.info(name)
        if not info.readable:
            raise ModelDiveError(info.note or f"{name} cannot be read.")
        if method not in self.methods():
            raise ModelDiveError("UMAP needs the umap-learn package: pip install 'modeldive[embed]'")
        matrix = as_matrix(source.read(name))
        rows, cols = matrix.shape
        if rows < 4 or cols < 3:
            raise ModelDiveError("A projection needs a matrix with at least 4 rows and 3 columns.")

        progress.update(0.05, "Finding the principal directions")
        wanted = _UMAP_INPUT_DIMS if method == "umap" else 3
        mean, axes, variance = principal_axes(matrix, info.dtype, min(wanted, cols, rows - 1))

        limit = _MAX_UMAP_POINTS if method == "umap" else _MAX_POINTS
        index = (
            np.arange(rows) if rows <= limit else np.unique(np.linspace(0, rows - 1, limit).astype(np.int64))
        )
        progress.update(0.5, "Projecting rows")
        picked = decode(matrix[index], info.dtype).astype(np.float64)
        norms = np.linalg.norm(picked, axis=1)
        reduced = (picked - mean) @ axes.T

        explained = None
        if method == "umap":
            import umap

            progress.update(0.6, "Running UMAP")
            coords = umap.UMAP(n_components=3, random_state=0).fit_transform(reduced)
        else:
            coords = reduced[:, :3]
            total = float(variance.sum()) or 1.0
            explained = [float(v / total) for v in variance[:3]]
        if coords.shape[1] < 3:
            coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))

        labels = row_labels(source, rows)
        return {
            "tensor": name,
            "method": method,
            "rows": rows,
            "cols": cols,
            "shown": int(index.size),
            "explained": explained,
            "labelled": labels is not None,
            "index": index.tolist(),
            "x": np.round(coords[:, 0], 4).tolist(),
            "y": np.round(coords[:, 1], 4).tolist(),
            "z": np.round(coords[:, 2], 4).tolist(),
            "norm": np.round(norms, 4).tolist(),
            "label": [labels[i] for i in index] if labels else None,
        }
