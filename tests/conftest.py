import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def weights(rng):
    """A small set of tensors covering the shapes and dtypes readers must handle."""
    return {
        "encoder.layer.0.weight": rng.normal(0, 0.02, (48, 32)).astype(np.float32),
        "encoder.layer.0.bias": np.zeros(48, dtype=np.float32),
        "encoder.layer.1.weight": rng.normal(0, 0.02, (16, 48)).astype(np.float16),
        "embed.weight": rng.normal(0, 1, (100, 32)).astype(np.float32),
        "steps": np.array(7, dtype=np.int64),
    }


@pytest.fixture
def safetensors_file(tmp_path, weights):
    from safetensors.numpy import save_file

    path = tmp_path / "model.safetensors"
    save_file(weights, str(path), metadata={"format": "pt"})
    return path
