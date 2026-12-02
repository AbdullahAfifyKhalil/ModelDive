"""llm-diving: a weight-only analysis laboratory.

Everything here reads checkpoint tensors and metadata and does mathematics on
them. Nothing here builds or runs the model the weights belong to: no forward
pass, no prompts, no activations, no gradients. The modules import NumPy and
the safetensors header validator, and deliberately not PyTorch, transformers or
any inference engine; ``tests/test_lab_boundary.py`` enforces that.

The question the laboratory exists to investigate is what mechanisms, stored
mappings and shared structures can be identified from weights and a documented
architecture alone. Its output is an evidence ledger of measurements and
hypotheses with their assumptions, never a verdict about intelligence.
"""

SCHEMA_VERSION = "1.0"
ALGORITHM_VERSION = "1"
