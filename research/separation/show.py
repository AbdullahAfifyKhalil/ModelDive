"""Print the battery's results as a table."""

import json
import sys
from pathlib import Path

results = json.loads((Path(__file__).parent / "results" / "battery.json").read_text())
columns = [
    "facts",
    "facts_b",
    "facts_varied",
    "reverse",
    "sort",
    "capitals",
    "other_facts",
    "copying",
    "agreement",
    "text_loss",
]
prefix = sys.argv[1] if len(sys.argv) > 1 else ""
print(f"{'':58s}" + " ".join(f"{c.replace('capitals_', 'c_')[:8]:>8s}" for c in columns))
for name, row in results.items():
    if name.startswith("geometry/") or not name.startswith(prefix):
        continue
    print(f"{name[:58]:58s}" + " ".join(f"{row.get(c, float('nan')):8.2f}" for c in columns))
for name, value in results.items():
    if name.startswith("geometry/") and not prefix:
        for part, matrix in value.items():
            print(f"\ncosines between updates ({part}):", " ".join(f"{n[:9]:>9s}" for n in matrix["names"]))
            for n, line, norm in zip(matrix["names"], matrix["cosine"], matrix["norm"]):
                print(f"  {n:14s} norm {norm:6.1f} " + " ".join(f"{v:9.3f}" for v in line))
