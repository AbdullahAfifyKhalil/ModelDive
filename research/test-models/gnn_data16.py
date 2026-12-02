"""Writes ModelDive's bundled graph datasets (our own small text format, gzip):
native/crates/engine/data/{karate,cora,mutag}.mdg.gz. Run with native/.work/runners16/venv.

Format: `mdgraph 1`, header lines (`title`, `classes a b ..`, `nodes N F`, `edges E EF`,
`graphs G`, `split train|val|test a-b,...`, `binary 0|1`), then one `n LABEL GRAPH feats` line per
node (binary: indices of the ones; else all values), `g LABEL` per graph, `e SRC DST [attr]` per edge.
"""
import gzip, os, sys
import torch
from torch_geometric.datasets import Planetoid, TUDataset, KarateClub
from torch_geometric.data import Batch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../native/crates/engine/data")
DATA = os.path.join(HERE, "../../native/.work/runners16/data")


def ranges(mask):
    idx = mask.nonzero().flatten().tolist()
    out, start, prev = [], None, None
    for i in idx:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append(f"{start}-{prev}"); start = prev = i
    if start is not None:
        out.append(f"{start}-{prev}")
    return ",".join(out)


def write(name, title, classes, d, graph_y=None, node_classes=None):
    x = d.x.float()
    binary = bool(((x == 0) | (x == 1)).all())
    lines = ["mdgraph 1", f"title {title}", "classes " + " ".join(classes)]
    if node_classes:
        lines.append("node_classes " + " ".join(node_classes))
    ea = getattr(d, "edge_attr", None)
    lines.append(f"nodes {x.shape[0]} {x.shape[1]}")
    lines.append(f"edges {d.edge_index.shape[1]} {0 if ea is None else ea.shape[1]}")
    ng = 1 if graph_y is None else len(graph_y)
    lines.append(f"graphs {ng}")
    lines.append(f"binary {int(binary)}")
    for m in ["train_mask", "val_mask", "test_mask"]:
        if hasattr(d, m) and getattr(d, m) is not None:
            lines.append(f"split {m[:-5]} {ranges(getattr(d, m))}")
    batch = d.batch.tolist() if graph_y is not None else [0] * x.shape[0]
    y = d.y.tolist() if graph_y is None else [-1] * x.shape[0]
    if node_classes:
        y = x.argmax(1).tolist()
    for i in range(x.shape[0]):
        row = x[i]
        feats = " ".join(str(j) for j in row.nonzero().flatten().tolist()) if binary else " ".join(repr(float(v)) for v in row.tolist())
        lines.append(f"n {y[i]} {batch[i]} {feats}".rstrip())
    if graph_y is not None:
        for v in graph_y:
            lines.append(f"g {v}")
    ei = d.edge_index.tolist()
    for k in range(len(ei[0])):
        extra = "" if ea is None else " " + " ".join(f"{v:g}" for v in ea[k].tolist())
        lines.append(f"e {ei[0][k]} {ei[1][k]}{extra}")
    data = ("\n".join(lines) + "\n").encode()
    with gzip.GzipFile(os.path.join(OUT, f"{name}.mdg.gz"), "wb", mtime=0) as f:
        f.write(data)
    print(name, len(data), os.path.getsize(os.path.join(OUT, f"{name}.mdg.gz")))


os.makedirs(OUT, exist_ok=True)
k = KarateClub()[0]
write("karate", "Zachary's karate club", ["0", "1", "2", "3"], k)
c = Planetoid(os.path.join(DATA, "Planetoid"), "Cora")[0]
write("cora", "Cora citations", ["Theory", "Reinforcement_Learning", "Genetic_Algorithms", "Neural_Networks", "Probabilistic_Methods", "Case_Based", "Rule_Learning"], c)
m = TUDataset(os.path.join(DATA, "TU"), "MUTAG")
b = Batch.from_data_list(list(m))
write("mutag", "MUTAG molecules", ["non-mutagenic", "mutagenic"], b, graph_y=[int(g.y) for g in m], node_classes=["C", "N", "O", "F", "I", "Cl", "Br"])
