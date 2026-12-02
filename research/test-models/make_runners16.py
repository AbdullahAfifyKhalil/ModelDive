"""Fixtures for runners round 16: graph neural networks (tiny random-weight PyG models).

    native/.work/runners16/venv/bin/python make_runners16.py [OUT_DIR]

Every model is saved four ways: `<name>.pt` (state dict), `<name>_full.pt` (torch.save of the
whole model: torch_geometric classes in the pickle), `<name>_ts.pt` (torch.jit.trace) and
`<name>.onnx` (torch.onnx.export, legacy exporter; skipped where PyG cannot export: max / LSTM
aggregation). `<name>.gnn.json` says what the files cannot (task, activation, pooling).
`expected.json` holds the input graphs and PyG's outputs (and GAT attention for `gat`).

Default OUT_DIR is native/.work/runners16/fixtures (all files, for parity_runners16.py); the
in-repo subset (native/crates/engine/tests/fixtures/runners16, < 500 KB) is copied by `--repo`.
"""
import json, os, shutil, sys, warnings
warnings.filterwarnings("ignore")
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import (GCNConv, SAGEConv, GATConv, GATv2Conv, GINConv, GINEConv, global_add_pool, global_mean_pool, global_max_pool)
from torch_geometric.nn.models import GCN, GAT, GIN, GraphSAGE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../native/.work/runners16/fixtures")
REPO = os.path.join(HERE, "../../native/crates/engine/tests/fixtures/runners16")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if args:
    OUT = args[0]
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)

F_IN, E_IN = 6, 3


def rand_graph(n, e, seed):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, n, (e,), generator=g)
    dst = torch.randint(0, n, (e,), generator=g)
    ei = torch.stack([src, dst])
    return ei


# The node-level test graph: 14 nodes, 40 edges (one self loop, maybe duplicates), sorted by
# target (the LSTM aggregator needs that; the order is kept for every model).
N = 14
ei = rand_graph(N, 40, 1)
ei[:, 0] = torch.tensor([3, 3])
order = torch.argsort(ei[1] * N + ei[0], stable=True)
ei = ei[:, order]
x = torch.randn(N, F_IN)
ea = torch.randn(ei.shape[1], E_IN)
# The graph-level batch: 3 graphs (5, 7, 4 nodes).
sizes = [5, 7, 4]
bx, bei, bea, bb = [], [], [], []
base = 0
for gi, s in enumerate(sizes):
    e = rand_graph(s, 3 * s, 10 + gi) + base
    bei.append(e)
    bx.append(torch.randn(s, F_IN))
    bea.append(torch.randn(e.shape[1], E_IN))
    bb += [gi] * s
    base += s
bx, bei, bea, bb = torch.cat(bx), torch.cat(bei, 1), torch.cat(bea), torch.tensor(bb)


class Seq(nn.Module):
    """conv → act → conv … (node classification), activation per model."""

    def __init__(self, convs, act="relu", edge=False):
        super().__init__()
        for i, c in enumerate(convs):
            setattr(self, f"conv{i + 1}", c)
        self.n = len(convs)
        self.act = act
        self.edge = edge

    def forward(self, x, edge_index, edge_attr=None):
        for i in range(self.n):
            c = getattr(self, f"conv{i + 1}")
            x = c(x, edge_index, edge_attr) if self.edge else c(x, edge_index)
            if i + 1 < self.n:
                x = F.elu(x) if self.act == "elu" else x.relu()
        return x


class GraphNet(nn.Module):
    def __init__(self, convs, head, pool="add", edge=False):
        super().__init__()
        for i, c in enumerate(convs):
            setattr(self, f"conv{i + 1}", c)
        self.n = len(convs)
        self.head = head
        self.pool = pool
        self.edge = edge

    def forward(self, x, edge_index, batch, edge_attr=None):
        for i in range(self.n):
            c = getattr(self, f"conv{i + 1}")
            x = (c(x, edge_index, edge_attr) if self.edge else c(x, edge_index)).relu()
        x = {"add": global_add_pool, "mean": global_mean_pool, "max": global_max_pool}[self.pool](x, batch)
        return self.head(x)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def randomize_bn(m):
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.5, 0.5)


class Wrap(nn.Module):
    """Gives BasicGNN models a plain (x, edge_index) forward for export."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, edge_index):
        return self.m(x, edge_index)


models = {}
models["gcn"] = (Seq([GCNConv(F_IN, 8), GCNConv(8, 4)]), "node", {})
models["gcn_variants"] = (Seq([GCNConv(F_IN, 8, improved=True), GCNConv(8, 4, normalize=False, add_self_loops=False)]), "node", {"layers": {"conv1": {"improved": True}, "conv2": {"normalize": False, "add_self_loops": False}}})
models["sage_mean"] = (Seq([SAGEConv(F_IN, 8), SAGEConv(8, 4, normalize=True, root_weight=False)]), "node", {"layers": {"conv2": {"normalize": True}}})
models["sage_max"] = (Seq([SAGEConv(F_IN, 8, aggr="max", project=True), SAGEConv(8, 4, aggr="sum")]), "node", {"layers": {"conv1": {"aggr": "max"}, "conv2": {"aggr": "sum"}}})
models["sage_lstm"] = (Seq([SAGEConv(F_IN, 5, aggr="lstm"), SAGEConv(5, 4)]), "node", {})
models["gat"] = (Seq([GATConv(F_IN, 4, heads=3), GATConv(12, 4, heads=2, concat=False)], act="elu"), "node", {"act": "elu"})
models["gat_edge"] = (Seq([GATConv(F_IN, 4, heads=2, edge_dim=E_IN, residual=True), GATConv(8, 3, heads=1, edge_dim=E_IN)], edge=True), "node", {})
models["gatv2"] = (Seq([GATv2Conv(F_IN, 4, heads=2), GATv2Conv(8, 3, heads=2, concat=False, share_weights=True)], act="elu"), "node", {"act": "elu"})
models["gin_graph"] = (GraphNet([GINConv(mlp(F_IN, 8, 8)), GINConv(mlp(8, 8, 8), train_eps=True)], nn.Linear(8, 2), "add"), "graph", {"task": "graph", "pool": "add"})
models["gine_graph"] = (GraphNet([GINEConv(mlp(F_IN, 8, 8), train_eps=True, edge_dim=E_IN)], mlp(8, 8, 2), "mean", edge=True), "graph", {"task": "graph", "pool": "mean"})
models["pool_max"] = (GraphNet([GCNConv(F_IN, 8)], nn.Linear(8, 3), "max"), "graph", {"task": "graph", "pool": "max"})
models["basic_gcn"] = (Wrap(GCN(F_IN, 8, num_layers=3, out_channels=4)), "node", {})
models["basic_gin"] = (Wrap(GIN(F_IN, 8, num_layers=3, out_channels=4, norm="batch_norm")), "node", {})
models["basic_gat"] = (Wrap(GAT(F_IN, 8, num_layers=2, out_channels=4, heads=2)), "node", {})
models["basic_sage"] = (Wrap(GraphSAGE(F_IN, 8, num_layers=2, out_channels=4)), "node", {})
models["link"] = (Seq([GCNConv(F_IN, 8), GCNConv(8, 8)]), "link", {"task": "link"})

expected = {
    "graph": {"x": x.tolist(), "edge_index": ei.tolist(), "edge_attr": ea.tolist(), "n": N},
    "batch": {"x": bx.tolist(), "edge_index": bei.tolist(), "edge_attr": bea.tolist(), "batch": bb.tolist(), "graphs": len(sizes)},
    "models": {},
}
NO_ONNX = {"sage_max", "sage_lstm", "pool_max", "basic_gin", "basic_sage"}
pairs = [[0, 1], [2, 5], [3, 3], [7, 13], [10, 4]]
for name, (m, task, side) in models.items():
    for p in m.parameters():
        p.data.uniform_(-0.6, 0.6)
    randomize_bn(m)
    m.eval()
    edge = getattr(m, "edge", False)
    with torch.no_grad():
        if task == "graph":
            inp = (bx, bei, bb, bea) if edge else (bx, bei, bb)
        else:
            inp = (x, ei, ea) if edge else (x, ei)
        out = m(*inp)
    rec = {"task": task, "out": out.tolist(), "edge": edge}
    if task == "link":
        rec["pairs"] = pairs
        rec["scores"] = [float(torch.sigmoid((out[a] * out[b]).sum())) for a, b in pairs]
    if name == "gat":
        with torch.no_grad():
            (e2, alpha) = m.conv1(x, ei, return_attention_weights=True)[1]
        rec["att_edge_index"] = e2.tolist()
        rec["alpha"] = alpha.tolist()
    expected["models"][name] = rec
    torch.save(m.state_dict(), os.path.join(OUT, f"{name}.pt"))
    torch.save(m, os.path.join(OUT, f"{name}_full.pt"))
    with torch.no_grad():
        tr = torch.jit.trace(m, inp, check_trace=False)
    tr.save(os.path.join(OUT, f"{name}_ts.pt"))
    with open(os.path.join(OUT, f"{name}.gnn.json"), "w") as f:
        json.dump(side, f)
    if name not in NO_ONNX:
        names = ["x", "edge_index"] + (["batch"] if task == "graph" else []) + (["edge_attr"] if edge else [])
        dyn = {"x": {0: "n"}, "edge_index": {1: "e"}}
        if task == "graph":
            dyn["batch"] = {0: "n"}
        if edge:
            dyn["edge_attr"] = {0: "e"}
        try:
            torch.onnx.export(m, inp, os.path.join(OUT, f"{name}.onnx"), input_names=names, output_names=["out"], dynamic_axes=dyn, dynamo=False, opset_version=17)
            rec["onnx"] = True
        except Exception as e:  # noqa: BLE001
            print(name, "onnx export failed:", str(e)[:200])
    print(name, tuple(out.shape))

with open(os.path.join(OUT, "expected.json"), "w") as f:
    json.dump(expected, f)

if "--repo" in sys.argv:
    os.makedirs(REPO, exist_ok=True)
    keep = []
    for name, rec in expected["models"].items():
        keep += [f"{name}.pt", f"{name}_full.pt", f"{name}.gnn.json"]
    for name in ["gcn", "gat", "gin_graph"]:
        keep.append(f"{name}_ts.pt")
    for name in ["gcn", "gat", "gin_graph", "gine_graph"]:
        keep.append(f"{name}.onnx")
    keep.append("expected.json")
    for f in os.listdir(REPO):
        os.remove(os.path.join(REPO, f))
    for k in keep:
        if os.path.exists(os.path.join(OUT, k)):
            shutil.copy(os.path.join(OUT, k), REPO)
    total = sum(os.path.getsize(os.path.join(REPO, f)) for f in os.listdir(REPO))
    print("repo fixtures", total, "bytes")
