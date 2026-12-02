"""Small real GNNs for runners round 16, trained in seconds with PyTorch Geometric.

    native/.work/runners16/venv/bin/python train_runners16.py

Writes native/.work/runners16/models/: cora_gcn, cora_gat, cora_sage (Planetoid Cora, standard
split, raw binary features), karate_gcn, mutag_gin (MUTAG; held-out fold = graphs whose index
% 5 == 0, the rest train), cora_link (GCN encoder + dot-product decoder) — each as `_full.pt`,
`.pt`, `_ts.pt` and `.onnx` where PyG exports — plus `preds.json`: PyG's argmax predictions on
every node / graph and the metrics, for `parity_runners16.py --real`.
"""
import json, os, warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.datasets import Planetoid, TUDataset, KarateClub
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv, global_add_pool
from torch_geometric.utils import negative_sampling

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "../../native/.work/runners16")
OUT = os.path.join(W, "models")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)
cora = Planetoid(os.path.join(W, "data/Planetoid"), "Cora")[0]
preds = {}


class Net(nn.Module):
    def __init__(self, c1, c2, act="relu"):
        super().__init__()
        self.conv1, self.conv2, self.act = c1, c2, act

    def forward(self, x, edge_index):
        x = F.dropout(x, 0.5, self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x) if self.act == "elu" else x.relu()
        x = F.dropout(x, 0.5, self.training)
        return self.conv2(x, edge_index)


def save(name, m, inp, side, onnx=True, names=("x", "edge_index")):
    m.eval()
    torch.save(m, os.path.join(OUT, f"{name}_full.pt"))
    torch.save(m.state_dict(), os.path.join(OUT, f"{name}.pt"))
    with torch.no_grad():
        torch.jit.trace(m, inp, check_trace=False).save(os.path.join(OUT, f"{name}_ts.pt"))
    json.dump(side, open(os.path.join(OUT, f"{name}.gnn.json"), "w"))
    if onnx:
        dyn = {k: ({1: "e"} if k == "edge_index" else {0: "n"}) for k in names}
        torch.onnx.export(m, inp, os.path.join(OUT, f"{name}.onnx"), input_names=list(names), output_names=["out"], dynamic_axes=dyn, dynamo=False, opset_version=17)


def train_node(name, m, data, epochs=200, lr=0.01, wd=5e-4, side=None, onnx=True):
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        m.train()
        opt.zero_grad()
        out = m(data.x, data.edge_index)
        F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        out = m(data.x, data.edge_index)
    p = out.argmax(1)
    acc = float((p[data.test_mask] == data.y[data.test_mask]).float().mean()) if hasattr(data, "test_mask") and data.test_mask is not None else float((p == data.y).float().mean())
    preds[name] = {"pred": p.tolist(), "test_acc": acc, "logits_head": out[:3].tolist()}
    save(name, m, (data.x, data.edge_index), side or {"dataset": "cora", "task": "node"}, onnx)
    print(name, "test acc", round(acc, 4))


train_node("cora_gcn", Net(GCNConv(1433, 16), GCNConv(16, 7)), cora)
train_node("cora_gat", Net(GATConv(1433, 8, heads=8, dropout=0.6), GATConv(64, 7, heads=1, concat=False, dropout=0.6), act="elu"), cora, lr=0.005, side={"dataset": "cora", "task": "node", "act": "elu"})
train_node("cora_sage", Net(SAGEConv(1433, 32), SAGEConv(32, 7)), cora)
k = KarateClub()[0]
k.test_mask = ~k.train_mask
train_node("karate_gcn", Net(GCNConv(34, 8), GCNConv(8, 4)), k, epochs=300, side={"dataset": "karate", "task": "node"})


# MUTAG: GIN, sum pooling, held-out fold i % 5 == 0.
class Gin(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.conv1 = GINConv(nn.Sequential(nn.Linear(7, h), nn.ReLU(), nn.Linear(h, h)))
        self.conv2 = GINConv(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h)))
        self.conv3 = GINConv(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h)))
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = self.conv3(x, edge_index).relu()
        return self.head(global_add_pool(x, batch))


mutag = TUDataset(os.path.join(W, "data/TU"), "MUTAG")
test_idx = [i for i in range(len(mutag)) if i % 5 == 0]
train_idx = [i for i in range(len(mutag)) if i % 5 != 0]
tr = Batch.from_data_list([mutag[i] for i in train_idx])
allb = Batch.from_data_list(list(mutag))
g = Gin()
opt = torch.optim.Adam(g.parameters(), lr=0.01)
for ep in range(150):
    g.train()
    opt.zero_grad()
    F.cross_entropy(g(tr.x, tr.edge_index, tr.batch), tr.y).backward()
    opt.step()
g.eval()
with torch.no_grad():
    out = g(allb.x, allb.edge_index, allb.batch)
p = out.argmax(1)
acc_test = float((p[test_idx] == allb.y[test_idx]).float().mean())
preds["mutag_gin"] = {"pred": p.tolist(), "test_acc": acc_test, "all_acc": float((p == allb.y).float().mean())}
save("mutag_gin", g, (allb.x, allb.edge_index, allb.batch), {"dataset": "mutag", "task": "graph", "pool": "add"}, names=("x", "edge_index", "batch"))
print("mutag_gin held-out acc", round(acc_test, 4))


# Link prediction on Cora: GCN encoder, dot-product decoder, trained on 85 % of the edges.
class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = GCNConv(1433, 64), GCNConv(64, 32)

    def forward(self, x, edge_index):
        return self.conv2(self.conv1(x, edge_index).relu(), edge_index)


torch.manual_seed(1)
ei = cora.edge_index
und = ei[:, ei[0] < ei[1]]
perm = torch.randperm(und.shape[1])
n_test = int(0.15 * und.shape[1])
test_pos = und[:, perm[:n_test]]
train_und = und[:, perm[n_test:]]
train_ei = torch.cat([train_und, train_und.flip(0)], 1)
enc = Enc()
opt = torch.optim.Adam(enc.parameters(), lr=0.01)
for ep in range(200):
    enc.train()
    opt.zero_grad()
    z = enc(cora.x, train_ei)
    neg = negative_sampling(train_ei, cora.num_nodes, train_und.shape[1])
    pos_s = (z[train_und[0]] * z[train_und[1]]).sum(-1)
    neg_s = (z[neg[0]] * z[neg[1]]).sum(-1)
    loss = F.binary_cross_entropy_with_logits(torch.cat([pos_s, neg_s]), torch.cat([torch.ones_like(pos_s), torch.zeros_like(neg_s)]))
    loss.backward()
    opt.step()
enc.eval()
torch.manual_seed(2)
test_neg = negative_sampling(ei, cora.num_nodes, n_test)
with torch.no_grad():
    z = enc(cora.x, train_ei)
ps = torch.sigmoid((z[test_pos[0]] * z[test_pos[1]]).sum(-1))
ns = torch.sigmoid((z[test_neg[0]] * z[test_neg[1]]).sum(-1))
labels = torch.cat([torch.ones_like(ps), torch.zeros_like(ns)])
scores = torch.cat([ps, ns])
order = scores.argsort(descending=True)
# AUC by ranks.
ranks = torch.empty_like(scores)
ranks[scores.argsort()] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
auc = float((ranks[labels == 1].sum() - len(ps) * (len(ps) + 1) / 2) / (len(ps) * len(ns)))
preds["cora_link"] = {"auc": auc, "test_pos": test_pos.tolist(), "test_neg": test_neg.tolist(), "train_edge_index": train_ei.tolist(), "scores": scores.tolist()}
json.dump(train_ei.tolist(), open(os.path.join(OUT, "link_edges.json"), "w"))
save("cora_link", enc, (cora.x, train_ei), {"dataset": "cora", "task": "link"})
print("cora_link AUC", round(auc, 4))
json.dump(preds, open(os.path.join(OUT, "preds.json"), "w"))
