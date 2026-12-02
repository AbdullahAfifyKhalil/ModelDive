"""Tiny random recommenders for runners round 18 (called by make_runners18.py rec).

One folder per architecture under fixtures/runners18/rec_<arch>, each with
  model.pt        state dict (+ rec.json: arch, fields, heads, first item, data)
  model_full.pt   the whole pickled module (torch.save(model))
  model_ts.pt     TorchScript (torch.jit.trace)
  model.onnx      for mf / neumf / two_tower / deepfm / sasrec (user/item, field or sequence inputs)
  data.json       12 users, 30 items with genres, ratings in time order
  expected.json   {"paths": [...], "cases": [{"args", "scores", "top", "explain"?}]}
"""
import json
import os
import random
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "runners18_ref"))

U, I, G, OCC = 12, 30, 5, 3  # users 1..12 (row 0 unused), items 1..30
FIELDS = [{"name": "user", "size": U + 1}, {"name": "item", "size": I + 1}, {"name": "gender", "size": 2}, {"name": "age", "size": 7},
          {"name": "occupation", "size": OCC}, {"name": "genre", "size": G, "bag": "mean"}]


def r7(v):
    return [float("%.7g" % x) for x in v]


def tiny_data():
    rnd = random.Random(7)
    users = [{"age": 0, "gender": 0, "occupation": 0}] + [{"age": rnd.randint(15, 70), "gender": rnd.randint(0, 1), "occupation": rnd.randint(0, OCC - 1)} for _ in range(U)]
    items = [{"title": "", "genres": []}] + [{"title": f"Item {i}", "genres": sorted(rnd.sample(range(G), rnd.randint(1, 3)))} for i in range(1, I + 1)]
    ratings, t = [], 1000
    for u in range(1, U + 1):
        for i in rnd.sample(range(1, I + 1), rnd.randint(4, 9)):
            t += rnd.randint(1, 50)
            ratings.append([u, i, rnd.randint(1, 5), t])
    return {"users": users, "items": items, "ratings": ratings, "genre_names": [f"g{g}" for g in range(G)], "occupations": [f"o{o}" for o in range(OCC)]}


def histories(data):
    per = {}
    for u, i, _, t in data["ratings"]:
        per.setdefault(u, []).append((t, i))
    return {u: [i for _, i in sorted(v)] for u, v in per.items()}


def field_inputs(data, users, items):
    """Per field: a LongTensor [B] or (flat, offsets) for the genre bag."""
    import torch
    out = []
    for f in FIELDS:
        n = f["name"]
        if n == "genre":
            flat, off = [], []
            for i in items:
                off.append(len(flat))
                flat.extend(data["items"][i]["genres"])
            out.append((torch.tensor(flat, dtype=torch.long), torch.tensor(off, dtype=torch.long)))
        else:
            vals = {"user": users, "item": items, "gender": [data["users"][u]["gender"] for u in users], "age": [min(data["users"][u]["age"] // 10, 6) for u in users],
                    "occupation": [data["users"][u]["occupation"] for u in users]}[n]
            out.append(torch.tensor(vals, dtype=torch.long))
    return out


def genre_bag(data, items):
    import torch
    flat, off = [], []
    for i in items:
        off.append(len(flat))
        flat.extend(data["items"][i]["genres"])
    return torch.tensor(flat, dtype=torch.long), torch.tensor(off, dtype=torch.long)


def top(scores, ids, exclude, k):
    pairs = sorted(((s, i) for s, i in zip(scores, ids) if i not in exclude), key=lambda p: (-p[0], p[1]))
    return [i for _, i in pairs[:k]]


FIELD_NAMES = ["user", "item", "gender", "age", "occupation", "genre", "genre_offsets"]


def wrapped(m):
    """A feature model with one plain tensor per field (for tracing / ONNX export)."""
    import torch.nn as nn

    class W(nn.Module):
        def __init__(s, m):
            super().__init__()
            s.m = m

        def forward(s, user, item, gender, age, occupation, genre, genre_offsets):
            return s.m([user, item, gender, age, occupation, (genre, genre_offsets)])
    return W(m)


def flat_fields(data, users, items):
    fi = field_inputs(data, users, items)
    return tuple(fi[:5]) + fi[5]


def rec(OUT):
    import torch
    import torch.nn as nn
    import recsys as R
    data = tiny_data()
    hist = histories(data)
    items = list(range(1, I + 1))
    k = 5
    jobs = ["mf", "two_tower", "neumf", "wide_deep", "deepfm", "dcnv2", "sasrec", "bert4rec"]
    for arch in jobs:
        torch.manual_seed(jobs.index(arch) + 11)
        side = {"arch": arch, "first_item": 1, "data": "data.json"}
        if arch == "mf":
            m = R.MF(U + 1, I + 1, 6)
        elif arch == "two_tower":
            m = R.TwoTower(U + 1, I + 1, G, 6, 10, 5, temperature=0.2)
        elif arch == "neumf":
            m = R.NeuMF(U + 1, I + 1, 4, 6, [8, 4])
        elif arch == "wide_deep":
            m = R.WideDeep(FIELDS, 3, [8, 4])
        elif arch == "deepfm":
            m = R.DeepFM(FIELDS, 3, [8, 4])
        elif arch == "dcnv2":
            m = R.DCNv2(FIELDS, 3, 2, [8, 4])
        elif arch == "sasrec":
            m = R.SASRec(I, 8, 2, 2, 6)
        else:
            m = R.BERT4Rec(I, 8, 2, 2, 6, ff=16)
        if arch in ("wide_deep", "deepfm", "dcnv2"):
            side["fields"] = FIELDS
        if arch in ("sasrec", "bert4rec"):
            side.update({"heads": 2, "max_len": 6})
        for p in m.parameters():
            if p.dim() >= 1 and not (p.dim() == 1 and arch in ("sasrec", "bert4rec") and p.shape[0] == 8):
                nn.init.normal_(p, std=0.4)
        m.eval()
        folder = os.path.join(OUT, f"rec_{arch}")
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        json.dump(data, open(os.path.join(folder, "data.json"), "w"))
        json.dump(side, open(os.path.join(folder, "rec.json"), "w"), indent=1)
        torch.save(m.state_dict(), os.path.join(folder, "model.pt"))
        torch.save(m, os.path.join(folder, "model_full.pt"))
        paths = ["model.pt", "model_full.pt"]
        cases = []
        with torch.no_grad():
            if arch in ("sasrec", "bert4rec"):
                for u in [1, 4, 9]:
                    h = hist[u][:-1]
                    x = R.seq_input(h, 6, I + 1 if arch == "bert4rec" else None)
                    keep = []
                    s = m(x)[0][1:I + 1].tolist()
                    cases.append({"args": ["history=" + ",".join(map(str, h)), f"k={k}"], "scores": r7(s), "top": top(s, items, set(h), k)})
                ex = R.seq_input(hist[1][:-1], 6, I + 1 if arch == "bert4rec" else None)
            else:
                for u in [1, 5, 12]:
                    uu = [u] * I
                    if arch in ("mf", "neumf"):
                        s = m(torch.tensor(uu), torch.tensor(items)).tolist()
                    elif arch == "two_tower":
                        s = m(torch.tensor(uu), torch.tensor(items), *genre_bag(data, items)).tolist()
                    else:
                        s = m(field_inputs(data, uu, items)).tolist()
                    seen = hist[u][:-1]
                    c = {"args": [f"user={u}", "seen=" + ",".join(map(str, seen)), f"k={k}"], "scores": r7(s), "top": top(s, items, set(seen), k)}
                    if u == 5 and arch in ("mf", "deepfm", "wide_deep", "neumf"):
                        c["explain"] = explain(m, arch, data, u, 7)
                    cases.append(c)
            # TorchScript: trace a wrapper with plain tensor inputs.
            ts = os.path.join(folder, "model_ts.pt")
            try:
                if arch in ("sasrec", "bert4rec"):
                    t = torch.jit.trace(m, (ex,), check_trace=False)
                elif arch in ("mf", "neumf"):
                    t = torch.jit.trace(m, (torch.tensor([1, 2]), torch.tensor([3, 4])), check_trace=False)
                elif arch == "two_tower":
                    t = torch.jit.trace(m, (torch.tensor([1, 2]), torch.tensor([3, 4]), *genre_bag(data, [3, 4])), check_trace=False)
                else:
                    t = torch.jit.trace(wrapped(m), flat_fields(data, [1, 2], [3, 4]), check_trace=False)
                t.save(ts)
                paths.append("model_ts.pt")
            except Exception as e:  # noqa
                print(arch, "TorchScript failed:", str(e)[:200])
            onnx = os.path.join(folder, "model.onnx")
            try:
                if arch in ("mf", "neumf"):
                    torch.onnx.export(m, (torch.tensor([1, 2]), torch.tensor([3, 4])), onnx, input_names=["user", "item"], output_names=["score"], dynamic_axes={"user": {0: "n"}, "item": {0: "n"}, "score": {0: "n"}}, dynamo=False)
                    paths.append("model.onnx")
                elif arch == "two_tower":
                    torch.onnx.export(m, (torch.tensor([1, 2]), torch.tensor([3, 4]), *genre_bag(data, [3, 4])), onnx, input_names=["user", "item", "genre", "genre_offsets"], output_names=["score"],
                                      dynamic_axes={"user": {0: "n"}, "item": {0: "n"}, "genre": {0: "g"}, "genre_offsets": {0: "n"}, "score": {0: "n"}}, dynamo=False)
                    paths.append("model.onnx")
                elif arch in ("deepfm", "wide_deep", "dcnv2"):
                    names = FIELD_NAMES
                    torch.onnx.export(wrapped(m), flat_fields(data, [1, 2], [3, 4]), onnx, input_names=names, output_names=["score"], dynamic_axes={**{n: {0: "n"} for n in names if n != "genre"}, "genre": {0: "g"}, "score": {0: "n"}}, dynamo=False)
                    paths.append("model.onnx")
                else:
                    torch.onnx.export(m, (ex,), onnx, input_names=["seq"], output_names=["scores"], dynamo=False)
                    paths.append("model.onnx")
            except Exception as e:  # noqa
                print(arch, "ONNX failed:", str(e)[:300])
        json.dump({"paths": paths, "cases": cases}, open(os.path.join(folder, "expected.json"), "w"))
        size = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
        print(folder, size, "bytes", paths)


def explain(m, arch, data, u, i):
    """Additive parts of one score, as engine::rec::Rec::explain lists them."""
    import torch
    with torch.no_grad():
        if arch == "mf":
            uv, iv = m.user_emb.weight[u], m.item_emb.weight[i]
            return r7((uv * iv).tolist() + [m.user_bias.weight[u, 0].item(), m.item_bias.weight[i, 0].item(), m.global_bias.item()])
        if arch == "neumf":
            g = m.gmf_user.weight[u] * m.gmf_item.weight[i]
            mm = m.mlp(torch.cat([m.mlp_user.weight[u], m.mlp_item.weight[i]]))
            w = m.predict.weight[0]
            return r7((w[:g.shape[0]] * g).tolist() + [(w[g.shape[0]:] * mm).sum().item(), m.predict.bias.item()])
        x = field_inputs(data, [u], [i])
        tables = m.wide if arch == "wide_deep" else m.linear
        first = [t[..., 0].item() for t in m.embed(tables, x)]
        bias = (m.wide_bias if arch == "wide_deep" else m.bias).item()
        v = m.embed(m.embeddings, x)
        deep = m.mlp(torch.cat(v, -1))[0, 0].item()
        if arch == "wide_deep":
            return r7(first + [bias, deep])
        pairs = [(v[a][0] * v[b][0]).sum().item() for a in range(len(v)) for b in range(a + 1, len(v))]
        return r7(first + [bias] + pairs + [deep])
