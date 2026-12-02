"""Train small recommenders on MovieLens-100K for runners round 18 (CPU, a few minutes in all).

    native/.work/runners17/venv/bin/python research/test-models/train_runners18.py [arch ...]

Data: ml-100k.zip from the app's cache (native/.work/runners18/settings/cache, fetched once by
`modeldive recommend … data=ml-100k`). Split: leave-one-out — each user's last interaction by
(time, item id) is held out, the rest trains; every rating counts as an implicit positive.
Models (runners18_ref/recsys.py) go to native/.work/runners18/models/<arch>/ with rec.json and
preds.json: the reference top-10 (training items left out) for every user and HR@10 / NDCG@10
on the held-out items, ranked against the full catalogue.
"""
import io, json, math, os, random, sys, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "runners18_ref"))
WORK = os.path.join(HERE, "../../native/.work/runners18")
ZIP = os.path.join(WORK, "settings", "cache", "ml-100k.zip")
OUT = os.path.join(WORK, "models")

import torch
import torch.nn as nn
import torch.nn.functional as F
import recsys as R

torch.set_num_threads(4)


def load():
    z = zipfile.ZipFile(ZIP)
    txt = lambda n: z.read("ml-100k/" + n).decode("latin-1")
    occ = [l.strip() for l in txt("u.occupation").splitlines() if l.strip()]
    users = {}
    for l in txt("u.user").splitlines():
        f = l.split("|")
        if len(f) >= 4:
            users[int(f[0])] = (min(int(f[1]) // 10, 6), int(f[2] == "F"), occ.index(f[3]))
    genres = {}
    for l in txt("u.item").splitlines():
        f = l.split("|")
        if len(f) >= 6:
            genres[int(f[0])] = [g for g, v in enumerate(f[5:]) if v.strip() == "1"]
    per = {}
    for l in txt("u.data").splitlines():
        u, i, r, t = map(int, l.split())
        per.setdefault(u, []).append((t, i))
    hist = {u: [i for _, i in sorted(v)] for u, v in per.items()}
    return users, genres, hist


USERS, GENRES, HIST = load()
NU, NI = 944, 1683
TRAIN = {u: h[:-1] for u, h in HIST.items()}
TEST = {u: h[-1] for u, h in HIST.items()}
PAIRS = [(u, i) for u, h in TRAIN.items() for i in h]
SEEN = {u: set(h) for u, h in TRAIN.items()}
FIELDS = [{"name": "user", "size": NU}, {"name": "item", "size": NI}, {"name": "gender", "size": 2}, {"name": "age", "size": 7},
          {"name": "occupation", "size": 21}, {"name": "genre", "size": 19, "bag": "mean"}]
ITEMS = torch.arange(1, NI)


def bag(items):
    flat, off = [], []
    for i in items:
        off.append(len(flat))
        flat.extend(GENRES.get(int(i), []))
    return torch.tensor(flat, dtype=torch.long), torch.tensor(off, dtype=torch.long)


def fields(us, its):
    us, its = [int(u) for u in us], [int(i) for i in its]
    return [torch.tensor(us), torch.tensor(its), torch.tensor([USERS[u][1] for u in us]), torch.tensor([USERS[u][0] for u in us]),
            torch.tensor([USERS[u][2] for u in us]), bag(its)]


def negatives(n):
    return torch.randint(1, NI, (n,))


def pair_batches(bs):
    p = PAIRS[:]
    random.shuffle(p)
    for k in range(0, len(p), bs):
        b = p[k:k + bs]
        yield torch.tensor([x[0] for x in b]), torch.tensor([x[1] for x in b])


def score_user(m, arch, u):
    with torch.no_grad():
        if arch in ("sasrec", "bert4rec"):
            x = R.seq_input(TRAIN[u], m.maxlen, m.mask_id if arch == "bert4rec" else None)
            return m(x)[0][1:NI]
        uu = torch.full((NI - 1,), u)
        if arch in ("mf", "neumf"):
            return m(uu, ITEMS)
        if arch == "two_tower":
            return m(uu, ITEMS, *bag(ITEMS.tolist()))
        return m(fields(uu.tolist(), ITEMS.tolist()))


def evaluate(m, arch, k=10, keep=False):
    m.eval()
    hr = ndcg = 0.0
    tops, top_scores, users = [], [], []
    for u in sorted(HIST):
        s = score_user(m, arch, u)
        seen = SEEN[u]
        t = TEST[u]
        st = s[t - 1].item()
        rank = sum(1 for i, v in enumerate(s.tolist(), start=1) if v > st and i not in seen and i != t)
        if rank < k:
            hr += 1
            ndcg += 1 / math.log2(rank + 2)
        if keep:
            pairs = sorted(((v, i) for i, v in enumerate(s.tolist(), start=1) if i not in seen), key=lambda p: (-p[0], p[1]))[:k]
            tops.append([i for _, i in pairs])
            top_scores.append([float("%.7g" % v) for v, _ in pairs])
            users.append(u)
    n = len(HIST)
    m.train()
    return hr / n, ndcg / n, users, tops, top_scores


def train_pairwise(m, arch, epochs, lr, loss="bpr", bs=1024, negs=4):
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-6 if arch != "mf" else 0)
    for ep in range(epochs):
        tot = 0.0
        for u, i in pair_batches(bs):
            if arch == "two_tower":
                # In-batch softmax: every other item in the batch is a negative.
                uv = m.user_vec(u)
                iv = m.item_vec(i, *bag(i.tolist()))
                logits = uv @ iv.T / m.temperature
                l = F.cross_entropy(logits, torch.arange(len(u)))
            elif loss == "bpr":
                j = negatives(len(u))
                l = -F.logsigmoid(m(u, i) - m(u, j)).mean() + 1e-5 * (m.user_emb(u).pow(2).sum() + m.item_emb(i).pow(2).sum()) / len(u)
            else:
                uu = u.repeat(negs + 1)
                ii = torch.cat([i, negatives(len(u) * negs)])
                y = torch.cat([torch.ones(len(u)), torch.zeros(len(u) * negs)])
                out = m(uu, ii) if arch == "neumf" else m(fields(uu.tolist(), ii.tolist()))
                l = F.binary_cross_entropy_with_logits(out, y)
            opt.zero_grad()
            l.backward()
            opt.step()
            tot += l.item()
        if ep % 5 == 4 or ep == epochs - 1:
            hr, nd, *_ = evaluate(m, arch)
            print(f"  {arch} epoch {ep + 1} loss {tot:.1f} HR@10 {hr:.3f} NDCG@10 {nd:.3f}", flush=True)


def train_seq(m, arch, epochs, lr, bs=128):
    opt = torch.optim.Adam(m.parameters(), lr=lr, betas=(0.9, 0.98))
    users = sorted(TRAIN)
    L = m.maxlen
    for ep in range(epochs):
        random.shuffle(users)
        tot = 0.0
        for k in range(0, len(users), bs):
            b = users[k:k + bs]
            if arch == "sasrec":
                # Every position predicts the next item (one sampled negative), as SASRec trains.
                seqs, pos = [], []
                for u in b:
                    h = TRAIN[u]
                    start = random.randint(0, max(0, len(h) - L - 1)) if len(h) > L + 1 else 0
                    w = h[-(L + 1):] if random.random() < 0.5 else h[start:start + L + 1]
                    inp, nxt = w[:-1], w[1:]
                    seqs.append([0] * (L - len(inp)) + inp)
                    pos.append([0] * (L - len(nxt)) + nxt)
                seq, pos = torch.tensor(seqs), torch.tensor(pos)
                neg = torch.randint(1, NI, pos.shape)
                f = m.feats(seq)
                pl = (f * m.item_emb(pos)).sum(-1)
                nl = (f * m.item_emb(neg)).sum(-1)
                mask = pos != 0
                l = (F.binary_cross_entropy_with_logits(pl[mask], torch.ones_like(pl[mask])) + F.binary_cross_entropy_with_logits(nl[mask], torch.zeros_like(nl[mask])))
            else:
                # Cloze: mask 20 % of the window (and always the last item), predict them over all items.
                seqs, labels = [], []
                for u in b:
                    h = TRAIN[u]
                    start = random.randint(0, max(0, len(h) - L))
                    w = h[start:start + L]
                    s, y = list(w), [0] * len(w)
                    for p in range(len(w)):
                        if random.random() < 0.2 or p == len(w) - 1:
                            y[p] = w[p]
                            s[p] = m.mask_id
                    seqs.append([0] * (L - len(s)) + s)
                    labels.append([0] * (L - len(y)) + y)
                seq, lab = torch.tensor(seqs), torch.tensor(labels)
                x = m.emb_ln(m.item_emb(seq) + m.pos_emb(torch.arange(L))[None])
                h = m.encoder(x, src_key_padding_mask=(seq == 0))
                logits = h @ m.item_emb.weight.T + m.out_bias
                mask = lab != 0
                l = F.cross_entropy(logits[mask], lab[mask])
            opt.zero_grad()
            l.backward()
            opt.step()
            tot += l.item()
        if ep % 10 == 9 or ep == epochs - 1:
            hr, nd, *_ = evaluate(m, arch)
            print(f"  {arch} epoch {ep + 1} loss {tot:.2f} HR@10 {hr:.3f} NDCG@10 {nd:.3f}", flush=True)


def main():
    archs = sys.argv[1:] or ["mf", "two_tower", "neumf", "wide_deep", "deepfm", "dcnv2", "sasrec", "bert4rec"]
    for arch in archs:
        random.seed(0)
        torch.manual_seed(0)
        t0 = time.time()
        side = {"arch": arch, "first_item": 1, "data": "ml-100k"}
        if arch == "mf":
            m = R.MF(NU, NI, 32)
            nn.init.normal_(m.user_emb.weight, std=0.1)
            nn.init.normal_(m.item_emb.weight, std=0.1)
            nn.init.zeros_(m.user_bias.weight)
            nn.init.zeros_(m.item_bias.weight)
            train_pairwise(m, arch, 30, 5e-3)
        elif arch == "two_tower":
            m = R.TwoTower(NU, NI, 19, 32, 64, 32, temperature=0.1)
            train_pairwise(m, arch, 20, 2e-3, bs=512)
        elif arch == "neumf":
            m = R.NeuMF(NU, NI, 16, 16, [32, 16, 8])
            train_pairwise(m, arch, 10, 2e-3, loss="bce")
        elif arch in ("wide_deep", "deepfm", "dcnv2"):
            side["fields"] = FIELDS
            m = {"wide_deep": lambda: R.WideDeep(FIELDS, 16, [64, 32]), "deepfm": lambda: R.DeepFM(FIELDS, 16, [64, 32]), "dcnv2": lambda: R.DCNv2(FIELDS, 16, 2, [64, 32])}[arch]()
            train_pairwise(m, arch, 6, 2e-3, loss="bce", bs=2048)
        elif arch == "sasrec":
            side.update({"heads": 2, "max_len": 50})
            m = R.SASRec(NI - 1, 48, 2, 2, 50)
            train_seq(m, arch, 200, 1e-3)
        else:
            side.update({"heads": 2, "max_len": 50})
            m = R.BERT4Rec(NI - 1, 48, 2, 2, 50, ff=192)
            train_seq(m, arch, 60, 1e-3)  # longer training overfits this small set (HR@10 0.035 at 200 epochs)
        hr, nd, users, tops, scores = evaluate(m, arch, keep=True)
        folder = os.path.join(OUT, arch)
        os.makedirs(folder, exist_ok=True)
        m.eval()
        torch.save(m.state_dict(), os.path.join(folder, "model.pt"))
        json.dump(side, open(os.path.join(folder, "rec.json"), "w"), indent=1)
        json.dump({"file": "model.pt", "k": 10, "data": "ml-100k", "users": users, "tops": tops, "top_scores": scores, "hr10": hr, "ndcg10": nd, "train_seconds": time.time() - t0},
                  open(os.path.join(folder, "preds.json"), "w"))
        print(f"{arch}: HR@10 {hr:.4f} NDCG@10 {nd:.4f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
