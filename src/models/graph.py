"""Graph models on PT1721 graphs (node feature: integer node-type id mapped to
a learned embedding) and the edge-blind baseline, which feeds the node-type
histogram and log node count to an MLP and ignores edges. The baseline is
reported as Hist. MLP (model key meanpool_mlp)."""
import time
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool
from torch_geometric.loader import DataLoader
from src.utils.seeding import seed_everything
from src.models.tabular import _macro_f1


class GNN(nn.Module):
    def __init__(self, vocab, embed_dim, hidden, arch, heads=4):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed_dim)
        if arch == "gcn":
            self.c1 = GCNConv(embed_dim, hidden)
            self.c2 = GCNConv(hidden, hidden)
        else:
            self.c1 = GATConv(embed_dim, hidden // heads, heads=heads)
            self.c2 = GATConv(hidden, hidden // heads, heads=heads)
            hidden = (hidden // heads) * heads
        self.head = nn.Linear(hidden, 1)

    def forward(self, data, return_emb=False):
        x = self.embed(data.x.long())
        x = torch.relu(self.c1(x, data.edge_index))
        x = torch.relu(self.c2(x, data.edge_index))
        z = global_mean_pool(x, data.batch)
        out = self.head(z).squeeze(-1)
        return (out, z) if return_emb else out


class HistMLP(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.ReLU())
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, return_emb=False):
        z = self.body(x)
        out = self.head(z).squeeze(-1)
        return (out, z) if return_emb else out


def _train_torch(model, opt, lossf, get_logits_tr, get_val, max_epochs, patience):
    best, best_state, wait, curve = -np.inf, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        tr_loss = get_logits_tr(model, opt, lossf)
        model.eval()
        with torch.no_grad():
            vloss, vf1 = get_val(model, lossf)
        curve.append((epoch, tr_loss, vloss, vf1))
        if vf1 > best:
            best, best_state, wait = vf1, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, curve


def fit_predict_graph(name, grid, fixed, graphs, y, tr, va, te, vocab, seed):
    y = np.asarray(y, dtype=np.float64)
    pos_w = torch.tensor([(y[tr].size - y[tr].sum()) / max(y[tr].sum(), 1.0)],
                         dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    t0 = time.time()
    results = []

    if name == "meanpool_mlp":
        from src.data.load import graph_type_histogram
        H = graph_type_histogram(graphs, vocab)
        mu, sd = H[tr].mean(0), H[tr].std(0) + 1e-9   # fit on train only
        Hn = (H - mu) / sd
        Xtr = torch.tensor(Hn[tr], dtype=torch.float32)
        Xva = torch.tensor(Hn[va], dtype=torch.float32)
        Xte = torch.tensor(Hn[te], dtype=torch.float32)
        ytr_t = torch.tensor(y[tr], dtype=torch.float32)
        yva_t = torch.tensor(y[va], dtype=torch.float32)
        for cfg in grid:
            seed_everything(seed)
            model = HistMLP(Hn.shape[1], cfg["hidden"])
            opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

            def step(m, o, lf):
                o.zero_grad(); loss = lf(m(Xtr), ytr_t); loss.backward(); o.step()
                return float(loss)

            def val(m, lf):
                vl = float(lf(m(Xva), yva_t))
                vp = torch.sigmoid(m(Xva)).numpy()
                return vl, _macro_f1(y[va], (vp >= 0.5).astype(int))

            model, vf1, curve = _train_torch(model, opt, lossf, step, val,
                                             fixed["max_epochs"], fixed["patience"])
            results.append((vf1, cfg, model, curve))
        results.sort(key=lambda r: r[0], reverse=True)
        vf1, cfg, model, curve = results[0]
        model.eval()
        with torch.no_grad():
            t1 = time.time()
            logits, emb = model(Xte, return_emb=True)
            prob_te = torch.sigmoid(logits).numpy()
            infer = time.time() - t1
            prob_va = torch.sigmoid(model(Xva)).numpy()
        return prob_te, prob_va, {"chosen_config": cfg, "val_macro_f1": float(vf1),
                                  "curve": curve, "embeddings_te": emb.numpy(),
                                  "train_seconds": time.time() - t0,
                                  "infer_seconds": infer}

    # GNNs
    tr_graphs = [graphs[i] for i in tr]; va_graphs = [graphs[i] for i in va]
    te_graphs = [graphs[i] for i in te]
    for g_list, idx in ((tr_graphs, tr), (va_graphs, va), (te_graphs, te)):
        for g, i in zip(g_list, idx):
            g.y_bin = torch.tensor([float(y[i])])
    tr_loader = DataLoader(tr_graphs, batch_size=8, shuffle=True)
    va_loader = DataLoader(va_graphs, batch_size=32)
    te_loader = DataLoader(te_graphs, batch_size=32)

    for cfg in grid:
        seed_everything(seed)
        model = GNN(vocab, fixed["embed_dim"], cfg["hidden"], name,
                    heads=fixed.get("heads", 4))
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

        def step(m, o, lf):
            tot, n = 0.0, 0
            for batch in tr_loader:
                o.zero_grad()
                loss = lf(m(batch).view(-1), batch.y_bin.view(-1))
                loss.backward(); o.step()
                tot += loss.item() * batch.num_graphs; n += batch.num_graphs
            return tot / max(n, 1)

        def val(m, lf):
            probs, ys, vl, n = [], [], 0.0, 0
            for batch in va_loader:
                logits = m(batch).view(-1)
                vl += float(lf(logits, batch.y_bin.view(-1))) * batch.num_graphs
                n += batch.num_graphs
                probs.append(torch.sigmoid(logits).numpy())
                ys.append(batch.y_bin.view(-1).numpy())
            vp = np.concatenate(probs); yv = np.concatenate(ys)
            return vl / max(n, 1), _macro_f1(yv, (vp >= 0.5).astype(int))

        model, vf1, curve = _train_torch(model, opt, lossf, step, val,
                                         fixed["max_epochs"], fixed["patience"])
        results.append((vf1, cfg, model, curve))
    results.sort(key=lambda r: r[0], reverse=True)
    vf1, cfg, model, curve = results[0]
    model.eval()
    probs, embs = [], []
    with torch.no_grad():
        t1 = time.time()
        for batch in te_loader:
            logits, z = model(batch, return_emb=True)
            probs.append(torch.sigmoid(logits).view(-1).numpy()); embs.append(z.numpy())
        infer = time.time() - t1
        vprobs = [torch.sigmoid(model(b)).view(-1).numpy() for b in va_loader]
    return (np.concatenate(probs), np.concatenate(vprobs),
            {"chosen_config": cfg, "val_macro_f1": float(vf1), "curve": curve,
             "embeddings_te": np.concatenate(embs),
             "train_seconds": time.time() - t0, "infer_seconds": infer})
