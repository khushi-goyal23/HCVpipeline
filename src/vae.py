"""GRU/LSTM sequence VAE for peptides: model, training, sampling, generator evaluation."""
import os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from scipy.spatial.distance import jensenshannon
from . import data as D, features as F

AA = D.AA
PAD, SOS, EOS = 0, 1, 2
V = len(AA) + 3
tok = {a: i + 3 for i, a in enumerate(AA)}
itok = {i + 3: a for i, a in enumerate(AA)}
torch.set_num_threads(max(1, os.cpu_count() // 2))


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


CDIM = 5  # [length/50, net charge/10, GRAVY/4.5, is_HCV, is_NS3]


def cond_vec(seq, hcv=0, ns3=0):
    pc = F.physchem(seq)  # len, mw, net_charge, ..., gravy at index 5
    return [len(seq) / 50.0, float(np.clip(pc[2] / 10.0, -1, 1)), pc[5] / 4.5, float(hcv), float(ns3)]


def cond_tensor(seqs, hcv, ns3):
    return torch.tensor([cond_vec(s, h, n) for s, h, n in zip(seqs, hcv, ns3)], dtype=torch.float32)


def encode(seqs, maxlen):
    """x: SOS + seq (decoder input), y: seq + EOS (target), padded to maxlen+1."""
    x = np.zeros((len(seqs), maxlen + 1), dtype=np.int64); y = x.copy()
    for i, s in enumerate(seqs):
        t = [tok[c] for c in s]
        x[i, : len(t) + 1] = [SOS] + t; y[i, : len(t) + 1] = t + [EOS]
    return torch.tensor(x), torch.tensor(y)


class VAE(nn.Module):
    def __init__(self, arch="gru", emb=16, hidden=64, latent=16, dropout=0.2, word_dropout=0.2, cdim=0):
        super().__init__()
        self.cdim = cdim
        R = nn.GRU if arch == "gru" else nn.LSTM
        self.arch, self.hidden, self.latent, self.wd = arch, hidden, latent, word_dropout
        self.emb = nn.Embedding(V, emb, padding_idx=PAD)
        self.enc = R(emb, hidden, batch_first=True)
        self.mu, self.lv = nn.Linear(hidden + cdim, latent), nn.Linear(hidden + cdim, latent)
        self.z2h = nn.Linear(latent + cdim, hidden)
        self.dec = R(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, V)

    def encode(self, y, c=None):
        """Encoder reads the sequence (target tokens without padding influence via packed lengths)."""
        lens = (y != PAD).sum(1).cpu()
        pk = nn.utils.rnn.pack_padded_sequence(self.drop(self.emb(y)), lens, batch_first=True, enforce_sorted=False)
        _, h = self.enc(pk)
        h = h[0] if self.arch == "lstm" else h
        h = h[-1]
        if self.cdim: h = torch.cat([h, c], 1)
        return self.mu(h), self.lv(h)

    def _init(self, z, c=None):
        if self.cdim: z = torch.cat([z, c], 1)
        h = torch.tanh(self.z2h(z)).unsqueeze(0)
        return (h, torch.zeros_like(h)) if self.arch == "lstm" else h

    def decode(self, z, x, c=None):
        if self.training and self.wd > 0:  # character dropout: weakens the decoder so z carries information
            m = (torch.rand_like(x, dtype=torch.float) < self.wd) & (x > SOS)
            x = x.masked_fill(m, PAD)
        o, _ = self.dec(self.drop(self.emb(x)), self._init(z, c))
        return self.out(self.drop(o))

    def forward(self, x, y, c=None):
        mu, lv = self.encode(y, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        return self.decode(z, x, c), mu, lv

    @torch.no_grad()
    def sample(self, n, maxlen, temp=1.0, z=None, c=None):
        self.eval()
        z = torch.randn(n, self.latent) if z is None else z
        state = self._init(z, c); x = torch.full((n, 1), SOS); outs = []
        for _ in range(maxlen + 1):
            o, state = self.dec(self.emb(x), state)
            p = Fn.softmax(self.out(o[:, -1]) / temp, -1); p[:, :2] = 0  # never emit PAD/SOS
            x = torch.multinomial(p / p.sum(1, keepdim=True), 1); outs.append(x)
        outs = torch.cat(outs, 1).numpy(); seqs, ok = [], []
        for r in outs:
            s = ""; done = False
            for t in r:
                if t == EOS: done = True; break
                s += itok[int(t)]
            seqs.append(s); ok.append(done)
        return seqs, np.array(ok)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def loss_fn(logits, y, mu, lv, beta):
    rec = Fn.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=PAD, reduction="sum") / len(y)
    kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
    return rec + beta * kl, rec, kl


def run_epoch(m, x, y, c, bs, beta, opt=None):
    idx = torch.randperm(len(x)) if opt else torch.arange(len(x))
    m.train(bool(opt)); tot = np.zeros(3); ntok = 0
    with torch.set_grad_enabled(bool(opt)):
        for i in range(0, len(x), bs):
            b = idx[i:i + bs]; lg, mu, lv = m(x[b], y[b], None if c is None else c[b])
            L, rec, kl = loss_fn(lg, y[b], mu, lv, beta)
            if opt:
                opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            tot += np.array([L.item(), rec.item(), kl.item()]) * len(b)
    return tot / len(x)


def generator_table(cfg):
    """Unique clean AVPdb peptides (min..max length) with metadata flags: is_hcv, is_ns3 (target contains NS3)."""
    c = cfg["data"]; d = D.load_avpdb(cfg)
    d = d[d["Sequence"].str.len().between(c["min_len"], c["max_len"])]
    d = d.assign(h=(d["Virus"].astype(str) == "Hepatitis C virus").astype(int),
                 n=d["Target"].astype(str).str.contains("NS3", case=False).astype(int))
    g = d.groupby("Sequence").agg(hcv=("h", "max"), ns3=("n", "max")).reset_index().rename(columns={"Sequence": "seq"})
    g["y"] = g["hcv"]
    return g


def train(cfg, seed, outdir, quiet=False):
    """Train one (conditional) VAE; early stopping on validation loss at the final beta."""
    v = cfg["vae"]; set_seed(seed); os.makedirs(outdir, exist_ok=True)
    cond = bool(v.get("cond", False)); cdim = CDIM if cond else 0
    corp = generator_table(cfg)
    trv, te = D.split(corp, seed, 0.1, cfg["data"]["cluster_jaccard"])
    tr, va = D.split(trv, seed, 0.1 / 0.9, cfg["data"]["cluster_jaccard"])
    ml = cfg["data"]["max_len"]
    (xt, yt), (xv, yv) = encode(tr.seq, ml), encode(va.seq, ml)
    ct = cond_tensor(tr.seq, tr.hcv, tr.ns3) if cond else None
    cv = cond_tensor(va.seq, va.hcv, va.ns3) if cond else None
    m = VAE(v["arch"], v["emb"], v["hidden"], v["latent"], v["dropout"], v["word_dropout"], cdim)
    opt = torch.optim.Adam(m.parameters(), lr=v["lr"])
    hist, best, bad, state = [], 1e9, 0, None
    for ep in range(v["epochs"]):
        beta = v["beta"] * min(1.0, (ep + 1) / max(1, v["anneal_epochs"]))
        a_ = run_epoch(m, xt, yt, ct, v["batch"], beta, opt)
        b_ = run_epoch(m, xv, yv, cv, v["batch"], v["beta"])
        hist.append(dict(epoch=ep, beta=beta, tr_loss=a_[0], tr_rec=a_[1], tr_kl=a_[2], va_loss=b_[0], va_rec=b_[1], va_kl=b_[2]))
        if ep >= v["anneal_epochs"]:
            if b_[0] < best - 1e-3: best, bad, state = b_[0], 0, {k: t.clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= v["patience"]: break
    if state: m.load_state_dict(state)
    H = pd.DataFrame(hist); H.to_csv(f"{outdir}/history.csv", index=False)
    torch.save(dict(state=m.state_dict(), v=v, cdim=cdim), f"{outdir}/vae.pt")
    ntok = int((yt != PAD).sum()); nfeat = len(tr) * ml * V
    info = dict(params=n_params(m), train_seqs=len(tr), train_tokens=ntok, input_features_onehot=nfeat,
                params_per_token=n_params(m) / ntok, best_val_loss=float(best), epochs_run=len(H), conditional=cond)
    return m, H, dict(tr=tr, va=va, te=te), info


def load_vae(path):
    d = torch.load(path, map_location="cpu"); v = d["v"]
    m = VAE(v["arch"], v["emb"], v["hidden"], v["latent"], v["dropout"], v["word_dropout"], d.get("cdim", 0))
    m.load_state_dict(d["state"]); m.eval(); return m


def sample_conditioned(m, n, maxlen, length=None, charge=None, gravy=None, hcv=1, ns3=0, temp=1.0, lo=5):
    """Sample peptides with prompt: target flags + desired length/charge/hydrophobicity (None = typical value)."""
    L = (length if length is not None else 16) / 50.0
    ch = float(np.clip((charge if charge is not None else 1.0) / 10.0, -1, 1))
    gv = (gravy if gravy is not None else -0.5) / 4.5
    c = torch.tensor([[L, ch, gv, float(hcv), float(ns3)]] * n, dtype=torch.float32)
    seqs, ok = m.sample(n, maxlen, temp, c=c)
    return [s for s, e in zip(seqs, ok) if e and len(s) >= lo]


def controllability(m, cfg, splits, judges, outdir, n=400, seed=0):
    """Does the prompt actually steer the output? length, charge, hydrophobicity and target flags."""
    set_seed(seed); ml = cfg["data"]["max_len"]; rows = []
    for L in [10, 14, 18, 22, 25]:
        g = sample_conditioned(m, n, ml, length=L)
        rows.append(dict(prompt="length", target=L, n=len(g), achieved=float(np.mean([len(x) for x in g])) if g else np.nan,
                         mae=float(np.mean([abs(len(x) - L) for x in g])) if g else np.nan))
    for ch in [-2, 0, 2, 4, 6]:
        g = sample_conditioned(m, n, ml, charge=ch)
        rows.append(dict(prompt="charge", target=ch, n=len(g), achieved=float(np.mean([F.physchem(x)[2] for x in g])) if g else np.nan))
    for gv in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        g = sample_conditioned(m, n, ml, gravy=gv)
        rows.append(dict(prompt="gravy", target=gv, n=len(g), achieved=float(np.mean([F.physchem(x)[5] for x in g])) if g else np.nan))
    for name, kw in [("other antiviral", dict(hcv=0, ns3=0)), ("HCV", dict(hcv=1, ns3=0)), ("HCV NS3 protease", dict(hcv=1, ns3=1))]:
        g = sample_conditioned(m, n, ml, **kw)
        row = dict(prompt="target", target=name, n=len(g))
        if g and judges:
            for jn in ["hcv_specific", "anti_hcv", "ns3"]:
                row[f"{jn}_mean"] = float(judges[jn](g).mean())
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(f"{outdir}/controllability.csv", index=False)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a_, p, lab in zip(ax[:3], ["length", "charge", "gravy"], ["length (aa)", "net charge", "GRAVY"]):
        d = df[df["prompt"] == p]; a_.plot(d.target, d.achieved, "o-", c="#E4572E"); a_.plot(d.target, d.target, "--", c="#9AA5B1", label="ideal")
        a_.set(xlabel=f"requested {lab}", ylabel=f"generated {lab} (mean)", title=f"Control of {p}"); a_.legend(frameon=False)
        a_.spines[["top", "right"]].set_visible(False)
    d = df[df["prompt"] == "target"]
    if "hcv_specific_mean" in d:
        a_ = ax[3]; w = .27
        for i, (col, cc) in enumerate([("hcv_specific_mean", "#E4572E"), ("anti_hcv_mean", "#4C78A8"), ("ns3_mean", "#9AA5B1")]):
            a_.bar(np.arange(len(d)) + (i - 1) * w, d[col], w, color=cc, label=col.replace("_mean", ""))
        a_.set_xticks(range(len(d))); a_.set_xticklabels([t.replace(" ", "\n", 1) for t in d.target], fontsize=8)
        a_.set_title("Target prompt vs judge score"); a_.legend(frameon=False, fontsize=8); a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{outdir}/controllability.png", dpi=150); plt.close()
    return df


def js_aac(a, b):
    f = lambda s: np.sum([F.aac(x) for x in s], 0) / len(s)
    return float(jensenshannon(f(a), f(b)))


def avg_sim(gen, ref, k=3, cap=1500, rng=None):
    """mean over generated of max 3-mer Jaccard to any reference (novelty proxy; lower = more novel)."""
    rng = rng or np.random.default_rng(0)
    gen = [gen[i] for i in rng.permutation(len(gen))[:cap]]
    R = [D._kmers(s, k) for s in ref]; out = []
    for s in gen:
        a = D._kmers(s, k); out.append(max(len(a & r) / len(a | r) for r in R))
    return float(np.mean(out))


def evaluate_generator(m, cfg, splits, n, temp, outdir, judges=None, seed=0):
    """Validity / uniqueness / novelty / diversity / distribution match / judge hit-rates vs random baselines."""
    os.makedirs(outdir, exist_ok=True); ml = cfg["data"]["max_len"]; lo, hi = cfg["data"]["gen_min"], cfg["data"]["gen_max"]
    set_seed(seed); rng = np.random.default_rng(seed)
    cc = None
    if m.cdim:  # condition on a mix of real test prompts so the "unprompted" sample matches the data distribution
        te = splits["te"]; ii = rng.integers(0, len(te), n)
        cc = cond_tensor(te.seq.values[ii], te.hcv.values[ii], te.ns3.values[ii])
    seqs, ended = m.sample(n, ml, temp, c=cc)
    valid = [s for s, e in zip(seqs, ended) if e and cfg["data"]["min_len"] <= len(s) <= ml]
    uniq = list(dict.fromkeys(valid))
    train_set = set(splits["tr"].seq) | set(splits["va"].seq)
    nov = [s for s in uniq if s not in train_set]
    ref = splits["te"].seq.tolist(); trs = splits["tr"].seq.tolist()
    inrange = [s for s in nov if lo <= len(s) <= hi]
    sub = [nov[i] for i in rng.permutation(len(nov))[:600]]
    S = [D._kmers(s) for s in sub]
    div = 1 - np.mean([len(S[i] & S[j]) / len(S[i] | S[j]) for i in range(len(S)) for j in range(i + 1, len(S))]) if len(S) > 1 else np.nan
    rec = dict(n_sampled=n, validity=len(valid) / n, uniqueness=len(uniq) / max(1, len(valid)),
               novelty=len(nov) / max(1, len(uniq)), diversity_3mer=float(div),
               mean_max_sim_to_train=avg_sim(nov, trs, rng=rng) if nov else np.nan,
               n_in_target_length=len(inrange))
    if nov:
        rec["len_ks_vs_real"] = float(ks_2samp([len(s) for s in nov], [len(s) for s in trs]).statistic)
        rec["aac_js_vs_real"] = js_aac(nov, trs)
        rec["aac_js_real_vs_real(test)"] = js_aac(ref, trs)  # reference floor
    # reconstruction accuracy on held-out test sequences
    x, y = encode(splits["te"].seq, ml); m.eval()
    with torch.no_grad():
        ct_ = cond_tensor(splits["te"].seq, splits["te"].hcv, splits["te"].ns3) if m.cdim else None
        lg, _, _ = m(x, y, ct_); acc = ((lg.argmax(-1) == y) & (y != PAD)).sum().item() / (y != PAD).sum().item()
    rec["test_recon_token_acc"] = acc
    # judge hit-rates vs baselines of same size/length profile
    base = {"generated": inrange or nov}
    if base["generated"]:
        n0 = len(base["generated"]); L = [len(s) for s in base["generated"]]
        base["random_uniform"] = ["".join(rng.choice(list(AA), l)) for l in L]
        freq = np.array([F.aac(s) for s in trs]).mean(0)
        base["random_composition"] = ["".join(rng.choice(list(AA), l, p=freq / freq.sum())) for l in L]
        base["real_test"] = ref
    if judges:
        for name, seqs_ in base.items():
            for jn, fn in judges.items():
                p = fn(seqs_); rec[f"{jn}|{name}|frac_pos"] = float((p >= 0.5).mean()); rec[f"{jn}|{name}|mean_score"] = float(p.mean())
    json.dump(rec, open(f"{outdir}/generator_metrics.json", "w"), indent=1)
    pd.DataFrame({"seq": nov}).assign(length=lambda d: d.seq.str.len()).to_csv(f"{outdir}/generated_novel.csv", index=False)
    # plots
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist([len(s) for s in trs], bins=range(5, 52), density=True, alpha=.6, color="#9AA5B1", label="AVPdb train")
    ax[0].hist([len(s) for s in nov], bins=range(5, 52), density=True, alpha=.6, color="#E4572E", label="generated")
    ax[0].set(xlabel="length", title="Length distribution"); ax[0].legend(frameon=False)
    fa = np.array([F.aac(s) for s in trs]).mean(0); fg = np.array([F.aac(s) for s in nov]).mean(0) if nov else np.zeros(20)
    w = .4; ax[1].bar(np.arange(20) - w / 2, fa, w, color="#9AA5B1", label="AVPdb"); ax[1].bar(np.arange(20) + w / 2, fg, w, color="#E4572E", label="generated")
    ax[1].set_xticks(range(20)); ax[1].set_xticklabels(list(AA)); ax[1].set_title("Amino-acid composition"); ax[1].legend(frameon=False)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{outdir}/generator_distributions.png", dpi=150); plt.close()
    if judges:
        fig, ax = plt.subplots(1, len(judges), figsize=(4.2 * len(judges), 3.6), squeeze=False)
        cols = {"generated": "#E4572E", "real_test": "#4C78A8", "random_composition": "#9AA5B1", "random_uniform": "#CBD2D9"}
        for a, jn in zip(ax[0], judges):
            ks = [k for k in cols if k in base]; vals = [rec[f"{jn}|{k}|frac_pos"] for k in ks]
            a.bar(range(len(ks)), vals, color=[cols[k] for k in ks]); a.set_xticks(range(len(ks)))
            a.set_xticklabels([k.replace("_", "\n") for k in ks], fontsize=8); a.set_title(f"{jn}: fraction predicted positive"); a.set_ylim(0, 1)
            a.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.savefig(f"{outdir}/judge_hit_rates.png", dpi=150); plt.close()
    return rec


def plot_history(H, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(H.epoch, H.tr_loss, c="#4C78A8", label="train"); ax[0].plot(H.epoch, H.va_loss, c="#E4572E", label="val")
    ax[0].set(xlabel="epoch", title="Total loss (rec + beta*KL)"); ax[0].legend(frameon=False)
    ax[1].plot(H.epoch, H.tr_rec, c="#4C78A8", label="recon"); ax[1].plot(H.epoch, H.tr_kl, c="#54A24B", label="KL")
    ax[1].set(xlabel="epoch", title="Train reconstruction vs KL"); ax[1].legend(frameon=False)
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
