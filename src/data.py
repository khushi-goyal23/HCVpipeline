"""Data loading, cleaning, labels and the cluster-aware split."""
import re, json
import numpy as np, pandas as pd
from scipy.stats import ks_2samp

AA = "ACDEFGHIKLMNPQRSTVWY"


def clean_seq(s):
    s = re.sub(r"\s+", "", str(s)).upper()
    return s if s and set(s) <= set(AA) else None


def load_avpdb(cfg):
    d = pd.read_csv(f"{cfg['paths']['raw']}/AVPdb_data.tsv", sep="\t")
    d["Sequence"] = d["Sequence"].map(clean_seq)
    return d.dropna(subset=["Sequence"])


def generator_corpus(cfg):
    """All unique clean AVPdb peptides, length min_len..max_len."""
    c = cfg["data"]
    s = load_avpdb(cfg)["Sequence"].drop_duplicates()
    return s[s.str.len().between(c["min_len"], c["max_len"])].reset_index(drop=True)


def anti_hcv(cfg):
    d = pd.read_csv(f"{cfg['paths']['raw']}/predahcp/P_N.csv", usecols=["Sequence", "Label"])
    d["Sequence"] = d["Sequence"].map(clean_seq)
    d = d.dropna().drop_duplicates("Sequence").rename(columns={"Sequence": "seq", "Label": "y"})
    return d.reset_index(drop=True)


def anti_hcv_validation(cfg):
    d = pd.read_csv(f"{cfg['paths']['raw']}/predahcp/Validation.csv")
    lab = "Label" if "Label" in d else d.columns[1]
    d["Sequence"] = d["Sequence"].map(clean_seq)
    return d.dropna(subset=["Sequence"]).rename(columns={"Sequence": "seq", lab: "y"})[["seq", "y"]]


def ns3(cfg):
    """Binary NS3/4A protease inhibition from AVPdb %-inhibition: >=pos -> 1, <=neg -> 0, middle dropped."""
    c = cfg["data"]
    d = load_avpdb(cfg)
    d = d[d["Target"].astype(str).str.contains("NS3", case=False)].copy()
    d["v"] = pd.to_numeric(d["Inhibition/IC50"], errors="coerce")
    d = d.dropna(subset=["v"]).groupby("Sequence", as_index=False)["v"].mean()
    d = d[(d.v >= c["ns3_pos"]) | (d.v <= c["ns3_neg"])]
    d["y"] = (d.v >= c["ns3_pos"]).astype(int)
    return d.rename(columns={"Sequence": "seq"})[["seq", "y"]].reset_index(drop=True)


def hcv_specific(cfg):
    """Harder control: HCV antiviral peptides (1) vs antiviral peptides against OTHER viruses (0), all from AVPdb.
    Removes the 'AVPdb vs non-AVPdb' shortcut. Sequences found in both classes are dropped."""
    c = cfg["data"]; d = load_avpdb(cfg)
    d = d[d["Sequence"].str.len().between(c["min_len"], c["max_len"])].copy()
    d["y"] = (d["Virus"].astype(str) == "Hepatitis C virus").astype(int)
    g = d.groupby("Sequence")["y"].agg(["min", "max"]).reset_index()
    g = g[g["min"] == g["max"]]
    return g.rename(columns={"Sequence": "seq", "min": "y"})[["seq", "y"]].reset_index(drop=True)


def toxicity(cfg):
    """ToxinPred3 train/independent-test peptides (toxic=1). Exact train/test overlaps are removed from test."""
    r = f"{cfg['paths']['raw']}/toxinpred3"
    def rd(n, y):
        s = pd.read_csv(f"{r}/{n}.csv", header=None)[0].map(clean_seq).dropna()
        return pd.DataFrame({"seq": s.values, "y": y})
    tr = pd.concat([rd("train_pos", 1), rd("train_neg", 0)]).drop_duplicates("seq")
    te = pd.concat([rd("test_pos", 1), rd("test_neg", 0)]).drop_duplicates("seq")
    te = te[~te.seq.isin(set(tr.seq))]
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def _kmers(s, k=3):
    return {s[i:i + k] for i in range(len(s) - k + 1)} or {s}


def cluster(seqs, thr=0.5):
    """Union-find clustering on 3-mer Jaccard >= thr (near-duplicates and Ala-scan series share a group)."""
    ks = [_kmers(s) for s in seqs]
    p = list(range(len(seqs)))

    def f(i):
        while p[i] != i:
            p[i] = p[p[i]]; i = p[i]
        return i
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            if len(ks[i] & ks[j]) / len(ks[i] | ks[j]) >= thr:
                p[f(i)] = f(j)
    return np.array([f(i) for i in range(len(seqs))])


def random_split(df, seed, test_frac=0.2, label="y"):
    """Naive stratified random split (used only for the leakage ablation)."""
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(df, test_size=test_frac, stratify=df[label], random_state=seed)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def split(df, seed, test_frac=0.2, thr=0.5, tries=400, label="y"):
    """Cluster-aware split: whole clusters go to train or test; of many random
    assignments keep the one whose label ratio and length distribution match best."""
    g = cluster(df["seq"].tolist(), thr)
    ids = np.unique(g)
    size = pd.Series(g).value_counts()
    L = df["seq"].str.len().values
    y = df[label].values if label in df else None
    rng = np.random.default_rng(seed)
    best = (9, None)
    for _ in range(tries):
        te = set(rng.permutation(ids)[: max(1, int(len(ids) * test_frac))])
        m = np.array([x in te for x in g])
        if not 0.5 * test_frac < m.mean() < 1.5 * test_frac or m.all() or not m.any():
            continue
        sc = ks_2samp(L[m], L[~m]).statistic
        if y is not None:
            sc += abs(y[m].mean() - y[~m].mean()) * 2
        sc += abs(m.mean() - test_frac)
        if sc < best[0]:
            best = (sc, m)
    m = best[1]
    return df[~m].reset_index(drop=True), df[m].reset_index(drop=True)


def split_report(tr, te, label="y"):
    r = {"n_train": len(tr), "n_test": len(te),
         "len_ks_stat": float(ks_2samp(tr.seq.str.len(), te.seq.str.len()).statistic),
         "len_ks_p": float(ks_2samp(tr.seq.str.len(), te.seq.str.len()).pvalue),
         "mean_len_train": float(tr.seq.str.len().mean()), "mean_len_test": float(te.seq.str.len().mean())}
    if label in tr:
        r.update(pos_frac_train=float(tr[label].mean()), pos_frac_test=float(te[label].mean()))
    r["exact_overlap"] = len(set(tr.seq) & set(te.seq))
    return r


def build_all(cfg, out="data/processed"):
    """Cleaned tables + overlap report between tasks and the generator corpus."""
    import os; os.makedirs(out, exist_ok=True)
    corp, a, n = generator_corpus(cfg), anti_hcv(cfg), ns3(cfg)
    h = hcv_specific(cfg); ttr, tte = toxicity(cfg)
    corp.to_frame("seq").to_csv(f"{out}/avpdb_corpus.csv", index=False)
    a.to_csv(f"{out}/anti_hcv.csv", index=False); n.to_csv(f"{out}/ns3.csv", index=False)
    rep = {"corpus": len(corp), "anti_hcv": len(a), "anti_hcv_pos": int(a.y.sum()),
           "ns3": len(n), "ns3_pos": int(n.y.sum()),
           "hcv_specific": len(h), "hcv_specific_pos": int(h.y.sum()),
           "tox_train": len(ttr), "tox_test": len(tte), "tox_test_pos": int(tte.y.sum()),
           "overlap_anti_ns3": len(set(a.seq) & set(n.seq)),
           "overlap_anti_pos_corpus": len(set(a[a.y == 1].seq) & set(corp)),
           "overlap_anti_neg_corpus": len(set(a[a.y == 0].seq) & set(corp)),
           "overlap_ns3_corpus": len(set(n.seq) & set(corp))}
    json.dump(rep, open(f"{out}/data_report.json", "w"), indent=1)
    return rep
