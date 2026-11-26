"""Sequence features (AAC, DPC, CKSAAP, physicochemical) + MI->VIF selection."""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.base import BaseEstimator, TransformerMixin

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
MW = dict(A=89.1, R=174.2, N=132.1, D=133.1, C=121.2, Q=146.2, E=147.1, G=75.1, H=155.2, I=131.2, L=131.2, K=146.2, M=149.2, F=165.2, P=115.1, S=105.1, T=119.1, W=204.2, Y=181.2, V=117.1)


def aac(s):
    v = np.zeros(20)
    for c in s: v[IDX[c]] += 1
    return v / len(s)


def cksaap(s, k):
    """Composition of residue pairs separated by k residues (k=0 is DPC)."""
    v = np.zeros(400)
    for i in range(len(s) - k - 1):
        v[IDX[s[i]] * 20 + IDX[s[i + k + 1]]] += 1
    return v / max(1, len(s) - k - 1)


def physchem(s):
    n = len(s); a = aac(s)
    pos = s.count("K") + s.count("R") + 0.1 * s.count("H"); neg = s.count("D") + s.count("E")
    hyd = np.array([KD[c] for c in s])
    h = hyd.mean()
    # hydrophobic moment at 100 degrees (helix)
    ang = np.arange(n) * np.deg2rad(100)
    mom = np.hypot((hyd * np.cos(ang)).sum(), (hyd * np.sin(ang)).sum()) / n
    aliph = 100 * (a[IDX["A"]] + 2.9 * a[IDX["V"]] + 3.9 * (a[IDX["I"]] + a[IDX["L"]]))
    return np.array([n, sum(MW[c] for c in s), pos - neg, pos / n, neg / n, h, mom, aliph,
                     a[[IDX[c] for c in "FWY"]].sum(), a[[IDX[c] for c in "AVILMFWC"]].sum(),
                     a[[IDX[c] for c in "STNQ"]].sum(), a[IDX["G"]] + a[IDX["P"]], hyd.max(), hyd.min()])


PC_NAMES = ["len", "mw", "net_charge", "frac_pos", "frac_neg", "gravy", "hyd_moment", "aliphatic",
            "aromatic", "hydrophobic", "polar", "gly_pro", "hyd_max", "hyd_min"]


def featurize(seqs, gaps=(0, 1, 2)):
    rows = [np.concatenate([aac(s), *[cksaap(s, k) for k in gaps], physchem(s)]) for s in seqs]
    return np.array(rows)


def feature_names(gaps=(0, 1, 2)):
    pairs = [a + b for a in AA for b in AA]
    return list(AA) + [f"gap{k}_{p}" for k in gaps for p in pairs] + PC_NAMES


def vif_prune(X, thr=10.0, max_iter=400):
    """Iteratively drop the column with highest VIF (diag of inverse correlation matrix)."""
    keep = list(range(X.shape[1]))
    C = np.corrcoef(X, rowvar=False)
    for _ in range(max_iter):
        if len(keep) < 3: break
        sub = C[np.ix_(keep, keep)] + 1e-6 * np.eye(len(keep))
        v = np.diag(np.linalg.pinv(sub))
        j = int(np.argmax(v))
        if v[j] <= thr: break
        keep.pop(j)
    return keep


class MIVIF(BaseEstimator, TransformerMixin):
    """Fit on train only: drop constants, keep top-n mutual information, then prune by VIF."""
    def __init__(self, n_mi=150, vif=10.0, seed=0):
        self.n_mi, self.vif, self.seed = n_mi, vif, seed

    def fit(self, X, y):
        var = np.where(X.std(0) > 1e-9)[0]
        mi = mutual_info_classif(X[:, var], y, random_state=self.seed)
        top = var[np.argsort(-mi)[: self.n_mi]]
        keep = vif_prune(X[:, top], self.vif)
        self.cols_ = top[keep]
        return self

    def transform(self, X):
        return X[:, self.cols_]
