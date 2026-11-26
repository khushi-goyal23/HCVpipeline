"""Runs inside .venv_tox (scikit-learn 1.2.2) because the ToxinPred3 pickle predates sklearn 1.3.
usage: python tox_worker.py model.pkl in.txt out.txt   (one sequence per line -> one P(toxic) per line)"""
import sys, pickle, warnings
import numpy as np
warnings.filterwarnings("ignore")
AA = "ACDEFGHIKLMNPQRSTVWY"; IDX = {a: i for i, a in enumerate(AA)}


def feats(s):
    a = np.zeros(20); d = np.zeros(400)
    for c in s: a[IDX[c]] += 1
    for i in range(len(s) - 1): d[IDX[s[i]] * 20 + IDX[s[i + 1]]] += 1
    return np.r_[a / len(s) * 100, d / max(1, len(s) - 1) * 100]


model = pickle.load(open(sys.argv[1], "rb"))
seqs = [l.strip() for l in open(sys.argv[2]) if l.strip()]
p = model.predict_proba(np.array([feats(s) for s in seqs]))[:, 1]
open(sys.argv[3], "w").write("\n".join(f"{x:.6f}" for x in p))
