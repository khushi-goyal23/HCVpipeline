"""Judges: trained HCV classifiers + pretrained ToxinPred3 (Model 1: ExtraTrees on AAC+DPC)."""
import warnings
import numpy as np, pandas as pd, joblib
from . import features as F

warnings.filterwarnings("ignore")
AA = F.AA


class Toxin:
    """ToxinPred3 Model 1 via an isolated env (see src/tox_worker.py)."""
    def __init__(self, path, py=None):
        import os
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.path = os.path.abspath(path)
        self.py = py or os.path.join(root, ".venv_tox", "Scripts" if os.name == "nt" else "bin", "python")
        self.worker = os.path.join(root, "src", "tox_worker.py")

    def p_toxic(self, seqs):
        import subprocess, tempfile, os
        with tempfile.TemporaryDirectory() as d:
            i, o = os.path.join(d, "in.txt"), os.path.join(d, "out.txt")
            open(i, "w").write(chr(10).join(seqs))
            subprocess.run([self.py, self.worker, self.path, i, o], check=True, capture_output=True)
            return np.array([float(x) for x in open(o).read().split()])


class Judge:
    def __init__(self, path):
        d = joblib.load(path); self.sc, self.sel, self.clf = d["sc"], d["sel"], d["clf"]

    def __call__(self, seqs):
        return self.clf.predict_proba(self.sel.transform(self.sc.transform(F.featurize(list(seqs)))))[:, 1]


def load_judges(resdir, toxin_path=None):
    """Our own trained judges. toxin_path (pretrained ToxinPred3) is optional and only used for external comparison."""
    j = {t: Judge(f"{resdir}/judge_{t}.joblib") for t in ["anti_hcv", "hcv_specific", "ns3", "toxicity"]}
    return j, (Toxin(toxin_path) if toxin_path else None)


def score_table(seqs, judges, tox=None):
    seqs = list(seqs)
    df = pd.DataFrame({"seq": seqs, "length": [len(s) for s in seqs],
                       "p_anti_hcv": judges["anti_hcv"](seqs), "p_hcv_specific": judges["hcv_specific"](seqs),
                       "p_ns3_inhibitor": judges["ns3"](seqs), "p_toxic": judges["toxicity"](seqs)})
    pc = np.array([F.physchem(s) for s in seqs])
    for i, n in enumerate(F.PC_NAMES): df[n] = pc[:, i]
    return df
