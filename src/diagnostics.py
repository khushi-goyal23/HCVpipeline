"""Over/under-fitting diagnostics: train vs CV vs test scores, learning curves, VAE train/val gap."""
import os, json
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from . import classify as C, data as D, features as F


def fit_gap(cfg, seed, outdir):
    """AUC on the training data, on cluster-aware CV folds, and on the locked test set, for every task and model."""
    os.makedirs(outdir, exist_ok=True); rows = []
    for t, (df, ps) in C.task_jobs(cfg, seed).items():
        res = C.run_task(t, df, seed, cfg, keep_models=True, presplit=ps)
        ytr = res["tr"].y.values
        for r in res["rows"]:
            m = r["model"]; tr_auc = roc_auc_score(ytr, res["fitted"][m].predict_proba(res["Xtr_sel"])[:, 1])
            rows.append(dict(task=t, model=m, train_auc=tr_auc, cv_auc=r["cv_auc"], test_auc=r["auc"], gap_train_test=tr_auc - r["auc"]))
    d = pd.DataFrame(rows); d.to_csv(f"{outdir}/fit_gap.csv", index=False)
    tasks = list(d.task.unique()); fig, ax = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.8), squeeze=False)
    for a, t in zip(ax[0], tasks):
        g = d[d.task == t]; x = np.arange(len(g)); w = .27
        for i, (c, col, lab) in enumerate([("train_auc", "#9AA5B1", "train"), ("cv_auc", "#4C78A8", "CV (train folds)"), ("test_auc", "#E4572E", "test")]):
            a.bar(x + (i - 1) * w, g[c], w, color=col, label=lab)
        a.set_xticks(x); a.set_xticklabels(g.model); a.set_ylim(0.4, 1.02); a.set(title=t, ylabel="ROC-AUC"); a.legend(frameon=False, fontsize=7)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{outdir}/fit_gap.png", dpi=150); plt.close()
    return d


def learning_curve(cfg, seed, outdir, fracs=(0.2, 0.4, 0.6, 0.8, 1.0), reps=3, models=("RF", "XGB", "LGBM")):
    """Test ROC-AUC as the training set grows. A curve that is still rising means more data would help (underfitting
    due to data); a large flat train-test gap means overfitting."""
    os.makedirs(outdir, exist_ok=True); rows = []; c = cfg["clf"]
    for t, (df, ps) in C.task_jobs(cfg, seed).items():
        tr, te = ps if ps else D.split(df, seed, cfg["data"]["test_frac"], cfg["data"]["cluster_jaccard"])
        Xte = F.featurize(te.seq); Xall = F.featurize(tr.seq)
        for f in fracs:
            for rep in range(reps):
                idx = np.random.default_rng(seed * 100 + rep).permutation(len(tr))[: max(20, int(len(tr) * f))]
                y = tr.y.values[idx]
                if len(set(y)) < 2: continue
                sc = StandardScaler().fit(Xall[idx]); sel = F.MIVIF(c["n_mi"], c["vif"], seed).fit(sc.transform(Xall[idx]), y)
                A, B = sel.transform(sc.transform(Xall[idx])), sel.transform(sc.transform(Xte))
                for m in models:
                    clf = C.make_clf(m, seed).fit(A, y)
                    rows.append(dict(task=t, model=m, frac=f, rep=rep, n=len(idx), train_auc=roc_auc_score(y, clf.predict_proba(A)[:, 1]),
                                     test_auc=roc_auc_score(te.y.values, clf.predict_proba(B)[:, 1])))
    d = pd.DataFrame(rows); d.to_csv(f"{outdir}/learning_curves.csv", index=False)
    tasks = list(d.task.unique()); fig, ax = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.6), squeeze=False)
    for a, t in zip(ax[0], tasks):
        for m in models:
            g = d[(d.task == t) & (d.model == m)].groupby("n")[["train_auc", "test_auc"]].agg(["mean", "std"]).fillna(0)
            col = C.PAL[m]; a.errorbar(g.index, g[("test_auc", "mean")], g[("test_auc", "std")], c=col, marker="o", ms=3, label=f"{m} test")
            a.plot(g.index, g[("train_auc", "mean")], c=col, ls="--", alpha=.6)
        a.set(title=f"{t}: learning curve", xlabel="training peptides", ylabel="ROC-AUC (solid=test, dashed=train)"); a.legend(frameon=False, fontsize=7)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{outdir}/learning_curves.png", dpi=150); plt.close()
    return d


def vae_gap(history_csv, out_png):
    """Generalisation gap of the VAE: per-sequence reconstruction loss on train vs validation."""
    H = pd.read_csv(history_csv); last = H.iloc[-1]
    fig, a = plt.subplots(figsize=(5.2, 3.6)); a.plot(H.epoch, H.tr_rec, c="#4C78A8", label="train reconstruction"); a.plot(H.epoch, H.va_rec, c="#E4572E", label="validation reconstruction")
    a.set(xlabel="epoch", ylabel="nats per peptide", title="VAE generalisation gap"); a.legend(frameon=False); a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()
    return dict(train_rec=float(H.tr_rec.min()), val_rec_best=float(H.va_rec.min()), final_train_rec=float(last.tr_rec), final_val_rec=float(last.va_rec),
                gap_final=float(last.va_rec - last.tr_rec), epochs=len(H))
