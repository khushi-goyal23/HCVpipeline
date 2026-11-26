"""Screening classifiers: split -> features -> MI/VIF -> 4 models -> metrics, plots, seed study."""
import os, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score,
                             confusion_matrix, roc_curve, precision_recall_curve, balanced_accuracy_score)
from xgboost import XGBClassifier
from . import data as D, features as F

warnings.filterwarnings("ignore")
MODELS = ["LR", "SVM", "RF", "XGB"]
PAL = {"LR": "#4C78A8", "SVM": "#F58518", "RF": "#54A24B", "XGB": "#B279A2"}


def make_clf(name, seed):
    if name == "LR": return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed)
    if name == "SVM": return SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
    if name == "RF": return RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=seed)
    return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", n_jobs=1, random_state=seed)


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    ok = len(set(y)) > 1
    return dict(acc=accuracy_score(y, yh), f1=f1_score(y, yh, zero_division=0), mcc=matthews_corrcoef(y, yh),
                auc=roc_auc_score(y, p) if ok else np.nan, prauc=average_precision_score(y, p) if ok else np.nan,
                sens=tp / max(1, tp + fn), spec=tn / max(1, tn + fp), bacc=balanced_accuracy_score(y, yh))


def run_task(task, df, seed, cfg, models=MODELS, keep_models=False):
    """One seed on one task. Returns metric rows (+ probs and fitted objects if keep_models).
    Selection is fit once on the train split; CV AUC is therefore slightly optimistic, the locked test set is clean."""
    c = cfg["clf"]
    tr, te = D.split(df, seed, cfg["data"]["test_frac"], cfg["data"]["cluster_jaccard"])
    Xtr, Xte = F.featurize(tr.seq), F.featurize(te.seq)
    sc = StandardScaler().fit(Xtr)
    sel = F.MIVIF(c["n_mi"], c["vif"], seed).fit(sc.transform(Xtr), tr.y.values)
    A, B = sel.transform(sc.transform(Xtr)), sel.transform(sc.transform(Xte))
    g = D.cluster(tr.seq.tolist(), cfg["data"]["cluster_jaccard"])
    k = max(2, min(c["cv"], int(tr.y.sum()), int((1 - tr.y).sum())))
    cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
    rows, probs, fitted = [], {}, {}
    for m in models:
        clf = make_clf(m, seed)
        try:
            cvp = cross_val_predict(clf, A, tr.y.values, cv=cv, groups=g, method="predict_proba")[:, 1]
            cvauc = roc_auc_score(tr.y.values, cvp)
        except Exception:
            cvauc = np.nan
        clf.fit(A, tr.y.values)
        p = clf.predict_proba(B)[:, 1]
        probs[m] = p; fitted[m] = clf
        rows.append(dict(task=task, seed=seed, model=m, cv_auc=cvauc, n_feat=A.shape[1], **metrics(te.y.values, p)))
    out = dict(rows=rows)
    if keep_models:
        out.update(tr=tr, te=te, probs=probs, fitted=fitted, sc=sc, sel=sel, Xte_sel=B, Xtr_sel=A)
    return out


def _clean(a):
    a.spines[["top", "right"]].set_visible(False)


def plot_task(task, res, outdir):
    os.makedirs(outdir, exist_ok=True)
    te, probs = res["te"], res["probs"]; y = te.y.values
    df = pd.DataFrame(res["rows"]).set_index("model")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for m, p in probs.items():
        f, t, _ = roc_curve(y, p); ax[0].plot(f, t, c=PAL[m], label=f"{m} ({df.loc[m,'auc']:.2f})")
        pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, c=PAL[m], label=f"{m} ({df.loc[m,'prauc']:.2f})")
    ax[0].plot([0, 1], [0, 1], "--", c="#999"); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"{task}: ROC (test)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title=f"{task}: Precision-Recall (test)")
    for a in ax: a.legend(frameon=False); _clean(a)
    plt.tight_layout(); plt.savefig(f"{outdir}/roc_pr.png", dpi=150); plt.close()
    mt = ["acc", "f1", "mcc", "auc", "prauc", "sens", "spec"]
    fig, a = plt.subplots(figsize=(9, 4)); w = 0.2
    for i, m in enumerate(df.index):
        a.bar(np.arange(len(mt)) + i * w, df.loc[m, mt].values.astype(float), w, color=PAL[m], label=m)
    a.set_xticks(np.arange(len(mt)) + 1.5 * w); a.set_xticklabels(mt); a.set_ylim(min(0, df[mt].min().min()), 1)
    a.legend(frameon=False, ncol=4); a.set_title(f"{task}: test metrics"); _clean(a)
    plt.tight_layout(); plt.savefig(f"{outdir}/metrics_bar.png", dpi=150); plt.close()
    b = df["auc"].idxmax(); cm = confusion_matrix(y, (probs[b] >= .5).astype(int))
    fig, a = plt.subplots(figsize=(3.6, 3.2)); a.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha="center", va="center")
    a.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True", title=f"{task}: {b}")
    plt.tight_layout(); plt.savefig(f"{outdir}/confusion_{b}.png", dpi=150); plt.close()
    names = np.array(F.feature_names())[res["sel"].cols_]
    imp = pd.Series(res["fitted"]["RF"].feature_importances_, index=names).nlargest(15)[::-1]
    fig, a = plt.subplots(figsize=(5, 4.5)); a.barh(imp.index, imp.values, color=PAL["RF"])
    a.set_title(f"{task}: top RF features"); _clean(a)
    plt.tight_layout(); plt.savefig(f"{outdir}/feature_importance.png", dpi=150); plt.close()
    from sklearn.decomposition import PCA
    X = np.vstack([res["Xtr_sel"], res["Xte_sel"]]); yy = np.r_[res["tr"].y.values, y]
    Z = PCA(2, random_state=0).fit_transform(X)
    fig, a = plt.subplots(figsize=(4.5, 4))
    for k, col in [(0, "#9AA5B1"), (1, "#E4572E")]: a.scatter(*Z[yy == k].T, s=8, c=col, alpha=.7, label=f"class {k}")
    a.legend(frameon=False); a.set_title(f"{task}: PCA of selected features"); _clean(a)
    plt.tight_layout(); plt.savefig(f"{outdir}/pca.png", dpi=150); plt.close()


def run_all(cfg, seed, outdir):
    """Single-seed full report for both supervised tasks + validation sanity check + fitted judges."""
    os.makedirs(outdir, exist_ok=True)
    tasks = {"anti_hcv": D.anti_hcv(cfg), "ns3": D.ns3(cfg)}
    allrows, rep = [], {}
    for t, df in tasks.items():
        res = run_task(t, df, seed, cfg, keep_models=True)
        allrows += res["rows"]
        plot_task(t, res, f"{outdir}/{t}")
        rep[t] = D.split_report(res["tr"], res["te"])
        r = pd.DataFrame(res["rows"]); bm = r.loc[r["cv_auc"].fillna(0).idxmax(), "model"]
        if t == "anti_hcv":
            v = D.anti_hcv_validation(cfg)
            Xv = res["sel"].transform(res["sc"].transform(F.featurize(v.seq)))
            pv = res["fitted"][bm].predict_proba(Xv)[:, 1]
            rep[t]["validation"] = dict(model=bm, n=len(v), n_pos=int(v.y.sum()),
                                        **{k: float(x) for k, x in metrics(v.y.values, pv).items()})
        allx = pd.concat([res["tr"], res["te"]]); X = F.featurize(allx.seq)
        sc = StandardScaler().fit(X); sel = F.MIVIF(cfg["clf"]["n_mi"], cfg["clf"]["vif"], seed).fit(sc.transform(X), allx.y.values)
        clf = make_clf(bm, seed).fit(sel.transform(sc.transform(X)), allx.y.values)
        joblib.dump(dict(sc=sc, sel=sel, clf=clf, model=bm), f"{outdir}/judge_{t}.joblib")
        rep[t]["judge_model"] = bm
    pd.DataFrame(allrows).to_csv(f"{outdir}/metrics.csv", index=False)
    json.dump(rep, open(f"{outdir}/split_and_validation.json", "w"), indent=1)
    return pd.DataFrame(allrows)


def _one(seed, cfg):
    tasks = {"anti_hcv": D.anti_hcv(cfg), "ns3": D.ns3(cfg)}
    return [r for t, df in tasks.items() for r in run_task(t, df, seed, cfg)["rows"]]


def seed_study(cfg, seeds, outdir, n_jobs=-1):
    """Repeat the whole classifier experiment over many seeds; pick the median-like seed (not the max)."""
    os.makedirs(outdir, exist_ok=True)
    rows = joblib.Parallel(n_jobs=n_jobs, verbose=5)(joblib.delayed(_one)(s, cfg) for s in seeds)
    df = pd.DataFrame([r for rr in rows for r in rr]); df.to_csv(f"{outdir}/seed_metrics.csv", index=False)
    mt = ["acc", "f1", "auc"]
    df.groupby(["task", "model"])[mt + ["mcc"]].agg(["mean", "std"]).to_csv(f"{outdir}/seed_summary.csv")
    pick = {}
    for t, g in df.groupby("task"):
        bm = g.groupby("model")["auc"].mean().idxmax(); gg = g[g.model == bm].set_index("seed")[mt]
        z = ((gg - gg.median()) / (gg.std() + 1e-9)).abs().sum(axis=1)
        pick[t] = dict(model=bm, median_seed=int(z.idxmin()), best_seed_by_auc=int(gg.auc.idxmax()),
                       mean_auc=float(gg.auc.mean()), sd_auc=float(gg.auc.std()))
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
        for a, m in zip(ax, mt):
            bp = a.boxplot([g[g.model == k][m].values for k in MODELS], labels=MODELS, patch_artist=True)
            for patch, k in zip(bp["boxes"], MODELS): patch.set_facecolor(PAL[k]); patch.set_alpha(.7)
            a.set_title(f"{t}: {m} over {g.seed.nunique()} seeds"); _clean(a)
        plt.tight_layout(); plt.savefig(f"{outdir}/seed_boxplots_{t}.png", dpi=150); plt.close()
        fig, a = plt.subplots(figsize=(8, 3.5)); a.plot(gg.index, gg.auc, "o-", ms=3, c=PAL[bm])
        a.axhline(gg.auc.median(), ls="--", c="#999"); a.axvline(pick[t]["median_seed"], c="#E4572E", label=f"chosen seed {pick[t]['median_seed']}")
        a.set(xlabel="seed", ylabel="test ROC-AUC", title=f"{t}/{bm}: AUC per seed"); a.legend(frameon=False); _clean(a)
        plt.tight_layout(); plt.savefig(f"{outdir}/seed_auc_{t}.png", dpi=150); plt.close()
    json.dump(pick, open(f"{outdir}/chosen_seed.json", "w"), indent=1)
    return pick
