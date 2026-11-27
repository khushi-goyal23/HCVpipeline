"""Screening classifiers: split -> features -> MI/VIF -> 4 models -> metrics, plots, seed study."""
import os, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score,
                             confusion_matrix, roc_curve, precision_recall_curve, balanced_accuracy_score)
from xgboost import XGBClassifier
from . import data as D, features as F

warnings.filterwarnings("ignore")
MODELS = ["LR", "SVM", "RF", "XGB", "LGBM"]
PAL = {"LR": "#4C78A8", "SVM": "#F58518", "RF": "#54A24B", "XGB": "#B279A2", "LGBM": "#8C6D31"}
BIG = 3000  # above this many training sequences: no clustering (O(n^2)), plain stratified CV


def make_clf(name, seed):
    if name == "LR": return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed)
    if name == "SVM": return SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
    if name == "RF": return RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=seed)
    if name == "LGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              class_weight="balanced", n_jobs=1, random_state=seed, verbose=-1)
    return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", n_jobs=1, random_state=seed)


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    ok = len(set(y)) > 1
    return dict(acc=accuracy_score(y, yh), f1=f1_score(y, yh, zero_division=0), mcc=matthews_corrcoef(y, yh),
                auc=roc_auc_score(y, p) if ok else np.nan, prauc=average_precision_score(y, p) if ok else np.nan,
                sens=tp / max(1, tp + fn), spec=tn / max(1, tn + fp), bacc=balanced_accuracy_score(y, yh))


def run_task(task, df, seed, cfg, models=MODELS, keep_models=False, presplit=None, mode=None):
    """One seed on one task. Returns metric rows (+ probs and fitted objects if keep_models).
    Selection is fit once on the train split; CV AUC is therefore slightly optimistic, the locked test set is clean."""
    c = cfg["clf"]
    mode = mode or cfg["data"].get("split_mode", "cluster")
    if presplit is not None: tr, te = presplit
    elif mode == "random": tr, te = D.random_split(df, seed, cfg["data"]["test_frac"])
    else: tr, te = D.split(df, seed, cfg["data"]["test_frac"], cfg["data"]["cluster_jaccard"])
    Xtr, Xte = F.featurize(tr.seq), F.featurize(te.seq)
    sc = StandardScaler().fit(Xtr)
    sel = F.MIVIF(c["n_mi"], c["vif"], seed).fit(sc.transform(Xtr), tr.y.values)
    A, B = sel.transform(sc.transform(Xtr)), sel.transform(sc.transform(Xte))
    k = max(2, min(c["cv"], int(tr.y.sum()), int((1 - tr.y).sum())))
    if len(tr) > BIG or mode == "random":
        g, cv = None, StratifiedKFold(k, shuffle=True, random_state=seed)
    else:
        g, cv = D.cluster(tr.seq.tolist(), cfg["data"]["cluster_jaccard"]), StratifiedGroupKFold(k, shuffle=True, random_state=seed)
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
        rows.append(dict(task=task, seed=seed, model=m, split=mode, cv_auc=cvauc, n_feat=A.shape[1], **metrics(te.y.values, p)))
    out = dict(rows=rows)
    if keep_models:
        out.update(tr=tr, te=te, probs=probs, fitted=fitted, sc=sc, sel=sel, Xte_sel=B, Xtr_sel=A)
    return out


def task_jobs(cfg, seed, names=None):
    """{task: (df, presplit)}. Toxicity uses the published independent test set and a seed-dependent 80% train subsample."""
    out = {"anti_hcv": (D.anti_hcv(cfg), None), "hcv_specific": (D.hcv_specific(cfg), None), "ns3": (D.ns3(cfg), None)}
    ttr, tte = D.toxicity(cfg)
    out["toxicity"] = (ttr, (ttr.sample(frac=0.8, random_state=seed).reset_index(drop=True), tte))
    return {k: v for k, v in out.items() if not names or k in names}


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
    from sklearn.manifold import TSNE
    idx = np.random.default_rng(0).permutation(len(X))[:1500]
    Z = TSNE(2, perplexity=30, random_state=0, init="pca").fit_transform(X[idx]); yy2 = yy[idx]
    fig, a = plt.subplots(figsize=(4.5, 4))
    for k, col in [(0, "#9AA5B1"), (1, "#E4572E")]: a.scatter(*Z[yy2 == k].T, s=8, c=col, alpha=.7, label=f"class {k}")
    a.legend(frameon=False); a.set_title(f"{task}: t-SNE of selected features"); _clean(a)
    plt.tight_layout(); plt.savefig(f"{outdir}/tsne.png", dpi=150); plt.close()


def run_all(cfg, seed, outdir):
    """Single-seed full report for both supervised tasks + validation sanity check + fitted judges."""
    os.makedirs(outdir, exist_ok=True)
    allrows, rep = [], {}
    for t, (df, ps) in task_jobs(cfg, seed).items():
        res = run_task(t, df, seed, cfg, keep_models=True, presplit=ps)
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


def _one(seed, cfg, names=None, mode=None):
    return [r for t, (df, ps) in task_jobs(cfg, seed, names).items() for r in run_task(t, df, seed, cfg, presplit=ps, mode=mode)["rows"]]


def seed_study(cfg, seeds, outdir, n_jobs=-1, names=None, mode=None):
    """Repeat the whole classifier experiment over many seeds; pick the median-like seed (not the max)."""
    os.makedirs(outdir, exist_ok=True)
    rows = joblib.Parallel(n_jobs=n_jobs, verbose=5)(joblib.delayed(_one)(s, cfg, names, mode) for s in seeds)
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


GRIDS = {
    "LR": {"C": [0.01, 0.1, 1, 10]},
    "SVM": {"C": [0.5, 1, 5, 10], "gamma": ["scale", 0.01]},
    "RF": {"n_estimators": [200, 500], "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.3]},
    "XGB": {"max_depth": [2, 3, 5], "learning_rate": [0.05, 0.1], "n_estimators": [100, 300]},
    "LGBM": {"num_leaves": [4, 8, 16], "learning_rate": [0.05, 0.1], "n_estimators": [100, 300]},
}


def clf_grid(cfg, seed, outdir, names=("anti_hcv", "hcv_specific"), n_jobs=6):
    """Tune each model on cluster-aware CV of the TRAIN split only; report test metrics for default vs tuned."""
    from sklearn.model_selection import GridSearchCV
    os.makedirs(outdir, exist_ok=True); rows, best = [], {}
    for t, (df, ps) in task_jobs(cfg, seed, list(names)).items():
        tr, te = ps if ps else D.split(df, seed, cfg["data"]["test_frac"], cfg["data"]["cluster_jaccard"])
        Xtr, Xte = F.featurize(tr.seq), F.featurize(te.seq); sc = StandardScaler().fit(Xtr)
        sel = F.MIVIF(cfg["clf"]["n_mi"], cfg["clf"]["vif"], seed).fit(sc.transform(Xtr), tr.y.values)
        A, B = sel.transform(sc.transform(Xtr)), sel.transform(sc.transform(Xte))
        g = D.cluster(tr.seq.tolist(), cfg["data"]["cluster_jaccard"])
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for m in MODELS:
            base = make_clf(m, seed); base.fit(A, tr.y.values)
            d_auc = roc_auc_score(te.y.values, base.predict_proba(B)[:, 1])
            gs = GridSearchCV(make_clf(m, seed), GRIDS[m], scoring="roc_auc", cv=cv, n_jobs=n_jobs, refit=True).fit(A, tr.y.values, groups=g)
            t_auc = roc_auc_score(te.y.values, gs.predict_proba(B)[:, 1])
            r = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]; r["task"], r["model"] = t, m
            r.to_csv(f"{outdir}/grid_{t}_{m}.csv", index=False)
            best[f"{t}/{m}"] = dict(params=gs.best_params_, cv_auc=float(gs.best_score_), cv_auc_worst=float(r.mean_test_score.min()))
            rows.append(dict(task=t, model=m, test_auc_default=d_auc, test_auc_tuned=t_auc, cv_auc_best=gs.best_score_,
                             cv_auc_worst=r.mean_test_score.min(), n_configs=len(r)))
    df = pd.DataFrame(rows); df.to_csv(f"{outdir}/tuning_summary.csv", index=False)
    json.dump(best, open(f"{outdir}/best_params.json", "w"), indent=1, default=str)
    tasks = df.task.unique(); fig, ax = plt.subplots(1, len(tasks), figsize=(5.5 * len(tasks), 3.8), squeeze=False)
    for a, t in zip(ax[0], tasks):
        d = df[df.task == t]; x = np.arange(len(d)); w = .38
        a.bar(x - w / 2, d.test_auc_default, w, color="#9AA5B1", label="default"); a.bar(x + w / 2, d.test_auc_tuned, w, color="#E4572E", label="tuned (CV on train)")
        a.set_xticks(x); a.set_xticklabels(d.model); a.set_ylim(0.5, 1); a.set(title=f"{t}: test ROC-AUC", ylabel="ROC-AUC"); a.legend(frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{outdir}/tuning_effect.png", dpi=150); plt.close()
    return df


def compare_toxinpred3(cfg, our_metrics_csv, outdir, tox_path):
    """External check: pretrained ToxinPred3 vs our toxicity model on the same published independent test set."""
    from . import screen
    os.makedirs(outdir, exist_ok=True)
    _, te = D.toxicity(cfg)
    p = screen.Toxin(tox_path).p_toxic(te.seq.tolist())
    ext = dict(model="ToxinPred3 (pretrained)", **metrics(te.y.values, p))
    ours = pd.read_csv(our_metrics_csv); ours = ours[ours.task == "toxicity"]
    rows = [ext] + [dict(model=f"ours: {r.model}", **{k: r[k] for k in ["acc", "f1", "mcc", "auc", "prauc", "sens", "spec", "bacc"]}) for _, r in ours.iterrows()]
    df = pd.DataFrame(rows); df.to_csv(f"{outdir}/toxicity_comparison.csv", index=False); return df


def split_ablation_plot(random_csv, cluster_csv, out):
    """Naive random split vs cluster-aware split: how much does leakage inflate test ROC-AUC? (mean +/- sd over seeds)"""
    r, c = pd.read_csv(random_csv), pd.read_csv(cluster_csv)
    r["split"], c["split"] = "random", "cluster-aware"
    d = pd.concat([r, c]); d = d[d.task.isin(r.task.unique())]
    s = d.groupby(["task", "model", "split"])["auc"].agg(["mean", "std"]).reset_index(); s.to_csv(out + "_summary.csv", index=False)
    tasks = list(s.task.unique()); fig, ax = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.8), squeeze=False)
    for a, t in zip(ax[0], tasks):
        g = s[s.task == t]; ms = [m for m in MODELS if m in set(g.model)]; x = np.arange(len(ms)); w = .38
        for i, (sp, col) in enumerate([("random", "#9AA5B1"), ("cluster-aware", "#E4572E")]):
            q = g[g.split == sp].set_index("model").loc[ms]; a.bar(x + (i - .5) * w, q["mean"], w, yerr=q["std"], color=col, label=sp, capsize=2)
        a.axhline(0.5, ls="--", c="#666", lw=.8); a.set_xticks(x); a.set_xticklabels(ms); a.set_ylim(0.3, 1); a.set(title=t, ylabel="test ROC-AUC"); a.legend(frameon=False, fontsize=8)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(out + ".png", dpi=150); plt.close()
    return s
