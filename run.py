"""One entry point.  python run.py <command> [--seed N] [--tag NAME] [options]
commands: data | classify | vae | generate | all | seeds-clf | seeds-vae | sweep
"""
import argparse, copy, itertools, json, os, sys, time
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import data as D, classify as C, features as F


def load_cfg(a):
    cfg = yaml.safe_load(open(a.config))
    for k in ["arch", "hidden", "latent", "dropout", "beta", "emb", "epochs", "word_dropout", "weight_decay", "pretrained", "ft_lr", "patience"]:
        if getattr(a, k, None) is not None: cfg["vae"][k] = getattr(a, k)
    if getattr(a, "cond", None) is not None: cfg["vae"]["cond"] = a.cond == "yes"
    return cfg


def vae_train_eval(cfg, seed, outdir, judges=None, n=None, quiet=True):
    import torch
    from src import vae
    torch.set_num_threads(1 if quiet else max(1, os.cpu_count() // 2))
    m, H, sp, info = vae.train(cfg, seed, outdir)
    vae.plot_history(H, f"{outdir}/training_curves.png")
    rec = vae.evaluate_generator(m, cfg, sp, n or cfg["gen"]["n"], cfg["gen"]["temperature"], outdir, judges, seed)
    if m.cdim and judges:
        vae.controllability(m, cfg, sp, judges, outdir, seed=seed)
        g = vae.evaluate_guidance(m, judges, cfg, outdir, seed=seed, n=800 if n and n < 3000 else 1000)
        for k, d in g.items(): rec.update({f"guid|{k}|{kk}": vv for kk, vv in d.items()})
    rec.update(info); rec.update({k: cfg["vae"][k] for k in ["arch", "hidden", "latent", "dropout", "beta", "word_dropout", "weight_decay", "pretrained"] if k in cfg["vae"]}); rec["cond"] = bool(cfg["vae"].get("cond", False)); rec["seed"] = seed
    json.dump(rec, open(f"{outdir}/generator_metrics.json", "w"), indent=1)
    return m, sp, rec


def make_fns(judges):
    return dict(anti_hcv=judges["anti_hcv"], hcv_specific=judges["hcv_specific"], ns3=judges["ns3"], nontoxic=lambda s: 1 - judges["toxicity"](list(s)))


def get_judges(cfg, clf_dir):
    from src import screen
    j, tox = screen.load_judges(clf_dir, cfg["paths"]["toxin_model"])
    return j, tox


def cmd_generate(cfg, seed, outdir, clf_dir, m, sp):
    """Sample from the trained VAE, score with all three judges, filter, write candidates."""
    from src import screen, vae
    judges, tox = get_judges(cfg, clf_dir)
    ml, lo, hi = cfg["data"]["max_len"], cfg["data"]["gen_min"], cfg["data"]["gen_max"]
    vae.set_seed(seed)
    prompt = {}
    rnd = {}
    if m.cdim:  # conditional + guided: latent-space search per prompt (length grid x NS3 flag), all HCV-targeted
        grid = [(L, n3) for L in range(lo, hi + 1, 3) for n3 in (0, 1)]
        fns = make_fns(judges); obj = lambda s: fns["hcv_specific"](s) * fns["nontoxic"](s)
        seqs = []
        for L, n3 in grid:
            d, _ = vae.guided_generate(m, obj, cfg["gen"]["n"] // len(grid), ml, length=L, hcv=1, ns3=n3, rounds=5, seed=seed + L, lo=lo)
            for s_, r_ in zip(d.seq, d["round"]): prompt.setdefault(s_, (L, n3)); rnd.setdefault(s_, int(r_))
            seqs += d.seq.tolist()
        seqs = [s for s in dict.fromkeys(seqs) if lo <= len(s) <= hi]
    else:
        seqs, ended = m.sample(cfg["gen"]["n"], ml, cfg["gen"]["temperature"])
        seqs = [s for s, e in zip(seqs, ended) if e and lo <= len(s) <= hi]
        seqs = list(dict.fromkeys(seqs))
    corp = D.generator_corpus(cfg).tolist(); known = set(corp); R = [D._kmers(s) for s in corp]
    sim = [max(len(D._kmers(s) & r) / len(D._kmers(s) | r) for r in R) for s in seqs]
    df = screen.score_table(seqs, judges); df["max_sim_to_avpdb"] = sim
    df["is_known"] = [s in known for s in seqs]; df["prompt_len"] = [prompt.get(s, (None, None))[0] for s in seqs]; df["prompt_ns3"] = [prompt.get(s, (None, None))[1] for s in seqs]; df["toxic_flag"] = df.p_toxic >= 0.5; df["search_round"] = [rnd.get(s) for s in seqs]; df["objective"] = df.p_hcv_specific * (1 - df.p_toxic)
    df.to_csv(f"{outdir}/candidates_all.csv", index=False)
    short = df[(~df.is_known) & (df.max_sim_to_avpdb < 0.8) & (~df.toxic_flag)].sort_values("objective", ascending=False)
    short.to_csv(f"{outdir}/shortlist.csv", index=False)
    return df, short


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd"); p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seed", type=int); p.add_argument("--vae-seed", type=int); p.add_argument("--tag"); p.add_argument("--clf-dir")
    p.add_argument("--start", type=int, default=1); p.add_argument("--end", type=int, default=100)
    p.add_argument("--jobs", type=int, default=-1); p.add_argument("--tasks"); p.add_argument("--cond", choices=["yes", "no"]); p.add_argument("--split-mode"); p.add_argument("--grid", default="full")
    for k, t in [("arch", str), ("hidden", int), ("latent", int), ("dropout", float), ("beta", float), ("emb", int), ("epochs", int), ("word_dropout", float), ("weight_decay", float), ("pretrained", str), ("ft_lr", float), ("patience", int)]:
        p.add_argument(f"--{k.replace('_','-')}", dest=k, type=t)
    a = p.parse_args(); cfg = load_cfg(a); seed = a.seed if a.seed is not None else cfg["seed"]
    tag = a.tag or f"seed{seed}"; root = f"{cfg['paths']['results']}/{tag}"; os.makedirs(root, exist_ok=True)
    json.dump(cfg, open(f"{root}/config_used.json", "w"), indent=1)
    t0 = time.time()
    if a.cmd == "data":
        print(json.dumps(D.build_all(cfg), indent=1))
    elif a.cmd == "classify":
        print(C.run_all(cfg, seed, f"{root}/classify").round(3).to_string())
    elif a.cmd == "reg-compare":
        from joblib import Parallel, delayed
        judges, tox = get_judges(cfg, a.clf_dir); fns = make_fns(judges)
        pre = "results/pretrain/vae_pre.pt"
        combos = {"A baseline": {},
                  "B weight decay 1e-4": dict(weight_decay=1e-4),
                  "C strong dropout (0.5/0.4)": dict(dropout=0.5, word_dropout=0.4),
                  "D pretrained + fine-tune": dict(pretrained=pre, ft_lr=0.001, epochs=40),
                  "E pretrained + wd + dropout 0.4": dict(pretrained=pre, ft_lr=0.001, epochs=40, weight_decay=1e-4, dropout=0.4),
                  "F pretrained, low lr": dict(pretrained=pre, ft_lr=0.0005, epochs=40)}
        if a.grid == "flags":
            combos = {"A2 baseline, flag x3": {},
                      "D2 pretrained 40ep, flag x3": dict(pretrained=pre, ft_lr=0.001, epochs=40),
                      "G2 pretrained 80ep no early stop": dict(pretrained=pre, ft_lr=0.001, epochs=80, patience=80),
                      "H2 pretrained 80ep dropout 0.4": dict(pretrained=pre, ft_lr=0.001, epochs=80, patience=80, dropout=0.4)}
        if a.grid == "ft":
            combos = {"J2 fixed 20ep lr2e-3": dict(pretrained=pre, ft_lr=0.002, epochs=20, select_best=False),
                      "K2 fixed 12ep lr1e-3": dict(pretrained=pre, ft_lr=0.001, epochs=12, select_best=False),
                      "L2 oversample HCV x3, best-val": dict(pretrained=pre, ft_lr=0.001, epochs=40, oversample_hcv=3),
                      "M2 oversample x3, fixed 15ep": dict(pretrained=pre, ft_lr=0.001, epochs=15, oversample_hcv=3, select_best=False)}
        seeds = [8, 16, 24]; jobs = [(n, c, s) for n, c in combos.items() for s in seeds]
        out = f"sweeps/{tag}"; os.makedirs(out, exist_ok=True)
        def one(n, c, s):
            cc = copy.deepcopy(cfg); cc["vae"].update(c)
            rec = vae_train_eval(cc, s, f"{out}/{n.split()[0]}_s{s}", fns, n=2000)[2]; rec["config"] = n; return rec
        recs = Parallel(n_jobs=a.jobs if a.jobs > 0 else 6, verbose=5)(delayed(one)(*j) for j in jobs)
        df = pd.DataFrame(recs); H = {}
        for r_ in recs:
            h = pd.read_csv(f"{out}/{r_['config'].split()[0]}_s{r_['seed']}/history.csv"); r_["train_rec_final"] = float(h.tr_rec.iloc[-1]); r_["val_rec_final"] = float(h.va_rec.iloc[-1]); r_["val_rec_best"] = float(h.va_rec.min())
        df = pd.DataFrame(recs); df["gap"] = df.val_rec_final - df.train_rec_final; df.to_csv(f"{out}/reg_compare_all.csv", index=False)
        cols = ["val_rec_best", "gap", "test_recon_token_acc", "novelty", "aac_js_vs_real", "len_ks_vs_real", "anti_hcv|generated|frac_pos", "hcv_specific|generated|frac_pos"]
        s_ = df.groupby("config")[cols].mean().round(3); s_.to_csv(f"{out}/reg_compare_summary.csv"); print(s_.to_string())
    elif a.cmd == "pretrain":
        from src import vae as V
        import torch; torch.set_num_threads(max(1, os.cpu_count() // 2))
        print(V.pretrain(cfg, seed, root))
    elif a.cmd == "diagnose":
        from src import diagnostics as G
        print(G.fit_gap(cfg, seed, root + "/diagnostics").round(3).to_string())
        G.learning_curve(cfg, seed, root + "/diagnostics")
        print(G.vae_gap(f"{a.clf_dir}/../vae/history.csv", root + "/diagnostics/vae_gap.png"))
    elif a.cmd == "clf-grid":
        print(C.clf_grid(cfg, seed, f"{cfg['paths']['results']}/{tag}", a.tasks.split(",") if a.tasks else ("anti_hcv", "hcv_specific"), 6 if a.jobs == -1 else a.jobs).round(3).to_string())
    elif a.cmd == "ablation-plot":
        R = cfg["paths"]["results"]
        print(C.split_ablation_plot(f"{R}/ablation_random_split/seed_metrics.csv", f"{R}/seed_study_clf_v2/seed_metrics.csv", f"{R}/split_ablation").round(3).to_string())
    elif a.cmd == "compare-tox":
        print(C.compare_toxinpred3(cfg, f"{a.clf_dir}/metrics.csv", f"{root}", cfg["paths"]["toxin_model"]).round(3).to_string())
    elif a.cmd == "seeds-clf":
        print(C.seed_study(cfg, range(a.start, a.end + 1), f"{cfg['paths']['results']}/{tag}", a.jobs, a.tasks.split(",") if a.tasks else None, a.split_mode))
    elif a.cmd in ("vae", "generate", "all"):
        clf_dir = a.clf_dir or f"{root}/classify"
        if a.cmd == "all" or not os.path.exists(f"{clf_dir}/judge_anti_hcv.joblib"):
            D.build_all(cfg); C.run_all(cfg, seed, f"{root}/classify"); clf_dir = f"{root}/classify"
        pre = cfg["vae"].get("pretrained")
        if pre and not os.path.exists(pre):  # one-off pretraining on the general peptide corpus (about 7 min)
            from src import vae as V
            print("pretraining:", V.pretrain(cfg, 0, os.path.dirname(pre)))
        judges, tox = get_judges(cfg, clf_dir)
        fns = make_fns(judges)
        vs = a.vae_seed if a.vae_seed is not None else seed
        m, sp, rec = vae_train_eval(cfg, vs, f"{root}/vae", fns, quiet=False)
        df, short = cmd_generate(cfg, vs, f"{root}/vae", clf_dir, m, sp)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, indent=1))
        print(f"{len(df)} candidates, {len(short)} shortlisted -> {root}/vae/shortlist.csv")
    elif a.cmd == "seeds-vae":
        from joblib import Parallel, delayed
        clf_dir = a.clf_dir; judges, tox = get_judges(cfg, clf_dir)
        fns = make_fns(judges)
        out = f"{cfg['paths']['results']}/{tag}"; os.makedirs(out, exist_ok=True)
        def one(s):
            return vae_train_eval(cfg, s, f"{out}/s{s}", fns, n=2000)[2]
        recs = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(s) for s in range(a.start, a.end + 1))
        df = pd.DataFrame(recs); df.to_csv(f"{out}/vae_seed_metrics.csv", index=False)
        cols = ["best_val_loss", "test_recon_token_acc", "aac_js_vs_real", "diversity_3mer", "novelty"]
        z = ((df[cols] - df[cols].median()) / (df[cols].std() + 1e-9)).abs().sum(axis=1)
        print(df[cols].agg(["mean", "std"]).round(3)); print("median-like seed:", int(df.loc[z.idxmin(), "seed"]))
        json.dump(dict(median_seed=int(df.loc[z.idxmin(), "seed"])), open(f"{out}/chosen_seed.json", "w"))
    elif a.cmd == "sweep":
        from joblib import Parallel, delayed
        clf_dir = a.clf_dir; judges, tox = get_judges(cfg, clf_dir); fns = dict(anti_hcv=judges["anti_hcv"], hcv_specific=judges["hcv_specific"], ns3=judges["ns3"])
        grid = dict(arch=["gru", "lstm"], hidden=[64, 128, 256], latent=[16, 32], dropout=[0.1, 0.3], beta=[0.1, 0.5])
        if a.grid == "small": grid = dict(arch=["gru", "lstm"], hidden=[64, 128], latent=[16], dropout=[0.2], beta=[0.1, 0.5])
        combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
        out = f"sweeps/{tag}"; os.makedirs(out, exist_ok=True)
        def one(i, c):
            cc = copy.deepcopy(cfg); cc["vae"].update(c)
            return vae_train_eval(cc, seed, f"{out}/cfg{i:02d}", fns, n=2000)[2]
        recs = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(i, c) for i, c in enumerate(combos))
        from src import sweep_report
        print(sweep_report.report(pd.DataFrame(recs), out))
    print(f"[{a.cmd}] done in {time.time()-t0:.0f}s -> {root}")


if __name__ == "__main__":
    main()
