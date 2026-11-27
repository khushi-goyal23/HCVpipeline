"""One entry point.  python run.py <command> [--seed N] [--tag NAME] [options]
commands: data | classify | vae | generate | all | seeds-clf | seeds-vae | sweep
"""
import argparse, copy, itertools, json, os, sys, time
import numpy as np, pandas as pd, yaml
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import data as D, classify as C, features as F


def load_cfg(a):
    cfg = yaml.safe_load(open(a.config))
    for k in ["arch", "hidden", "latent", "dropout", "beta", "emb", "epochs", "word_dropout"]:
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
    if m.cdim and judges: vae.controllability(m, cfg, sp, judges, outdir, seed=seed)
    rec.update(info); rec.update({k: cfg["vae"][k] for k in ["arch", "hidden", "latent", "dropout", "beta", "word_dropout"]}); rec["cond"] = bool(cfg["vae"].get("cond", False)); rec["seed"] = seed
    json.dump(rec, open(f"{outdir}/generator_metrics.json", "w"), indent=1)
    return m, sp, rec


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
    if m.cdim:  # conditional: sample under a grid of prompts (length x NS3 flag), all HCV-targeted
        grid = [(L, n3) for L in range(lo, hi + 1, 3) for n3 in (0, 1)]
        seqs = []
        for L, n3 in grid:
            g = vae.sample_conditioned(m, cfg["gen"]["n"] // len(grid), ml, length=L, hcv=1, ns3=n3, temp=cfg["gen"]["temperature"], lo=lo)
            for x in g: prompt.setdefault(x, (L, n3))
            seqs += g
        seqs = [s for s in dict.fromkeys(seqs) if lo <= len(s) <= hi]
    else:
        seqs, ended = m.sample(cfg["gen"]["n"], ml, cfg["gen"]["temperature"])
        seqs = [s for s, e in zip(seqs, ended) if e and lo <= len(s) <= hi]
        seqs = list(dict.fromkeys(seqs))
    corp = D.generator_corpus(cfg).tolist(); known = set(corp); R = [D._kmers(s) for s in corp]
    sim = [max(len(D._kmers(s) & r) / len(D._kmers(s) | r) for r in R) for s in seqs]
    df = screen.score_table(seqs, judges); df["max_sim_to_avpdb"] = sim
    df["is_known"] = [s in known for s in seqs]; df["prompt_len"] = [prompt.get(s, (None, None))[0] for s in seqs]; df["prompt_ns3"] = [prompt.get(s, (None, None))[1] for s in seqs]; df["toxic_flag"] = df.p_toxic >= 0.5
    df.to_csv(f"{outdir}/candidates_all.csv", index=False)
    short = df[(~df.is_known) & (df.max_sim_to_avpdb < 0.8) & (~df.toxic_flag)].sort_values("p_anti_hcv", ascending=False)
    short.to_csv(f"{outdir}/shortlist.csv", index=False)
    return df, short


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd"); p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seed", type=int); p.add_argument("--vae-seed", type=int); p.add_argument("--tag"); p.add_argument("--clf-dir")
    p.add_argument("--start", type=int, default=1); p.add_argument("--end", type=int, default=100)
    p.add_argument("--jobs", type=int, default=-1); p.add_argument("--tasks"); p.add_argument("--cond", choices=["yes", "no"]); p.add_argument("--split-mode"); p.add_argument("--grid", default="full")
    for k, t in [("arch", str), ("hidden", int), ("latent", int), ("dropout", float), ("beta", float), ("emb", int), ("epochs", int), ("word_dropout", float)]:
        p.add_argument(f"--{k.replace('_','-')}", dest=k, type=t)
    a = p.parse_args(); cfg = load_cfg(a); seed = a.seed if a.seed is not None else cfg["seed"]
    tag = a.tag or f"seed{seed}"; root = f"{cfg['paths']['results']}/{tag}"; os.makedirs(root, exist_ok=True)
    json.dump(cfg, open(f"{root}/config_used.json", "w"), indent=1)
    t0 = time.time()
    if a.cmd == "data":
        print(json.dumps(D.build_all(cfg), indent=1))
    elif a.cmd == "classify":
        print(C.run_all(cfg, seed, f"{root}/classify").round(3).to_string())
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
        judges, tox = get_judges(cfg, clf_dir)
        fns = dict(anti_hcv=judges["anti_hcv"], hcv_specific=judges["hcv_specific"], ns3=judges["ns3"], nontoxic=lambda s: 1 - judges["toxicity"](list(s)))
        vs = a.vae_seed if a.vae_seed is not None else seed
        m, sp, rec = vae_train_eval(cfg, vs, f"{root}/vae", fns, quiet=False)
        df, short = cmd_generate(cfg, vs, f"{root}/vae", clf_dir, m, sp)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, indent=1))
        print(f"{len(df)} candidates, {len(short)} shortlisted -> {root}/vae/shortlist.csv")
    elif a.cmd == "seeds-vae":
        from joblib import Parallel, delayed
        clf_dir = a.clf_dir; judges, tox = get_judges(cfg, clf_dir)
        fns = dict(anti_hcv=judges["anti_hcv"], hcv_specific=judges["hcv_specific"], ns3=judges["ns3"])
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
