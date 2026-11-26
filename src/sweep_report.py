"""Rank sweep configs and plot hyperparameter effects."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(df, out):
    df = df.copy()
    # generation-quality score: reconstruct well, match real composition/length, stay valid and novel
    df["gen_score"] = df.test_recon_token_acc - df.aac_js_vs_real - df.len_ks_vs_real
    df.loc[(df.validity < 0.9) | (df.novelty < 0.9), "gen_score"] -= 1
    df = df.sort_values("gen_score", ascending=False)
    cols = ["arch", "hidden", "latent", "dropout", "beta", "params", "params_per_token", "best_val_loss", "test_recon_token_acc",
            "validity", "novelty", "diversity_3mer", "aac_js_vs_real", "len_ks_vs_real", "gen_score"]
    df[cols].to_csv(f"{out}/sweep_results.csv", index=False)
    hp = ["hidden", "latent", "dropout", "beta"]
    fig, ax = plt.subplots(2, 4, figsize=(16, 6.5))
    for j, h in enumerate(hp):
        for arch, col in [("gru", "#4C78A8"), ("lstm", "#F58518")]:
            g = df[df.arch == arch].groupby(h)
            for i, (met, ttl) in enumerate([("test_recon_token_acc", "test reconstruction acc"), ("gen_score", "generation score")]):
                m, s = g[met].mean(), g[met].std().fillna(0)
                ax[i, j].errorbar(m.index.astype(str), m.values, s.values, marker="o", c=col, label=arch, capsize=3)
                ax[i, j].set(xlabel=h, title=ttl)
        for i in range(2): ax[i, j].spines[["top", "right"]].set_visible(False)
    ax[0, 0].legend(frameon=False); plt.tight_layout(); plt.savefig(f"{out}/hyperparameter_effects.png", dpi=150); plt.close()
    fig, a = plt.subplots(figsize=(5.5, 4))
    for arch, col in [("gru", "#4C78A8"), ("lstm", "#F58518")]:
        g = df[df.arch == arch]; a.scatter(g.params_per_token, g.gen_score, c=col, label=arch, s=25, alpha=.8)
    a.set(xlabel="trainable params / training tokens", ylabel="generation score", title="Capacity vs quality"); a.legend(frameon=False)
    a.spines[["top", "right"]].set_visible(False); plt.tight_layout(); plt.savefig(f"{out}/capacity_vs_quality.png", dpi=150); plt.close()
    return df[cols].head(8).round(3).to_string()
