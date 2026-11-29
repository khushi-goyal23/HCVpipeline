"""Draws the two paper diagrams (pipeline overview, conditional VAE architecture). python docs/make_diagrams.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, ACC, MUTE, SOFT, BLUE = "#1F2933", "#E4572E", "#9AA5B1", "#F2EFEA", "#4C78A8"


def box(ax, x, y, w, h, text, fc=SOFT, ec=MUTE, fs=9, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p, q, color=INK, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color, connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def pipeline(path):
    fig, ax = plt.subplots(figsize=(13, 6.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
    ax.text(0.1, 5.95, "A. Screening branch (four classifiers)", fontsize=11, fontweight="bold", color=BLUE)
    ax.text(0.1, 2.75, "B. Generation branch (conditional VAE)", fontsize=11, fontweight="bold", color=ACC)
    # row A
    box(ax, 0.1, 4.45, 2.2, 1.1, "Labelled data\nPred-AHCP (652)\nAVPdb HCV vs other (1,768)\nAVPdb NS3/4A (147)\nToxinPred3 (11,036)", fs=8)
    box(ax, 2.9, 4.45, 2.1, 1.1, "Cluster-aware split\n3-mer Jaccard >= 0.5\nmatched label and\nlength distributions", fs=8.5)
    box(ax, 5.6, 4.45, 2.1, 1.1, "Features (1,234)\nAAC, CKSAAP,\nphysicochemical\nMI -> VIF selection", fs=8.5)
    box(ax, 8.3, 4.45, 2.2, 1.1, "5 classifiers\nLR, SVM, RF,\nXGBoost, LightGBM\n100 seeds, tuning", fs=8.5)
    box(ax, 11.0, 4.45, 1.9, 1.1, "Judges\nanti-HCV\nHCV-specific\nNS3/4A, toxicity", fc="#FBE3DA", ec=ACC, fs=8.5, bold=True)
    for a, b in [(2.3, 2.9), (5.0, 5.6), (7.7, 8.3), (10.5, 11.0)]: arrow(ax, (a, 5.0), (b, 5.0))
    # row B
    box(ax, 0.1, 1.35, 2.2, 1.1, "Pretraining corpus\n10,420 general peptides\n(similar-to-AVPdb\nremoved)", fs=8)
    box(ax, 2.9, 1.35, 2.1, 1.1, "Fine-tune on AVPdb\n1,511 train peptides\nflags: HCV, NS3\nearly stopping", fs=8)
    box(ax, 5.6, 1.35, 2.1, 1.1, "Conditional\nGRU-VAE\n122k parameters", fc="#FBE3DA", ec=ACC, fs=9, bold=True)
    box(ax, 8.3, 1.35, 2.2, 1.1, "Guided sampling\nprompt: target, length,\ncharge, hydrophobicity;\nlatent search on judges", fs=8)
    box(ax, 11.0, 1.35, 1.9, 1.1, "Filter and rank\nnovel, non-toxic,\nscores kept\nseparate", fs=8.5)
    for a, b in [(2.3, 2.9), (5.0, 5.6), (7.7, 8.3), (10.5, 11.0)]: arrow(ax, (a, 1.9), (b, 1.9))
    arrow(ax, (11.95, 4.45), (11.95, 2.45), color=ACC)  # judges -> filter
    ax.text(12.05, 3.45, "scores", fontsize=8, color=ACC)
    box(ax, 5.6, 0.1, 5.0, 0.65, "Dashboard (Streamlit): generate by prompt, paste a sequence, model report", fc="white", fs=8.5)
    arrow(ax, (11.95, 1.35), (10.6, 0.5));
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def vae(path):
    fig, ax = plt.subplots(figsize=(13, 5.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 5.2); ax.axis("off")
    # encoder
    box(ax, 0.1, 2.2, 1.5, 1.0, "Peptide\nM K L V ...", fs=9)
    box(ax, 1.9, 2.2, 1.5, 1.0, "Embedding\n(16)", fs=9)
    box(ax, 3.7, 2.2, 1.6, 1.0, "GRU encoder\n(128 units)", fc="#E4EEF7", ec=BLUE, fs=9, bold=True)
    box(ax, 5.6, 3.35, 1.5, 0.8, "mean  mu", fs=9); box(ax, 5.6, 1.25, 1.5, 0.8, "log-variance", fs=9)
    box(ax, 7.4, 2.2, 1.3, 1.0, "latent z\n(16-d)\nz = mu + eps*sigma", fs=8, fc="#FBE3DA", ec=ACC, bold=True)
    box(ax, 9.0, 2.2, 1.3, 1.0, "linear\ninitial state", fs=9)
    box(ax, 10.6, 2.2, 1.2, 1.0, "GRU decoder\n(128 units)", fc="#E4EEF7", ec=BLUE, fs=8.5, bold=True)
    box(ax, 12.0, 2.2, 0.95, 1.0, "softmax\n(23 tokens)", fs=8)
    for p, q in [((1.6, 2.7), (1.9, 2.7)), ((3.4, 2.7), (3.7, 2.7)), ((5.3, 2.9), (5.6, 3.7)), ((5.3, 2.5), (5.6, 1.65)),
                 ((7.1, 3.75), (7.55, 3.2)), ((7.1, 1.65), (7.55, 2.2)), ((8.7, 2.7), (9.0, 2.7)), ((10.3, 2.7), (10.6, 2.7)), ((11.8, 2.7), (12.0, 2.7))]:
        arrow(ax, p, q)
    # condition
    box(ax, 3.2, 0.1, 6.2, 0.75, "Condition c = [length/50, net charge/10, GRAVY/4.5, HCV flag, NS3 flag]", fc="#FFF6D6", ec="#C9A227", fs=9, bold=True)
    arrow(ax, (4.5, 0.85), (4.5, 2.2), color="#C9A227", ls="--"); ax.text(4.6, 1.4, "to encoder", fontsize=8, color="#8a6d00")
    arrow(ax, (8.0, 0.85), (8.05, 2.2), color="#C9A227", ls="--"); ax.text(8.15, 1.4, "joined to z", fontsize=8, color="#8a6d00")
    box(ax, 10.3, 3.8, 2.6, 0.9, "Training loss =\ncross-entropy + beta * KL\n(beta 0.1, annealed)", fs=8.5)
    box(ax, 10.3, 0.2, 2.6, 1.2, "Pretrained on general peptides,\nthen fine-tuned on AVPdb.\nGeneration: z ~ N(0, I) or searched,\nchoose c, decode token by token", fc="white", fs=8)
    ax.text(0.1, 4.8, "Conditional sequence VAE: 122,567 trainable parameters, 29,921 training tokens", fontsize=11, fontweight="bold", color=INK)
    plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


if __name__ == "__main__":
    pipeline("docs/figures/fig20_pipeline_overview.png"); vae("docs/figures/fig21_vae_architecture.png"); print("ok")
