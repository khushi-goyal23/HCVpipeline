"""HCV peptide studio: minimal dashboard.  Local: streamlit run app/app.py   Deploy: see docs/DEPLOY.md
Reads everything from app/artifacts/ (built by `python deploy/build_artifacts.py`)."""
import os, sys
import numpy as np, pandas as pd, streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import screen, vae, data as D  # noqa: E402

ART = os.path.join(HERE, "artifacts")
# palette: cream, beige, dusty rose, sienna, red, deep maroon, ink
CREAM, BEIGE, ROSE, SIENNA, RED, MAROON, INK, SAND = "#FAF1EC", "#E4CEC2", "#905F66", "#A0522D", "#8B0000", "#4E0911", "#280707", "#F5DEB3"

st.set_page_config(page_title="HCV peptide studio", page_icon="🧬", layout="centered")
st.markdown(f"""<style>
.stApp {{background:{CREAM}; color:{INK}}}
h1 {{color:{MAROON}; font-weight:600; letter-spacing:.01em; margin-bottom:0}}
h2,h3 {{color:{MAROON}; font-weight:600}}
.sub {{color:{ROSE}; margin:0 0 1.2rem 0; font-size:1.02rem}}
div.stButton>button {{background:{RED}; color:#FFF5EE; border:0; border-radius:4px; padding:.45rem 1.6rem; font-weight:600}}
div.stButton>button:hover {{background:{MAROON}; color:#FFF5EE}}
.stTabs [data-baseweb=tab] {{color:{ROSE}}} .stTabs [aria-selected=true] {{color:{MAROON}}}
.stTabs [data-baseweb=tab-highlight] {{background:{RED}}}
.card {{background:#FFF5EE; border:1px solid {BEIGE}; border-radius:6px; padding:.9rem 1.1rem; margin-bottom:.6rem}}
.lab {{font-size:.82rem; color:{ROSE}; text-transform:uppercase; letter-spacing:.08em}}
.val {{font-size:1.9rem; color:{MAROON}; font-weight:600; line-height:1.1}}
.bar {{height:7px; background:{BEIGE}; border-radius:4px; margin-top:.35rem}} .bar>div {{height:7px; border-radius:4px}}
.note {{color:{ROSE}; font-size:.85rem}}
[data-testid=stMetricValue] {{color:{MAROON}}}
footer, #MainMenu {{visibility:hidden}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load():
    j, _ = screen.load_judges(ART)
    m = vae.load_vae(os.path.join(ART, "vae.pt"))
    corpus = [x.strip() for x in open(os.path.join(ART, "avpdb_sequences.txt")) if x.strip()]
    return j, m, set(corpus), [D._kmers(x) for x in corpus]


if not os.path.exists(os.path.join(ART, "vae.pt")):
    st.error("Model files not found. Run `python deploy/build_artifacts.py --run <results folder>` first."); st.stop()
J, M, KNOWN, KMERS = load()


def score_card(label, p, good_high=True, note=""):
    col = RED if (p >= .5) == good_high else ROSE
    st.markdown(f"""<div class="card"><div class="lab">{label}</div><div class="val">{p:.2f}</div>
    <div class="bar"><div style="width:{int(p*100)}%; background:{col}"></div></div><div class="note">{note}</div></div>""", unsafe_allow_html=True)


st.title("HCV peptide studio")
st.markdown('<p class="sub">Generate candidate anti-hepatitis C peptides from a prompt, then screen them. Computational predictions only, not laboratory evidence.</p>', unsafe_allow_html=True)
with st.expander("How to use this page"):
    st.markdown("""
**Generate.** Describe the peptide you want (target, length, charge, hydrophobicity) and press Generate. The model invents new sequences, then scores each one. The table shows the 15 best.

**Read the scores (0 to 1).** *HCV-specific*: looks like a peptide that fights HCV rather than another virus. *Anti-HCV*: resembles known anti-HCV peptides. *Toxicity*: lower is better. A good candidate is high, high, low. The scores are model predictions, not laboratory results.

**Options.** *Optimise* runs an extra search that favours peptides the models score well. *Exclude predicted toxic* and *Novel only* filter the list.

**Screen a peptide.** Paste any sequence to get its scores. **About the models** shows the evidence: how well prompts steer the output and how accurate the classifiers are.
""")
t1, t2, t3 = st.tabs(["Generate", "Screen a peptide", "About the models"])

TARGETS = ["HCV (general)", "HCV NS3 protease", "Other antiviral (control)"]
PRESETS = {
    "Custom": {},
    "NS3 protease-targeted, short": dict(target=TARGETS[1], L=12),
    "HCV-targeted, mid-length": dict(target=TARGETS[0], L=17),
    "HCV-targeted, long": dict(target=TARGETS[0], L=23),
    "Highly cationic": dict(target=TARGETS[0], L=16, charge=5),
    "Hydrophobic": dict(target=TARGETS[0], L=16, gravy=1.0),
    "Polar and soluble": dict(target=TARGETS[0], L=16, gravy=-1.5),
}
with t1:
    pr = st.selectbox("Suggested prompt", list(PRESETS)); P = PRESETS[pr]
    c1, c2 = st.columns(2)
    with c1:
        tg = st.radio("Target", TARGETS, index=TARGETS.index(P.get("target", TARGETS[0])))
        L = st.slider("Length (residues)", 10, 25, P.get("L", 16))
    with c2:
        ch = st.slider("Net charge", -4, 8, P.get("charge", 1))
        gv = st.slider("Hydrophobicity (GRAVY)", -3.0, 3.0, float(P.get("gravy", -0.5)))
    c3, c4 = st.columns(2)
    rank = c3.selectbox("Rank by", ["p_hcv_specific", "p_anti_hcv"], format_func=lambda x: {"p_hcv_specific": "HCV-specific score", "p_anti_hcv": "Anti-HCV score"}[x])
    opt = c4.checkbox("Optimise for predicted HCV activity (slower, about 20 s)", True)
    c5, c6 = st.columns(2)
    safe = c5.checkbox("Exclude predicted toxic", True); novel = c6.checkbox("Novel only", True)
    if st.button("Generate"):
        vae.set_seed(int(np.random.randint(1_000_000)))
        kw = dict(length=L, charge=ch, gravy=gv, hcv=int(tg != TARGETS[2]), ns3=int(tg == TARGETS[1]))
        if opt:  # latent-space search: keep the latents whose peptides score best on HCV-specificity x non-toxicity
            obj = lambda s: J["hcv_specific"](s) * (1 - J["toxicity"](list(s)))
            with st.spinner("Searching the latent space..."):
                d, _ = vae.guided_generate(M, obj, 400, 50, rounds=4, seed=int(np.random.randint(1_000_000)), **kw)
            seqs = d.seq.tolist()
        else:
            seqs = list(dict.fromkeys(vae.sample_conditioned(M, 500, 50, lo=5, **kw)))
        df = screen.score_table(seqs, J)
        df["novel"] = [s not in KNOWN and max(len(D._kmers(s) & r) / len(D._kmers(s) | r) for r in KMERS) < 0.8 for s in seqs]
        df["toxic"] = df.p_toxic >= 0.5
        st.session_state["gen"] = (df, rank, safe, novel)
    if "gen" in st.session_state:
        df, rank, safe, novel = st.session_state["gen"]; keep = pd.Series(True, index=df.index)
        if safe: keep &= ~df.toxic
        if novel: keep &= df.novel
        f = df[keep].sort_values(rank, ascending=False).head(15)
        st.markdown(f'<p class="note">{len(df)} peptides sampled, {int(keep.sum())} pass the filters, top {len(f)} shown.</p>', unsafe_allow_html=True)
        st.dataframe(f[["seq", "length", "p_hcv_specific", "p_anti_hcv", "p_toxic"]].rename(columns={
            "seq": "Peptide", "length": "Len", "p_hcv_specific": "HCV-specific", "p_anti_hcv": "Anti-HCV", "p_toxic": "Toxicity"}),
            hide_index=True, width="stretch", column_config={
                "HCV-specific": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "Anti-HCV": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                "Toxicity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
        st.download_button("Download CSV", f.to_csv(index=False), "peptides.csv")

with t2:
    s = st.text_input("Peptide sequence (one-letter amino acid code)", "KGSVVIVGRIILSGRK").strip().upper()
    if st.button("Screen"):
        if not (4 <= len(s) <= 50) or set(s) - set(D.AA): st.warning("Enter 4 to 50 standard amino acids.")
        else:
            r = screen.score_table([s], J).iloc[0]
            a, b = st.columns(2)
            with a:
                score_card("HCV-specific", r.p_hcv_specific, True, "HCV antivirals vs antivirals against other viruses")
                score_card("Toxicity", r.p_toxic, False, "likely toxic" if r.p_toxic >= .5 else "likely non-toxic")
            with b:
                score_card("Anti-HCV activity", r.p_anti_hcv, True, "similarity to known anti-HCV peptides")
                score_card("NS3/4A inhibition", r.p_ns3_inhibitor, True, "low-confidence: very small training set")
            st.markdown(f'<p class="note">Length {int(r.length)} &middot; net charge {r.net_charge:.1f} &middot; GRAVY {r.gravy:.2f} &middot; hydrophobic moment {r.hyd_moment:.2f}</p>', unsafe_allow_html=True)

with t3:
    st.markdown("""**Generator.** A conditional GRU variational autoencoder, pretrained on general peptides and fine-tuned on AVPdb antiviral peptides. The prompt sets target, length, charge and hydrophobicity.

**Screening.** Separate classifiers for anti-HCV activity, HCV-specificity and toxicity, evaluated on held-out peptides that are dissimilar to the training peptides. The NS3/4A model has too little data to be reliable and is shown for transparency only.""")
    rep = os.path.join(ART, "report")
    for title, f, cap in [
        ("Prompts steer the output", "controllability.png",
         "Each orange line is the length, charge or hydrophobicity the model produced for the value requested; the dashed diagonal is a perfect match. The bars on the right show the scores of peptides generated for each target prompt."),
        ("Searching the latent space improves the scores", "guidance.png",
         "Left: the search objective (HCV-specific score x non-toxicity) rises over search rounds. Right: before and after the search. The anti-HCV score was not part of the objective, so its rise is an independent check. This is what the Optimise option does."),
        ("Generated vs real vs random peptides (plain sampling, no search)", "judge_hit_rates.png",
         "Fraction of peptides each classifier calls positive. Without the search, generated peptides score close to random ones; the search above is what raises the scores."),
        ("Classifier accuracy: HCV-specific", "hcv_specific_roc_pr.png",
         "ROC curve (left): the closer to the top-left corner the better; the number in the legend is the area under the curve (1.0 perfect, 0.5 guessing). Precision-recall curve (right): the higher the better."),
        ("Classifier accuracy: toxicity", "toxicity_roc_pr.png", "Same reading as above, on a held-out test set of 2,208 peptides.")]:
        if os.path.exists(os.path.join(rep, f)):
            st.subheader(title); st.image(os.path.join(rep, f)); st.markdown(f'<p class="note">{cap}</p>', unsafe_allow_html=True)
