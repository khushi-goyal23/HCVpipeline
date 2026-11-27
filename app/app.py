"""Minimal dashboard.  streamlit run app/app.py
Needs a finished `python run.py all` run (results/<tag>/vae/vae.pt and results/<tag>/classify/judge_*.joblib)."""
import os, sys, glob
import numpy as np, pandas as pd, streamlit as st, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import screen, vae, data as D

INK, ACC, MUTE, BG = "#1F2933", "#E4572E", "#9AA5B1", "#F7F5F2"
st.set_page_config(page_title="HCV peptide studio", page_icon="🧬", layout="wide")
st.markdown(f"""<style>
.stApp {{background:{BG}; color:{INK}}} h1,h2,h3 {{color:{INK}; font-weight:600}}
div.stButton>button {{background:{ACC}; color:white; border:0; border-radius:6px; padding:.4rem 1.2rem}}
[data-testid=stMetricValue] {{color:{ACC}}} .stTabs [aria-selected=true] {{color:{ACC}}}
</style>""", unsafe_allow_html=True)

cfg = yaml.safe_load(open("configs/default.yaml"))
runs = sorted(p for p in glob.glob("results/*/vae/vae.pt")
              if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), "classify", "judge_toxicity.joblib")))
if not runs:
    st.error("No finished run found. Run `python run.py all --seed 45 --vae-seed 8 --tag final2` first."); st.stop()
run = st.sidebar.selectbox("Run", [os.path.normpath(r).split(os.sep)[1] for r in runs], index=len(runs) - 1)
base = f"results/{run}"


@st.cache_resource
def load(base):
    j, _ = screen.load_judges(f"{base}/classify")
    return j, vae.load_vae(f"{base}/vae/vae.pt")


@st.cache_resource
def corpus():
    s = D.generator_corpus(cfg).tolist()
    return set(s), [D._kmers(x) for x in s]


J, M = load(base)
known, kmers = corpus()
TARGETS = ["HCV (general)", "HCV NS3 protease", "Other antiviral (control)"]
st.title("HCV peptide studio")
st.caption("Computational predictions only, not experimental evidence. The NS3/4A model is trained on very little data and is shown for transparency.")
t1, t2, t3 = st.tabs(["Generate", "Classify a peptide", "Model report"])

PRESETS = {
    "Custom": {},
    "NS3 protease-targeted, short (10-14 aa)": dict(target="HCV NS3 protease", L=12),
    "HCV-targeted, mid-length (15-20 aa)": dict(target="HCV (general)", L=17),
    "HCV-targeted, long (21-25 aa)": dict(target="HCV (general)", L=23),
    "Highly cationic": dict(target="HCV (general)", L=16, charge=5),
    "Hydrophobic": dict(target="HCV (general)", L=16, gravy=1.0),
    "Polar / soluble": dict(target="HCV (general)", L=16, gravy=-1.5),
}
with t1:
    c1, c2 = st.columns([1, 2.2])
    with c1:
        pr = st.selectbox("Suggested prompt", list(PRESETS)); P = PRESETS[pr]
        tg = st.radio("Target", TARGETS, index=TARGETS.index(P.get("target", "HCV (general)")))
        L = st.slider("Length (aa)", 10, 25, P.get("L", 16))
        ch = st.slider("Target net charge", -4, 8, P.get("charge", 1))
        gv = st.slider("Target hydrophobicity (GRAVY)", -3.0, 3.0, float(P.get("gravy", -0.5)))
        n = st.select_slider("Peptides to sample", [100, 200, 400, 800], 400)
        rank = st.radio("Rank by", ["p_hcv_specific", "p_anti_hcv", "p_ns3_inhibitor"], format_func=lambda x: {"p_hcv_specific": "HCV-specific score", "p_anti_hcv": "Anti-HCV activity", "p_ns3_inhibitor": "NS3/4A (unreliable)"}[x])
        safe = st.checkbox("Exclude predicted toxic", True); novel = st.checkbox("Novel only (3-mer similarity to AVPdb < 0.8)", True)
        go = st.button("Generate")
    if go:
        vae.set_seed(int(np.random.randint(1_000_000)))
        seqs = list(dict.fromkeys(vae.sample_conditioned(M, n, cfg["data"]["max_len"], length=L, charge=ch, gravy=gv,
                                                         hcv=int(tg != TARGETS[2]), ns3=int(tg == TARGETS[1]), lo=5)))
        df = screen.score_table(seqs, J)
        df["novel"] = [s not in known and max(len(D._kmers(s) & r) / len(D._kmers(s) | r) for r in kmers) < 0.8 for s in seqs]
        df["toxic"] = df.p_toxic >= 0.5
        st.session_state["gen"] = (df, rank, safe, novel)
    with c2:
        if "gen" in st.session_state:
            df, rank, safe, novel = st.session_state["gen"]; keep = pd.Series(True, index=df.index)
            if safe: keep &= ~df.toxic
            if novel: keep &= df.novel
            f = df[keep].sort_values(rank, ascending=False).head(20)
            a, b, c = st.columns(3); a.metric("Sampled", len(df)); b.metric("Pass filters", int(keep.sum()))
            c.metric("Top score", f"{f[rank].max():.2f}" if len(f) else "-")
            st.dataframe(f[["seq", "length", "p_hcv_specific", "p_anti_hcv", "p_ns3_inhibitor", "p_toxic", "net_charge", "gravy"]].round(2), hide_index=True, width="stretch")
            st.download_button("Download CSV", f.to_csv(index=False), "peptides.csv")
        else:
            st.info("Pick a prompt and press Generate.")

with t2:
    s = st.text_input("Paste a peptide sequence (one-letter code)", "KGSVVIVGRIILSGRK").strip().upper()
    if st.button("Score", key="score"):
        if not (4 <= len(s) <= 50) or set(s) - set(D.AA): st.warning("Use 4-50 standard amino acids.")
        else:
            r = screen.score_table([s], J).iloc[0]
            a, b, c, d = st.columns(4)
            a.metric("HCV-specific", f"{r.p_hcv_specific:.2f}"); b.metric("Anti-HCV activity", f"{r.p_anti_hcv:.2f}")
            c.metric("NS3/4A (unreliable)", f"{r.p_ns3_inhibitor:.2f}"); d.metric("Toxicity", f"{r.p_toxic:.2f}", "likely toxic" if r.p_toxic >= .5 else "likely non-toxic", delta_color="inverse")
            st.write(f"Length {int(r.length)} · net charge {r.net_charge:.1f} · GRAVY {r.gravy:.2f} · hydrophobic moment {r.hyd_moment:.2f}")

with t3:
    for title, path in [("Does the prompt steer the output?", "vae/controllability.png"), ("Generated vs real vs random (judge hit rates)", "vae/judge_hit_rates.png"),
                        ("Generated vs real distributions", "vae/generator_distributions.png"), ("Training curves", "vae/training_curves.png")]:
        if os.path.exists(f"{base}/{path}"): st.subheader(title); st.image(f"{base}/{path}")
    for t in ["anti_hcv", "hcv_specific", "toxicity", "ns3"]:
        p = f"{base}/classify/{t}/roc_pr.png"
        if os.path.exists(p): st.subheader(f"Classifier: {t}"); st.image(p)
