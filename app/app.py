"""Minimal dashboard.  streamlit run app/app.py
Needs a finished `python run.py all` run (results/<tag>/vae and results/<tag>/classify)."""
import os, sys, glob, json
import numpy as np, pandas as pd, streamlit as st
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
from src import screen, features as F, data as D

INK, ACC, MUTE, BG = "#1F2933", "#E4572E", "#9AA5B1", "#F7F5F2"
st.set_page_config(page_title="HCV peptide screen", page_icon="🧬", layout="wide")
st.markdown(f"""<style>
.stApp {{background:{BG}; color:{INK}}} h1,h2,h3 {{color:{INK}; font-weight:600}}
div.stButton>button {{background:{ACC}; color:white; border:0; border-radius:6px}}
[data-testid=stMetricValue] {{color:{ACC}}}
</style>""", unsafe_allow_html=True)

cfg = yaml.safe_load(open("configs/default.yaml"))
runs = sorted(glob.glob("results/*/classify/judge_anti_hcv.joblib"))
if not runs:
    st.error("No trained judges found. Run `python run.py all --seed 7` first."); st.stop()
run = st.sidebar.selectbox("Run", [r.split(os.sep)[1] for r in runs])
clf_dir = f"results/{run}/classify"


@st.cache_resource
def judges(d):
    return screen.load_judges(d, cfg["paths"]["toxin_model"])


J, TOX = judges(clf_dir)
st.title("HCV NS3/4A peptide generator and screen")
st.caption("Computational predictions only: not experimental evidence. NS3/4A model is trained on a very small set (see README).")
tab1, tab2 = st.tabs(["Generate", "Classify a peptide"])

with tab1:
    cand_path = f"results/{run}/vae/candidates_all.csv"
    if not os.path.exists(cand_path):
        st.info("No candidates for this run yet (run `python run.py generate`).")
    else:
        df = pd.read_csv(cand_path)
        presets = {"Short, clean (10-14 aa)": dict(L=(10, 14), tox=True), "Mid-length (15-20)": dict(L=(15, 20), tox=True),
                   "Long (21-25)": dict(L=(21, 25), tox=True), "Highly cationic": dict(L=(10, 25), tox=True, charge=3),
                   "Hydrophobic": dict(L=(10, 25), tox=True, gravy=0.5)}
        c1, c2 = st.columns([1, 2])
        with c1:
            pr = st.selectbox("Suggested prompt", ["Custom"] + list(presets))
            P = presets.get(pr, {})
            L = st.slider("Length", 10, 25, P.get("L", (10, 25)))
            minc = st.slider("Min net charge", -5, 10, P.get("charge", -5))
            gmin, gmax = st.slider("GRAVY (hydrophobicity)", -3.0, 3.0, (P.get("gravy", -3.0), 3.0))
            goal = st.radio("Rank by", ["p_anti_hcv", "p_ns3_inhibitor"], format_func=lambda x: {"p_anti_hcv": "Anti-HCV activity", "p_ns3_inhibitor": "NS3/4A inhibition (unreliable)"}[x])
            safe = st.checkbox("Exclude predicted toxic", P.get("tox", True))
            novel = st.checkbox("Novel only (similarity to AVPdb < 0.8)", True)
            k = st.slider("Show top", 5, 50, 15)
        f = df[df.length.between(*L) & (df.net_charge >= minc) & df.gravy.between(gmin, gmax)]
        if safe: f = f[~f.toxic_flag]
        if novel: f = f[(~f.is_known) & (f.max_sim_to_avpdb < 0.8)]
        f = f.sort_values(goal, ascending=False).head(k)
        with c2:
            m1, m2, m3 = st.columns(3); m1.metric("Candidates", len(df)); m2.metric("After filters", len(f)); m3.metric("Best score", f"{f[goal].max():.2f}" if len(f) else "-")
            st.dataframe(f[["seq", "length", "p_anti_hcv", "p_ns3_inhibitor", "p_toxic", "net_charge", "gravy"]].round(3), hide_index=True, width="stretch")
            st.download_button("Download CSV", f.to_csv(index=False), "shortlist.csv")

with tab2:
    s = st.text_input("Paste a peptide sequence (one-letter code)", "KGSVVIVGRIILSGRK").strip().upper()
    if st.button("Score"):
        if not (5 <= len(s) <= 50) or set(s) - set(D.AA): st.warning("Use 5-50 standard amino acids.")
        else:
            r = screen.score_table([s], J, TOX).iloc[0]
            a, b, c = st.columns(3)
            a.metric("Anti-HCV probability", f"{r.p_anti_hcv:.2f}"); b.metric("NS3/4A inhibitor probability", f"{r.p_ns3_inhibitor:.2f}")
            c.metric("Toxicity probability", f"{r.p_toxic:.2f}", "likely toxic" if r.p_toxic >= .38 else "likely non-toxic", delta_color="inverse")
            st.write(f"Length {int(r.length)} · net charge {r.net_charge:.1f} · GRAVY {r.gravy:.2f} · hydrophobic moment {r.hyd_moment:.2f}")
