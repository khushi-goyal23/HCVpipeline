"""Collect everything the dashboard needs into app/artifacts/ (small, deployable).
usage: python deploy/build_artifacts.py --run results/final3"""
import argparse, os, shutil, sys, joblib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
from src import data as D

p = argparse.ArgumentParser(); p.add_argument("--run", required=True); a = p.parse_args()
cfg = yaml.safe_load(open("configs/default.yaml")); out = "app/artifacts"
shutil.rmtree(out, ignore_errors=True); os.makedirs(f"{out}/report")
for t in ["anti_hcv", "hcv_specific", "ns3", "toxicity"]:
    joblib.dump(joblib.load(f"{a.run}/classify/judge_{t}.joblib"), f"{out}/judge_{t}.joblib", compress=3)
shutil.copy(f"{a.run}/vae/vae.pt", f"{out}/vae.pt")
open(f"{out}/avpdb_sequences.txt", "w").write("\n".join(D.generator_corpus(cfg)))
for src, dst in [("vae/controllability.png", "controllability.png"), ("vae/guidance.png", "guidance.png"), ("vae/judge_hit_rates.png", "judge_hit_rates.png"),
                 ("classify/hcv_specific/roc_pr.png", "hcv_specific_roc_pr.png"), ("classify/toxicity/roc_pr.png", "toxicity_roc_pr.png")]:
    shutil.copy(f"{a.run}/{src}", f"{out}/report/{dst}")
tot = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
print(f"artifacts ready in {out}: {tot/1e6:.1f} MB")
