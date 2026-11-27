# HCV NS3/4A peptide generation and screening

GRU-VAE trained on AVPdb generates peptides; classifiers screen them (anti-HCV activity, NS3/4A inhibition) and pretrained ToxinPred3 flags toxicity.

## Setup
```
pip install -r requirements.txt
python -m venv .venv_tox && .venv_tox/Scripts/pip install "scikit-learn==1.2.2" "numpy<2" "pandas<2.2"   # ToxinPred3 pickle needs old sklearn
```
Put `AVPdb_data.tsv` in `data/raw/`, Pred-AHCP `P_N.csv`/`Validation.csv` in `data/raw/predahcp/`, and `toxinpred3.0_model.pkl` (raghavagps/toxinpred3) in `model/`.

## Commands
| Command | What it does |
|---|---|
| `python run.py all --seed 45 --vae-seed 8 --tag final` | data -> classifiers -> VAE -> generate -> score/filter (about 2 min on CPU) |
| `python run.py seeds-clf --start 1 --end 100` | classifier seed study, picks the median-like seed |
| `python run.py sweep --tag sweep_main --clf-dir results/main/classify` | VAE hyperparameter grid (GRU/LSTM, hidden, latent, dropout, beta) |
| `python run.py seeds-vae --clf-dir results/main/classify` | VAE seed study |
| `streamlit run app/app.py` | dashboard |

Long jobs: `nohup python run.py sweep ... > results/sweep.log 2>&1 &`. Everything lands in `results/<tag>/` (metrics CSV/JSON, plots, judges, candidates).

## Design choices
- Splits keep similar peptides (3-mer Jaccard >= 0.5) together, then pick the cluster assignment whose label ratio and length distribution best match (KS test reported).
- Features: AAC, CKSAAP (gaps 0-2), physicochemical; mutual information then VIF, fit on train only.
- Seeds: report mean +/- sd; use the median-like seed, not the best.
- GRU default (beat LSTM in the sweep); hidden 128 so parameters stay within about 4 per training token.

## Results (seed 45, CPU)
- Anti-HCV, 100 seeds, test ROC-AUC: XGB 0.900 +/- 0.045, RF 0.891, SVM 0.832, LR 0.794. Median-like seed 45.
- NS3/4A (147 sequences, 44 positive): ROC-AUC 0.45 +/- 0.15. No usable signal; not used for ranking.
- Generator: 99% valid, 98.5% unique, 99% novel; predicted anti-HCV positive 45% vs 31% for composition-matched random and 25% for uniform random (real held-out AVPdb: 43%).

## Caveats
- AVPdb is both the generator corpus and the source of the positive labels, and Pred-AHCP negatives are other bioactive peptides, so the anti-HCV judge partly detects "AVPdb-like". The hit-rate comparison shows the generator matches real data, not wet-lab activity.
- 18 validation sequences are a sanity check only.
- NS3/4A labels come from % inhibition in AVPdb (>=20 positive, <=5 negative), mostly alanine-scan series; the task is too small and too homogeneous.
- Pred-AHCP and ToxinPred3 licences should be checked before redistributing their data/models; `data/raw`, `model/` and `results/` are git-ignored.

VAE seed study (20 seeds): validity 0.990 +/- 0.004, novelty 0.991 +/- 0.003, anti-HCV hit rate 0.435 +/- 0.027 vs 0.299 +/- 0.022 random; median-like seed 8. See `docs/PAPER_UPDATES.md` for what changed relative to the original methodology.
