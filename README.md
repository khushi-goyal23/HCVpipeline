# HCV NS3/4A peptide generation and screening

A conditional GRU-VAE trained on AVPdb generates anti-HCV peptide candidates from a prompt (target, length, charge, hydrophobicity). Four classifiers screen them: anti-HCV activity, HCV-specificity, NS3/4A inhibition and toxicity.

## Setup
```
pip install -r requirements.txt
```
Data (not in git, see licences below): `data/raw/AVPdb_data.tsv`; `data/raw/predahcp/{P_N,Validation}.csv` (Pred-AHCP); `data/raw/toxinpred3/{train,test}_{pos,neg}.csv` (raghavagps/toxinpred3, `dataset/`).
Optional external check only: `model/toxinpred3.0_model.pkl` plus `python -m venv .venv_tox && .venv_tox/Scripts/pip install "scikit-learn==1.2.2" "numpy<2" "pandas<2.2"` (the pickle predates scikit-learn 1.3).

## Commands
| Command | What it does |
|---|---|
| `python run.py all --seed 45 --vae-seed 8 --tag final2` | data, 4 classifier tasks x 5 models, conditional VAE, generation, scoring, filtering (about 8 min on CPU) |
| `python run.py seeds-clf --start 1 --end 100 --tag seed_study_clf_v2` | classifier seed study, median-like seed per task |
| `python run.py seeds-clf --split-mode random --tasks anti_hcv,hcv_specific,ns3 --tag ablation_random_split` then `python run.py ablation-plot` | naive vs cluster-aware split |
| `python run.py clf-grid --seed 45 --tag clf_tuning` | hyperparameter grids for every classifier |
| `python run.py sweep --tag sweep_main --clf-dir results/final2/classify` | VAE grid (GRU/LSTM, hidden, latent, dropout, beta) |
| `python run.py seeds-vae --start 1 --end 20 --clf-dir results/final2/classify --tag seed_study_vae_cond` | VAE seed study |
| `python run.py compare-tox --tag toxicity_vs_toxinpred3 --clf-dir results/final2/classify` | our toxicity model vs pretrained ToxinPred3 |
| `streamlit run app/app.py` | dashboard: live prompted generation, paste-a-sequence scoring, model report |

Long jobs: `nohup python run.py <cmd> ... > results/x.log 2>&1 &`. Everything lands in `results/<tag>/` (metrics, plots, judges, candidates).

## Design
- **Splits:** similar peptides (3-mer Jaccard >= 0.5) are kept together; the cluster assignment whose label ratio and length distribution match best is chosen (KS test reported). Toxicity uses the published independent test set.
- **Features:** AAC, CKSAAP (gaps 0-2), physicochemical; mutual information then VIF, fit on the training split only.
- **Classifiers:** LR, SVM, RF, XGBoost, LightGBM. Metrics: accuracy, F1, MCC, ROC-AUC, PR-AUC, sensitivity, specificity.
- **Tasks:** `anti_hcv` (Pred-AHCP), `hcv_specific` (HCV vs other-virus antivirals from AVPdb, removes the "AVPdb vs not" shortcut), `ns3` (AVPdb % inhibition >= 20 vs <= 5), `toxicity` (ToxinPred3 data).
- **Generator:** GRU-VAE, hidden 128, latent 16, 122k parameters (4.1 per training token). Conditioning vector: length, net charge, GRAVY, HCV flag, NS3 flag.
- **Seeds:** classifiers 100, VAE 20; median-like seed, never the maximum.

## Results
Test ROC-AUC, mean +/- sd over 100 seeds, cluster-aware split:

| Task | Best model | ROC-AUC | Random-split AUC (leaky) |
|---|---|---|---|
| Anti-HCV | XGB | 0.900 +/- 0.045 | 0.966 |
| HCV-specific | RF | 0.929 +/- 0.034 | 0.984 |
| Toxicity (independent test) | RF | 0.937 +/- 0.002 | n/a |
| NS3/4A | LGBM | 0.559 +/- 0.107 (others 0.41-0.45) | 0.58-0.71 |

- NS3/4A has no usable signal; the apparent signal under a random split is leakage between similar peptides.
- Our toxicity RF reaches AUC 0.938 vs 0.950 for pretrained ToxinPred3 on the same independent test set (ours trained on 80% of the training data).
- Classifier tuning (`results/clf_tuning`) changes test AUC by about 0.01-0.04; default settings are close to optimal.
- Conditional generator, 20 seeds: validity 0.995, novelty 0.998, anti-HCV hit rate 0.384 +/- 0.047 vs 0.297 +/- 0.014 random (median-like seed 16); prompts control length, charge and hydrophobicity (see `controllability.png`).

See `docs/PAPER_UPDATES.md` for the changes relative to the original methodology and the limitations.

## Caveats
- AVPdb is the generator corpus and the source of positive labels; judge scores measure resemblance to known antivirals, not wet-lab activity.
- 18 Pred-AHCP validation sequences are a sanity check only.
- Pred-AHCP (repo licence not stated) and ToxinPred3 (GPL-3.0) data are not redistributed here; `data/`, `model/` and `results/` are git-ignored. Check licences before sharing.
