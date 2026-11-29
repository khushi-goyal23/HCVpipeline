# HCV NS3/4A peptide generation and screening

A conditional GRU-VAE, pretrained on general peptides and fine-tuned on AVPdb antiviral peptides, generates anti-HCV peptide candidates from a prompt (target, length, charge, hydrophobicity). A latent-space search then steers samples towards predicted HCV-specificity and low toxicity. Four classifiers screen the peptides: anti-HCV activity, HCV-specificity, NS3/4A inhibition and toxicity.

## Setup
```
pip install -r requirements.txt
```
Data (not in git, see licences below): `data/raw/AVPdb_data.tsv`; `data/raw/predahcp/{P_N,Validation}.csv` (Pred-AHCP); `data/raw/toxinpred3/{train,test}_{pos,neg}.csv` (raghavagps/toxinpred3, `dataset/`).
Optional external check only: `model/toxinpred3.0_model.pkl` plus a venv `.venv_tox` with scikit-learn 1.2.2 (the pickle predates scikit-learn 1.3).

## Commands
| Command | What it does |
|---|---|
| `python run.py all --seed 45 --vae-seed 8 --tag final4` | data, 4 classifier tasks x 5 models, VAE pretraining (first run only), fine-tuning, guided generation, scoring and filtering (about 8 min on CPU, plus 7 min once for pretraining) |
| `python run.py seeds-clf --start 1 --end 100 --tag seed_study_clf_v2` | classifier seed study, median-like seed per task |
| `python run.py seeds-clf --split-mode random --tasks anti_hcv,hcv_specific,ns3 --tag ablation_random_split` then `python run.py ablation-plot` | naive vs cluster-aware split |
| `python run.py clf-grid --seed 45 --tag clf_tuning` | hyperparameter grids for every classifier |
| `python run.py diagnose --seed 45 --tag diag --clf-dir results/final4/classify` | train/CV/test gaps, learning curves, VAE gap |
| `python run.py sweep --tag sweep_main --clf-dir results/final4/classify` | VAE architecture grid (GRU/LSTM, hidden, latent, dropout, beta) |
| `python run.py reg-compare --tag reg_compare --clf-dir results/final4/classify` (also `--grid flags`, `--grid ft`) | overfitting study: weight decay, dropout, pretraining |
| `python run.py seeds-vae --start 1 --end 20 --clf-dir results/final4/classify --tag seed_study_vae_v3` | VAE seed study |
| `python run.py compare-tox --tag toxicity_vs_toxinpred3 --clf-dir results/final4/classify` | our toxicity model vs pretrained ToxinPred3 |
| `streamlit run app/app.py` | dashboard (see `docs/DEPLOY.md` to put it online) |

Long jobs: `nohup python run.py <cmd> ... > results/x.log 2>&1 &`. Everything lands in `results/<tag>/`.

## Design
- **Splits:** similar peptides (3-mer Jaccard >= 0.5) stay together; the cluster assignment with the best-matching label ratio and length distribution is chosen (KS test reported). Toxicity uses the published independent test set.
- **Features:** AAC, CKSAAP (gaps 0-2), physicochemical; mutual information then VIF, fit on the training split only.
- **Classifiers:** LR, SVM, RF, XGBoost, LightGBM; accuracy, F1, MCC, ROC-AUC, PR-AUC, sensitivity, specificity.
- **Tasks:** `anti_hcv` (Pred-AHCP), `hcv_specific` (HCV vs other-virus antivirals from AVPdb), `ns3` (AVPdb % inhibition >= 20 vs <= 5), `toxicity` (ToxinPred3 data).
- **Generator:** conditional GRU-VAE, hidden 128, latent 16, 122,567 parameters. Pretrained on 10,420 general peptides (everything similar to an AVPdb peptide removed), fine-tuned on 1,511 AVPdb peptides with HCV peptides shown 3 times, early stopping.
- **Guided generation:** latent-space search (6 rounds, keep top 25%, perturb) on HCV-specific score x non-toxicity; the anti-HCV judge is held out as an independent check.
- **Seeds:** classifiers 100, VAE 20; median-like seed, never the maximum.

## Results
Test ROC-AUC over 100 seeds, cluster-aware split:

| Task | Best model | ROC-AUC | Random-split AUC (leaky) |
|---|---|---|---|
| Anti-HCV | XGB | 0.900 +/- 0.045 | 0.966 |
| HCV-specific | RF | 0.929 +/- 0.034 | 0.984 |
| Toxicity (independent test) | RF | 0.937 +/- 0.002 | n/a |
| NS3/4A | LGBM | 0.559 +/- 0.107 (others 0.41-0.45) | 0.58-0.71 |

Generator, 20 seeds (final pipeline): validity 1.00, novelty 1.00, diversity 0.998, mean maximum similarity to AVPdb 0.085, test reconstruction accuracy 0.383 +/- 0.022 (0.296 without pretraining).
Guided generation (HCV prompt): HCV-specific score 0.257 -> 0.584, held-out anti-HCV judge 0.446 -> 0.535, non-toxic 0.644 -> 0.740. NS3 prompt: 0.380 -> 0.712, held-out 0.568 -> 0.687.

- NS3/4A has no usable signal; the apparent signal under a random split is leakage between similar peptides.
- Our toxicity RF reaches AUC 0.938 vs 0.950 for pretrained ToxinPred3 on the same independent test set.
- Without pretraining the VAE memorised: 48 of 249 NS3-prompted samples were exact copies of AVPdb peptides; with pretraining none are.

See `docs/PAPER_UPDATES.md` and `docs/PAPER_BRIEF.md` for the changes relative to the original methodology, all numbers and the limitations.

## Caveats
- AVPdb is the generator corpus and the source of positive labels; scores measure resemblance to known antivirals, not laboratory activity.
- 18 Pred-AHCP validation sequences are a sanity check only.
- Pred-AHCP (repo licence not stated) and ToxinPred3 (GPL-3.0) data are not redistributed; `data/`, `model/` and `results/` are git-ignored. Check licences before sharing.
