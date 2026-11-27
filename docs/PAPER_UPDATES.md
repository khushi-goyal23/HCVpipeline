# What to change in the paper

| Section | Before | Now |
|---|---|---|
| VAE | LSTM, 1024 hidden units, unconditional | Conditional GRU-VAE, 128 hidden, latent 16, dropout 0.3, KL weight 0.1 (122,567 parameters, 4.1 per training token). Prompt = target (HCV / NS3 protease), length, net charge, GRAVY. GRU beat LSTM in a 48-config sweep (`sweeps/sweep_main`). |
| Target task | multi-class NS3 / NS5A / NS5B | binary NS3/4A (AVPdb % inhibition >= 20 vs <= 5; 147 sequences) plus an HCV-specific task (HCV vs other-virus antivirals, 414 vs 1354) |
| Toxicity | to be chosen | own classifiers trained on the ToxinPred3 dataset (8,828 train, 2,208 independent test); compared with pretrained ToxinPred3 |
| Split | random / similarity-aware | cluster-aware (3-mer Jaccard >= 0.5), label ratio and length matched, KS test reported; random split kept only as an ablation |
| Classifiers | fixed | LR, SVM, RF, XGBoost, LightGBM; hyperparameter grids (`results/clf_tuning`) |
| Reproducibility | none | classifiers: 100 seeds; VAE: 20 seeds; median-like seed, not the best |
| Generator evaluation | none | validity, uniqueness, novelty, diversity, length/composition match, judge hit-rate vs random baselines, controllability of prompts |

## Numbers to cite (100 seeds, cluster-aware split, test ROC-AUC)
- Anti-HCV: XGB 0.900 +/- 0.045 (RF 0.891, LGBM 0.895, SVM 0.832, LR 0.794). Random split: 0.97.
- HCV-specific: RF 0.929 +/- 0.034 (XGB 0.920, LGBM 0.918). Random split: 0.98.
- Toxicity (independent test set): RF 0.937 +/- 0.002; pretrained ToxinPred3 0.950 on the same set.
- NS3/4A: 0.41-0.56 (no signal). Random split: 0.58-0.71, i.e. leakage between similar peptides.
- Unconditional VAE, 20 seeds: validity 0.990, novelty 0.991, diversity 0.997, anti-HCV hit rate 0.435 +/- 0.027 vs 0.299 +/- 0.022 for composition-matched random.
- Conditional VAE: prompts monotonically control length, charge and GRAVY (`controllability.png`); the NS3 prompt raises the HCV-specific score (0.21 -> 0.56 in the seed-8 run). The 20-seed study of the conditional model was still running when this file was written; add its numbers from `results/seed_study_vae_cond`.

## Limitations to state
1. AVPdb is both the generator corpus and the source of positive labels; judges measure resemblance to known antivirals, not activity. The HCV-specific task reduces but does not remove this.
2. Pred-AHCP negatives are other bioactive peptides, so the anti-HCV judge partly learns "AVPdb-like".
3. 18 validation sequences are a sanity check only.
4. NS3/4A data is tiny and dominated by alanine-scan series; the model does not generalise to unseen series.
5. Classifier CV AUC is slightly optimistic (feature selection fit once on the training split); only the locked test numbers are unbiased.
6. Toxicity labels are database-derived; our model was trained on 80% of the training set per seed.
7. Length control weakens at the long end (a request for 25 residues yields about 20 on average).
8. All scores are computational predictions with no wet-lab confirmation.
