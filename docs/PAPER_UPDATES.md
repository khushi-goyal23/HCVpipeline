# What to change in the paper

| Section | Before | Now |
|---|---|---|
| VAE | LSTM, 1024 hidden units | GRU, 128 hidden, latent 16, dropout 0.3, KL weight 0.1 (121,767 parameters, 4.3 per training token). Chosen from a 48-config sweep; GRU beat LSTM on average. |
| Target task | multi-class NS3 / NS5A / NS5B | binary NS3/4A inhibitor vs not, from AVPdb % inhibition (>=20 positive, <=5 negative; 147 sequences, 44 positive) |
| Split | random / similarity-aware | cluster-aware (3-mer Jaccard >= 0.5); label ratio and length matched; KS test reported |
| Toxicity | to be chosen | pretrained ToxinPred3 (Model 1), threshold 0.38 |
| Reproducibility | none | classifiers: 100 seeds; VAE: 20 seeds; median-like seed reported, not the best |
| Evaluation of generator | none | validity, uniqueness, novelty, diversity, length/composition match, judge hit-rate vs random baselines |

## Numbers to cite (all in results/ and sweeps/)
- Anti-HCV test ROC-AUC over 100 seeds: XGB 0.900 +/- 0.045, RF 0.891, SVM 0.832, LR 0.794.
- NS3/4A ROC-AUC 0.45 +/- 0.15 (no signal).
- VAE over 20 seeds: validity 0.990, novelty 0.991, diversity 0.997, anti-HCV hit rate 0.435 +/- 0.027 vs 0.299 +/- 0.022 for composition-matched random.

## Limitations to state
1. AVPdb is both the generator corpus and the source of positive labels; Pred-AHCP negatives are other bioactive peptides, so the judge partly learns "AVPdb-like".
2. 18 validation sequences are a sanity check only.
3. NS3/4A data is tiny and dominated by alanine-scan series; the model does not generalise to unseen series.
4. VAE latent space is weakly used (reconstruction accuracy about 0.28).
5. All scores are computational predictions, with no wet-lab confirmation.
6. Classifier CV AUC is slightly optimistic (feature selection fit once on the training split); only the locked test numbers are unbiased.
