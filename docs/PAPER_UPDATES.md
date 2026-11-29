# What changed relative to the original methodology

| Section | Before | Now |
|---|---|---|
| VAE | LSTM, 1024 hidden units, unconditional | Conditional GRU-VAE, hidden 128, latent 16 (122,567 parameters). Prompt = target (HCV / NS3 protease), length, net charge, GRAVY. Pretrained on 10,420 general peptides, fine-tuned on AVPdb. GRU beat LSTM in a 48-config sweep. |
| Overfitting | not examined | Train/validation reconstruction gap measured; weight decay did not help, dropout helped a little, pretraining cut validation loss by about 18% and removed memorisation (see brief, section 4.6) |
| Generation | random sampling | Latent-space search guided by HCV-specificity and non-toxicity, checked on a held-out judge |
| Target task | multi-class NS3 / NS5A / NS5B | binary NS3/4A (147 sequences, no usable signal) plus an HCV-specific task (HCV vs other-virus antivirals) |
| Toxicity | to be chosen | own classifiers on ToxinPred3 data (8,828 train, 2,208 independent test); compared with pretrained ToxinPred3 |
| Split | random / similarity-aware | cluster-aware with matched label and length distributions; random split kept as an ablation |
| Classifiers | fixed | LR, SVM, RF, XGBoost, LightGBM; tuning grids; train/CV/test gap and learning curves |
| Reproducibility | none | classifiers 100 seeds; VAE 20 seeds; median-like seed |
| Dashboard | none | Streamlit app with live prompted and optimised generation, peptide screening, model report; deployment guide in `docs/DEPLOY.md` |

All numbers and limitations are in `docs/PAPER_BRIEF.md`.
