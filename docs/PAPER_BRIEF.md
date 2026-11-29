# Paper brief (facts and structure, not prose)

This file gives you every fact, number and figure you need for the final paper. It deliberately contains **no paragraphs to copy**: the instructions say the paper must be in your own words, and Turnitin checks AI score (< 20%) and similarity (< 15%). Write each section yourself from the bullets.

## 0. Submission checklist (deadline extended to 30 Nov 2026, 11:59 pm; 20% of marks lost per day late)
- Folder `SLGroup_11/` with subfolders `Paper/` and `Data_Codes/` (wrong names cost 20% of marks).
- `Paper/SLgroup_11.PDF` (PDF only) plus the Turnitin report in `Paper/`.
- `Data_Codes/` gets this repository (code) and the data files. The raw data is not in git: copy `data/raw/` from the project machine.
- Zip the whole `SLGroup_11` folder and upload to Google Classroom > Classwork > Evaluation > Final Paper.
- At least 4000 words excluding figures and tables. LaTeX recommended. Both authors' names on page 1 under the title. Your own title (not a published paper's title). Upload to Turnitin before the deadline.
- The pre-midsem literature review and methodology review can be reused, since the rubric says so.

## 1. Required sections and what goes in each
| Section | Content to cover (write it yourself) |
|---|---|
| Title, authors, abstract | Problem, approach, 3-4 headline numbers (section 4), main limitation |
| Introduction | HCV burden; why peptides; why NS3/4A protease; generative models for peptides; what is missing |
| Problem statement | Generate peptide candidates for HCV and screen them with ML; two linked tasks (generation, screening) |
| Review of methodology (reuse from pre-midsem) | RNN/LSTM/GRU, autoencoders, VAE, KL annealing, conditional VAE; peptide feature encodings (AAC, DPC/CKSAAP, physicochemical); classical classifiers; feature selection (mutual information, VIF); existing tools Pred-AHCP, iDNS3IP, ToxinPred3 |
| Methods | Section 3 below, with figures |
| Results and discussion | Section 4 below: model comparison, hyperparameter tuning, metrics, seed study, split ablation, generator evaluation, controllability |
| Innovation | Section 5 below |
| Limitations | Section 6 below |
| References | Section 7 below (verify every detail against the original before citing) |

## 2. Data (table `tables/data_report.json`)
| Dataset | Source | Use | Size |
|---|---|---|---|
| AVPdb | antiviral peptide database (AVPdb_data.tsv, 2,059 rows, 18 columns) | generator training; HCV vs other-virus labels; NS3/4A labels | 1,785 unique clean peptides (20 standard amino acids, length 5-50) |
| Pred-AHCP | Saraswat et al. 2024 (GitHub PredAHCP/Pred-AHCP) | anti-HCV activity | 652 peptides (326 positive, 326 negative), plus 18 validation sequences |
| HCV vs other antivirals | built from AVPdb | HCV-specific task | 1,768 peptides: 414 HCV (positive), 1,354 other-virus (negative) |
| NS3/4A | built from AVPdb "NS3 protease" rows, % inhibition | NS3/4A inhibition | 147 peptides: 44 positive (>= 20%), 103 negative (<= 5%); middle values dropped |
| ToxinPred3 | raghavagps/toxinpred3 `dataset/` (GPL-3.0) | toxicity | train 8,828 (4,414 per class), independent test 2,208 (1,104 per class), length 4-35 |

Facts about the data worth stating: 69 sequences appear in both the anti-HCV and NS3/4A sets; all 326 anti-HCV positives are also in AVPdb, so they are in the generator's training corpus; the NS3/4A peptides are mostly alanine-scan variants of a few parent sequences.

## 3. Methods (what we built; code in `src/`)
**Pipeline:** `python run.py all --seed 45 --vae-seed 8 --tag final2` runs everything (about 8 min on CPU). Other commands are listed in the README.

**3.1 Cluster-aware train/test split (`src/data.py`)**
- Peptides are clustered by 3-mer Jaccard similarity >= 0.5 (union-find); whole clusters go to train or test.
- 400 random cluster assignments are tried per seed; the one with the best matching label ratio and length distribution (KS statistic) is kept. This answers the professor's point that train and test should have similar distributions.
- Reported in `tables/split_and_validation_seed45.json`: for example anti-HCV train/test mean length 15.85/15.93, KS p = 0.99, positive fraction 0.496/0.516.
- A naive stratified random split is kept only as an ablation.

**3.2 Features and selection (`src/features.py`)**
- 1,234 features: amino acid composition (20), composition of residue pairs at gap 0, 1, 2 (3 x 400 = 1,200), and 14 physicochemical descriptors (length, mass, net charge, fractions of positive/negative/aromatic/hydrophobic/polar residues, GRAVY, hydrophobic moment, aliphatic index, and others).
- Selection, fit on the training split only: remove constant columns, keep the 150 highest mutual-information features, then repeatedly drop the feature with the highest variance inflation factor until all VIF <= 10. About 130-140 features remain.

**3.3 Classifiers (`src/classify.py`)**
- Logistic regression, SVM (RBF), random forest, XGBoost, LightGBM; class-balanced; standardised inputs.
- Metrics: accuracy, F1, MCC, ROC-AUC, PR-AUC, sensitivity, specificity, balanced accuracy. Locked test set; 5-fold cluster-aware CV on the training split.
- Four tasks: anti-HCV, HCV-specific, NS3/4A, toxicity. Toxicity uses the published independent test set and an 80% random subsample of the training set per seed.
- Hyperparameter grids per model (`tables/classifier_best_params.json`, `tables/classifier_tuning_summary.csv`).

**3.4 Generator (`src/vae.py`)**
- Character-level sequence VAE over 20 amino acids plus padding/start/end tokens. Encoder: embedding (16), GRU (128 units), linear layers for mean and log-variance of a 16-dim latent. Decoder: GRU initialised from the latent through a linear layer, softmax over the vocabulary.
- Loss = reconstruction cross-entropy + beta x KL (beta 0.1, annealed over 20 epochs when training from scratch); 20% character dropout on decoder inputs; dropout 0.3; Adam.
- **Conditional:** a 5-number condition vector (length/50, net charge/10, GRAVY/4.5, HCV flag x3, NS3 flag x3) is concatenated to the encoder state and to the latent. The flags are scaled by 3 so a pretrained decoder learns to use them quickly.
- **Two-stage training:** (1) pretraining on 10,420 general peptides (ToxinPred3 peptides of length 5-50 with every peptide removed whose 3-mer Jaccard similarity to ANY AVPdb peptide is >= 0.5, so nothing similar to the evaluation data is seen); 30 epochs, flags = 0. (2) Fine-tuning on the 1,511 AVPdb training peptides: lr 0.001, HCV-labelled peptides shown 3 times, early stopping on validation loss (patience 12, at most 40 epochs).
- Size: 122,567 trainable parameters = 4.1 per unique AVPdb training token (29,921 tokens) and about 0.5 per token if the pretraining corpus is counted. Hidden size 128 chosen from the sweep; GRU chosen over LSTM.
- Sampling: latent drawn from N(0, I) (or searched, see 3.5), decoded token by token, temperature 1.

**3.4b Guided generation (`src/vae.py: guided_generate`)**
- Latent-space search: draw 1,000-1,500 latents for a prompt; decode; score with an objective; keep the top 25% of latents; perturb them with Gaussian noise (sigma 0.6); repeat for 6 rounds.
- Objective = HCV-specific probability x (1 - toxicity probability). The anti-HCV and NS3/4A judges are NOT in the objective, so their change is an independent check against the search exploiting one scorer.

**3.5 Screening and filtering (`run.py`, `src/screen.py`)**
- Generated peptides are scored by the four classifiers (anti-HCV, HCV-specific, NS3/4A, toxicity). Filters: length 10-25, not already in AVPdb, 3-mer similarity to AVPdb below 0.8, predicted toxicity below 0.5. The four scores stay visible separately; only the search objective combines two of them.

**3.6 Dashboard (`app/app.py`)**
- Streamlit app: suggested prompts (target-specific, length 10-25, property-based), live generation, paste-a-sequence scoring, model-report tab. Optional section; take a screenshot for a figure.

## 4. Results (every number comes from a file in this repo)
### 4.1 Classifiers, 100 seeds, cluster-aware split, test set (mean over seeds; full table `tables/classifier_100_seeds.csv`)
| Task | Model | Accuracy | F1 | ROC-AUC (mean +/- sd) |
|---|---|---|---|---|
| Anti-HCV | XGBoost | 0.768 | 0.725 | 0.900 +/- 0.045 |
| Anti-HCV | LightGBM | 0.768 | 0.727 | 0.895 +/- 0.044 |
| Anti-HCV | Random forest | 0.714 | 0.623 | 0.891 +/- 0.046 |
| Anti-HCV | SVM | 0.697 | 0.612 | 0.832 +/- 0.069 |
| Anti-HCV | Logistic regression | 0.703 | 0.657 | 0.794 +/- 0.075 |
| HCV-specific | Random forest | 0.851 | 0.533 | 0.929 +/- 0.034 |
| HCV-specific | XGBoost | 0.876 | 0.656 | 0.920 +/- 0.033 |
| HCV-specific | LightGBM | 0.889 | 0.732 | 0.918 +/- 0.033 |
| HCV-specific | SVM | 0.789 | 0.308 | 0.816 +/- 0.057 |
| HCV-specific | Logistic regression | 0.759 | 0.480 | 0.759 +/- 0.079 |
| Toxicity | Random forest | 0.871 | 0.868 | 0.937 +/- 0.002 |
| Toxicity | XGBoost | 0.844 | 0.836 | 0.921 +/- 0.003 |
| Toxicity | LightGBM | 0.844 | 0.836 | 0.920 +/- 0.003 |
| Toxicity | SVM | 0.846 | 0.846 | 0.916 +/- 0.004 |
| Toxicity | Logistic regression | 0.820 | 0.810 | 0.894 +/- 0.006 |
| NS3/4A | LightGBM | 0.628 | 0.293 | 0.559 +/- 0.107 |
| NS3/4A | XGBoost / RF / SVM / LR | 0.56-0.70 | 0.03-0.17 | 0.41-0.45 (at or below chance) |

Median-like seeds (reproducibility): anti-HCV 45, HCV-specific 3, NS3/4A 79, toxicity 8 (`results/seed_study_clf_v2/chosen_seed.json`; the pipeline's single-run default uses 45 for classifiers). The seed with the highest score is not used, because picking the best seed is cherry-picking. Figures 13-17 show the spread.

### 4.2 Random split vs cluster-aware split (Figure 18, `tables/split_ablation_summary.csv`)
- Best-model test ROC-AUC: anti-HCV 0.97 (random) vs 0.90 (cluster-aware); HCV-specific 0.98 vs 0.93; NS3/4A 0.58-0.71 vs 0.41-0.56.
- Reading: a naive split inflates scores because near-identical peptides sit in both train and test. For NS3/4A the apparent signal disappears entirely, i.e. it was leakage.

### 4.3 Hyperparameter tuning of classifiers (Figure 19)
- Grids: LR C; SVM C, gamma; RF trees, leaf size, max features; XGBoost depth, learning rate, trees; LightGBM leaves, learning rate, trees. Selected on cluster-aware CV of the training split only.
- Test ROC-AUC default to tuned, for example anti-HCV RF 0.920 to 0.937, SVM 0.871 to 0.890, LR 0.881 to 0.868, LightGBM 0.923 to 0.910. Effects are small (about 0.01-0.04) and sometimes negative on the test set. Full table in `tables/classifier_tuning_summary.csv`.

### 4.4 Toxicity model vs pretrained ToxinPred3 (`tables/toxicity_vs_toxinpred3.csv`)
- Same independent test set (2,208 peptides). ToxinPred3 pretrained: accuracy 0.889, F1 0.887, MCC 0.779, ROC-AUC 0.950. Ours (random forest): accuracy 0.876, F1 0.873, MCC 0.753, ROC-AUC 0.938. Ours used 80% of the training data.

### 4.5 Generator architecture sweep (48 configurations; Figures 5-6, `tables/vae_sweep_48_configs.csv`)
- Grid: GRU or LSTM x hidden {64, 128, 256} x latent {16, 32} x dropout {0.1, 0.3} x beta {0.1, 0.5}; score = reconstruction accuracy minus composition and length distances (penalised if validity or novelty < 0.9).
- GRU beat LSTM on average (mean score 0.088 vs 0.045). Larger hidden sizes scored better but raised parameters per training token from 1.5 to 18. Latent size and dropout had small effects. Hidden 128 chosen (best score under 5 parameters per token).

### 4.6 Overfitting study of the generator (`tables/vae_overfitting_comparison.csv`, Figure 25)
- Problem found: the baseline VAE reached a per-peptide training reconstruction loss of about 29 nats against about 49 on validation (gap about 20), still widening during training.
- Compared on 3 seeds each (validation reconstruction loss, lower is better; reconstruction accuracy on test): baseline 45.6 / 0.296; weight decay 1e-4: 46.4 / 0.294 (no help); strong dropout 0.5 and 0.4: 46.1 / 0.288 (gap smaller, 12.3 vs 18.5); pretrained then fine-tuned: 37.5 / 0.375 (-18% loss, +27% accuracy).
- Memorisation check (seed 8, NS3 prompt, 249 samples): without pretraining 48 samples were exact copies of AVPdb peptides and the mean maximum similarity to AVPdb was 0.55; with pretraining 0 copies and similarity 0.15. The baseline's strong response to the NS3 prompt (HCV-specific score 0.91) was therefore partly memorisation; the pretrained model responds more weakly (0.36 to 0.38) but honestly.
- Trade-off: pretrained models control length and charge almost exactly; target steering is weaker. This is why guided generation (4.8) is used for target-directed output.

### 4.7 Generator quality, final pipeline, 20 seeds (mean +/- sd; `tables/vae_seed_study_final.csv`)
| Measure | Value |
|---|---|
| Validity / uniqueness / novelty (not in AVPdb training set) | 1.000 / 1.000 / 1.000 |
| Diversity (1 - mean 3-mer Jaccard) | 0.998 |
| Mean maximum 3-mer similarity to AVPdb | 0.085 +/- 0.003 |
| Test reconstruction accuracy | 0.383 +/- 0.022 (0.296 without pretraining) |
| Composition distance to real data (Jensen-Shannon) | 0.048 +/- 0.008 |
| Length distribution gap (KS statistic) | 0.076 +/- 0.016 |
| Anti-HCV judge, fraction predicted positive: generated (unguided) vs composition-matched random | 0.376 +/- 0.050 vs 0.317 +/- 0.022 |
| HCV-specific judge, same comparison | 0.216 +/- 0.033 vs 0.163 +/- 0.019 |

Median-like VAE seed: 16. Figure 3 compares generated, real held-out, composition-matched random and uniform random peptides.

### 4.7b Controllability (Figure 4, `tables/controllability.csv`, seed 8)
- Requested length 10/14/18/22/25 gave mean length 9.9/13.9/17.9/21.7/24.5; requested net charge -2/0/2/4/6 gave -1.5/0.1/2.0/3.8/5.4; requested GRAVY -2/-1/0/1/2 gave -1.59/-0.86/0.06/0.99/1.84.
- Target prompt, mean HCV-specific score: other-antiviral prompt 0.20; HCV 0.26; HCV + NS3 protease 0.36.

### 4.8 Guided generation (Figure 22, `tables/guidance_summary.json`; 20-seed means)
| Prompt, length 16 | HCV-specific (objective) | Anti-HCV (held-out judge) | Non-toxic (objective) | Max similarity to AVPdb |
|---|---|---|---|---|
| HCV, unguided | 0.257 +/- 0.015 | 0.446 +/- 0.014 | 0.644 +/- 0.024 | 0.084 |
| HCV, guided | 0.584 +/- 0.031 | 0.535 +/- 0.024 | 0.740 +/- 0.016 | 0.114 |
| NS3, unguided | 0.380 +/- 0.041 | 0.568 +/- 0.034 | 0.708 +/- 0.029 | 0.119 |
| NS3, guided | 0.712 +/- 0.032 | 0.687 +/- 0.032 | 0.788 +/- 0.011 | 0.198 |
- All peptides stay unique and novel; length is preserved. The held-out judge (trained on different data and negatives) also rises, which is evidence the search is not only exploiting the objective classifiers. All judges are still trained on AVPdb-derived positives, so this remains a computational result.

### 4.9 Over/underfitting diagnostics for the classifiers (Figures 23-24, `tables/classifier_train_cv_test_gap.csv`)
- Tree models reach about 1.0 ROC-AUC on their training data but cluster-aware CV (about 0.93) and the locked test (about 0.92) agree, so the test score is a consistent estimate and not a collapse. LR and SVM show larger train-test gaps (0.11-0.12) on the small anti-HCV and HCV-specific sets. Toxicity has a small gap (0.01-0.06) because it has 7,000 training peptides.
- Learning curves: anti-HCV test AUC rises from about 0.6-0.78 at 100 peptides to about 0.93 at 300 and then plateaus; HCV-specific plateaus by about 600; toxicity is still rising slowly (0.906 to 0.938), so more data would help a little. NS3/4A stays at about 0.5 whatever the training size while training AUC rises: overfitting on data with no signal; more of the same data would not fix it.

### 4.10 Validation set (18 sequences)
- Pred-AHCP's 18 validation sequences: our random forest classified all 18 correctly in the seed-45 run. With only 18 sequences this is a sanity check, not evidence of accuracy.

## 5. Innovation (what goes beyond the literature we reviewed)
1. A conditional peptide VAE whose prompts steer target (HCV / NS3 protease) and properties (length, charge, hydrophobicity).
2. Transfer learning for small peptide corpora: pretraining on general peptides (with everything similar to the evaluation data removed) cuts validation loss by about 18% and removes the memorisation seen without it.
3. Latent-space search guided by predicted HCV-specificity and non-toxicity, validated on a held-out judge.
4. Cluster-aware splits with matched label and length distributions, plus a measured comparison with random splits (leakage is quantified).
5. An HCV-specific task that removes the "AVPdb vs non-AVPdb" shortcut present in the original anti-HCV benchmark.
6. Capacity-aware model selection (parameters per training token) and explicit over/underfitting diagnostics (train/CV/test gaps, learning curves, train/validation VAE curves).
7. Large reproducibility study: 100 seeds for classifiers, 20 for the generator, median-like seed reported instead of the maximum.

## 6. Limitations (state them plainly in the paper)
1. AVPdb is both the generator corpus and the source of positive labels; judge scores measure resemblance to known antivirals, not activity. All results are computational predictions without wet-lab confirmation.
2. The guided search optimises classifier scores. The held-out judge reduces but cannot remove the risk that the search exploits shared biases of AVPdb-derived classifiers.
3. Pred-AHCP negatives are "other bioactive peptides"; the HCV-specific task reduces but does not remove this bias.
4. NS3/4A data is tiny and dominated by alanine-scan series; the model has no generalisable signal (AUC 0.41-0.56).
5. The 18-sequence validation set is too small for statistics.
6. Classifier CV AUC is slightly optimistic (feature selection fit once on the training split); only the locked-test numbers are unbiased.
7. The VAE still has a train/validation gap (reconstruction loss about 26 vs 41 nats) although it is early-stopped; weaker target steering than the memorising baseline is the price of generalisation.
8. The pretraining corpus contains toxic peptides, so unconditional samples can resemble toxins; the toxicity filter addresses this only approximately (our toxicity model: AUC 0.94).
9. The generator study uses 20 seeds, not 100, because of CPU cost.
10. Length control weakens slightly at the extremes; toxicity labels are database-derived.

## 7. Reading list (check authors, year and venue yourself before citing; some entries may be in your pre-midsem review)
- Kingma and Welling, "Auto-Encoding Variational Bayes", ICLR 2014.
- Bowman et al., "Generating Sentences from a Continuous Space", CoNLL 2016 (KL annealing, word dropout).
- Sohn, Lee and Yan, "Learning Structured Output Representation using Deep Conditional Generative Models", NeurIPS 2015.
- Hochreiter and Schmidhuber, "Long Short-Term Memory", Neural Computation 1997; Cho et al., GRU paper, EMNLP 2014.
- Breiman, "Random Forests", Machine Learning 2001; Chen and Guestrin, XGBoost, KDD 2016; Ke et al., LightGBM, NeurIPS 2017.
- Saraswat et al. 2024, Pred-AHCP (anti-hepatitis C peptide prediction; see https://github.com/PredAHCP/Pred-AHCP for the exact citation).
- iDNS3IP: identification and characterisation of HCV NS3 protease inhibitory peptides, Int. J. Mol. Sci. 2025, 26(11), 5356, DOI 10.3390/ijms26115356.
- Rathore et al., "ToxinPred 3.0: An improved method for predicting the toxicity of peptides", Computers in Biology and Medicine 179, 108926 (2024).
- AVPdb (Qureshi et al., Database 2014) and the sources cited in your pre-midsem review.
- Optional: Hemolytik 2.0 (Singh et al., Chem. Res. Toxicol. 2025, DOI 10.1021/acs.chemrestox.5c00322) as a pointer for future toxicity work.

## 8. Figure map (all in `docs/figures/`)
| File | Use in paper |
|---|---|
| fig01_generator_training_curves | VAE loss: reconstruction vs KL |
| fig02_generator_distributions | generated vs real length and composition |
| fig03_judge_hit_rates | generated vs real vs random baselines |
| fig04_prompt_controllability | control of length, charge, GRAVY, target |
| fig05, fig06 | generator architecture sweep |
| fig07-fig09 | anti-HCV ROC/PR, metrics, feature importance |
| fig10, fig11, fig12 | HCV-specific, toxicity, NS3/4A ROC/PR |
| fig13-fig17 | classifier seed studies |
| fig18_split_ablation_random_vs_cluster | leakage |
| fig19_classifier_tuning_effect | tuning |
| fig20_pipeline_overview, fig21_vae_architecture | diagrams |
| fig22_guided_generation | latent-space search and held-out check |
| fig23_classifier_train_cv_test_gap, fig24_classifier_learning_curves | over/underfitting of classifiers |
| fig25_vae_train_val_gap | VAE generalisation gap |
| dash_generate_results, dash_screen, dash_generate_empty | dashboard screenshots |

## 9. Reproducing or re-running anything
README lists every command. Quick start: `python run.py all --seed 45 --vae-seed 8 --tag final2` (needs the three data folders in `data/raw/`).
