# Paper brief (facts and structure, not prose)

This file gives you every fact, number and figure you need for the final paper. It deliberately contains **no paragraphs to copy**: the instructions say the paper must be in your own words, and Turnitin checks AI score (< 20%) and similarity (< 15%). Write each section yourself from the bullets.

## 0. Submission checklist (deadline 28 Nov 2026; 20% of marks lost per day late)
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
- Character-level sequence VAE over 20 amino acids + padding/start/end tokens. Encoder: embedding (16), GRU, linear layers for mean and log-variance of a 16-dim latent. Decoder: GRU initialised from the latent through a linear layer, then a softmax over the vocabulary.
- Loss = reconstruction cross-entropy + beta x KL. KL annealed linearly over the first 20 epochs to beta = 0.1; 20% character dropout on decoder inputs; dropout 0.3; Adam, lr 0.003, batch 64, early stopping on validation loss.
- **Conditional version:** a 5-number condition vector (length/50, net charge/10, GRAVY/4.5, HCV flag, NS3 flag) is concatenated to the encoder state and to the latent before decoding. At generation time you choose the prompt.
- Size: 122,567 trainable parameters, 29,921 training tokens (4.1 parameters per token). GRU chosen over LSTM from the sweep; hidden size 128 chosen as the best trade-off with at most about 5 parameters per training token. This addresses the professor's point on parameters vs inputs.
- Sampling: draw a latent from N(0, I), decode token by token with temperature 1.

**3.5 Screening and filtering (`run.py`, `src/screen.py`)**
- Generated peptides are scored by the four classifiers (anti-HCV, HCV-specific, NS3/4A, toxicity). Filters: length 10-25, not already in AVPdb, 3-mer similarity to AVPdb below 0.8, predicted toxicity below 0.5. Scores are kept separate, never merged into one number.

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

### 4.5 Generator hyperparameter sweep (48 configurations; Figures 5-6, `tables/vae_sweep_48_configs.csv`)
- Grid: GRU or LSTM x hidden {64, 128, 256} x latent {16, 32} x dropout {0.1, 0.3} x beta {0.1, 0.5}.
- Generation score = test reconstruction accuracy minus composition distance minus length distance (penalised if validity < 0.9 or novelty < 0.9).
- Findings: GRU beat LSTM on average (mean score 0.088 vs 0.045; reconstruction accuracy 0.263 vs 0.180). Bigger hidden size scored better (mean 0.033, 0.074, 0.093 for 64, 128, 256) but parameters per training token rose from 1.5 to 18. Latent size and dropout had small effects. Chosen: GRU, hidden 128, latent 16, dropout 0.3, beta 0.1 (4.3 parameters per token, rank 3 overall and best under 5 parameters per token).

### 4.6 Generator quality (Figures 1-3, `tables/vae_*_20_seeds.csv`)
| Measure (mean over 20 seeds) | Unconditional | Conditional |
|---|---|---|
| Validity | 0.990 +/- 0.004 | 0.995 +/- 0.002 |
| Uniqueness | about 0.99 | see csv |
| Novelty (not in training set) | 0.991 +/- 0.003 | 0.998 +/- 0.003 |
| Diversity (1 - mean 3-mer Jaccard) | 0.997 | 0.998 |
| Composition distance to real data (Jensen-Shannon) | 0.038 +/- 0.004 | 0.058 +/- 0.010 |
| Length distribution gap (KS statistic) | 0.182 +/- 0.030 | 0.105 +/- 0.021 |
| Test reconstruction accuracy | 0.287 +/- 0.024 | 0.296 +/- 0.018 |
| Anti-HCV judge: fraction predicted positive, generated | 0.435 +/- 0.027 | 0.384 +/- 0.047 |
| Same, composition-matched random peptides | 0.299 +/- 0.022 | 0.297 +/- 0.014 |
| HCV-specific judge: positive fraction, generated vs random | n/a | 0.196 +/- 0.036 vs 0.140 +/- 0.013 |

Median-like VAE seeds: unconditional 8, conditional 16.
Baselines in Figure 3: generated vs real held-out AVPdb peptides vs composition-matched random vs uniform random peptides. The NS3/4A judge scores generated and random peptides alike, which confirms it carries no signal.

### 4.7 Controllability of the conditional model (Figure 4, `tables/controllability.csv`)
- Requested length 10/14/18/22/25 gave mean generated length 10.7/13.0/15.9/19.0/21.6: monotone, but compressed at the long end (mean absolute error 1.6 to 3.6 residues).
- Requested net charge -2 to 6 gave mean charge -1.4/0.2/1.8/3.4/5.1; requested GRAVY -2 to 2 gave -1.64/-0.92/-0.06/0.82/1.68. Monotone control.
- Target prompt, mean HCV-specific score: other-antiviral prompt 0.21; HCV 0.27; HCV + NS3 protease 0.56.

### 4.8 Validation set (18 sequences)
- Pred-AHCP's 18 validation sequences: our random forest classified all 18 correctly in the seed-45 run. With only 18 sequences this is a sanity check, not evidence of accuracy.

## 5. Innovation (what goes beyond the literature we reviewed)
1. A conditional peptide VAE whose prompts steer both target (HCV / NS3 protease) and properties, so that "target-specific", "length 10-25" and "property-based" requests are served by the model itself.
2. Cluster-aware splits with matched label and length distributions, plus a measured comparison with random splits (leakage is quantified, not just mentioned).
3. An HCV-specific task (HCV vs other-virus antivirals) that removes the "AVPdb vs non-AVPdb" shortcut present in the original anti-HCV benchmark.
4. Capacity-aware model selection: parameters per training token reported and used in model choice.
5. Large-scale reproducibility study: 100 seeds for classifiers, 20 for the generator, with the median-like seed reported instead of the maximum.
6. Generator evaluation against random baselines with several complementary metrics, instead of reporting one accuracy number.

## 6. Limitations (state them plainly in the paper)
1. AVPdb is both the generator corpus and the source of positive labels; judge scores measure resemblance to known antivirals, not wet-lab activity. All scores are computational predictions.
2. Pred-AHCP negatives are "other bioactive peptides", so the anti-HCV task partly learns "AVPdb-like"; the HCV-specific task reduces but does not remove this.
3. The NS3/4A data is tiny and dominated by alanine-scan series; there is no generalisable signal.
4. The 18-sequence validation set is too small for statistics.
5. Feature selection is fit once on the training split, so CV AUC is slightly optimistic; only the locked-test numbers are unbiased.
6. Reconstruction accuracy is low (about 0.3): the decoder carries much of the information.
7. Length control weakens at the long end.
8. The generator study uses 20 seeds, not 100, because of CPU cost.
9. Toxicity labels come from a database; our model used 80% of the training set per seed.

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
| fig01_generator_training_curves | training loss, reconstruction vs KL |
| fig02_generator_distributions | generated vs real length and amino acid composition |
| fig03_judge_hit_rates | generated vs real vs random baselines |
| fig04_prompt_controllability | control of length, charge, GRAVY, target |
| fig05_vae_sweep_hyperparameter_effects, fig06_vae_capacity_vs_quality | generator hyperparameter study |
| fig07-fig09 | anti-HCV ROC/PR, metrics, feature importance |
| fig10, fig11, fig12 | HCV-specific, toxicity, NS3/4A ROC/PR |
| fig13-fig17 | seed studies |
| fig18_split_ablation_random_vs_cluster | leakage |
| fig19_classifier_tuning_effect | tuning |
You will also want an architecture diagram of the VAE and a pipeline flow diagram; draw these yourself (they are not generated by the code).

## 9. Reproducing or re-running anything
README lists every command. Quick start: `python run.py all --seed 45 --vae-seed 8 --tag final2` (needs the three data folders in `data/raw/`).
