# Existing vs. Learned ECG Features for Heart Disease Prediction

EC 503 Learning from Data, Boston University, Fall 2026
Hanwei Fu, Charles Herman, Anagh Sinha

**Question.** Can a 10-second, 12-lead ECG tell which patients need a heart ultrasound
(echocardiogram)? We treat two conditions as separate yes/no classification problems:

| Condition | Meaning | Label column |
|---|---|---|
| **Weak pumping** | the heart pumps out 45% or less of its blood per beat (LVEF ≤ 45%) | `lvef_lte_45_flag` |
| **Thick heart wall** | the left-ventricle wall is 1.3 cm or thicker (LVWT ≥ 1.3 cm) | `lvwt_gte_13_flag` |

We compare **existing ECG features**, which a cardiologist can read and name (intervals,
wave heights, axes), with **deep-learning features** taken from the pretrained ECG-FM model.
Every feature set uses the same patients, the same splits and the same nine classifiers.

## Main results (test split, 4,825 patients never used for training)

| Feature set | Weak pumping AUROC | Thick wall AUROC |
|---|---|---|
| ECG device features (4) | 0.771 | 0.654 |
| Existing features (40) | 0.850 | 0.724 |
| Deep-learning features, top 40 by PCA | 0.866 | 0.714 |
| Existing + deep-learning (80) | 0.874 | 0.730 |
| Deep-learning features, all 768 | **0.888** | **0.738** |

- **Weak pumping:** the deep-learning features do better than the existing ones.
- **Thick wall:** the 40 existing features are statistically as good as the 768 deep-learning
  numbers (paired bootstrap).
- **The features matter more than the classifier.** Within one feature set the nine
  classifiers differ by at most 0.03 AUROC; changing the features moves it by up to 0.12.

## Repository structure

```
.
├── README.md                     this file
├── environment.yml               main conda environment (features, experiments, figures)
├── pyproject.toml                makes src/ecgpipe installable with "pip install -e ."
│
├── src/ecgpipe/                  the methods (a small Python package)
│   ├── paths.py                  where the data, model weights and results live
│   ├── markers.py                the 40 existing features measured from one ECG
│   ├── ecgfm.py                  ECG-FM: preprocessing, model loading, embeddings
│   ├── features.py               loads the 5 feature sets; preprocessing fitted on train only
│   ├── models.py                 the 9 classifiers and the settings tried for each
│   └── evaluation.py             AUROC and other metrics, thresholds, bootstrap intervals
│
├── scripts/                      the pipeline, run in this order
│   ├── 01_make_split_csvs.py     clean label table per split (drops ECGs without echo values)
│   ├── 02_extract_markers.py     40 existing features for every ECG             (CPU)
│   ├── 03_embed_ecgfm.py         768 deep-learning features for every ECG       (GPU)
│   ├── 04_fit_pca.py             768 -> top 40 with PCA, fitted on train only
│   ├── 05_run_experiments.py     90 models, ablations, interpretability          (CPU)
│   └── 06_make_figures.py        report figures and LaTeX tables (written to docs/report/)
│
├── jobs/                         SCC batch-job files for the long steps
│   ├── extract_markers.qsub      step 2
│   ├── embed_ecgfm.qsub          step 3 (1 GPU)
│   ├── run_experiments.qsub      steps 5 and 6
│   ├── run_on_gpu.sh             run a command on a GPU one of our jobs already holds
│   └── gpu_attach.sh             helper used by run_on_gpu.sh
│
├── setup/                        one-time environment setup on the SCC
│   ├── setup_env.sh              main environment "ecgpipe"
│   └── setup_ecgfm_env.sh        separate environment "fairseq" for ECG-FM
│
└── data/                         only a README; the restricted data is linked here (see below)
```

**How the pieces fit together.** Each script in `scripts/` is short: it handles reading,
writing and command-line options. The methods themselves live in `src/ecgpipe/`. For
example, `02_extract_markers.py` reads the ECGs and writes a table, while the feature
definitions are in `ecgpipe/markers.py`. The experiment script combines `features.py`
(data and preprocessing), `models.py` (classifiers) and `evaluation.py` (metrics).

| Name in the code | Name in the report and slides |
|---|---|
| `machine4` | ECG device features (4) |
| `markers40` | existing features (40) |
| `ecgfm40` | deep-learning features, top 40 (PCA) |
| `combined` | existing + deep-learning (80) |
| `ecgfm768` | deep-learning features, all 768 |

## Data

We use **EchoNext v1.1.1** from PhysioNet: about 100,000 ECGs, each linked to an
echocardiogram. Access requires a credentialed PhysioNet account and a signed data-use
agreement. For that reason **this repository contains no data and nothing derived per
patient**.

After downloading the data, link the folder into the repository once:

```bash
ln -sfn /path/to/echonext data/echonext       # or: export ECHONEXT_DIR=/path/to/echonext
```

Facts about the data that the code relies on:
- Waveforms are `(n_ecgs, 1, 2500, 12)`: 10 s at 250 Hz, 12 leads, standard lead order assumed.
- Amplitudes are normalised by the dataset, so voltages are relative units, not millivolts.
- A missing echo value is stored with a flag of 0 (the same as "healthy"); step 1 removes those ECGs.
- We use the official train / validation / test splits. No patient appears in two of them.

Our second dataset, **LUDB** (PhysioNet: 200 ECGs with wave boundaries marked by
cardiologists), was used only to check that our wave detection finds the waves in the
right places: F1 of 92–99% for heartbeats and QRS, and 72.6% for the T-wave end.

## How to reproduce

Run all commands from the repository root on the BU SCC.

```bash
# 0. one-time setup (two batch jobs)
qsub -P ec500wc -l h_rt=02:00:00 -pe omp 4 -cwd setup/setup_env.sh
qsub -P ec500wc -l h_rt=02:00:00 -pe omp 4 -cwd setup/setup_ecgfm_env.sh
module load miniconda && conda activate /projectnb/ec500wc/projects/project_team_10/$USER/envs/ecgpipe

# 1. label tables
python scripts/01_make_split_csvs.py

# 2. the 40 existing features (a few minutes per split on 4 cores)
for s in train val test; do qsub -v SPLIT=$s jobs/extract_markers.qsub; done

# 3. ECG-FM deep-learning features on a GPU (about 7 minutes for all splits)
for s in train val test; do qsub -v SPLIT=$s jobs/embed_ecgfm.qsub; done

# 4. PCA: 768 -> top 40
python scripts/04_fit_pca.py

# 5 + 6. all experiments, then figures and tables (about 3 hours on 4 cores)
qsub jobs/run_experiments.qsub
```

For a fast end-to-end check, `python scripts/05_run_experiments.py --quick` uses only
3,000 training ECGs and writes to `outputs/results/quick/`. Every step uses a fixed random
seed, so re-running gives the same numbers.

## Method in short

1. **Labels and splits** (`01`): keep ECGs that have both echo values; official patient-separated splits.
2. **Existing features** (`02`, `ecgpipe/markers.py`): band-pass filter, beat detection, a median
   beat per lead, then 40 measurements (rhythm, intervals, wave heights, voltage criteria, axes).
3. **Deep-learning features** (`03`, `04`, `ecgpipe/ecgfm.py`): the frozen ECG-FM transformer
   gives 768 numbers per ECG; PCA keeps the top 40 directions (71% of the variance).
4. **Preprocessing** (`ecgpipe/features.py`): fill missing values with the training median and
   add "was missing" flags, clip outliers to the training 0.5–99.5% range, then z-score.
   Every step is fitted on the training split only.
5. **Classifiers** (`ecgpipe/models.py`): logistic regression, LDA, linear SVM, k-NN, RBF SVM,
   random forest, AdaBoost with stumps, gradient-boosted trees, and a small neural network.
   Settings are chosen on validation, and the chosen model is tested once.
6. **Evaluation** (`ecgpipe/evaluation.py`): AUROC, AUPRC, balanced accuracy, sensitivity at
   90% specificity, bootstrap 95% intervals and paired bootstrap comparisons.

## Software and hardware

Python 3.10, NumPy, pandas, SciPy, scikit-learn, Matplotlib and joblib. ECG-FM also needs
PyTorch and fairseq-signals. Step 3 downloads the pretrained ECG-FM weights from Hugging Face
(`wanglab/ecg-fm`, file `mimic_iv_ecg_physionet_pretrained.pt`). Everything ran on the BU
Shared Computing Cluster: one GPU for step 3 and 4 CPU cores for the other steps.
