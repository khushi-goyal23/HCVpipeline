# Setting up the project on your own computer

## 0. Accept access
- Open the email invitation from GitHub (or github.com/khushi-goyal23/HCVpipeline) and click **Accept invitation**. You need a free GitHub account.

## 1. Install (once)
- **Git**: https://git-scm.com/downloads
- **Python 3.10 or 3.11**: https://www.python.org/downloads (tick "Add Python to PATH" in the installer)
- **VS Code**: https://code.visualstudio.com

## 2. Clone the project
In VS Code press `Ctrl+Shift+P`, type **Git: Clone**, paste `https://github.com/khushi-goyal23/HCVpipeline.git`, choose a folder (for example `D:\Projects`), and open it. Sign in to GitHub in the browser window that appears.
Or in a terminal:
```
git clone https://github.com/khushi-goyal23/HCVpipeline.git
cd HCVpipeline
```

## 3. Create an environment and install libraries
In the VS Code terminal (`Ctrl+``), from the project folder:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
(The first install takes a few minutes. Do this once.)

## 4. Add the data (it is not in GitHub)
Get the data folder from Khushi (Drive link or USB) and copy its contents so you have:
```
data/raw/AVPdb_data.tsv
data/raw/predahcp/P_N.csv
data/raw/predahcp/Validation.csv
data/raw/toxinpred3/train_pos.csv, train_neg.csv, test_pos.csv, test_neg.csv
```
Do not commit `data/`, `results/` or `model/`; they are git-ignored.

## 5. Look at the project without running anything
- Dashboard (live): use the link Khushi shares.
- Everything for the paper: `docs/PAPER_BRIEF.md` (facts, numbers, structure), `docs/figures/` (all plots and diagrams), `docs/tables/` (all result tables).
- How the code is organised: `README.md`.

## 6. Run it yourself (optional)
```
python run.py all --seed 45 --vae-seed 8 --tag mytest     # whole pipeline, about 15 minutes the first time
streamlit run app/app.py                                   # dashboard on your computer
```
Longer studies (100 seeds, sweeps) are listed in `README.md`; run them in the background with `nohup` only on a machine that stays on.

## 7. Getting updates and sharing changes
```
git pull                                  # get the latest from GitHub
git add -A
git commit -m "describe your change"
git push                                  # send your change
```
Pull before you start working each day, so you do not overwrite each other.
