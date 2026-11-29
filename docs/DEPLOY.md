# Deploying the dashboard (Streamlit Community Cloud, free)

The dashboard needs no raw data: everything it loads is in `app/artifacts/` (about 20 MB) and the pinned libraries in `app/requirements.txt`.

## One-time preparation (already done if `app/artifacts/` is in the repo)
1. `python run.py all --seed 45 --vae-seed 8 --tag final4`
2. `python deploy/build_artifacts.py --run results/final4`
3. `git add app/artifacts && git commit -m "Add dashboard artifacts" && git push`

## Deploy
1. Go to https://share.streamlit.io and sign in with the GitHub account that owns the repo; allow access to private repositories when asked.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Repository `khushi-goyal23/HCVpipeline`, branch `main`, main file path `app/app.py`.
4. Open **Advanced settings** and choose **Python 3.11**.
5. Deploy. The first build takes a few minutes (installs PyTorch CPU). You get a URL like `https://<name>.streamlit.app`; Settings > Sharing controls who can open it.

## Notes
- The libraries are pinned because the saved classifiers only load under the scikit-learn version that trained them (1.7.2).
- The app uses CPU only; one generation with optimisation takes about 20 seconds.
- The page repeats that outputs are computational predictions. Keep that line if you share the URL.
- Licences: the app ships trained models and a list of AVPdb sequences (for the novelty check), not the raw datasets. Check the Pred-AHCP and ToxinPred3 terms before making the app public.
- Alternative host: Hugging Face Spaces (Streamlit template) with the same files.
