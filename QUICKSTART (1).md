# EarlySignal — Quick Start

## Setup (do this first)

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

That's it — `train_model.py` already ran successfully here, getting **97.4% accuracy** and **0.998 ROC-AUC** on held-out test data. It trains in under 2 seconds.

It will:
1. Load the Wisconsin Breast Cancer dataset (built into scikit-learn, no download)
2. Train a RandomForest classifier
3. Save `model.joblib`, `feature_names.joblib`, `example_patients.csv`, `full_dataset.csv`

Then `streamlit run app.py` opens the demo in your browser with three tabs:
- **Risk Score** — pick a preset patient or drag sliders, see risk %, triage band, and which features drove the score
- **Data Explorer** — feature importance chart + correlation heatmap ("dozens of correlations")
- **About & Safety** — the responsible-AI disclaimer panel

## Verified working right now
Preset examples produce cleanly separated scores:
- Low-risk examples: 1.4% and 0.7% risk
- High-risk examples: 95.9% and 100% risk

This is your guaranteed demo moment — lead with these presets first.

## What to customize tonight/tomorrow
- `app.py` line with `KEY_FEATURES` — change which sliders show up for the "Adjust manually" mode
- `followup_table` in `app.py` — rewrite the educational follow-up text in your own words
- Page title/icon in `st.set_page_config` — make it yours
- Add your team name/logo to the sidebar (`st.sidebar.title`)

## If you want the stretch goal (image tab) later
Only attempt this if the core app above is fully solid and rehearsed.
`pip install medmnist` and add a 4th tab loading `BreastMNIST` — ask for this scaffold separately once the base demo is locked in.

## If something breaks
- "FileNotFoundError: model.joblib" → you forgot to run `python train_model.py` first
- Streamlit not found → re-run `pip install -r requirements.txt`
- Blank/broken chart → check you haven't renamed a column in `train_model.py` without updating `app.py`
