# Machine Learning Applications in Modeling Semiconductor Supply Chain Trends and Shortages

This project forecasts monthly global chip sales 1, 3 and 6 months ahead and flags months of high supply-chain pressure. 

I tested eleven models with an expanding-window walk-forward design that respects data release delays. A lightly tuned LightGBM model had the lowest 1- and 6-month error, and a simple average of models was best at 3 months. A persistence model flags ongoing stress better than LightGBM. All models fail after 2023, when sales rose far beyond anything in training. I also built a newsletter tool in which a local language model drafts a report from a facts table and a validator checks the draft.

This file explains how to set the project up and run it, and where it is likely to go wrong. Please read the section on data first, because the project can run without the real data and then give different numbers.

## 1. What is in this folder

| File | What it does |
|---|---|
| `config.py` | Paths, FRED series IDs, release lags, test windows and the stress threshold |
| `ingest.py` | Loads WSTS, FRED and GSCPI into one monthly table, or builds a synthetic table |
| `features.py` | Shifts each series by its release lag, builds features and targets |
| `models.py` | Model builders: ETS, SARIMA, ridge, LightGBM, random forest, LSTM, ensembles |
| `evaluate.py` | Walk-forward test, Diebold–Mariano tests, regime test, ablation, stress classifier, SHAP |
| `report_tables.py` | Builds extra paper tables (RMSE by period, stress prevalence, warning lead times) from the results files |
| `newsletter.py` | Facts table, writer (local LLM or plain template), validator, draft files |
| `main-2.ipynb` | Runs everything in order and shows the results |
| `requirements-2.txt` | Python packages |
| `conftest.py`, `test_*.py` | Tests, run with `pytest` |

Run everything from the folder that holds `config.py`. The modules import each other by name, and `config.py` decides where data and reports go.

## 2. Setup

**Python.** Use Python 3.9 or newer. I did not record the exact version I used.

**Packages.** Install the requirements file, then two extra packages that it does not list:

```
pip install -r requirements.txt
pip install openpyxl torch
```

- `openpyxl` is needed to read the New York Fed's GSCPI spreadsheet.
- `torch` is listed as optional, but the tables need it. Without it the LSTM is skipped, and the two ensembles are built from fewer models, so Table 3 will not match. A CPU-only install is enough.

**Local language model (only for the newsletter).** The paper's newsletter used Llama 3.1 8B through Ollama.

1. Install Ollama from ollama.com.
2. Run `ollama pull llama3.1:8b`.
3. Start it with `ollama serve`, or let the notebook do it.

If you do not want to install it, skip this step. The newsletter then falls back to a plain template (see section 6).

## 3. Data

The project uses three sources.

| Source | Series | How it arrives |
|---|---|---|
| WSTS | Monthly global chip sales (the target) | **You supply it by hand** |
| FRED | `IPG3344S`, `PCU334413334413`, `AMTMTI`, `AMTMVS`, `AMTMNO` | Downloaded with `fredapi` |
| NY Fed | GSCPI | Downloaded from the NY Fed website |

**WSTS sales.** WSTS has no free download interface, so the project cannot fetch it. Put a file at `data/raw/wsts_monthly.csv` with two columns, `date` and `chip_sales`. Values must be raw monthly sales in USD billions, not 3-month averages. The paper's file runs from 2003-01 to 2026-09. I have not included it here.

**FRED key.** FRED requires a free API key (fred.stlouisfed.org). Set it as an environment variable:

```
export FRED_API_KEY=your_key_here
```

The first settings cell of `main.ipynb` also sets this variable in plain text. If you run the notebook, replace that value with your own key, and do not share the notebook with a key in it.

**The synthetic fallback.** If the WSTS file or the FRED key is missing, `ingest.py` prints a message and builds a synthetic table instead. It does not stop. The notebook then runs to the end and produces numbers that look normal but mean nothing about chips. Before you trust any result, check that this file says `real`:

```
cat data/processed/data_kind.txt
```

Synthetic data is useful for testing the code, and for nothing else. Every result in the paper uses the real series.

**Caching.** Downloads are saved in `data/raw/` with a timestamp and SHA-256 hash in `data/raw/manifest.json`. Add `--refresh` to download again. FRED and GSCPI values are revised over time, so a fresh download will not match the paper exactly (see section 7).

## 4. Running the project

### Option A: the notebook

Open `main-2.ipynb` and run the cells in order. The settings cell has three switches:

- `FAST = True` uses 5 Optuna trials and refits every 6 months. The notebook comment estimates about 4 minutes. The paper used this setting. `False` uses 40 trials and refits every 3 months, which takes much longer; I have not timed it.
- `USE_SYNTHETIC = False` tries real data first.
- `USE_LLM = True` uses the local model for the newsletter. Set it to `False` to use the template.

The second cell starts `ollama serve`. If Ollama is already running, that cell may print an error you can ignore. If Ollama is not installed, skip that cell and set `USE_LLM = False`.

### Option B: the command line

```
python ingest.py                 # add --synthetic to force fake data
python features.py
python evaluate.py --fast        # add --skip-ablation to save time
python report_tables.py
python newsletter.py --backend ollama
python -m pytest -q
```

Run them in this order. Each step reads the files the one before it wrote.

## 5. What you get

| Output | Contents |
|---|---|
| `data/processed/raw_panel.csv`, `panel.csv` | The joined monthly table and the features and targets |
| `reports/results/regression_results.csv` | RMSE, MAPE and relative MAE for each model and horizon |
| `reports/results/diebold_mariano.csv` | DM tests against the best baseline |
| `reports/results/regime_test.csv` | RMSE by period, walk-forward and frozen at 2019 |
| `reports/results/ablation.csv` | LightGBM without the macro group |
| `reports/results/stress_classification.csv`, `stress_lead_times.csv` | Stress scores and warning lead times |
| `reports/results/shap_importance.csv` | Mean absolute SHAP values, calm and shock |
| `reports/results/paper_tables.md`, `.tex` | Extra tables from `report_tables.py` |
| `reports/figures/` | Forecast and SHAP plots |
| `reports/newsletters/` | Draft reports (`.md`, `.html`), the facts used, and `validation_log.jsonl` |

To check that your run matches the paper, look at `regression_results.csv`. With the real data and the fast setting, LightGBM should be near 0.077, 0.136 and 0.182 (RMSE of log sales at 1, 3 and 6 months), and the model average near 0.080, 0.131 and 0.184. Small differences are normal. Library versions and hardware change the trees and the LSTM slightly, and both use a single seed (42). A refreshed download of revised data can also shift the numbers. Large differences usually mean the synthetic fallback was used.

## 6. The newsletter

The newsletter works in three steps: a facts table built from the models, a writer, and a validator that checks every number and citation. The writer may use only what is in the facts table and the headlines. The validator rejects a draft that contains a number not in the facts, a citation to a headline that does not exist, or a forecast horizon label that does not match the facts. A rejected draft is retried up to twice, then replaced by a plain template. Every draft is marked pending human review.

Things to know before running it:

- **Default backend.** The default writer is Anthropic's API, which needs `ANTHROPIC_API_KEY` and costs money. The paper's issues used Ollama. Choose it with `--backend ollama` or `LLM_BACKEND=ollama`. The `LLM_MODEL` setting in `config.py` applies only to the Anthropic backend.
- **No writer available.** If the chosen backend is not running or has no key, `newsletter.py` uses the template and says so.
- **Headlines.** `newsletter.py` reads live news headlines from an RSS feed, so the latest issue changes from day to day. For a backtest issue (`--asof 2022-06-01`), the command line also fetches today's headlines, which would not have existed then. The notebook avoids this by giving backtest issues no headlines. To do the same on the command line, pass `--news-file` with a JSON list of headlines dated before the issue.
- **Repeatability.** A language model at low temperature is still not exactly repeatable, so two runs can give different wording. Numbers come from the facts table and should not change.
- **What the validator misses.** It does not check whether a sentence says "higher" or "lower" correctly, whether units are right, or whether a date is right. A person must read every draft.

## 7. Known limits

- **Revised data.** FRED values and the GSCPI are the latest revised values, not real-time vintages, so the scores may be slightly optimistic. ALFRED vintages are a next step.
- **Light tuning.** Hyperparameters were tuned once per horizon on the initial training window with 5 trials, then held fixed. I used the fast setting for every reported result.
- **Few stress episodes.** The stress label has only four onsets (2020-02, 2020-12, 2026-04, 2026-08), so the stress results rest on few episodes.
- **No feature groups for trade and company data.** The code can use them, but I did not ingest them. The ablations for those groups show no change for that reason.
- **Differences are mostly not significant.** At 6 months LightGBM beats the best baseline by about 6% (p = 0.08).
- **Not done yet.** Per-period significance tests, forecast interval coverage and bias checks, and a drift baseline.


