# Zomato Order Intelligence Platform

This synthetic delivery project estimates arrival times, flags orders for confirmation and answers support questions from a small policy collection. It also evaluates customer groups, unusual baskets and recommendations. The service uses the two saved Part B pipelines and the reviewed Part D configuration.

## How the repository fits together

| Path | Use |
| --- | --- |
| `data/` | Original generator, eight outputs, order splits and evaluation questions |
| `src/` and `scripts/` | Importable data and modelling code, then runnable programs for A through E |
| `experiments/` and `models/` | Model comparisons, training sweep, evaluations, fitted files and operating rules |
| `app/`, `guardrails/` and `prompts/` | API, local support models, input and response checks |
| `mlops/` and `tests/` | Gates, drift, monitoring and executable checks |
| `reports/` and `docs/` | Results, model cards, decisions and verification log |

Follow A, B1, B2, B3, C, D and E below from the root. Start a fresh process for each command. Use only trusted model files because joblib can execute code. For a service-only check using the saved artefacts, set up Python as in A, rebuild the index as in D and run E. Training again replaces saved artefacts.

Part A follows 12,400 rows of synthetic order data through cleaning and a stratified split. The audit asks how delivery times vary with weather and city, and whether cancellations are associated with payment method.

For model training, use `data/train.csv` and fit the missing-value rules inside each validation fold. The audit uses `data/train_imputed.csv` so that the pandas and NumPy calculations cover exactly the same orders. Reserve `data/test.csv` for final evaluation.

Part B compares checkout ETA models, estimates cancellation risk and tests a small neural network against the selected classifier. The restaurants, customers, orders and policies are fictional.

Part C groups customers by behaviour, checks orders for unusual baskets and ranks restaurants for a separate panel of users.

## Reproduce Part A

Run from the repository root using CPython 3.12 on CPU. The verification environment used Python 3.12.16 on Linux. Direct dependencies are pinned in `requirements.txt`. The generator retains its supplied random states. Other random operations use seed 42. Keep Python assertions enabled.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install uv==0.13.15
python -m uv pip install --torch-backend cpu -r requirements.txt
python -m pip check
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python tests/partA_checks.py
```

Use the CPU backend shown above to resolve the pinned CPU wheel. The tested stack uses PyTorch 2.8.0+cpu on Linux x86-64. Plain pip with only its default index may fail to locate this wheel.

In Windows PowerShell, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. Set `$env:PYTHONPATH = "."` once and run the Python commands without the inline `PYTHONPATH=. ` prefix.

| Command after environment setup | One output line from the tested CPU run |
| --- | --- |
| `python data/generate_data.py` | orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400 |
| `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | Part A passed \| cleaned=11960 \| train=9568 \| test=2392 \| imputed gaps=0 \| NumPy checks passed |
| `PYTHONPATH=. python tests/partA_checks.py` | Part A checks passed |

The audit updates the tables in `reports/partA_data_audit.md` and preserves the discussion below `<!-- Personal analysis -->`. The Colab commands and results are in `docs/verification_log.md`.

## Reproduce Part B1

Use the same environment and install the current requirements before running these commands. On Linux x86-64 the project uses the CPU-only XGBoost wheel. The Part A data files are already tracked. If starting from raw data, run Part A first.

```bash
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python tests/eta_checks.py
```

| Command | One output line from the Linux CPU verification |
| --- | --- |
| `PYTHONPATH=. python scripts/partB_eta.py` | ETA \| Lasso \| RMSE=6.106331 min \| reduction=58.6001% \| log rows=66 |
| `PYTHONPATH=. python tests/eta_checks.py` | ETA checks passed |

The first command fits candidates, ranks them by shuffled five-fold training RMSE and refits the winner. The separate 80/20 split inside training supplies validation scores, the forest comparison and the XGBoost early-stopping diagnostic. The holdout test file first enters the workflow after selection. The second command checks the log, reproduces the winning validation score and tests the artifact on individual rows.

| Path | Contents |
| --- | --- |
| `src/features.py` | Checkout input list, restaurant lookup, time features, training counts, fixed distance bins and preprocessing |
| `src/eta_search.py` | Search spaces, shared folds, forest importance and separate XGBoost stopping fit |
| `src/eta.py` | Linear diagnostics, refit, held-out evaluation and experiment logging |
| `src/eta_report.py` | Tables and interpretation section of the ETA report |
| `reports/partB_eta_model.md` | Generated audit of the estimate at checkout |
| `experiments/experiment_log.csv` | One row per configuration, a stopping diagnostic and the single `FINAL` record |
| `models/eta_pipeline.joblib` | Trained estimator with the feature function and fitted transformations |

The joblib pipeline looks up the catalogue in `data/restaurants.csv`. Keep the file and `src/features.py` available. The report records separate hashes for the training CSV and the fitted model. Matching hashes confirm the file contents. Only load trusted model files.

The run replaces the previous log and model together. It also updates the measured report sections while preserving commentary below `<!-- Personal analysis -->`. Review that commentary again whenever the results change.

## Reproduce Part B2

Use the pinned CPU environment above, including imbalanced-learn and SHAP. The classifier flags orders for a confirmation call at checkout. Run these commands after Part A and B1.

```bash
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python tests/cancel_checks.py
```

| Command | One output line from the Linux CPU verification |
| --- | --- |
| `PYTHONPATH=. python scripts/partB_cancel.py` | Cancel \| XGBoost \| threshold=0.66 \| test PR-AUC=0.264099 \| INR/1000=5919.73 |
| `PYTHONPATH=. python tests/cancel_checks.py` | Cancellation checks passed |

The first command regenerates the measured sections of `reports/partB_cancel_risk.md` and saves the pipeline and call threshold together. It preserves analysis after `<!-- Personal analysis -->` on subsequent runs. Recheck the analysis after changing any inputs. The tests refit the winning configuration on all five training folds, rebuild the costs and compare the saved model with the report.

| File | Role |
| --- | --- |
| `src/cancel.py` | Fit the five candidates, rank by mean average precision and save the selected pipeline before opening the test file |
| `src/cancel_metrics.py` | Verify the confusion-matrix arithmetic and apply the INR cost rule |
| `src/cancel_audit.py` | Check imbalance, run the isolated leakage demonstration and compare logistic and tree predictions |
| `src/cancel_explain.py` | Check XGBoost margins and find the largest signed effects |
| `src/cancel_report.py` | Write the tables, decision rules and analysis section |
| `experiments/cancel_cv_folds.csv` | Validation scores and sampling counts for each training fold and model |
| `experiments/cancel_cost_sweep.csv` | Every training cutoff and its cost |
| `models/cancel_pipeline.joblib` | Checkout features, fitted transformers and classifier |
| `models/cancel_threshold.json` | Alert threshold, tie rule, costs and SHA-256 digests |

The checkout function uses the same stored-count design and restaurant catalogue as ETA. The cancellation model excludes actual preparation time and assigned rider load. Weighted classifier scores are used for ranking. The chosen threshold depends on the assumed costs and can change if these costs change.

## Reproduce Part B3

### Check the submitted Colab run

Run this command first to verify the saved weights, validation cutoff and test tables without retraining.

```bash
PYTHONPATH=. python tests/neural_checks.py
```

### Train and replay on the same runtime

Run these commands in order in a fresh copy. Training replaces the Stage 3 checkpoint, decision file, CSVs and measured report tables. The same-runtime replay uses a temporary checkpoint. Stage 2 files stay unchanged.

```bash
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python tests/neural_checks.py --replay
```

| Command | Observed output |
| --- | --- |
| `PYTHONPATH=. python tests/neural_checks.py` | Neural checks passed |
| `PYTHONPATH=. python scripts/partB_neural.py` on Colab | Neural \| best epoch=15 \| stopped=23 \| test PR-AUC=0.211274 \| INR/1000=6408.86 |
| `PYTHONPATH=. python scripts/partB_neural.py` on the local CPU | Neural \| best epoch=15 \| stopped=23 \| test PR-AUC=0.212319 \| INR/1000=6415.13 |
| `PYTHONPATH=. python tests/neural_checks.py --replay` immediately after local training | Neural checks passed |

Colab and the local CPU produced slightly different training losses. With the saved Colab weights, both systems produced the same reported validation and test metrics. A new training run can differ across CPU environments even with seed 42. Training always compares the best validation logits with a fresh reload at absolute tolerance 1e-6. See `docs/verification_log.md` for both runs.

Stage 3 reuses the first two fitted steps of the trusted Stage 2 pipeline. The network learns from 80% of the training orders. The other 20% provide the stopping score and the cost cutoff. No test orders enter the choice. A fresh fit of the incumbent on those same 80% provides a development comparison. Keep the incumbent unless the challenger improves both validation average precision and validation cost. The test table uses the original Stage 2 model and cutoff alongside the reloaded neural checkpoint and its own validation cutoff.

| File | Role |
| --- | --- |
| `src/neural.py` | Two hidden layers, parameter totals, weighted loss, Adam, scheduling, early stopping and checkpoint reload |
| `src/neural_eval.py` | Frozen checkout preprocessing, split, validation choices and final comparison |
| `src/neural_report.py` | Write the epoch and comparison tables in `reports/partB_neural_challenger.md` |
| `models/cancel_mlp.pt` | Best network state dictionary including BatchNorm buffers |
| `models/cancel_mlp_threshold.json` | Split counts, rule, model hashes, validation scores and checkpoint details |
| `experiments/neural_epochs.csv` | Loss, validation average precision, rate, stopping counter and best epoch |
| `experiments/neural_validation_costs.csv` | All 91 costs calculated on validation rows |

The report writer refreshes an untouched generated draft when results change. It retains edits after `<!-- Personal analysis -->`. Review the interpretation after every rerun and keep the recommendation within 150 words.

## Reproduce Part C

Run these commands from the repository root in the pinned CPU environment. The first command generates `reports/partC_customer_intelligence.md`. The second checks its tables and the calculations behind them.

```bash
PYTHONPATH=. python scripts/partC_customer.py
PYTHONPATH=. python tests/customer_checks.py
```

| Command | One output line from the CPU run |
| --- | --- |
| `PYTHONPATH=. python scripts/partC_customer.py` | Part C \| K=3 \| PCs for 95%=3 \| orders=11960 \| global RMSE=1.175105 \| item RMSE=1.005450 |
| `PYTHONPATH=. python tests/customer_checks.py` | Part C checks passed |

| Module | Input and purpose |
| --- | --- |
| `src/segmentation.py` | Four standardised customer attributes, K-Means, pairwise Dunn index, original-unit profiles and PCA |
| `src/anomalies.py` | Combined Part A splits, median fills, z-scores, IQR flags and Isolation Forest. The truth IDs enter only at scoring. |
| `src/recommender.py` | Training-only fit on rating rows for test RMSE, then a full refit for recommendations |
| `src/customer_report.py` | Markdown tables and interpretation |
| `tests/customer_checks.py` | Independent distance, covariance, anomaly, rating and ranking checks |

Part C uses the combined orders solely for a retrospective anomaly analysis. Neither the Part A files nor the prediction models are modified. The rating panel has its own user IDs, separate from the customer table. Its dimensions include users with no recorded rating. Ratings are centred before filling unobserved cells with zero.

The report writer preserves text after `<!-- Personal analysis -->` on subsequent runs. Keep the deployment paragraph under its heading and within 120 words. Review all interpretations after regenerating the tables.

## Part A files

| Path | Purpose |
| --- | --- |
| `data/` | Original generator, its eight outputs and four split files |
| `src/cleaning.py` | Raw loader, validation, split, outlier flags and training-derived fills |
| `src/statistics_audit.py` | Quality counts, joins, grouped tables, NumPy checks, EDA, hypothesis tests and interval |
| `src/reporting.py` | Markdown tables using standard Python |
| `src/part_a_report.py` | Writes the measured sections of the audit |
| `scripts/partA_clean_and_audit.py` | Workflow entry point |
| `tests/partA_checks.py` | Independent checks of raw defects, training-only statistics, saved values and report |
| `reports/partA_data_audit.md` | Data and statistical audit |

## Order data dictionary

`data/orders.csv` is deliberately dirty. Each original order has one `order_id`, with some rows later duplicated by the generator. Time is represented in local clock time.

| Column | Meaning and representation |
| --- | --- |
| `order_id` | Order identifier. Used to preserve record identity through cleaning and splitting. |
| `customer_id` | Customer key joining to `customers.csv`. |
| `restaurant_id` | Restaurant key joining to `restaurants.csv`. |
| `order_ts` | Order time as `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM`. The two patterns are parsed separately. |
| `city` | Order city, including case, whitespace and Bangalore spelling variants. Valid cities are Bengaluru, Mumbai, Delhi, Hyderabad and Pune. |
| `items` | Number of basket items. Zero is invalid. Large positive baskets are retained. |
| `order_value_inr` | Basket value in Indian rupees. Some entries include a unit and commas, such as `INR 1,240`. |
| `distance_km` | Restaurant-to-customer distance in kilometres. Some values are blank or negative. |
| `prep_time_min` | Kitchen preparation time in minutes, possibly missing. |
| `rider_load` | Number of orders already assigned to the rider, possibly missing. |
| `weather` | `clear`, `rain`, `heavy_rain` or the literal missing sentinel `NA`. |
| `payment_mode` | Payment channel, one of `upi`, `card`, `cod` (cash on delivery) or `wallet`. |
| `promo_used` | Promotion applied, 1 for yes or 0 for no. |
| `delivery_time_min` | Delivery time in minutes, the ETA regression target. |
| `cancelled` | Cancellation outcome, 1 for cancellation or 0 for completion. The classification target and stratification variable. |
| `refund_issued` | Post-outcome refund indicator, 1 for yes or 0 for no. Unavailable at order time. |

## Other data files

All files in this table live under `data/`.

| File | Fields and meaning |
| --- | --- |
| `restaurants.csv` | `restaurant_id` identifies a restaurant, `cuisine` is its food category, `rating` its score, `avg_prep_min` its typical preparation time and `price_tier` its price level from 1 to 3. |
| `customers.csv` | `customer_id` identifies a customer, `city` is the home city, `monthly_orders` is monthly frequency, `avg_order_value_inr` is average spend, and `promo_share` and `late_night_share` are the respective order fractions. |
| `anomaly_truth.csv` | `order_id` identifies an injected abnormal basket. Reserved for scoring anomaly detectors in Part C. |
| `interactions.csv` | `user_id` identifies a member of a separate rating panel, `restaurant_id` identifies the item, and `rating` is the user's score from 1 to 5. Panel user IDs cannot be joined to customer IDs. |
| `tickets.csv` | `ticket_id` identifies a complaint, `text` contains the message and `category` is one of `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality` or `account`. |
| `help_center.json` | `doc_id` identifies a fictional policy and `text` contains the policy wording. |
| `golden_set.json` | `question` is a policy query and `expected_doc_id` is the relevant reference document. |
| `train.csv` | Cleaned training orders with missingness preserved and `is_value_outlier` added. For model training with fold-level preprocessing. |
| `test.csv` | Held-out orders with the same schema and missingness preserved. For final evaluation after choices are frozen. |
| `train_imputed.csv` | The same training IDs, with numeric gaps filled by training medians and weather by the training mode. Used for the audit. |
| `test_imputed.csv` | The same test IDs with identical training-derived fills. Exported for completeness. |

The split is 80/20, stratified on `cancelled`. The flag `is_value_outlier` is 1 when the basket value falls below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR, and 0 otherwise. Both cutoffs come from the training orders.

## Part D — Support assistant

Run in Python 3.12 on CPU. The inputs are `data/tickets.csv`, `data/help_center.json`, `data/golden_set.json` and eight additional questions in `data/oos_questions.json`. The first three inputs come from the supplied generator. The outside questions have a domain and a question. No personal credentials are needed.

The default uses Qwen/Qwen2.5-0.5B-Instruct for greedy triage, injection detection, answering and judging. It uses sentence-transformers/all-MiniLM-L6-v2 for both query and policy vectors, and cross-encoder/ms-marco-MiniLM-L-6-v2 to rerank the RRF candidates. Public model weights are cached locally after the first download. Chroma stores the cosine collection in `chroma_store/`. Rebuild it after cloning.

Run from the project root after activating a Python 3.12 environment.

```bash
python -m pip install uv==0.13.15
python -m uv pip install --python "$(command -v python)" --torch-backend cpu -r requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_assistant.py
PYTHONPATH=. python tests/support_checks.py
PYTHONPATH=. python scripts/partD_review.py --show
```

Review the eight displayed questions against their policies without looking at the judge. Rate accuracy from 1 (incorrect) to 5 (fully correct). For an interactive review, run `PYTHONPATH=. python scripts/partD_review.py --interactive`. The command shows each answer with its policy and asks for a score before showing the next item. Alternatively, pass eight integers in displayed order after `--scores`. A non-answer to an answerable question earns the lowest rating under the rubric. A disagreement with the automated judge is valid. On a fresh checkout, reuse the saved scores only if the reviewed answers and references match.

```bash
PYTHONPATH=. python scripts/partD_review.py --reuse
PYTHONPATH=. python tests/support_checks.py --require-human
```

The initial evaluation leaves human agreement pending until ratings exist. The review script rebuilds the report using the stored predictions. The check with `--require-human` rejects absent or stale grades. Edit the interpretation after the personal analysis marker and change the heading to `## Interpretation` so later runs retain it.

### Independent fallback settings

- If Qwen cannot run, set `--llm stub` for deterministic ticket rules, security heuristics and verbatim policy answers. The default judge follows the language setting. Set `--judge stub` to change only the judge. An invalid model judgement uses a labelled overlap score. Invalid triage predictions always remain errors.
- If embedding weights cannot be downloaded, pass `--embedding tfidf` to both the build and evaluation commands. The persisted collection still uses cosine distance.
- If the cross-encoder cannot run, pass `--reranker hybrid` to evaluation. The last ranking then repeats RRF and cannot measure an independent reranking effect.

### Files used for verification

| File | Contents |
| --- | --- |
| `app/triage.py` | Ticket parser and classification |
| `app/language.py` | Lazy CPU model loading and greedy decoding |
| `app/retrieval.py` | Chroma index, BM25, fusion and cross-encoder |
| `app/support.py` | Input screening, dense threshold, generation, output checks |
| `app/judge.py` | Five-dimension scoring with short reasons |
| `guardrails/input_guard.py` and `guardrails/output_guard.py` | Input decisions, contact masking and domain restrictions |
| `experiments/partD_results.json` | Evaluation predictions, ranked IDs, similarities, guard decisions, answers and rubric scores |
| `experiments/partD_human.json` | Eight scores, question numbers and a digest of the reviewed texts |
| `models/support_config.json` | Selected retriever, threshold and the active backends |
| `reports/partD_support_assistant.md` | Measurements and interpretation |

The threshold and retriever are selected on these small evaluation sets. Their figures are descriptive. A separate sample is needed to estimate performance on new queries. A high similarity or an accepting model judge can still accompany a wrong answer.

<!-- Part D run -->
### Recorded Part D run

These are the exact model settings for this run. Use these commands in place of the default build and evaluation commands above when the settings differ.

```text
PYTHONPATH=. python scripts/partD_build_index.py --embedding minilm
Index ready | minilm | 18 documents | 384 dimensions | cosine
PYTHONPATH=. python scripts/partD_assistant.py --embedding minilm --llm qwen --judge qwen --reranker cross
Part D | 100 tickets | 18 policies | 16 questions | cross | threshold=0.25 | human=8/8
```
<!-- End Part D run -->

## Reproduce Part E

Use the Python 3.12 Linux CPU environment created in Part A. Start from matching trained artefacts, a reviewed support configuration and a rebuilt Chroma store. The standard release is local. It uses no paid endpoint. The two checkout models remain fixed throughout this evaluation. The working copy keeps comments under `## Interpretation` after the personal analysis marker when the report is regenerated.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH=. python scripts/partE_prepare.py
PYTHONPATH=. python scripts/partE_release.py
PYTHONPATH=. python tests/partE_checks.py
PYTHONPATH=. python scripts/partE_git.py
```

| Command | Result to check |
| --- | --- |
| `scripts/partE_prepare.py` | Prepared \| ETA width=30 \| cancel width=35 \| flag=0.66 \| call=0.80 |
| `scripts/partE_release.py` | Part E \| 6 endpoints \| 3 passing gates \| expected failure exit 1 \| 200 requests \| 20 log lines |
| `tests/partE_checks.py` | Part E checks passed |
| `scripts/partE_git.py` | Reports actual branch, commit count, IST days and short messages. REVIEW means history still needs attention. |

The default release uses the reviewed Qwen configuration. If the local language weights are unavailable, append `--stub` to the release command. This switches only the language model and its security classifier, keeps MiniLM and the cross-encoder, and labels the report and verification log. To serve the same fallback, set `ZOMATO_LLM_STUB=1` before starting Uvicorn.

The release command runs the following component checks automatically. A return code of 1 is expected only from the deliberate gate failure. The verification log records the actual results, the live health check and a sample of 20 lines. The server uses one process for the in-memory counters.

```bash
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python mlops/pipeline_gates.py --demo-fail
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python scripts/partE_monitor.py
```

The clean run prints three PASS lines. The altered copy prints FAIL for the data gate. The API check ends with `API checks passed` and the monitor prints a JSON summary followed by the sample. The two input drift tables are included in the release report. To inspect the raw values separately, run `PYTHONPATH=. python mlops/drift.py`.

### Start and use the API

```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Leave the process running and call `GET /health` for status and `GET /info` for the input lists and model versions. POST the following object to `/predict/eta` or `/predict/cancel-risk`. Timestamps are local. Additional fields and missing weather are rejected.

```json
{"restaurant_id":61,"order_ts":"2026-01-22 18:56","city":"Hyderabad","items":3,"order_value_inr":566.0,"distance_km":3.63,"weather":"rain","payment_mode":"wallet","promo_used":0}
```

For `POST /support/ask` send `{"question":"What does ZPOL-GC-04 say?"}`. This path needs the local weights and the matching index. Without the store it refuses. The API check deliberately requires a functioning index.

### Packaging

```bash
docker build -t zomato-orders:local .
docker run --rm -p 8000:8000 zomato-orders:local
```

The Docker build installs the CPU wheel using the same uv backend as the environment above. Chroma files and local model downloads are outside the image. A working Docker engine triggers a build and live health check during release. If the engine is unavailable, the release runner starts Uvicorn on a free loopback port, checks health and records that limitation in `docs/verification_log.md`. Logs stay local and are excluded from version control.
