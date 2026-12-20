# Verification log

## Part A — Order data and statistical audit

The project runs from the repository root. The generator and check outputs below were captured from the Colab CPU run. The complete audit is in `reports/partA_data_audit.md`.

### Generator

```text
!/content/zomato_env/bin/python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

### Audit command

```text
!PYTHONPATH=. /content/zomato_env/bin/python scripts/partA_clean_and_audit.py
```

### Independent checks

```text
!PYTHONPATH=. /content/zomato_env/bin/python tests/partA_checks.py
All five raw and cleaning counts agree with the reference run.
PASS | Raw defects, timestamp ambiguity and uncapped basket values
PASS | Shifted test inputs did not alter fences or fills
PASS | train membership, source values, flags and imputation
PASS | test membership, source values, flags and imputation
PASS | Unmatched=0 | max percentage error=3.5527136788e-15 | max mean error=1.42108547152e-14
PASS | Confidence interval and generated report match the saved data
Part A checks passed
```

The leading exclamation mark runs a shell command in Colab. The equivalent commands for a shell with the project's Python environment active appear in the README.

## Part B1 — ETA regression

The submitted run files were checked against the Part A split on Linux CPU using Python 3.12.16. The report, experiment log and saved pipeline matched the independent run byte for byte. Only the FINAL row contains test metrics. The five-row prediction check uses the existing pipeline.

```text
PYTHONPATH=. python tests/eta_checks.py
PASS | 64 distinct candidates, one stopping diagnostic and one FINAL row
PASS | Rejected four invalid log copies
PASS | Winning configuration reproduced validation RMSE 6.017753 with inner-fit medians
PASS | Checkout inputs, peak hours, bin edges, missing distance and stored frequencies
PASS | Saved design rank 31 of 31 including intercept
PASS | Model size, both SHA-256 digests, report metrics and five single-row predictions
ETA checks passed
```

## Part B2 — Cancellation risk

The Colab run and an independent Linux CPU run with Python 3.12.16 produced identical copies of all seven files. These were the report, fold scores, threshold sweep, fitted pipeline, decision rule and two console logs. The training excerpt shows the first and last two status lines. The check output is complete.

```text
PYTHONPATH=. python scripts/partB_cancel.py | tee ../cancel_run.txt
Locked on training folds | XGBoost | threshold=0.66
PASS | Hand precision, recall and F1, root Gini and three raw-margin SHAP checks
Cancel | XGBoost | threshold=0.66 | test PR-AUC=0.264099 | INR/1000=5919.73

PYTHONPATH=. python tests/cancel_checks.py | tee ../cancel_checks.txt
PASS | 25 fold results, training-only sampling, winner and five repeated validation scores
PASS | Rebuilt all 91 out-of-fold costs and confirmed threshold 0.66
PASS | File hashes, size, frozen counts, excluded inputs, single-row scores and both test costs
PASS | Global top five, three XGBoost margins and nine signed local contributions
Cancellation checks passed
```

## Part B3 — Neural challenger

### Colab run used for the report

The submitted network, threshold, training history, validation sweep and report come from the same Colab run. The training excerpt below includes the original checkpoint result and final test comparison. The complete epoch table is in `reports/partB_neural_challenger.md`. The Colab check included a full replay on that runtime.

```text
PYTHONPATH=. python scripts/partB_neural.py | tee ../neural_run.txt
Locked before test | serve=XGBoost | neural cutoff=0.62
- A fresh network restored the weights and BatchNorm buffers. Maximum absolute
  difference across all validation logits was **0**, within 1e-6.
### Final comparison on the same 2392 test orders

The saved Stage 2 model retains its out-of-fold threshold of 0.66.
The neural checkpoint uses its validation threshold of 0.62.
Only the saved model and checkpoint enter this table. Neither cutoff changes after testing.

| Model | Cutoff | PR-AUC | Recall | Precision | FN | FP | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.66 | 0.264099 | 0.43949 | 0.223301 | 88 | 240 | 5919.732441 |
| Neural network | 0.62 | 0.211274 | 0.471338 | 0.171296 | 83 | 358 | 6408.862876 |
Neural | best epoch=15 | stopped=23 | test PR-AUC=0.211274 | INR/1000=6408.86

PYTHONPATH=. python tests/neural_checks.py | tee ../neural_checks.txt
PASS | Learning rates, best epoch 15 and stop at epoch 23
PASS | 35 inputs, 4609 parameters, epoch replay and restored validation logits
PASS | All validation costs and the frozen neural cutoff 0.62
PASS | Two models on 2392 test orders and a 77-word recommendation
Neural checks passed
```

### Independent check of the saved Colab model

The saved checkpoint reproduced validation average precision and all 91 validation confusion matrices on the local CPU. Both saved models reproduced the reported metrics on the original test orders. The neural network caught five extra cancellations at the cost of 118 extra false alarms. Across 2,392 orders, the additional expected cost was 118 × INR 15 − 5 × INR 120 = INR 1,170, or INR 489.13 per 1,000 orders.

The original test also repeated training and compared each loss with Colab to 1e-9. That cross-runtime comparison failed at the first epoch. The default check now verifies the saved checkpoint, including the best validation loss, logits and metrics. The strict training replay is available with `--replay` after retraining in the same environment. The 1e-6 logit tolerance has not changed.

```text
PYTHONPATH=. python tests/neural_checks.py
PASS | Learning rates, best epoch 15 and stop at epoch 23
PASS | 35 inputs, 4609 parameters, checkpoint logits and best validation loss
PASS | All validation costs and the frozen neural cutoff 0.62
PASS | Two models on 2392 test orders and a 77-word recommendation
Neural checks passed
```

### Independent training run in a clean checkout

The local run used Linux CPU, Python 3.12.16 and PyTorch 2.8.0+cpu. Its neural test result differed from Colab by one additional false positive. Both training runs selected the same epoch, cutoff and serving recommendation. The local training summary and full strict replay output follow. The repository retains the Colab results.

```text
PYTHONPATH=. python scripts/partB_neural.py
Neural | best epoch=15 | stopped=23 | test PR-AUC=0.212319 | INR/1000=6415.13

PYTHONPATH=. python tests/neural_checks.py --replay
PASS | Learning rates, best epoch 15 and stop at epoch 23
PASS | 35 inputs, 4609 parameters, checkpoint logits and best validation loss
PASS | Strict training replay matched all epochs and best validation logits
PASS | All validation costs and the frozen neural cutoff 0.62
PASS | Two models on 2392 test orders and a 77-word recommendation
Neural checks passed
```

## Part C — Customer intelligence

The Colab check output matches the Linux CPU checks. The report contains the detailed tables. The final training line and the full independent checks follow.

```text
PYTHONPATH=. python scripts/partC_customer.py
Part C | K=3 | PCs for 95%=3 | orders=11960 | global RMSE=1.175105 | item RMSE=1.005450

PYTHONPATH=. python tests/customer_checks.py
PASS | Six WCSS and Dunn scores, profile totals and PCA explained variance
PASS | Original baskets intact, all three methods and three contamination rates rescored
PASS | Positive-only neighbours, ten-item cap, ID tie-break, zero residual and mean fallback
PASS | Both RMSEs verified across 3939 held-out ratings including 10 cold starts
PASS | All three refitted lists, 15 unseen restaurants and six-decimal ranking
PASS | Report tables match and deployment paragraph contains 85 words
Part C checks passed
```

## Part D — Support assistant

The report contains the complete tables. The index output, final summary lines and checks from this run follow.

```text
PYTHONPATH=. python scripts/partD_build_index.py --embedding minilm
{
  "count": 18,
  "dimension": 384,
  "norm_error": 9.14868270029956e-08,
  "raw_max": 130,
  "indexed_max": 142,
  "raw_chunks": 18,
  "indexed_chunks": 18,
  "query": "When will I receive a refund for cancelling my order?",
  "refunds": [
    [
      "ZPOL-RF-02",
      0.6221869587898254
    ],
    [
      "ZPOL-RF-01",
      0.5550118684768677
    ],
    [
      "ZPOL-RF-03",
      0.534893810749054
    ]
  ]
}
Index ready | minilm | 18 documents | 384 dimensions | cosine

PYTHONPATH=. python scripts/partD_assistant.py --embedding minilm --llm qwen --judge qwen --reranker cross
Part D | 100 tickets | 18 policies | 16 questions | cross | threshold=0.25 | human=0/8

PYTHONPATH=. python scripts/partD_review.py --reuse
Part D | 100 tickets | 18 policies | 16 questions | cross | threshold=0.25 | human=8/8

PYTHONPATH=. python tests/support_checks.py --require-human
PASS | Same 100 tickets, six disjoint example texts, invalid JSON and both matrices
PASS | Cosine store, vectors, document lengths, chunks and refund-only filter
PASS | 16 rank rows, positive BM25, RRF, candidate sets, Hit@3 and MRR
PASS | Six thresholds, lower tie-break, eight outside questions and exact refusal
PASS | 20 security cases, keyword miss and false alarm, harmful content and 8 masks
PASS | 16 answers, five scores and reasons each, report matches recorded run
PASS | Eight human ratings match these answers and both agreement statistics
Part D checks passed

```

### Accuracy review and independent check

The reviewer revisited the eight saved replies against the policies. Only human scores and derived comparisons changed. The original ticket predictions, answers, automated judgements, retrieval results and settings were preserved. A separate CPU verification rebuilt the MiniLM index and reproduced all 64 expected-document ranks. The model answers were read from the supplied run.

```text
PYTHONPATH=. python scripts/partD_review.py --scores 1 4 1 1 1 1 4 4
Part D | 100 tickets | 18 policies | 16 questions | cross | threshold=0.25 | human=8/8

PYTHONPATH=. python scripts/partD_review.py --reuse
Part D | 100 tickets | 18 policies | 16 questions | cross | threshold=0.25 | human=8/8

PYTHONPATH=. python tests/support_checks.py --require-human
PASS | Same 100 tickets, six disjoint example texts, invalid JSON and both matrices
PASS | Cosine store, vectors, document lengths, chunks and refund-only filter
PASS | 16 rank rows, positive BM25, RRF, candidate sets, Hit@3 and MRR
PASS | Six thresholds, lower tie-break, eight outside questions and exact refusal
PASS | 20 security cases, keyword miss and false alarm, harmful content and 8 masks
PASS | 16 answers, five scores and reasons each, report matches recorded run
Answer audit | correct first policy=13 | unknown only=9 | correct source among unknown=7
PASS | Eight ratings linked to these answers and both agreement statistics verified
Part D checks passed
```
