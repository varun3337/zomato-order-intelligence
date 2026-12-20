# A neural challenger for cancellation alerts

## 17. Architecture and parameter count

The checkout pipeline from Stage 2 transforms the Part A rows into 35 dense
float32 features. Only the first two fitted steps of `models/cancel_pipeline.joblib`
are used to transform inputs. The network never receives a tree score or a target column.

| Layer | Trainable parameters |
| --- | --- |
| Linear input to 64 | (35 + 1) × 64 = 2304 |
| BatchNorm before first ReLU | 2 × 64 = 128 |
| Linear 64 to 32 | (64 + 1) × 32 = 2,080 |
| BatchNorm before second ReLU | 2 × 32 = 64 |
| Linear 32 to one logit | (32 + 1) × 1 = 33 |

Each linear layer uses He normal initialisation and zero biases. The output has no
normalisation or activation. BatchNorm contributes a learned scale and shift for
each hidden unit. Its running means and variances are buffers.

- Formula count = 4417 linear + 192 BatchNorm = **4609**
- `sum(p.numel() for p in model.parameters())` = **4609**
- Parameter count assertion passed.

## 18. Loss and optimiser

Adam starts at 0.001. Weighted `BCEWithLogitsLoss` operates directly on logits.
The positive weight is 7153 / 501 = 14.277445,
using only the rows that update the network. A sigmoid converts logits to scores
for evaluation. The weights change the score scale, so the cutoff is chosen empirically.

## 19. Training and validation

The split reserves 20% of the Part A training orders using stratification on
`cancelled` and seed 42. The frozen Stage 2 preprocessing already used the entire
Part A training split for feature statistics, including these validation inputs.
Validation labels do not update the weights. The test set stays separate.

| Subset | Orders | Completed | Cancelled |
| --- | --- | --- | --- |
| Neural training | 7654 | 7153 | 501 |
| Validation | 1914 | 1789 | 125 |

Each epoch shuffles the training rows in a DataLoader with batch size 256,
giving 30 batches including the last partial batch. For each batch
the loop clears gradients, makes a prediction, computes the loss, backpropagates and
updates the weights. Evaluation uses `eval()` with gradients disabled.

## 20. Learning rate, stopping and reload

PR-AUC uses average precision as in Stage 2. Training loss is the sample-weighted
mean across batches. Each row shows the learning rate used for that epoch.
ReduceLROnPlateau halves the rate after three consecutive epochs without a strict
increase in validation PR-AUC. Early stopping allows eight such epochs, up to 60 total.

| Epoch | Train BCE | Validation BCE | Validation PR-AUC | Learning rate | Epochs without improvement | Best checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.322382 | 1.176917 | 0.158036 | 0.001 | 0 |  |
| 2 | 1.195776 | 1.140589 | 0.187045 | 0.001 | 0 |  |
| 3 | 1.135749 | 1.132114 | 0.195655 | 0.001 | 0 |  |
| 4 | 1.103781 | 1.125346 | 0.208032 | 0.001 | 0 |  |
| 5 | 1.074518 | 1.123071 | 0.218869 | 0.001 | 0 |  |
| 6 | 1.051482 | 1.115313 | 0.225028 | 0.001 | 0 |  |
| 7 | 1.029293 | 1.119516 | 0.225081 | 0.001 | 0 |  |
| 8 | 1.008085 | 1.123048 | 0.230547 | 0.001 | 0 |  |
| 9 | 0.990765 | 1.13121 | 0.231884 | 0.001 | 0 |  |
| 10 | 0.973817 | 1.133295 | 0.233546 | 0.001 | 0 |  |
| 11 | 0.962564 | 1.136791 | 0.233357 | 0.001 | 1 |  |
| 12 | 0.950232 | 1.155932 | 0.226452 | 0.001 | 2 |  |
| 13 | 0.931681 | 1.159522 | 0.235926 | 0.001 | 0 |  |
| 14 | 0.913856 | 1.171523 | 0.234515 | 0.001 | 1 |  |
| 15 | 0.908102 | 1.178862 | 0.239206 | 0.001 | 0 | Yes |
| 16 | 0.898272 | 1.188228 | 0.236298 | 0.001 | 1 |  |
| 17 | 0.880076 | 1.210176 | 0.236655 | 0.001 | 2 |  |
| 18 | 0.863302 | 1.210914 | 0.230497 | 0.001 | 3 |  |
| 19 | 0.850893 | 1.229565 | 0.234136 | 0.0005 | 4 |  |
| 20 | 0.839124 | 1.230369 | 0.234834 | 0.0005 | 5 |  |
| 21 | 0.834342 | 1.240762 | 0.233264 | 0.0005 | 6 |  |
| 22 | 0.828512 | 1.2373 | 0.235597 | 0.00025 | 7 |  |
| 23 | 0.821806 | 1.245115 | 0.236737 | 0.00025 | 8 |  |

- The following epochs started at a lower learning rate than the preceding epoch — 19, 22.
- Best epoch **15** with validation PR-AUC **0.239206**.
- Training ended at epoch **23** because of early stopping.
- Best state dictionary saved in `models/cancel_mlp.pt`, 25077 bytes.
- A fresh network restored the weights and BatchNorm buffers. Maximum absolute
  difference across all validation logits was **0**, within 1e-6.

## 21. Which model should handle confirmation calls?

### Decision made before opening the test file

The incumbent stays in service unless the challenger improves both validation PR-AUC
and validation cost. For a comparable development check, a fresh copy of the Stage 2
classifier was fitted on the neural training rows with the same frozen features.
Its class ratio was recalculated on those rows. This temporary fit avoids scoring
validation labels with a tree that trained on them.

Both development rows use their own validation cost minimum. The sweep covers
0.05 through 0.95 in steps of 0.01. A score equal to the threshold triggers a flag.
The lowest threshold wins a tie. Cost in INR per 1,000 orders is
`1000 × (120 × FN + 15 × FP) / orders`.

| Model | Cutoff | PR-AUC | Recall | Precision | FN | FP | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.59 | 0.256463 | 0.52 | 0.207668 | 60 | 248 | 5705.329154 |
| Neural network | 0.62 | 0.239206 | 0.488 | 0.190031 | 64 | 260 | 6050.15674 |

The training-only decision was **XGBoost**. These validation figures
also guided checkpoint and cutoff choice, so the held-out comparison follows separately.

### Final comparison on the same 2392 test orders

The saved Stage 2 model retains its out-of-fold threshold of 0.66.
The neural checkpoint uses its validation threshold of 0.62.
Only the saved model and checkpoint enter this table. Neither cutoff changes after testing.

| Model | Cutoff | PR-AUC | Recall | Precision | FN | FP | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.66 | 0.264099 | 0.43949 | 0.223301 | 88 | 240 | 5919.732441 |
| Neural network | 0.62 | 0.211274 | 0.471338 | 0.171296 | 83 | 358 | 6408.862876 |

<!-- Personal analysis -->

### Serving recommendation (draft)

I would serve XGBoost. The challenger did not improve both ranking and cost on validation. The existing tree also gives the team a SHAP explanation for each alert. On the held-out orders, XGBoost had PR-AUC 0.2641 and cost INR 5919.73 per 1,000 orders. The network reached 0.2113 at INR 6408.86. Compared with the tree, the network had 5 fewer missed cancellations and 118 more false alarms. The call and dispatch costs determine how much that trade-off matters.
