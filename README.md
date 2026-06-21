# SROIE2019 Receipt Understanding Pipeline

An end-to-end **document understanding** system for scanned receipts, built on the [SROIE2019](https://rrc.cvc.uab.es/?ch=13) dataset. The pipeline combines **LayoutLM** (multimodal layout-aware token classification) with a **Gemini** post-processing layer to extract structured fields: **company**, **date**, **address**, and **total**.

---

## Highlights

| Capability | Detail |
|---|---|
| **Model** | `microsoft/layoutlm-base-uncased` fine-tuned for BIO token classification |
| **Loss** | Weighted cross-entropy to handle severe class imbalance (`O` vs entity tags) |
| **Optimizer** | AdamW + linear warmup scheduler (10% warmup) |
| **Validation F1** | **0.672** (epoch 5) |
| **Test F1** | **0.628** |
| **Field accuracy (LayoutLM)** | **30.8%** on 30 validation receipts |
| **Field accuracy (Gemini layer)** | **60.0%** on 10 validation receipts |
| **Training time** | ~2.5 min / 5 epochs on CUDA (T4-class GPU) |

---

## Architecture

The system is a **two-stage extraction pipeline**: LayoutLM performs layout-aware NER over OCR words and bounding boxes; extracted spans are optionally refined by Gemini using full OCR context.

```mermaid
flowchart TB
    subgraph Input["Input (SROIE2019)"]
        IMG["Receipt image"]
        BOX["OCR box file<br/>(word + 4-point coords)"]
        ENT["Entity annotations<br/>(company, date, address, total)"]
    end

    subgraph Preprocess["Preprocessing"]
        PARSE["Parse boxes & entities"]
        BIO["Assign BIO labels<br/>(B/I-COMPANY, DATE, ADDRESS, TOTAL)"]
        NORM["Normalize bounding boxes<br/>to 0–1000 scale"]
        TOK["LayoutLM tokenizer<br/>(wordpieces + boxes)"]
    end

    subgraph Train["LayoutLM Training"]
        DS["ReceiptDataset<br/>(532 train / 94 val)"]
        WCE["Weighted CrossEntropyLoss"]
        LM["LayoutLMForTokenClassification<br/>(9 labels)"]
        TR["Hugging Face Trainer<br/>AdamW · FP16 · Early stopping"]
    end

    subgraph Infer["Inference"]
        PRED["Token-level BIO predictions"]
        SPAN["Span aggregation → JSON fields"]
    end

    subgraph Refine["Optional: Gemini Validation"]
        GEM["Gemini 2.5 Flash<br/>OCR + model output → corrected JSON"]
    end

    subgraph Output["Structured Output"]
        OUT["{ company, date, address, total }"]
    end

    IMG --> PARSE
    BOX --> PARSE
    ENT --> BIO
    PARSE --> BIO --> NORM --> TOK --> DS
    DS --> LM
    WCE --> TR --> LM
    TR --> PRED --> SPAN --> OUT
    SPAN --> GEM --> OUT
```

### Data flow (inference)

```
Receipt OCR boxes  →  normalize coords  →  LayoutLM  →  BIO tags  →  field spans  →  [Gemini]  →  JSON
```

---

## Results

### Token-level metrics (seqeval)

| Split | Loss | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| **Validation** | 0.439 | 0.571 | 0.817 | **0.672** | 0.880 |
| **Test** | 0.480 | 0.529 | 0.771 | **0.628** | 0.873 |

### Per-epoch validation progress

| Epoch | Train Loss | Val Loss | Precision | Recall | F1 | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.893 | 1.131 | 0.384 | 0.267 | 0.315 | 0.826 |
| 2 | 3.090 | 0.586 | 0.526 | 0.726 | 0.610 | 0.855 |
| 3 | 2.309 | 0.510 | 0.495 | 0.786 | 0.607 | 0.840 |
| 4 | 2.108 | 0.463 | 0.546 | 0.810 | 0.652 | 0.868 |
| 5 | 1.888 | 0.439 | 0.571 | 0.817 | **0.672** | 0.880 |

**Observations**

- **Recall (0.82)** outpaces **precision (0.57)** — the model finds most entity tokens but includes some noise in spans (especially dates and totals).
- Validation loss drops steadily from **1.13 → 0.44** with no sign of overfitting; train loss remains higher due to weighted CE on imbalanced labels.
- F1 improves monotonically from **0.315 → 0.672** across 5 epochs.

### Document-level field extraction

| Method | Samples | Avg field accuracy | Exact match |
|---|---:|---:|---:|
| LayoutLM only | 30 | 0.308 | 0.0 |
| LayoutLM + Gemini | 10 | **0.600** | **0.300** |

Gemini corrects common OCR/extraction errors (e.g. trailing artifacts like `*S`, merged totals) when API quota allows.

### Example extraction

| Field | Ground truth | LayoutLM output |
|---|---|---|
| Company | MR. D.I.Y. (M) SDN BHD | MR. D.I.Y. (M) SDN BHD *S |
| Date | 27-04-18 | *(empty)* |
| Address | LOT 1851-A & 1851-B, JALAN KPB 6, … | LOT 1851-A & 1851-B, JALAN KPB 6, … |
| Total | 38.00 | 9.50 38.00 RM 38.00 RM 50.00 |

Address extraction is strong; **date** and **total** remain the hardest fields due to format variation and duplicate amounts on receipts.

---

## Training curves

### Loss

Train loss decreases from ~8.3 to ~1.9 over 335 steps. Validation loss stabilizes near **0.44** by epoch 5.

![Training and Validation Loss](assets/training-validation-loss.png)

### Validation F1

F1 rises sharply in epoch 1–2, dips slightly at epoch 3, then climbs to **0.672** by epoch 5.

![Validation F1 Curve](assets/validation-f1-curve.png)

---

## Dataset

| Split | Receipts |
|---|---:|
| Train (full) | 626 |
| Train (used) | 532 |
| Validation | 94 |
| Test | 347 |

**Labels (BIO scheme, 9 classes)**

```
O | B-COMPANY | I-COMPANY | B-DATE | I-DATE | B-ADDRESS | I-ADDRESS | B-TOTAL | I-TOTAL
```

**Class distribution (train)** — heavily imbalanced toward `O`:

| Label | Count |
|---|---:|
| O | 23,462 |
| B-ADDRESS | 530 |
| I-ADDRESS | 1,156 |
| B-TOTAL | 505 |
| I-TOTAL | 860 |
| B-DATE | 381 |
| I-DATE | 1,147 |
| B-COMPANY | 456 |
| I-COMPANY | 341 |

Class weights use inverse square-root frequency: `weight = 1 / sqrt(count)`, normalized to mean 1.

---

## Training configuration

| Hyperparameter | Value |
|---|---|
| Base model | `microsoft/layoutlm-base-uncased` |
| Epochs | 5 (early stopping patience: 2) |
| Batch size | 2 × 4 grad accumulation = effective 8 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Scheduler | Linear warmup (10%) |
| Optimizer | AdamW (`adamw_torch`) |
| Precision | FP16 (CUDA) |
| Max sequence length | 512 |
| Best model criterion | Validation F1 |

---

## Project structure

```
OCR/
├── code.py                          # Full Kaggle notebook-style pipeline
├── README.md
└── assets/
    ├── training-validation-loss.png
    └── validation-f1-curve.png
```

Saved artifacts (after training on Kaggle):

```
./receipt_layoutlm_pipeline_best/   # Best checkpoint + tokenizer
```

---

## Setup & usage

Designed to run on **Kaggle** with GPU and the [SROIE2019 dataset](https://www.kaggle.com/datasets/urbikn/sroie-datasetv2).

### Requirements

```bash
pip install torch transformers seqeval scikit-learn pandas matplotlib tqdm google-genai
```

### Kaggle secrets

Store your Gemini API key as a Kaggle secret named `ocr`:

```python
from kaggle_secrets import UserSecretsClient
GEMINI_API_KEY = UserSecretsClient().get_secret("ocr")
```

### Run

Execute `code.py` top to bottom. The script will:

1. Load and split SROIE2019 data
2. Fine-tune LayoutLM with weighted CE loss
3. Evaluate on validation and test sets
4. Plot loss and F1 curves
5. Benchmark field-level accuracy
6. Optionally refine outputs with Gemini
7. Save the best model to `./receipt_layoutlm_pipeline_best`

### Single-GPU note

LayoutLM hits a known `DataParallel` / `StopIteration` bug on multi-GPU Kaggle kernels. The pipeline forces single-GPU usage via `CUDA_VISIBLE_DEVICES=0` and `training_args._n_gpu = 1`.

---

## Tech stack

- **PyTorch** + **Hugging Face Transformers** (LayoutLM, Trainer)
- **seqeval** — entity-level P/R/F1
- **scikit-learn** — train/val split
- **Google Gemini 2.5 Flash** — optional validation / correction layer
- **SROIE2019** — Scanned Receipt OCR and Information Extraction

---

## Author

**Raiyan Bhuiyan** — [GitHub](https://github.com/RAIYANBHUIYAN/OCR)
