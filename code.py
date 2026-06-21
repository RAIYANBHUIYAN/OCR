# ============================================================
# SROIE2019 RECEIPT UNDERSTANDING PIPELINE
# LayoutLM + weighted CE loss + AdamW + scheduler
# train/val/test split + Precision/Recall/F1 + Exact Match
# loss curves + Gemini validation layer
# ============================================================

!pip install -q seqeval google-genai

import os
# IMPORTANT: Force single-GPU usage.
# Kaggle often provides 2x T4 GPUs. HF Trainer auto-wraps the model in
# nn.DataParallel when it sees >1 visible GPU, and LayoutLM's forward()
# triggers a `StopIteration` bug when run under DataParallel (its `self.dtype`
# property generator breaks on the replicated module on device 0).
# Restricting to one GPU avoids the DataParallel wrap entirely.
# This MUST be set before torch is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import re
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from transformers import (
    LayoutLMConfig,
    LayoutLMTokenizerFast,
    LayoutLMForTokenClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    default_data_collator,
)

from seqeval.metrics import precision_score, recall_score, f1_score, classification_report

from kaggle_secrets import UserSecretsClient
from google import genai

# -----------------------------
# 0) Reproducibility
# -----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("Device:", device)

# -----------------------------
# 1) Paths
# -----------------------------
BASE_PATH = "/kaggle/input/datasets/urbikn/sroie-datasetv2/SROIE2019"

TRAIN_IMG_DIR = os.path.join(BASE_PATH, "train", "img")
TRAIN_BOX_DIR = os.path.join(BASE_PATH, "train", "box")
TRAIN_ENT_DIR = os.path.join(BASE_PATH, "train", "entities")

TEST_IMG_DIR = os.path.join(BASE_PATH, "test", "img")
TEST_BOX_DIR = os.path.join(BASE_PATH, "test", "box")
TEST_ENT_DIR = os.path.join(BASE_PATH, "test", "entities")

# Use the dataset's folder for tokenizer files only.
# Do NOT load its weights as a model checkpoint because it is mismatched for token classification.
TOKENIZER_DIR = os.path.join(BASE_PATH, "layoutlm-base-uncased")

print("Train images:", len(os.listdir(TRAIN_IMG_DIR)))
print("Test images :", len(os.listdir(TEST_IMG_DIR)))
print("Tokenizer dir exists:", os.path.exists(TOKENIZER_DIR))

# -----------------------------
# 2) Labels
# -----------------------------
LABELS = [
    "O",
    "B-COMPANY", "I-COMPANY",
    "B-DATE", "I-DATE",
    "B-ADDRESS", "I-ADDRESS",
    "B-TOTAL", "I-TOTAL",
]

label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}

# -----------------------------
# 3) Gemini API from Kaggle Secret
# -----------------------------
user_secrets = UserSecretsClient()
GEMINI_API_KEY = user_secrets.get_secret("ocr")
client = genai.Client(api_key=GEMINI_API_KEY)
print("Gemini ready")

# -----------------------------
# 4) Text helpers
# -----------------------------
DATE_REGEX = re.compile(
    r"(\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b)"
)
AMOUNT_REGEX = re.compile(r"(?<!\d)(?:\d{1,3}(?:,\d{3})*|\d+)\.\d{2}(?!\d)")

def normalize_text(s: str) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize_simple(s: str):
    s = normalize_text(s)
    return s.split() if s else []

def normalize_value(s):
    return normalize_text(s)

def find_subsequence(seq, target):
    if not seq or not target or len(target) > len(seq):
        return -1
    for i in range(len(seq) - len(target) + 1):
        if seq[i:i + len(target)] == target:
            return i
    return -1

# -----------------------------
# 5) File parsers
# -----------------------------
def parse_box_file(box_path):
    """
    SROIE box format:
    x1,y1,x2,y2,x3,y3,x4,y4,word
    """
    words = []
    boxes = []
    with open(box_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 9:
                continue

            coords = list(map(float, parts[:8]))
            word = ",".join(parts[8:]).strip()

            xs = coords[0::2]
            ys = coords[1::2]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)

            words.append(word)
            boxes.append([x0, y0, x1, y1])

    return words, boxes

def parse_entity_file(entity_path):
    """
    Robust parser for entity files.
    Returns:
      {"company": "", "date": "", "address": "", "total": ""}
    """
    fields = {"company": "", "date": "", "address": "", "total": ""}

    if not os.path.exists(entity_path):
        return fields

    with open(entity_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read().strip()

    if not content:
        return fields

    # Try JSON first
    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            for k in fields:
                if k in obj and obj[k] is not None:
                    fields[k] = str(obj[k]).strip()
            return fields
    except Exception:
        pass

    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    leftovers = []

    for line in lines:
        raw = line
        if ":" in line:
            k, v = line.split(":", 1)
        elif "\t" in line:
            k, v = line.split("\t", 1)
        else:
            k, v = "", line

        k_norm = normalize_text(k)
        v = v.strip()

        if "company" in k_norm or "merchant" in k_norm or "vendor" in k_norm:
            fields["company"] = v if v else raw
            continue
        if "date" in k_norm or DATE_REGEX.search(raw):
            fields["date"] = v if v else raw
            continue
        if "address" in k_norm:
            fields["address"] = v if v else raw
            continue
        if "total" in k_norm or "amount" in k_norm or AMOUNT_REGEX.search(raw):
            fields["total"] = v if v else raw
            continue

        leftovers.append(raw)

    # fallback heuristics
    if not fields["company"] and leftovers:
        fields["company"] = leftovers[0]
    if not fields["address"] and len(leftovers) >= 2:
        fields["address"] = " ".join(leftovers[1:-1]) if len(leftovers) > 2 else leftovers[1]
    if not fields["date"]:
        for ln in leftovers:
            if DATE_REGEX.search(ln):
                fields["date"] = DATE_REGEX.search(ln).group(0)
                break
    if not fields["total"]:
        for ln in leftovers:
            m = AMOUNT_REGEX.search(ln)
            if m:
                fields["total"] = m.group(0)
                break

    return fields

# -----------------------------
# 6) Build file pairs
# -----------------------------
def build_pairs(img_dir, box_dir, ent_dir):
    pairs = []
    for img_file in sorted(os.listdir(img_dir)):
        if not img_file.lower().endswith(".jpg"):
            continue
        base = os.path.splitext(img_file)[0]
        box_file = os.path.join(box_dir, base + ".txt")
        ent_file = os.path.join(ent_dir, base + ".txt")
        img_file_path = os.path.join(img_dir, img_file)

        if os.path.exists(box_file) and os.path.exists(ent_file):
            pairs.append({
                "image_path": img_file_path,
                "box_path": box_file,
                "entity_path": ent_file,
                "base": base
            })
    return pairs

train_pairs = build_pairs(TRAIN_IMG_DIR, TRAIN_BOX_DIR, TRAIN_ENT_DIR)
test_pairs = build_pairs(TEST_IMG_DIR, TEST_BOX_DIR, TEST_ENT_DIR)

train_items, val_items = train_test_split(train_pairs, test_size=0.15, random_state=SEED)

print("Train:", len(train_items))
print("Val  :", len(val_items))
print("Test :", len(test_pairs))

# -----------------------------
# 7) Tokenizer
# -----------------------------
# Load tokenizer from the local dataset folder if available.
# If not, fall back to the standard LayoutLM tokenizer name.
try:
    tokenizer = LayoutLMTokenizerFast.from_pretrained(TOKENIZER_DIR)
except Exception as e:
    print("Local tokenizer load failed, falling back:", e)
    tokenizer = LayoutLMTokenizerFast.from_pretrained("microsoft/layoutlm-base-uncased")

print("Tokenizer vocab size:", tokenizer.vocab_size)

# -----------------------------
# 8) Label assignment
# -----------------------------
def assign_bio_labels(words, entities):
    """
    Creates word-level BIO labels by matching entity values to OCR words.
    """
    labels = ["O"] * len(words)
    norm_words = [normalize_text(w) for w in words]

    for field in ["company", "date", "address", "total"]:
        value = entities.get(field, "")
        if not value:
            continue

        target_tokens = tokenize_simple(value)
        if not target_tokens:
            continue

        start = find_subsequence(norm_words, target_tokens)
        if start != -1:
            for j in range(start, start + len(target_tokens)):
                labels[j] = ("B-" if j == start else "I-") + field.upper()
            continue

        # fallback token overlap
        value_norm = normalize_text(value)
        first = True
        for i, w in enumerate(norm_words):
            if w and w in value_norm and labels[i] == "O":
                labels[i] = ("B-" if first else "I-") + field.upper()
                first = False

    return labels

# -----------------------------
# 9) Compute class weights
# -----------------------------
def collect_label_counts(items):
    counts = {l: 0 for l in LABELS}
    for item in tqdm(items, desc="Counting labels"):
        words, _ = parse_box_file(item["box_path"])
        entities = parse_entity_file(item["entity_path"])
        labs = assign_bio_labels(words, entities)
        for lab in labs:
            counts[lab] += 1
    return counts

label_counts = collect_label_counts(train_items)
print("Label counts:", label_counts)

def compute_class_weights(label_counts, labels):
    freqs = np.array([label_counts.get(lbl, 1) for lbl in labels], dtype=np.float32)
    freqs = np.maximum(freqs, 1.0)
    weights = 1.0 / np.sqrt(freqs)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)

class_weights = compute_class_weights(label_counts, LABELS)
print("Class weights:", class_weights.tolist())

# -----------------------------
# 10) Box normalization
# -----------------------------
def normalize_box(box, width, height):
    x0, y0, x1, y1 = box
    width = max(width, 1)
    height = max(height, 1)
    x0 = max(0, min(1000, int(1000 * x0 / width)))
    y0 = max(0, min(1000, int(1000 * y0 / height)))
    x1 = max(0, min(1000, int(1000 * x1 / width)))
    y1 = max(0, min(1000, int(1000 * y1 / height)))
    return [x0, y0, x1, y1]

# -----------------------------
# 11) Dataset
# -----------------------------
class ReceiptDataset(Dataset):
    def __init__(self, items, tokenizer, max_length=512):
        self.items = items
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        words, boxes = parse_box_file(item["box_path"])
        entities = parse_entity_file(item["entity_path"])

        word_labels = assign_bio_labels(words, entities)
        label_ids = [label2id[l] for l in word_labels]

        # Approximate normalization using the spread of bounding boxes.
        # This is practical for SROIE box annotation files.
        if len(boxes) > 0:
            xs = [b[0] for b in boxes] + [b[2] for b in boxes]
            ys = [b[1] for b in boxes] + [b[3] for b in boxes]
            width = max(xs) if max(xs) > 0 else 1
            height = max(ys) if max(ys) > 0 else 1
            norm_boxes = [normalize_box(b, width, height) for b in boxes]
        else:
            norm_boxes = []

        encoding = self.tokenizer(
            words,
            boxes=norm_boxes,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Align labels to wordpieces
        word_ids = encoding.word_ids(batch_index=0)
        aligned_labels = []
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)
            elif word_idx != previous_word_idx:
                aligned_labels.append(label_ids[word_idx] if word_idx < len(label_ids) else -100)
            else:
                aligned_labels.append(-100)
            previous_word_idx = word_idx

        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        encoding["labels"] = torch.tensor(aligned_labels, dtype=torch.long)
        return encoding

train_dataset = ReceiptDataset(train_items, tokenizer)
val_dataset = ReceiptDataset(val_items, tokenizer)
test_dataset = ReceiptDataset(test_pairs, tokenizer)

# -----------------------------
# 12) Model
# -----------------------------
MODEL_NAME = "microsoft/layoutlm-base-uncased"

try:
    model = LayoutLMForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    print("Loaded pretrained LayoutLM weights from Hugging Face.")
except Exception as e:
    print("Could not load pretrained weights, using fresh LayoutLM config:", e)
    config = LayoutLMConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=514,
        type_vocab_size=2,
        max_2d_position_embeddings=1024,
        num_labels=len(LABELS),
        id2label=id2label,
        label2id=label2id,
    )
    model = LayoutLMForTokenClassification(config)

model = model.to(device)
print("Model ready")

# -----------------------------
# 13) Metrics
# -----------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    preds = np.argmax(logits, axis=2)

    true_predictions = []
    true_labels = []

    for pred_seq, lab_seq in zip(preds, labels):
        pred_tags = []
        lab_tags = []
        for p_id, l_id in zip(pred_seq, lab_seq):
            if l_id == -100:
                continue
            pred_tags.append(id2label[int(p_id)])
            lab_tags.append(id2label[int(l_id)])
        true_predictions.append(pred_tags)
        true_labels.append(lab_tags)

    p_score = precision_score(true_labels, true_predictions)
    r_score = recall_score(true_labels, true_predictions)
    f_score = f1_score(true_labels, true_predictions)

    flat_true = []
    flat_pred = []
    for t_seq, p_seq in zip(true_labels, true_predictions):
        flat_true.extend(t_seq)
        flat_pred.extend(p_seq)
    acc = float(np.mean([t == p for t, p in zip(flat_true, flat_pred)])) if flat_true else 0.0

    return {
        "precision": p_score,
        "recall": r_score,
        "f1": f_score,
        "accuracy": acc,
    }

def field_accuracy(gt, pred):
    keys = ["company", "date", "address", "total"]
    correct = 0
    for k in keys:
        if normalize_value(gt.get(k, "")) == normalize_value(pred.get(k, "")) and normalize_value(gt.get(k, "")) != "":
            correct += 1
    return correct / len(keys)

def exact_match(gt, pred):
    keys = ["company", "date", "address", "total"]
    for k in keys:
        if normalize_value(gt.get(k, "")) != normalize_value(pred.get(k, "")):
            return 0
    return 1

# -----------------------------
# 14) Weighted-loss Trainer + AdamW + scheduler
# -----------------------------
class WeightedTokenTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device) if self.class_weights is not None else None,
            ignore_index=-100,
        )
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# -----------------------------
# 15) Training arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./receipt_layoutlm_pipeline",
    num_train_epochs=5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    lr_scheduler_type="linear",
    logging_strategy="steps",
    logging_steps=25,
    save_strategy="epoch",
    eval_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    report_to="none",
    remove_unused_columns=False,
    save_total_limit=2,
    optim="adamw_torch",   # AdamW optimizer
)

# Defensive override: force single-GPU behavior at the Trainer level.
# Setting CUDA_VISIBLE_DEVICES at import time only works if CUDA hasn't been
# initialized yet in this process. On a long-lived Kaggle kernel that already
# touched CUDA in an earlier run/cell, the env var is ignored and torch still
# reports multiple visible devices, so Trainer wraps the model in
# nn.DataParallel and we hit the same `StopIteration` bug. Overriding
# `_n_gpu` here works regardless of kernel state, since Trainer checks
# `self.args.n_gpu > 1` (backed by `_n_gpu`) to decide whether to wrap.
training_args._n_gpu = 1
print("torch.cuda.device_count():", torch.cuda.device_count())
print("training_args.n_gpu (forced):", training_args.n_gpu)

# -----------------------------
# 16) Trainer
# -----------------------------
# NOTE: Newer `transformers` versions (>=4.46) removed/deprecated the
# `tokenizer=` kwarg on Trainer in favor of `processing_class=`.
# This was the source of:
#   TypeError: Trainer.__init__() got an unexpected keyword argument 'tokenizer'
trainer = WeightedTokenTrainer(
    class_weights=class_weights,
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,   # <-- FIXED: was tokenizer=tokenizer
    data_collator=default_data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)

# -----------------------------
# 17) Train
# -----------------------------
train_output = trainer.train()
print(train_output)

# -----------------------------
# 18) Validation / Test
# -----------------------------
val_metrics = trainer.evaluate(val_dataset)
test_metrics = trainer.evaluate(test_dataset)

print("\nVALIDATION METRICS")
print(val_metrics)

print("\nTEST METRICS")
print(test_metrics)

# -----------------------------
# 19) Loss and metric curves
# -----------------------------
history = pd.DataFrame(trainer.state.log_history)

train_loss_df = history[history["loss"].notna()][["step", "loss"]].copy()
eval_loss_df = history[history["eval_loss"].notna()][["step", "eval_loss"]].copy()
eval_f1_df = history[history["eval_f1"].notna()][["step", "eval_f1"]].copy()

plt.figure(figsize=(10, 5))
if not train_loss_df.empty:
    plt.plot(train_loss_df["step"], train_loss_df["loss"], label="Train Loss")
if not eval_loss_df.empty:
    plt.plot(eval_loss_df["step"], eval_loss_df["eval_loss"], label="Validation Loss")
plt.title("Training and Validation Loss")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

if not eval_f1_df.empty:
    plt.figure(figsize=(10, 5))
    plt.plot(eval_f1_df["step"], eval_f1_df["eval_f1"], label="Validation F1")
    plt.title("Validation F1 Curve")
    plt.xlabel("Step")
    plt.ylabel("F1")
    plt.legend()
    plt.grid(True)
    plt.show()

# -----------------------------
# 20) Prediction helpers
# -----------------------------
def extract_fields_from_bio(words, preds):
    out = {"company": [], "date": [], "address": [], "total": []}
    current_field = None

    for word, tag in zip(words, preds):
        if tag == "O":
            current_field = None
            continue

        prefix, field = tag.split("-", 1)
        field = field.lower()

        if prefix == "B" or current_field != field:
            out[field].append(word)
            current_field = field
        elif prefix == "I":
            out[field].append(word)
            current_field = field

    return {k: " ".join(v).strip() for k, v in out.items()}

def predict_one(item):
    words, boxes = parse_box_file(item["box_path"])
    entities = parse_entity_file(item["entity_path"])

    if len(boxes) > 0:
        xs = [b[0] for b in boxes] + [b[2] for b in boxes]
        ys = [b[1] for b in boxes] + [b[3] for b in boxes]
        width = max(xs) if max(xs) > 0 else 1
        height = max(ys) if max(ys) > 0 else 1
        norm_boxes = [normalize_box(b, width, height) for b in boxes]
    else:
        norm_boxes = []

    encoding = tokenizer(
        words,
        boxes=norm_boxes,
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt",
    )

    inputs = {k: v.to(device) for k, v in encoding.items()}
    model.eval()

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0].cpu().numpy()

    word_ids = encoding.word_ids(batch_index=0)
    seen = set()
    word_preds = []

    for i, word_id in enumerate(word_ids):
        if word_id is None or word_id in seen:
            continue
        seen.add(word_id)
        pred_id = int(np.argmax(logits[i]))
        word_preds.append(id2label[pred_id])

    min_len = min(len(words), len(word_preds))
    words = words[:min_len]
    word_preds = word_preds[:min_len]

    extracted = extract_fields_from_bio(words, word_preds)
    return {
        "ocr_text": " ".join(words),
        "word_predictions": word_preds,
        "extracted": extracted,
        "ground_truth": entities,
    }

# -----------------------------
# 21) Gemini validation layer
# -----------------------------
import time

# Free tier for gemini-2.5-flash allows ~5 requests/minute.
# Space calls out so we don't hit 429 RESOURCE_EXHAUSTED.
GEMINI_MIN_INTERVAL_SECONDS = 13.0  # ~60s / 5 requests + margin
_last_gemini_call_time = [0.0]

def gemini_validate(ocr_text, extracted_fields, max_retries=3):
    prompt = f"""
You are an expert document understanding system.

Correct obvious OCR / extraction mistakes and return ONLY valid JSON
with exactly these keys:
company, date, address, total

OCR TEXT:
{ocr_text}

MODEL OUTPUT:
{json.dumps(extracted_fields, indent=2)}

Return only:
{{
  "company": "",
  "date": "",
  "address": "",
  "total": ""
}}
"""
    for attempt in range(max_retries):
        # Throttle: ensure minimum spacing between calls.
        elapsed = time.time() - _last_gemini_call_time[0]
        if elapsed < GEMINI_MIN_INTERVAL_SECONDS:
            time.sleep(GEMINI_MIN_INTERVAL_SECONDS - elapsed)

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            _last_gemini_call_time[0] = time.time()
            text = response.text.strip()

            try:
                start = text.find("{")
                end = text.rfind("}")
                if start != -1 and end != -1:
                    return json.loads(text[start:end + 1])
            except Exception:
                pass

            return {"raw": text}

        except Exception as e:
            _last_gemini_call_time[0] = time.time()
            msg = str(e)
            is_rate_limit = "RESOURCE_EXHAUSTED" in msg or "429" in msg

            if is_rate_limit and attempt < max_retries - 1:
                # Try to parse the suggested retryDelay; fall back to a fixed backoff.
                retry_after = 30.0
                match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s", msg)
                if match:
                    retry_after = float(match.group(1)) + 2.0
                print(f"Gemini rate-limited (attempt {attempt + 1}/{max_retries}), "
                      f"retrying in {retry_after:.1f}s...")
                time.sleep(retry_after)
                continue

            # Non-rate-limit error, or out of retries: give up gracefully.
            return {"raw": msg, "error": True}

    return {"raw": "max retries exceeded", "error": True}

# -----------------------------
# 22) Benchmark
# -----------------------------
def benchmark(items, use_gemini=False, max_items=50):
    rows = []
    for item in tqdm(items[:max_items], desc="Benchmark"):
        try:
            pred = predict_one(item)
            final_pred = pred["extracted"]

            if use_gemini:
                validated = gemini_validate(pred["ocr_text"], pred["extracted"])
                if isinstance(validated, dict) and "raw" not in validated:
                    final_pred = validated

            gt = pred["ground_truth"]

            rows.append({
                "file": os.path.basename(item["image_path"]),
                "gt_company": gt.get("company", ""),
                "gt_date": gt.get("date", ""),
                "gt_address": gt.get("address", ""),
                "gt_total": gt.get("total", ""),
                "pred_company": final_pred.get("company", ""),
                "pred_date": final_pred.get("date", ""),
                "pred_address": final_pred.get("address", ""),
                "pred_total": final_pred.get("total", ""),
                "field_accuracy": field_accuracy(gt, final_pred),
                "exact_match": exact_match(gt, final_pred),
            })
        except Exception as e:
            print("Error on", item["image_path"], e)

    return pd.DataFrame(rows)

val_df = benchmark(val_items, use_gemini=False, max_items=min(30, len(val_items)))
print(val_df.head())

print("\nAverage field accuracy:", val_df["field_accuracy"].mean())
print("Exact match rate      :", val_df["exact_match"].mean())

# Gemini-validated sample benchmark
val_df_gemini = benchmark(val_items, use_gemini=True, max_items=min(10, len(val_items)))
print("\nGemini field accuracy:", val_df_gemini["field_accuracy"].mean())
print("Gemini exact match   :", val_df_gemini["exact_match"].mean())

# -----------------------------
# 23) Save model
# -----------------------------
SAVE_DIR = "./receipt_layoutlm_pipeline_best"
os.makedirs(SAVE_DIR, exist_ok=True)

trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

print("Saved model and tokenizer to:", SAVE_DIR)

# -----------------------------
# 24) One-sample inference
# -----------------------------
sample_item = val_items[0]
out = predict_one(sample_item)

print("\nGROUND TRUTH")
print(out["ground_truth"])

print("\nEXTRACTED")
print(out["extracted"])

print("\nGEMINI VALIDATED")
print(gemini_validate(out["ocr_text"], out["extracted"]))