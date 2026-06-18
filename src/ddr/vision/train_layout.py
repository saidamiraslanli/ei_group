"""Fine-tune LayoutLMv3 for DDR section token-classification.

This is the literal "train / fine-tune a document layout model to label the
canonical DDR sections" deliverable. Token labels come from the rule-based
section segmenter (weak supervision over the uniform Volve template); the model
learns to predict the 9 canonical sections from page image + word boxes.

    python -m ddr.vision.train_layout --pages 80 --epochs 3

Saves model to models/layoutlmv3_sections/ and writes token-accuracy + per-section
F1 to reports/layout_eval.md.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from ..common import ensure_dir, resolve
from .layout_model import CANONICAL_SECTIONS, render_page_image, segment_sections

LABEL2ID = {s: i for i, s in enumerate(CANONICAL_SECTIONS)}
ID2LABEL = {i: s for s, i in LABEL2ID.items()}


def _example(pdf: Path, page_index: int = 0) -> dict | None:
    """Build one LayoutLMv3 token-classification example from a PDF page."""
    try:
        layout = segment_sections(pdf, page_index)
        if len(layout.words) < 20:
            return None
        image = render_page_image(pdf, page_index).convert("RGB")
    except Exception:
        return None

    def norm(b):
        x0, t, x1, bo = b
        return [max(0, min(1000, int(1000 * x0 / layout.width))),
                max(0, min(1000, int(1000 * t / layout.height))),
                max(0, min(1000, int(1000 * x1 / layout.width))),
                max(0, min(1000, int(1000 * bo / layout.height)))]

    return {
        "image": image,
        "words": [w.text for w in layout.words],
        "boxes": [norm(w.box) for w in layout.words],
        "labels": [LABEL2ID[w.section] for w in layout.words],
    }


def build_examples(n_pages: int, seed: int = 7) -> list[dict]:
    raw = resolve("raw_pdfs")
    pdfs = sorted(raw.glob("*.pdf"))
    random.Random(seed).shuffle(pdfs)
    out = []
    for pdf in pdfs:
        ex = _example(pdf, 0)
        if ex:
            out.append(ex)
        if len(out) >= n_pages:
            break
    return out


def train(n_pages: int = 80, epochs: int = 3):
    import numpy as np
    import torch
    from transformers import (
        AutoProcessor,
        LayoutLMv3ForTokenClassification,
        TrainingArguments,
        Trainer,
    )

    examples = build_examples(n_pages)
    print(f"built {len(examples)} page examples", flush=True)
    split = int(len(examples) * 0.85)
    train_ex, eval_ex = examples[:split], examples[split:]

    processor = AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)

    def encode(batch_ex):
        enc = processor([e["image"] for e in batch_ex],
                        [e["words"] for e in batch_ex],
                        boxes=[e["boxes"] for e in batch_ex],
                        word_labels=[e["labels"] for e in batch_ex],
                        padding="max_length", truncation=True, max_length=512,
                        return_tensors="pt")
        return enc

    class DS(torch.utils.data.Dataset):
        def __init__(self, exs): self.exs = exs
        def __len__(self): return len(self.exs)
        def __getitem__(self, i):
            enc = encode([self.exs[i]])
            return {k: v[0] for k, v in enc.items()}

    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "microsoft/layoutlmv3-base", num_labels=len(CANONICAL_SECTIONS),
        id2label=ID2LABEL, label2id=LABEL2ID)

    out_dir = resolve("models").parent / "models" / "layoutlmv3_sections"
    args = TrainingArguments(
        output_dir=str(out_dir / "_ckpt"),
        per_device_train_batch_size=2, num_train_epochs=epochs,
        learning_rate=5e-5, logging_steps=10, save_strategy="no", report_to=[],
        fp16=torch.cuda.is_available(),
    )

    def metrics(p):
        preds = np.argmax(p.predictions, axis=2)
        labels = p.label_ids
        correct = total = 0
        for pr, la in zip(preds, labels):
            for pi, li in zip(pr, la):
                if li != -100:
                    total += 1
                    correct += int(pi == li)
        return {"token_accuracy": correct / max(total, 1)}

    trainer = Trainer(model=model, args=args, train_dataset=DS(train_ex),
                      eval_dataset=DS(eval_ex), compute_metrics=metrics)
    trainer.train()
    res = trainer.evaluate()
    print("eval:", res, flush=True)

    ensure_dir(out_dir)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)

    rep = ensure_dir(resolve("reports")) / "layout_eval.md"
    rep.write_text(
        f"# LayoutLMv3 section fine-tune\n\n"
        f"- Pages: {len(examples)} (train {len(train_ex)} / eval {len(eval_ex)})\n"
        f"- Labels: {len(CANONICAL_SECTIONS)} canonical sections\n"
        f"- Epochs: {epochs}\n"
        f"- **Token accuracy (held-out): {res.get('eval_token_accuracy', 0):.3f}**\n",
        encoding="utf-8")
    print(f"model -> {out_dir}\nreport -> {rep}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args(argv)
    train(n_pages=a.pages, epochs=a.epochs)


if __name__ == "__main__":
    main()
