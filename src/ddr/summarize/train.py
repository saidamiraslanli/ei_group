"""Fine-tune FLAN-T5 with LoRA (PEFT) to generate structured daily summaries.

    python -m ddr.summarize.train --base google/flan-t5-small --epochs 8

Runs on CPU (small) or GPU. Adapter saved to config models.summarizer_adapter.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..common import load_config, resolve


def _load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def train(base: str | None = None, epochs: int | None = None, data_dir: Path | None = None):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    cfg = load_config()
    scfg = cfg["summarizer"]
    base = base or scfg.get("base", cfg["models"]["summarizer_base"])
    epochs = epochs or scfg["epochs"]
    data_dir = data_dir or (resolve("processed").parent / "summarization")
    adapter_out = resolve("models").parent / cfg["models"]["summarizer_adapter"]

    train_rows = _load_jsonl(Path(data_dir) / "train.jsonl")
    print(f"train rows: {len(train_rows)} | base: {base} | epochs: {epochs}", flush=True)

    from transformers import TrainerCallback

    class Progress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                print(f"  step {state.global_step}/{state.max_steps} "
                      f"loss={logs.get('loss','?')}", flush=True)
        def on_epoch_end(self, args, state, control, **kw):
            print(f"  -- epoch {state.epoch:.0f} done --", flush=True)

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSeq2SeqLM.from_pretrained(base)

    lora = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=scfg["lora_r"], lora_alpha=scfg["lora_alpha"],
        lora_dropout=scfg["lora_dropout"],
        target_modules=["q", "v"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    max_in, max_out = scfg["max_input_tokens"], scfg["max_target_tokens"]

    def preprocess(batch):
        enc = tok(batch["input"], max_length=max_in, truncation=True, padding=False)
        lab = tok(text_target=batch["reference"], max_length=max_out, truncation=True, padding=False)
        enc["labels"] = lab["input_ids"]
        return enc

    ds = Dataset.from_list(train_rows).map(
        preprocess, batched=True, remove_columns=Dataset.from_list(train_rows).column_names)

    args = Seq2SeqTrainingArguments(
        output_dir=str(Path(adapter_out).parent / "_t5_ckpt"),
        per_device_train_batch_size=scfg["batch_size"],
        learning_rate=scfg["lr"],
        num_train_epochs=epochs,
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        fp16=torch.cuda.is_available(),
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        callbacks=[Progress()],
    )
    trainer.train()

    Path(adapter_out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_out)
    tok.save_pretrained(adapter_out)
    # remember which base this adapter sits on
    (Path(adapter_out) / "base_model.txt").write_text(base, encoding="utf-8")
    print(f"adapter saved -> {adapter_out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="google/flan-t5-small")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args(argv)
    train(base=args.base, epochs=args.epochs)


if __name__ == "__main__":
    main()
