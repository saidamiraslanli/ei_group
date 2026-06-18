"""Load base FLAN-T5 + LoRA adapter and generate summaries."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..common import load_config, resolve
from ..schema import Report
from .reference import build_reference, serialize_input


@lru_cache(maxsize=1)
def _load(adapter: str | None = None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    cfg = load_config()
    adapter_path = Path(adapter or (resolve("models").parent / cfg["models"]["summarizer_adapter"]))
    base_file = adapter_path / "base_model.txt"
    base = base_file.read_text(encoding="utf-8").strip() if base_file.exists() \
        else cfg["models"]["summarizer_base"]

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSeq2SeqLM.from_pretrained(base)
    if adapter_path.exists():
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tok, model.to(device), device


def summarize(rpt: Report, use_model: bool = True) -> str:
    """Generate a daily summary. Falls back to the authored template if model absent."""
    if not use_model:
        return build_reference(rpt)
    try:
        import torch
        tok, model, device = _load()
        cfg = load_config()["summarizer"]
        text = serialize_input(rpt)
        enc = tok(text, return_tensors="pt", truncation=True,
                  max_length=cfg["max_input_tokens"]).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg["max_target_tokens"],
                                 num_beams=4, no_repeat_ngram_size=3)
        return tok.decode(out[0], skip_special_tokens=True)
    except Exception:
        # no adapter / no torch -> deterministic template summary
        return build_reference(rpt)
