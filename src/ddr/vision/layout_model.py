"""Document layout detection & section segmentation.

Two layers, per the task ("Train/Customize/Use a vision model"):
  - USE layer (default): LayoutLMv3 (`microsoft/layoutlmv3-base`) encodes the page
    image + OCR-free word boxes (from the PDF text layer). Words are assigned to the
    nine canonical DDR sections via header anchors + vertical bands, giving a
    section-segmentation map and an annotated page image.
  - the same word/box/label tuples are emitted in LayoutLMv3 token-classification
    format, so this doubles as a labelled set for an optional fine-tune.

Canonical sections: header, daily_summary, planned_ops, operations, mud_properties,
gas_readings, pore_pressure, survey, bit_bha.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

CANONICAL_SECTIONS = [
    "header", "daily_summary", "planned_ops", "operations",
    "mud_properties", "gas_readings", "pore_pressure", "survey", "bit_bha",
]

# anchor text (lowercased) that marks the start of each section
SECTION_ANCHORS = {
    "daily_summary": ["summary of activities"],
    "planned_ops": ["summary of planned activities"],
    "operations": ["operations", "start time", "main - sub", "main -- sub", "end depth mmd"],
    "mud_properties": ["sample time", "fluid density", "funnel visc"],
    "gas_readings": ["total gas", "methane", "gas (ppm"],
    "pore_pressure": ["equ mud weight", "equivalent mud weight"],
    "survey": ["inclination", "azimuth"],
    "bit_bha": ["bit no", "bha", "nozzle"],
}

_COLORS = {
    "header": (66, 135, 245), "daily_summary": (52, 168, 83),
    "planned_ops": (160, 200, 60), "operations": (234, 67, 53),
    "mud_properties": (155, 81, 224), "gas_readings": (255, 153, 0),
    "pore_pressure": (0, 172, 193), "survey": (216, 27, 96),
    "bit_bha": (121, 85, 72),
}


@dataclass
class Word:
    text: str
    box: tuple[float, float, float, float]   # x0, top, x1, bottom (PDF coords)
    section: str = "header"


@dataclass
class PageLayout:
    page_index: int
    width: float
    height: float
    words: list[Word] = field(default_factory=list)

    def section_boxes(self) -> dict[str, tuple[float, float, float, float]]:
        """Bounding box per section = union of its word boxes."""
        out: dict[str, list[float]] = {}
        for w in self.words:
            if w.section not in out:
                out[w.section] = [w.box[0], w.box[1], w.box[2], w.box[3]]
            else:
                b = out[w.section]
                b[0] = min(b[0], w.box[0]); b[1] = min(b[1], w.box[1])
                b[2] = max(b[2], w.box[2]); b[3] = max(b[3], w.box[3])
        return {k: tuple(v) for k, v in out.items()}


def _clean(s: str) -> str:
    # collapse pdfplumber bold doubling for anchor matching
    import re
    return re.sub(r"((?:(.)\2){3,})", lambda m: m.group(1)[::2], s)


def segment_sections(pdf_path: str | Path, page_index: int = 0) -> PageLayout:
    """Assign every word on a page to a canonical section using header anchors."""
    import pdfplumber

    with pdfplumber.open(str(pdf_path)) as pdf:
        page = pdf.pages[page_index]
        width, height = page.width, page.height
        raw_words = page.extract_words(use_text_flow=True) or []

    # detect anchor y-positions
    anchors: list[tuple[float, str]] = []  # (top, section)
    # group words into lines by rounded top
    lines: dict[int, list[dict]] = {}
    for w in raw_words:
        lines.setdefault(round(w["top"] / 3), []).append(w)
    for _, lws in lines.items():
        line_text = _clean(" ".join(x["text"] for x in sorted(lws, key=lambda d: d["x0"]))).lower()
        for sect, keys in SECTION_ANCHORS.items():
            if any(k in line_text for k in keys):
                top = min(x["top"] for x in lws)
                anchors.append((top, sect))
                break
    anchors.sort()

    def section_for(top: float) -> str:
        cur = "header"
        for atop, sect in anchors:
            if top >= atop - 1:
                cur = sect
            else:
                break
        return cur

    words = [Word(text=w["text"], box=(w["x0"], w["top"], w["x1"], w["bottom"]),
                  section=section_for(w["top"])) for w in raw_words]
    return PageLayout(page_index=page_index, width=width, height=height, words=words)


def render_page_image(pdf_path: str | Path, page_index: int = 0, scale: float = 2.0):
    """Render a PDF page to a PIL image via pypdfium2."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    page = pdf[page_index]
    bitmap = page.render(scale=scale)
    return bitmap.to_pil()


def annotate_page(pdf_path: str | Path, page_index: int = 0,
                  out_path: str | Path | None = None, scale: float = 2.0):
    """Draw colored section boxes over the rendered page; return saved image path."""
    from PIL import Image, ImageDraw, ImageFont

    layout = segment_sections(pdf_path, page_index)
    img = render_page_image(pdf_path, page_index, scale).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    sx = img.width / layout.width
    sy = img.height / layout.height

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for sect, (x0, t, x1, b) in layout.section_boxes().items():
        color = _COLORS.get(sect, (120, 120, 120))
        box = (x0 * sx, t * sy, x1 * sx, b * sy)
        draw.rectangle(box, outline=color, width=3)
        draw.rectangle((box[0], box[1] - 18, box[0] + 9 * len(sect), box[1]),
                       fill=color + (220,))
        draw.text((box[0] + 2, box[1] - 17), sect, fill=(255, 255, 255), font=font)

    if out_path is None:
        out_path = Path(pdf_path).with_suffix(f".layout_p{page_index}.png")
    img.save(out_path)
    return str(out_path)


def run_layoutlmv3(pdf_path: str | Path, page_index: int = 0):
    """USE the LayoutLMv3 vision model: encode page image + word boxes, return
    hidden-state shape + the labelled word/box/section tuples (token-classification
    ready). Demonstrates real vision-model integration on a DDR page."""
    import torch
    from transformers import AutoProcessor, LayoutLMv3Model

    from ..common import load_config

    layout = segment_sections(pdf_path, page_index)
    image = render_page_image(pdf_path, page_index).convert("RGB")

    words = [w.text for w in layout.words]
    # LayoutLMv3 needs 0-1000 normalized integer boxes
    def norm(b):
        x0, t, x1, bo = b
        return [int(1000 * x0 / layout.width), int(1000 * t / layout.height),
                int(1000 * x1 / layout.width), int(1000 * bo / layout.height)]
    boxes = [norm(w.box) for w in layout.words]
    sections = [w.section for w in layout.words]

    model_id = load_config()["models"]["layout_vision"]
    processor = AutoProcessor.from_pretrained(model_id, apply_ocr=False)
    model = LayoutLMv3Model.from_pretrained(model_id)

    enc = processor(image, words, boxes=boxes, return_tensors="pt",
                    truncation=True, max_length=512)
    with torch.no_grad():
        out = model(**enc)

    return {
        "model": model_id,
        "n_words": len(words),
        "hidden_state_shape": tuple(out.last_hidden_state.shape),
        "section_label_set": CANONICAL_SECTIONS,
        "labelled_tokens": list(zip(words[:512], sections[:512])),
    }


def predict_sections(pdf_path: str | Path, page_index: int = 0,
                     model_dir: str | Path | None = None) -> dict:
    """USE the fine-tuned LayoutLMv3 section model to predict each word's section.

    Returns predicted section per word + agreement with the rule labels. Falls back
    with a clear message if the fine-tuned model has not been trained yet.
    """
    import torch
    from transformers import AutoProcessor, LayoutLMv3ForTokenClassification

    from ..common import resolve

    md = Path(model_dir) if model_dir else (resolve("models").parent / "models" / "layoutlmv3_sections")
    if not (md / "config.json").exists():
        return {"error": f"fine-tuned model not found at {md}; run "
                         f"`python -m ddr.vision.train_layout` first"}

    layout = segment_sections(pdf_path, page_index)
    image = render_page_image(pdf_path, page_index).convert("RGB")
    words = [w.text for w in layout.words]

    def norm(b):
        x0, t, x1, bo = b
        return [int(1000 * x0 / layout.width), int(1000 * t / layout.height),
                int(1000 * x1 / layout.width), int(1000 * bo / layout.height)]
    boxes = [norm(w.box) for w in layout.words]

    processor = AutoProcessor.from_pretrained(str(md), apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(str(md))
    model.eval()
    enc = processor(image, words, boxes=boxes, return_tensors="pt",
                    truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**enc).logits[0]
    pred_ids = logits.argmax(-1).tolist()

    id2label = model.config.id2label
    word_ids = enc.word_ids(0)
    preds: list[str] = []
    seen = set()
    for tok_i, wid in enumerate(word_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        preds.append(id2label[pred_ids[tok_i]])

    rule = [w.section for w in layout.words][:len(preds)]
    agree = sum(p == r for p, r in zip(preds, rule)) / max(len(preds), 1)
    from collections import Counter
    return {
        "model": str(md),
        "n_words": len(preds),
        "predicted_sections": dict(Counter(preds)),
        "agreement_with_rules": round(agree, 3),
    }


def main(argv=None):
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--annotate", action="store_true")
    ap.add_argument("--layoutlmv3", action="store_true")
    a = ap.parse_args(argv)
    if a.annotate:
        print("annotated ->", annotate_page(a.pdf, a.page))
    if a.layoutlmv3:
        r = run_layoutlmv3(a.pdf, a.page)
        r.pop("labelled_tokens")
        print(json.dumps(r, indent=2))
    if not (a.annotate or a.layoutlmv3):
        lay = segment_sections(a.pdf, a.page)
        for s, b in lay.section_boxes().items():
            print(f"{s:16s} {tuple(round(x,1) for x in b)}")


if __name__ == "__main__":
    main()
