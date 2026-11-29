#!/usr/bin/env python
"""Score the news table with a financial sentiment model and fill ``sentiment``.

Why this exists: ``news.parquet``'s ``sentiment`` column is a null-typed column —
every value missing — which made ``sent_mean_30d``, ``sent_std_30d`` and
``sent_neg_share_30d`` structurally NaN across the whole panel (the audit gate
calls this out as a hard defect). The aggregation code in
``shingan.features.text.aggregate_news_features`` already consumes the column, so
scoring the rows and writing them back is the entire integration: no schema
change, no builder change.

Model: ``ProsusAI/finbert`` (BERT-base fine-tuned on financial text, 3-class
positive / negative / neutral). The score written is ``P(positive) - P(negative)``,
in ``[-1, 1]``, which matches the pipeline's negative-share threshold of ``-0.2``.
Rows with neither a title nor a body get NaN — "nothing to score" is a different
fact from "scored neutral".

Usage
-----

Smoke first (a few hundred rows, proves the model loads and the mapping works)::

    ./.venv/Scripts/python.exe scripts/compute_news_sentiment.py --limit 200

Full run (~168k rows; roughly 15-25 minutes on the RTX 5090)::

    ./.venv/Scripts/python.exe scripts/compute_news_sentiment.py

Promote (atomic swap: the unscored table is kept as ``news_unscored.parquet``)::

    ./.venv/Scripts/python.exe scripts/compute_news_sentiment.py --promote

``--promote`` also writes ``news_scored_manifest.json`` next to the output with the
model id, row counts and score distribution, so a later reader can tell a scored
table from an unscored one without trusting the filename.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "raw" / "real" / "news.parquet"
DEFAULT_MODEL = "ProsusAI/finbert"
MANIFEST_VERSION = "1.0.0"

#: Batch size for GPU inference. BERT-base at 128 tokens fits comfortably at this
#: size on a 32 GB card; the CPU path below divides it by 16.
DEFAULT_BATCH_SIZE = 256
DEFAULT_MAX_LENGTH = 128


def build_scoring_text(frame: pd.DataFrame) -> list[str | None]:
    """Title + body per row; ``None`` when both are empty (the NaN contract)."""
    texts: list[str | None] = []
    for title, body in zip(frame["title"], frame["body"], strict=True):
        title = "" if pd.isna(title) else str(title).strip()
        body = "" if pd.isna(body) else str(body).strip()
        combined = " ".join(part for part in (title, body) if part)
        texts.append(combined or None)
    return texts


def score_texts(
    texts: list[str | None],
    *,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: str | None = None,
    log_every: int = 50,
) -> np.ndarray:
    """Score texts with the financial sentiment model.

    Args:
        texts: Texts to score; ``None`` entries pass through as NaN.
        model_name: HuggingFace model id.
        batch_size: Rows per forward pass.
        max_length: Tokenizer truncation length.
        device: ``cuda`` / ``cpu``; auto-detected when None.
        log_every: Batches between progress lines.

    Returns:
        A float array of ``P(positive) - P(negative)`` per row, NaN for None texts.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    # The label order is a property of the fine-tune, not of the architecture;
    # asserting it here means a re-pointed --model fails loudly instead of writing
    # an inverted score.
    labels = getattr(model.config, "id2label", {})
    assert labels.get(0) == "positive" and labels.get(1) == "negative" and labels.get(2) == "neutral", (
        f"unexpected label mapping {labels}; the P(positive)-P(negative) mapping "
        "assumes the ProsusAI/finbert label order"
    )

    positive_id = 0
    negative_id = 1
    scores = np.full(len(texts), np.nan, dtype=np.float64)
    indices = [index for index, text in enumerate(texts) if text is not None]
    print(f"device={device} model={model_name} scoring {len(indices)}/{len(texts)} rows", flush=True)

    autocast = device == "cuda"
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch = [texts[i] for i in batch_indices]  # type: ignore[index]
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast):
                logits = model(**encoded).logits.float()
            probabilities = torch.softmax(logits, dim=-1)
            values = (
                probabilities[:, positive_id] - probabilities[:, negative_id]
            ).cpu().numpy()
            scores[batch_indices] = values
            done = start + len(batch_indices)
            if (start // batch_size) % log_every == 0 or done == len(indices):
                print(f"  {done}/{len(indices)} scored", flush=True)
    return scores


def score_frame(
    frame: pd.DataFrame,
    *,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: str | None = None,
) -> pd.DataFrame:
    """Return a copy of ``frame`` with a float ``sentiment`` column."""
    scored = frame.copy()
    texts = build_scoring_text(scored)
    scored["sentiment"] = score_texts(
        texts,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    return scored


def promote(scored_path: Path, input_path: Path) -> Path:
    """Swap the scored table into ``input_path``, keeping the original as backup."""
    backup = input_path.with_name("news_unscored.parquet")
    if backup.exists():
        raise SystemExit(
            f"{backup} already exists; refusing to overwrite the unscored backup. "
            "Remove or rename it deliberately before promoting again."
        )
    shutil.move(input_path, backup)
    shutil.move(scored_path, input_path)
    print(f"promoted {scored_path.name} -> {input_path.name}; original kept as {backup.name}")
    return backup


def write_manifest(
    path: Path, *, frame: pd.DataFrame, model_name: str, elapsed_s: float
) -> None:
    scores = frame["sentiment"]
    payload = {
        "version": MANIFEST_VERSION,
        "date": date.today().isoformat(),
        "model": model_name,
        "score_definition": "P(positive) - P(negative), in [-1, 1]",
        "rows": int(len(frame)),
        "scored": int(scores.notna().sum()),
        "unscored_no_text": int(scores.isna().sum()),
        "mean": float(scores.mean()),
        "share_negative_le_-0.2": float((scores.dropna() <= -0.2).mean()),
        "elapsed_seconds": round(elapsed_s, 1),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"manifest written to {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None,
                        help="default: <input stem>_scored.parquet next to the input")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--device", default=None, choices=[None, "cuda", "cpu"], type=str)
    parser.add_argument("--limit", type=int, default=None,
                        help="score only the first N rows (smoke runs)")
    parser.add_argument("--promote", action="store_true",
                        help="after scoring, swap the output into the input path "
                        "(backup kept as news_unscored.parquet)")
    args = parser.parse_args(argv)

    import time

    input_path: Path = args.input
    if not input_path.is_file():
        raise SystemExit(f"input table {input_path} not found")
    output_path = args.output or input_path.with_name(f"{input_path.stem}_scored.parquet")

    frame = pd.read_parquet(input_path)
    if "sentiment" in frame.columns and frame["sentiment"].notna().any():
        raise SystemExit(
            f"{input_path} already carries non-null sentiment values; scoring again "
            "would overwrite them. Pass --input pointing at the unscored table."
        )
    if args.limit is not None:
        frame = frame.head(args.limit).copy()
        print(f"--limit {args.limit}: scoring the first {len(frame)} rows only")

    started = time.perf_counter()
    scored = score_frame(
        frame,
        model_name=args.model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
    )
    elapsed = time.perf_counter() - started

    scored.to_parquet(output_path, index=False)
    write_manifest(
        output_path.with_name(f"{output_path.stem}_manifest.json"),
        frame=scored,
        model_name=args.model,
        elapsed_s=elapsed,
    )
    if args.promote and args.limit is None:
        promote(output_path, input_path)
    elif args.promote:
        print("--limit given, skipping --promote (smoke runs never promote)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
