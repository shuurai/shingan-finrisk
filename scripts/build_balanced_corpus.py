"""Build a class-balanced SFT train fold by oversampling positives.

Why this exists
---------------
``docs/09`` sections 27.11-27.15 closed the attribution chain: the LoRA arm emits a
constant ``0.0`` on every parseable row because the train fold is 97.89% majority
class -- the constant *is* the loss optimum. The input-consistency fix (v3, pinned
signals) changed the base model's behaviour but could not change what the LoRA
learned, because nothing about the target distribution moved. The one variable this
script moves is the training distribution: positives are duplicated (never removed,
never re-labelled) until the train fold reaches a target positive share.

Design constraints, each one load-bearing:

* **Line fidelity.** Every emitted line is the original JSONL line text, byte for
  byte -- duplicates included. A duplicated row must be *the same example*, not a
  re-serialised lookalike.
* **Determinism.** The shuffle seed is a CLI argument recorded in the manifest, so
  two runs with the same seed are byte-identical.
* **Validation fold untouched.** The eval split keeps the natural distribution:
  per-epoch loss on a balanced fold would not be comparable to anything.
* **Manifest provenance.** The output manifest is the source manifest plus a
  ``balance`` block (method, target share, factor, seed, counts, source SHA-256).
  ``eval lora``'s ``CorpusScope`` reads ``prompt_contract`` from the manifest, so
  copying it keeps the pinned-signal contract alive for scoring.
* **No new information.** Duplication adds sample exposures, not rows -- the
  leakage structure (purge margins, fold membership) is inherited unchanged.

This is a corpus *ablation*, so the result is not comparable with historical
artifacts by construction -- that incomparability is the point of the experiment,
not a defect to hide.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_factor(n_neg: int, n_pos: int, target_share: float) -> int:
    """How many *additional* copies of each positive line reach ``target_share``.

    With ``factor`` additional copies, every original positive stays, so the
    share is ``n_pos * (factor + 1) / (n_neg + n_pos * (factor + 1))``; solve for
    the factor nearest the target and never below one (a factor of zero is the
    source corpus itself, which the caller should refuse -- balancing to the
    natural share is a no-op, not a corpus).
    """
    if n_pos <= 0:
        raise ValueError(
            "the train fold holds no positives; oversampling cannot balance it -- "
            "this is a data problem, not a parameter problem"
        )
    if not 0.0 < target_share < 1.0:
        raise ValueError(f"target_share must be in (0, 1), got {target_share}")
    raw = (n_neg / n_pos) * (target_share / (1.0 - target_share))
    return max(1, round(raw) - 1)


def build(src_dir: Path, dst_dir: Path, target_share: float, seed: int) -> dict:
    src_manifest_path = src_dir / "manifest.json"
    if not src_manifest_path.is_file():
        raise FileNotFoundError(f"source corpus has no manifest: {src_manifest_path}")
    src_train = src_dir / "train.jsonl"
    src_valid = src_dir / "valid.jsonl"
    if not src_train.is_file():
        raise FileNotFoundError(f"source corpus has no train fold: {src_train}")

    lines: list[str] = []
    positives: list[str] = []
    label_of_line: dict[str, int] = {}
    n_pos = 0
    n_neg = 0
    with src_train.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.rstrip("\n")
            if not stripped:
                continue
            record = json.loads(stripped)
            meta = record.get("meta")
            label = meta.get("label_binary") if isinstance(meta, dict) else None
            if label is None:
                raise ValueError(
                    f"a train record carries no meta.label_binary; refusing to guess "
                    f"which rows to duplicate (sample_id={meta.get('sample_id') if isinstance(meta, dict) else '?'})"
                )
            lines.append(stripped)
            label_of_line[stripped] = label
            if label == 1:
                positives.append(stripped)
                n_pos += 1
            else:
                n_neg += 1

    factor = positive_factor(n_neg, n_pos, target_share)
    balanced = list(lines) + positives * factor
    random.Random(seed).shuffle(balanced)

    # The counts written to the manifest are measured from the emitted lines, not
    # derived from the formula -- a displayed share that the file does not contain
    # is the failure mode this project's reports exist to prevent.
    positives_final = sum(1 for line in balanced if label_of_line[line] == 1)

    dst_dir.mkdir(parents=True, exist_ok=True)
    with (dst_dir / "train.jsonl").open("wb") as handle:
        for line in balanced:
            handle.write(line.encode("utf-8"))
            handle.write(b"\n")
    shutil.copyfile(src_valid, dst_dir / "valid.jsonl")

    manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    manifest["balance"] = {
        "method": "oversample_positives",
        "target_positive_share": target_share,
        "additional_copies_per_positive": factor,
        "seed": seed,
        "rows_original": len(lines),
        "rows_final": len(balanced),
        "positives_original": n_pos,
        "positives_final": positives_final,
        "negatives": n_neg,
        "positive_share_final": positives_final / len(balanced),
        "source_train_sha256": sha256_file(src_train),
    }
    (dst_dir / "manifest.json").write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return manifest["balance"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("data/processed/sft_stage2_wide_seq4096_v3"),
        help="source corpus directory (train.jsonl / valid.jsonl / manifest.json)",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("data/processed/sft_stage2_wide_seq4096_v3_bal"),
        help="output corpus directory (created; existing files are overwritten)",
    )
    parser.add_argument(
        "--target-positive-share",
        type=float,
        default=0.5,
        help="desired positive share of the train fold after duplication (default 0.5)",
    )
    parser.add_argument("--seed", type=int, default=42, help="shuffle seed, recorded in the manifest")
    args = parser.parse_args(argv)

    try:
        balance = build(args.src, args.dst, args.target_positive_share, args.seed)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"balance build failed before writing anything: {exc}", file=sys.stderr)
        return 2

    print(f"source:            {args.src}")
    print(f"output:            {args.dst}")
    print(f"rows:              {balance['rows_original']} -> {balance['rows_final']}")
    print(f"positives:         {balance['positives_original']} x{1 + balance['additional_copies_per_positive']}"
          f" -> {balance['positives_final']}")
    print(f"positive share:    {balance['positives_original'] / balance['rows_original']:.4f}"
          f" -> {balance['positive_share_final']:.4f}")
    print(f"seed:              {balance['seed']}")
    print(f"valid fold:        copied byte-identically from the source (natural distribution)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
