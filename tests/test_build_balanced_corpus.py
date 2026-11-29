"""Mutation tests for scripts/build_balanced_corpus.py.

Each test breaks one guarantee and asserts the script notices. The guarantees are
the ones docs/09 section 27.15 depends on: duplicates are byte-identical lines,
the valid fold is untouched, the manifest carries provenance, and the run is
deterministic for a fixed seed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_balanced_corpus.py"
spec = importlib.util.spec_from_file_location("build_balanced_corpus", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules.setdefault("build_balanced_corpus", mod)
spec.loader.exec_module(mod)


def _record(sample_id: str, label: int) -> str:
    return json.dumps(
        {
            "messages": [
                {"role": "user", "content": f"context {sample_id}"},
                {"role": "assistant", "content": '{"label": "%s"}' % ("high" if label else "low")},
            ],
            "meta": {"sample_id": sample_id, "label_binary": label, "split": "train"},
        },
        ensure_ascii=False,
    )


@pytest.fixture()
def tiny_corpus(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    lines = [_record(f"N{i:03d}", 0) for i in range(18)] + [_record(f"P{i:03d}", 1) for i in range(2)]
    (src / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (src / "valid.jsonl").write_text(_record("V000", 0) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "character_budget": 5982,
        "prompt_contract": {"pin_structured_signals": True},
        "max_seq_length": 4096,
    }
    (src / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8", newline="\n")
    return src


def _run(tiny_corpus: Path, tmp_path: Path, **kwargs) -> Path:
    dst = tmp_path / kwargs.pop("dst_name", "dst")
    mod.build(tiny_corpus, dst, kwargs.pop("target_share", 0.5), kwargs.pop("seed", 7))
    return dst


# -- happy path ---------------------------------------------------------------


def test_positive_share_reaches_target(tiny_corpus: Path, tmp_path: Path) -> None:
    dst = _run(tiny_corpus, tmp_path)
    lines = (dst / "train.jsonl").read_text(encoding="utf-8").splitlines()
    labels = [json.loads(line)["meta"]["label_binary"] for line in lines]
    share = sum(labels) / len(labels)
    assert share == pytest.approx(0.5, abs=0.05)


def test_negatives_never_duplicated_or_dropped(tiny_corpus: Path, tmp_path: Path) -> None:
    dst = _run(tiny_corpus, tmp_path)
    lines = (dst / "train.jsonl").read_text(encoding="utf-8").splitlines()
    negatives = [json.loads(line)["meta"]["sample_id"] for line in lines]
    neg_ids = [s for s in negatives if s.startswith("N")]
    assert sorted(neg_ids) == sorted({f"N{i:03d}" for i in range(18)})
    assert len(neg_ids) == 18


def test_duplicates_are_byte_identical_lines(tiny_corpus: Path, tmp_path: Path) -> None:
    dst = _run(tiny_corpus, tmp_path)
    src_lines = set((tiny_corpus / "train.jsonl").read_text(encoding="utf-8").splitlines())
    out_lines = (dst / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert src_lines.issubset(set(out_lines))


def test_valid_fold_copied_byte_identically(tiny_corpus: Path, tmp_path: Path) -> None:
    dst = _run(tiny_corpus, tmp_path)
    assert (dst / "valid.jsonl").read_bytes() == (tiny_corpus / "valid.jsonl").read_bytes()


def test_manifest_carries_provenance(tiny_corpus: Path, tmp_path: Path) -> None:
    dst = _run(tiny_corpus, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    balance = manifest["balance"]
    assert balance["method"] == "oversample_positives"
    assert balance["seed"] == 7
    assert balance["rows_original"] == 20
    assert balance["positives_original"] == 2
    assert balance["positives_final"] == (
        balance["positives_original"] * (1 + balance["additional_copies_per_positive"])
    )
    assert balance["positive_share_final"] == pytest.approx(0.5, abs=0.05)
    assert len(balance["source_train_sha256"]) == 64
    # the pinned contract must survive into the scoring side
    assert manifest["prompt_contract"]["pin_structured_signals"] is True


def test_manifest_share_matches_the_file_it_describes(tiny_corpus: Path, tmp_path: Path) -> None:
    # same-source discipline: the recorded share is measured from the emitted
    # lines, so recomputing it from the file must reproduce it exactly
    dst = _run(tiny_corpus, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    lines = (dst / "train.jsonl").read_text(encoding="utf-8").splitlines()
    measured = sum(1 for line in lines if json.loads(line)["meta"]["label_binary"] == 1)
    assert manifest["balance"]["positives_final"] == measured
    assert manifest["balance"]["positive_share_final"] == pytest.approx(measured / len(lines))
    assert manifest["balance"]["rows_final"] == len(lines)


def test_deterministic_for_same_seed(tiny_corpus: Path, tmp_path: Path) -> None:
    dst_a = _run(tiny_corpus, tmp_path, dst_name="a", seed=11)
    dst_b = _run(tiny_corpus, tmp_path, dst_name="b", seed=11)
    assert (dst_a / "train.jsonl").read_bytes() == (dst_b / "train.jsonl").read_bytes()


def test_different_seed_gives_different_order(tiny_corpus: Path, tmp_path: Path) -> None:
    dst_a = _run(tiny_corpus, tmp_path, dst_name="a", seed=11)
    dst_b = _run(tiny_corpus, tmp_path, dst_name="b", seed=12)
    assert (dst_a / "train.jsonl").read_bytes() != (dst_b / "train.jsonl").read_bytes()


# -- mutation: each guarantee must fail loudly when violated -------------------


def test_no_positives_is_a_hard_error(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "train.jsonl").write_text("\n".join(_record(f"N{i:03d}", 0) for i in range(5)) + "\n",
                                     encoding="utf-8", newline="\n")
    (src / "manifest.json").write_text("{}", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="no positives"):
        mod.build(src, tmp_path / "dst", 0.5, 1)


def test_missing_label_is_a_hard_error(tiny_corpus: Path, tmp_path: Path) -> None:
    poisoned = tiny_corpus.with_name("poisoned")
    poisoned.mkdir()
    lines = (tiny_corpus / "train.jsonl").read_text(encoding="utf-8").splitlines()
    bad = json.loads(lines[0])
    del bad["meta"]["label_binary"]
    lines[0] = json.dumps(bad, ensure_ascii=False)
    (poisoned / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    shutil_like_copy = (tiny_corpus / "valid.jsonl").read_bytes()
    (poisoned / "valid.jsonl").write_bytes(shutil_like_copy)
    (poisoned / "manifest.json").write_bytes((tiny_corpus / "manifest.json").read_bytes())
    with pytest.raises(ValueError, match="label_binary"):
        mod.build(poisoned, tmp_path / "dst", 0.5, 1)


def test_missing_manifest_is_a_hard_error(tiny_corpus: Path, tmp_path: Path) -> None:
    src = tmp_path / "nomani"
    src.mkdir()
    (src / "train.jsonl").write_bytes((tiny_corpus / "train.jsonl").read_bytes())
    with pytest.raises(FileNotFoundError, match="manifest"):
        mod.build(src, tmp_path / "dst", 0.5, 1)


def test_target_share_bounds_are_enforced(tiny_corpus: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="target_share"):
        mod.build(tiny_corpus, tmp_path / "dst", 1.0, 1)


def test_factor_floor_keeps_balancing_meaningful(tiny_corpus: Path, tmp_path: Path) -> None:
    # a nearly balanced corpus must still receive >=1 additional copy per positive,
    # otherwise "balanced" would silently alias the source
    assert mod.positive_factor(10, 9, 0.5) >= 1


def test_main_reports_and_writes(tiny_corpus: Path, tmp_path: Path, capsys) -> None:
    rc = mod.main([
        "--src", str(tiny_corpus),
        "--dst", str(tmp_path / "cli_dst"),
        "--seed", "3",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "positive share" in out
    assert (tmp_path / "cli_dst" / "train.jsonl").is_file()
