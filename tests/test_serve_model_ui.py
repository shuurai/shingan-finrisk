"""Tests for scripts/serve_model_ui.py -- the contract, not the GPU.

None of these tests load the 14B weights. The generation path is exercised with a
fake model whose ``disable_adapter`` records whether the zero-shot arm really ran
inside that context: deleting the context manager is a mutation this suite must
catch, because a "zero_shot" comparison that forgot to disable the adapter would
look like a plausible result and be one.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "serve_model_ui.py"
SPEC = importlib.util.spec_from_file_location("serve_model_ui", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
mod = importlib.util.module_from_spec(SPEC)
sys.modules["serve_model_ui"] = mod
SPEC.loader.exec_module(mod)

from shingan.prompts import SYSTEM_PROMPT  # noqa: E402


def form_fixture() -> dict:
    return {
        "as_of": "2020-02-21",
        "label": "tail_risk",
        "horizon_days": 30,
        "signals": dict.fromkeys(mod.SIGNAL_COLUMNS) | {
            "debt_to_equity": 1.4857,
            "n_news_30d": 15.0,
        },
        "filings": [{
            "doc_type": "10-K", "filed": "2020-02-21", "section": "Item 1A",
            "text": "Risk factors discussed here.",
        }],
        "news": [{
            "published": "2020-02-01", "source": "reuters",
            "title": "Alcoa shares fall", "body": "",
        }],
    }


# ---------------------------------------------------------------------------
# Pure contract
# ---------------------------------------------------------------------------


def test_signal_columns_match_the_prompt_contract() -> None:
    assert tuple(mod.PROMPT_SIGNAL_COLUMNS) == mod.SIGNAL_COLUMNS
    assert len(mod.SIGNAL_COLUMNS) == 12
    assert mod.BUDGET_CHARS == 5982
    assert mod.HORIZON_DAYS == 30
    assert mod.LABEL == "tail_risk"


def test_context_preserves_missing_signals_as_none() -> None:
    ctx = mod.context_from_form(form_fixture())
    assert list(ctx.structured_signals) == list(mod.SIGNAL_COLUMNS)
    assert ctx.structured_signals["debt_to_equity"] == 1.4857
    assert ctx.structured_signals["altman_z"] is None
    assert ctx.as_of.isoformat() == "2020-02-21"
    assert ctx.horizon_days == 30
    assert len(ctx.filings) == 1 and len(ctx.news) == 1
    assert ctx.filings[0].source_ref == "10-K:2020-02-21:Item 1A"


def test_unknown_signal_column_is_rejected_not_silently_dropped() -> None:
    form = form_fixture()
    form["signals"]["debt_to_equity_typo"] = 1.0
    with pytest.raises(ValueError, match="unknown signal columns"):
        mod.context_from_form(form)


def test_bad_date_is_rejected() -> None:
    form = form_fixture()
    form["as_of"] = "not-a-date"
    with pytest.raises(ValueError, match="ISO date"):
        mod.context_from_form(form)


def test_oversized_document_is_rejected() -> None:
    form = form_fixture()
    form["filings"][0]["text"] = "x" * (mod.MAX_DOC_CHARS + 1)
    with pytest.raises(ValueError, match="limit"):
        mod.context_from_form(form)


def test_render_uses_the_repository_system_prompt_verbatim() -> None:
    payload = mod.render_payload(form_fixture())
    assert payload["messages"][0]["content"] == SYSTEM_PROMPT
    assert payload["meta"]["system_sha256"] == hashlib.sha256(
        SYSTEM_PROMPT.encode("utf-8")
    ).hexdigest()
    assert payload["meta"]["system_chars"] == len(SYSTEM_PROMPT)
    for tag in ("<AS_OF>", "<TASK>", "<STRUCTURED_SIGNALS>", "<FILING_EXCERPTS>", "<NEWS>"):
        assert tag in payload["user"]


def test_render_omits_none_signals_and_reports_which_are_present() -> None:
    payload = mod.render_payload(form_fixture())
    block = payload["user"].split("<STRUCTURED_SIGNALS>")[1].split("</STRUCTURED_SIGNALS>")[0]
    assert "debt_to_equity: 1.4857" in block
    assert "n_news_30d: 15" in block
    assert "altman_z" not in block
    assert payload["meta"]["signal_columns_present"] == ["debt_to_equity", "n_news_30d"]
    assert payload["meta"]["truncated"] is False


def test_render_is_deterministic_and_label_change_moves_the_hash() -> None:
    a = mod.render_payload(form_fixture())
    b = mod.render_payload(form_fixture())
    assert a["meta"]["user_sha256"] == b["meta"]["user_sha256"]
    changed = form_fixture()
    changed["horizon_days"] = 90
    c = mod.render_payload(changed)
    assert c["meta"]["user_sha256"] != a["meta"]["user_sha256"]
    assert "horizon_days=90" in c["user"]


def test_long_context_is_truncated_and_reported() -> None:
    form = form_fixture()
    form["filings"][0]["text"] = "Risk. " * 2500  # 15k chars: under the 20k input cap, over the 5,982 budget
    payload = mod.render_payload(form)
    assert payload["meta"]["truncated"] is True
    assert payload["meta"]["drop_log"], "a truncation must not be silent"
    # pin_signals=True keeps every declared signal line even under pressure.
    assert len(payload["meta"]["signal_columns_present"]) == 2


# ---------------------------------------------------------------------------
# Output parsing: no lenient second parser, no defaulted score
# ---------------------------------------------------------------------------


def _valid_json(**overrides: object) -> str:
    payload = {
        "label": "tail_risk", "severity": "high", "score": 0.8,
        "horizon_days": 30, "reasons": ["x"], "evidence": [],
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_summarise_accepts_a_valid_generation() -> None:
    out = mod.summarise_generation(
        _valid_json(), label="tail_risk", horizon_days=30, elapsed_s=0.25
    )
    assert out["parse_ok"] is True
    assert out["parsed"]["score"] == 0.8
    assert out["parse_reason"] is None
    assert out["elapsed_s"] == 0.25
    assert out["citation"]["not_audited"] is True, "no context supplied => explicitly not audited"


def test_summarise_rejects_prose_without_defaulting_the_score() -> None:
    out = mod.summarise_generation(
        "I cannot answer that.", label="tail_risk", horizon_days=30, elapsed_s=0.0
    )
    assert out["parse_ok"] is False
    assert out["parsed"] is None
    assert out["parse_reason"], "a rejection needs a reason, not a bare None"
    assert out["citation"]["not_audited"] is True


def test_summarise_enforces_label_and_horizon() -> None:
    wrong_label = mod.summarise_generation(
        _valid_json(label="fraud_risk"), label="tail_risk", horizon_days=30, elapsed_s=0.0
    )
    wrong_horizon = mod.summarise_generation(
        _valid_json(horizon_days=365), label="tail_risk", horizon_days=30, elapsed_s=0.0
    )
    assert wrong_label["parse_ok"] is False
    assert wrong_horizon["parse_ok"] is False
    assert "label" in wrong_label["parse_reason"]
    assert "horizon" in wrong_horizon["parse_reason"]


def test_citation_summary_flags_a_fabricated_source_ref() -> None:
    """The smoke run's adapter cited a document that is not in the prompt.

    Reusing ``citation_summary`` means the UI reports this as a disclosure rather
    than quietly dropping the row or inventing a resolution.
    """
    payload = mod.render_payload(form_fixture())
    fake = json.dumps({
        "label": "tail_risk", "severity": "high", "score": 0.9,
        "horizon_days": 30, "reasons": ["x"],
        "evidence": [{
            "source_type": "filing",
            "source_ref": "10-K:2019-01-01:Item 9Z:made-up-accession",
            "quote": "never in the prompt",
        }],
    })
    out = mod.summarise_generation(
        fake, label="tail_risk", horizon_days=30, elapsed_s=0.0,
        context=payload["context"],
    )
    assert not out["citation"].get("not_audited", False)
    assert out["citation"]["n_unresolved"] == 1
    assert out["citation"]["n_resolved"] == 0
    assert "made-up-accession" in out["citation"]["unresolved"][0]["source_ref"]


def test_citation_summary_resolves_a_ref_from_the_form() -> None:
    payload = mod.render_payload(form_fixture())
    good = json.dumps({
        "label": "tail_risk", "severity": "low", "score": 0.1,
        "horizon_days": 30, "reasons": ["x"],
        "evidence": [{
            "source_type": "filing",
            "source_ref": "10-K:2020-02-21:Item 1A",
            "quote": "Risk factors discussed here.",
        }],
    })
    out = mod.summarise_generation(
        good, label="tail_risk", horizon_days=30, elapsed_s=0.0,
        context=payload["context"],
    )
    assert out["citation"]["n_resolved"] == 1
    assert out["citation"]["n_unresolved"] == 0


# ---------------------------------------------------------------------------
# Samples and the pandas-NA trap
# ---------------------------------------------------------------------------


def test_safe_text_handles_pandas_na_none_and_strings() -> None:
    assert mod._safe_text(pd.NA, 100) == ""
    assert mod._safe_text(None, 100) == ""
    assert mod._safe_text(float("nan"), 100) == ""
    assert mod._safe_text("  hello  ", 100) == "  hello  "
    assert mod._safe_text("abcdef", 3) == "abc"


def test_fallback_samples_are_labelled_and_have_no_invented_documents() -> None:
    samples = mod.fallback_samples()
    assert len(samples) == 3
    for sample in samples:
        assert "内置回退" in sample["title"]
        assert "panel.parquet" in sample["source"]
        assert list(sample["form"]["signals"]) == list(mod.SIGNAL_COLUMNS)
        assert sample["form"]["filings"] == []
        assert sample["form"]["news"] == []
    # The 2008 positive has no news in the local snapshot; the sample must say so.
    assert samples[1]["form"]["signals"]["n_news_30d"] == 0.0


def test_build_samples_falls_back_when_parquet_files_are_absent(tmp_path: Path) -> None:
    samples = mod.build_samples_from_data(
        tmp_path / "no_panel.parquet", tmp_path / "no_filings.parquet",
        tmp_path / "no_news.parquet",
    )
    assert len(samples) == 3
    assert all("内置回退" in s["title"] for s in samples)


def test_real_samples_are_generated_from_local_data() -> None:
    if not all(p.exists() for p in (mod.PANEL_PATH, mod.FILINGS_PATH, mod.NEWS_PATH)):
        pytest.skip("local parquet data not present")
    samples = mod.build_samples_from_data()
    assert len(samples) == 3
    assert all("真实摘录" in s["title"] for s in samples)
    for sample in samples:
        assert list(sample["form"]["signals"]) == list(mod.SIGNAL_COLUMNS)
        assert "NOT an expected score" in sample["source"]
        # the generated form must render without raising
        mod.render_payload(sample["form"])


# ---------------------------------------------------------------------------
# Identity and HTTP layer (no model load)
# ---------------------------------------------------------------------------


def test_model_identity_is_read_without_loading_weights() -> None:
    if not mod.DEFAULT_ADAPTER.exists():
        pytest.skip("adapter not present")
    identity = mod.model_identity(mod.DEFAULT_ADAPTER)
    assert identity["mode"] == "adapter"
    assert identity["base_model"] == "Qwen/Qwen3-14B"
    assert identity["quantization"].startswith("4-bit nf4")
    assert identity["adapter"]["weights_bytes"] > 100_000_000
    assert len(identity["adapter"]["weights_sha256"]) == 64
    assert identity["measured_test_auc"] == 0.5209


@pytest.fixture()
def http_server():
    if not mod.DEFAULT_ADAPTER.exists():
        pytest.skip("adapter not present")
    state = mod.UIState(mod.DEFAULT_ADAPTER, mod.fallback_samples())
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(state))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def _get(base: str, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(base + path, timeout=10) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _post(base: str, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_config_exposes_the_negative_verdict(http_server: str) -> None:
    code, cfg = _get(http_server, "/api/config")
    assert code == 200
    assert "0.5209" in cfg["honesty_banner_html"]
    assert cfg["identity"]["measured_test_auc"] == 0.5209
    assert cfg["signal_columns"] == list(mod.SIGNAL_COLUMNS)
    assert cfg["budget_chars"] == 5982
    assert len(cfg["samples"]) == 3


def test_status_reports_model_not_loaded(http_server: str) -> None:
    code, status = _get(http_server, "/api/status")
    assert code == 200
    assert status["model_loaded"] is False


def test_render_endpoint_never_loads_the_model(http_server: str) -> None:
    code, data = _post(http_server, "/api/render", form_fixture())
    assert code == 200
    assert data["arms"] == []
    assert data["prompt_meta"]["system_chars"] == len(SYSTEM_PROMPT)
    assert data["prompt_meta"]["truncated"] is False
    _, status = _get(http_server, "/api/status")
    assert status["model_loaded"] is False


def test_unknown_arm_is_rejected_before_any_model_load(http_server: str) -> None:
    payload = form_fixture() | {"arms": ["adapter", "magic"]}
    code, data = _post(http_server, "/api/run", payload)
    assert code == 400 and "unknown arms" in data["error"]
    _, status = _get(http_server, "/api/status")
    assert status["model_loaded"] is False


def test_invalid_form_returns_400(http_server: str) -> None:
    payload = form_fixture() | {"as_of": "garbage"}
    code, data = _post(http_server, "/api/render", payload)
    assert code == 400 and "ISO date" in data["error"]


def test_unknown_path_returns_404(http_server: str) -> None:
    code, _ = _get(http_server, "/api/does-not-exist")
    assert code == 404


# ---------------------------------------------------------------------------
# Generation arms: the disable_adapter context is the whole comparison
# ---------------------------------------------------------------------------


def test_zero_shot_arm_runs_inside_disable_adapter(monkeypatch) -> None:
    import shingan.models.lora_inference as li

    events: list[tuple] = []
    inside = {"flag": False}

    class Ctx:
        def __enter__(self):
            inside["flag"] = True
            events.append(("enter",))
            return self

        def __exit__(self, *args):
            inside["flag"] = False
            events.append(("exit",))
            return False

    class FakeModel:
        def disable_adapter(self):
            return Ctx()

    calls: list[dict] = []

    def fake_generate(model, tokenizer, conversations, **kwargs):
        calls.append({"inside_disable": inside["flag"], "kwargs": kwargs,
                      "n_conversations": len(conversations)})
        return [_valid_json()]

    monkeypatch.setattr(li, "generate_texts", fake_generate)
    monkeypatch.setattr(mod.ModelSession, "ensure_loaded", lambda self: None)

    session = mod.ModelSession(mod.DEFAULT_ADAPTER)
    session._model = FakeModel()
    session._tokenizer = object()
    session._loaded = True
    messages = mod.render_payload(form_fixture())["messages"]
    results = session.run(
        messages, ["adapter", "zero_shot"], label="tail_risk", horizon_days=30,
        context=mod.render_payload(form_fixture())["context"],
    )

    assert [r["arm"] for r in results] == ["adapter", "zero_shot"]
    assert all(r["parse_ok"] for r in results)
    assert len(calls) == 2
    # Mutation guard: if the context manager is removed (or moved to the adapter
    # arm), these two booleans stop distinguishing the arms and the test fails.
    assert calls[0]["inside_disable"] is False
    assert calls[1]["inside_disable"] is True
    assert events.count(("enter",)) == 1 and events.count(("exit",)) == 1
    for call in calls:
        assert call["n_conversations"] == 1
        assert call["kwargs"]["max_new_tokens"] == 512
        assert call["kwargs"]["temperature"] == 0.0
        assert call["kwargs"]["enable_thinking"] is False
        assert call["kwargs"]["batch_size"] == 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_self_check_cli(capsys) -> None:
    assert mod.main(["--self-check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["parse_bad_reason"]


def test_render_only_cli(tmp_path: Path, capsys) -> None:
    src = tmp_path / "form.json"
    dst = tmp_path / "prompt.txt"
    src.write_text(json.dumps(form_fixture()), encoding="utf-8")
    assert mod.main(["--render-only", "--input", str(src), "--out", str(dst)]) == 0
    text = dst.read_text(encoding="utf-8")
    assert SYSTEM_PROMPT in text
    assert "<AS_OF>2020-02-21</AS_OF>" in text
    assert "wrote" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Browser JS: the Python suite does not execute scripts/model_ui.html
# ---------------------------------------------------------------------------


def test_frontend_read_form_collects_news_body() -> None:
    """Regression guard for "undefined (reading 'value')" in the browser.

    docBlock() used to store a NEWS textarea as inputs.text while collectDocs()
    read g('body'). These tests never execute the page script, so the only way
    to catch it is to run it under node. The checker also mutates the fixed key
    back to the broken one and requires the check to fail.
    """
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node not available for the browser-JS harness")
    checker = ROOT / "scripts" / "check_model_ui_js.py"
    proc = subprocess.run(
        [sys.executable, str(checker), "--html", str(mod.HTML_PATH)],
        capture_output=True, text=True, timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["form"]["news"][0]["body"] == "Weak demand hit the quarter."
    assert report["assertions"]["mutation_detected"] is True
    assert "undefined" in report["mutation_error"]

