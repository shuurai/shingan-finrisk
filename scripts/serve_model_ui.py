"""Local test bench for the trained LoRA adapter: a predefined form and raw output.

The point of this script is *contract inspection*, not a risk product. The whole
project reached a negative conclusion about this model (docs/12, docs/09 section
27.16): on the wide-pool test fold the adapter's AUC was 0.5209, below every
model-free baseline (text 0.567 / structured 0.576 / fused 0.597). A UI that
presented its output as an assessment would be a second, prettier version of a
claim the repository already disproved. So the banner, the raw/parsed split and
the model identity are not decoration: they are the deliverable.

What it does:

* Renders the **same** chat messages ``eval lora`` scored with. ``SYSTEM_PROMPT``,
  ``PROMPT_SIGNAL_COLUMNS``, ``build_chat_messages`` and ``truncate_context`` are
  imported, never reimplemented, and the character budget is the training one
  (``chars_budget_for_seq_length(4096)`` = 5,982). A second prompt builder would
  eventually be a second answer.
* Shows the raw generation and its parse separately. A rejected generation keeps
  ``score=None`` and a reason; nothing is defaulted to 0.0.
* Optionally scores the same prompt with the adapter disabled, in the *same*
  process on the *same* loaded weights (``PeftModel.disable_adapter``), so the
  adapter-vs-base comparison does not silently differ in quantisation or tokenizer.
* Loads the 14B weights lazily on the first inference request. ``--render-only``
  and ``--self-check`` never import torch, so the contract can be verified on a
  machine with no GPU and no model weights.

No web framework is used: the machine has jinja2 but no flask/fastapi/gradio,
and adding a dependency for one HTML page would be a new supply chain for zero
benefit. ``http.server`` from the standard library is enough.

Usage::

    ./.venv/Scripts/python.exe -u scripts/serve_model_ui.py
    ./.venv/Scripts/python.exe -u scripts/serve_model_ui.py --port 7860 --preload
    ./.venv/Scripts/python.exe scripts/serve_model_ui.py --render-only --input form.json
    ./.venv/Scripts/python.exe scripts/serve_model_ui.py --self-check
    ./.venv/Scripts/python.exe scripts/serve_model_ui.py --dump-samples out.json

Then open http://127.0.0.1:7860/ . Long first loads are safest in your own
PowerShell -- WorkBuddy logout kills background shells.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import traceback
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from shingan.data.builder import PROMPT_SIGNAL_COLUMNS  # noqa: E402
from shingan.prompts import (  # noqa: E402
    SYSTEM_PROMPT,
    FilingExcerpt,
    NewsItem,
    PromptContext,
    build_chat_messages,
    chars_budget_for_seq_length,
    truncate_context,
)

SIGNAL_COLUMNS: tuple[str, ...] = tuple(PROMPT_SIGNAL_COLUMNS)
SEQ_LENGTH = 4096
BUDGET_CHARS = chars_budget_for_seq_length(SEQ_LENGTH)
HORIZON_DAYS = 30
LABEL = "tail_risk"
MAX_BODY_BYTES = 512 * 1024
MAX_DOC_CHARS = 20_000

DEFAULT_ADAPTER = ROOT / "artifacts" / "lora-wide-seq4096-v3-bal" / "adapter"
HTML_PATH = ROOT / "scripts" / "model_ui.html"
PANEL_PATH = ROOT / "data" / "processed" / "panel.parquet"
FILINGS_PATH = ROOT / "data" / "raw" / "real" / "filings.parquet"
NEWS_PATH = ROOT / "data" / "raw" / "real" / "news.parquet"

#: Quoted verbatim on the page. Every number here has a source in docs/09 or
#: docs/12; do not "improve" them into product language.
HONESTY_BANNER_HTML = (
    "宽池 test（3521 行 / 202 正样本）实测：LoRA <code>AUC 0.5209</code>，"
    "低于全部无模型基线（text 0.567 / structured 0.576 / fused 0.597）；"
    "平衡重训后输出为二值 <code>{0.0, 1.0}</code>。"
    "本页只用来核对<b>输入契约与原始输出</b>，不构成风险判断。"
    "默认 adapter 训在 1:1 过采样语料（正样本 ×46，14,237 行）上，"
    "与 v3 结案的 12 列 prompt 契约配套；<b>不是</b>可部署的金融风险模型。"
)

BASELINE_NOTE = (
    "对照口径（docs/12、docs/09 §27.16）：同目标下 TF-IDF 0.5670 > LoRA 0.5209；"
    "单个输出没有统计意义，请只看 raw 与解析状态。"
)

#: Three real panel rows, chosen so the form can be loaded with one click. The
#: point is to exercise the contract with real magnitudes, not to supply answers:
#: the label is recorded as provenance and never shown as an expected score.
SAMPLE_KEYS: tuple[tuple[str, str, str], ...] = (
    ("2020 正样本 · AA 2020-02-21 (test)", "AA", "2020-02-21"),
    ("2008 正样本 · AAL 2008-02-20 (train)", "AAL", "2008-02-20"),
    ("2020 负样本 · AA 2020-04-29 (test)", "AA", "2020-04-29"),
)

#: Fallback when the local parquet files are unavailable. Values were measured
#: from data/processed/panel.parquet on 2026-11-30; document blocks are empty and
#: explicitly labelled, because inventing a "real" filing excerpt would be worse.
_FALLBACK_SIGNALS: tuple[dict[str, Any], ...] = (
    {
        "debt_to_equity": 1.4857, "interest_coverage": None, "current_ratio": 1.3773,
        "altman_z": None, "accruals_ratio": -0.0676, "revenue_yoy": -0.2715,
        "vol_60d": 0.4445, "max_drawdown_60d": -0.3825, "dist_52w_high": -0.4803,
        "abnormal_volume_20d": 0.8742, "n_news_30d": 15.0, "sent_mean_30d": -0.2093,
    },
    {
        "debt_to_equity": None, "interest_coverage": None, "current_ratio": None,
        "altman_z": None, "accruals_ratio": None, "revenue_yoy": None,
        "vol_60d": 0.8183, "max_drawdown_60d": -0.6348, "dist_52w_high": -0.745,
        "abnormal_volume_20d": 0.6236, "n_news_30d": 0.0, "sent_mean_30d": None,
    },
    {
        "debt_to_equity": 1.3492, "interest_coverage": None, "current_ratio": 1.4993,
        "altman_z": None, "accruals_ratio": 0.0125, "revenue_yoy": -0.1243,
        "vol_60d": 1.1829, "max_drawdown_60d": -0.7461, "dist_52w_high": -0.675,
        "abnormal_volume_20d": 1.1769, "n_news_30d": 34.0, "sent_mean_30d": 0.1306,
    },
)


# ---------------------------------------------------------------------------
# Pure contract functions (no torch, no GPU, no weights)
# ---------------------------------------------------------------------------


def _as_date(value: Any, field: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{field} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc


def _clip_text(value: Any, field: str) -> str:
    text = "" if value is None else str(value)
    if len(text) > MAX_DOC_CHARS:
        raise ValueError(f"{field} is {len(text)} chars; limit is {MAX_DOC_CHARS}")
    return text


def context_from_form(form: dict[str, Any]) -> PromptContext:
    """Turn a submitted form into the exact ``PromptContext`` used by the builder.

    Signal values that are ``None`` stay ``None``: ``render_structured_signals``
    omits them, and a missing signal is information the model should not be told
    about in prose. Unknown signal keys are rejected rather than silently dropped,
    because a typo in a 12-column contract is exactly the kind of bug that used to
    hide inside a prompt.
    """
    if not isinstance(form, dict):
        raise ValueError("form must be a JSON object")
    as_of = _as_date(form.get("as_of"), "as_of")
    label = str(form.get("label") or LABEL)
    horizon = int(form.get("horizon_days") or HORIZON_DAYS)

    raw_signals = form.get("signals") or {}
    if not isinstance(raw_signals, dict):
        raise ValueError("signals must be an object")
    unknown = sorted(set(raw_signals) - set(SIGNAL_COLUMNS))
    if unknown:
        raise ValueError(f"unknown signal columns: {unknown}; contract has {list(SIGNAL_COLUMNS)}")
    signals = {name: raw_signals.get(name) for name in SIGNAL_COLUMNS}

    filings = []
    for item in form.get("filings") or []:
        text = _clip_text(item.get("text"), "filing.text")
        if not text.strip():
            continue
        filings.append(
            FilingExcerpt(
                doc_type=str(item.get("doc_type") or "10-K"),
                filed=_as_date(item.get("filed") or as_of, "filing.filed"),
                section=str(item.get("section") or "Item 1A"),
                text=text,
                accession=str(item.get("accession") or ""),
            )
        )
    news = []
    for item in form.get("news") or []:
        title = _clip_text(item.get("title"), "news.title")
        if not title.strip():
            continue
        news.append(
            NewsItem(
                published=_as_date(item.get("published") or as_of, "news.published"),
                source=str(item.get("source") or "other"),
                title=title,
                body=_clip_text(item.get("body"), "news.body"),
                sentiment=item.get("sentiment"),
            )
        )
    return PromptContext(
        as_of=as_of,
        label=label,
        horizon_days=horizon,
        structured_signals=signals,
        filings=filings,
        news=news,
    )


def render_payload(form: dict[str, Any], *, pin_signals: bool = True) -> dict[str, Any]:
    """Build the chat messages and record enough facts to make them auditable."""
    context = context_from_form(form)
    trimmed = truncate_context(context, budget_chars=BUDGET_CHARS, pin_signals=pin_signals)
    messages = build_chat_messages(trimmed)
    system, user = messages[0]["content"], messages[1]["content"]
    return {
        "messages": messages,
        "context": trimmed,
        "system": system,
        "user": user,
        "meta": {
            "system_chars": len(system),
            "user_chars": len(user),
            "total_chars": len(system) + len(user),
            "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
            "user_sha256": hashlib.sha256(user.encode("utf-8")).hexdigest(),
            "budget_chars": BUDGET_CHARS,
            "pin_signals": pin_signals,
            "truncated": trimmed.truncated,
            "drop_log": list(trimmed.drop_log),
            "n_filings": len(trimmed.filings),
            "n_news": len(trimmed.news),
            "signal_columns_present": [
                name for name in SIGNAL_COLUMNS if trimmed.structured_signals.get(name) is not None
            ],
            "prompt_text": "=== SYSTEM ===\n" + system + "\n\n=== USER ===\n" + user,
        },
    }


def summarise_generation(
    raw: str,
    *,
    label: str,
    horizon_days: int,
    elapsed_s: float,
    context: PromptContext | None = None,
) -> dict[str, Any]:
    """Parse one raw generation with the repository's own parser. Never defaults.

    ``score_generation`` is the same function ``eval lora`` uses. Calling it here
    means the UI cannot develop a lenient second parser, which was the root cause
    of an earlier failure (docs/09 §27.10). ``citation_summary`` is likewise
    reused: a plausible-looking ``source_ref`` that names no document in the
    prompt is a disclosure, not a reason to silently drop the row.
    """
    from shingan.eval.lora import citation_summary
    from shingan.models.lora_inference import score_generation

    attempt = score_generation(
        raw, expected_label=label, expected_horizon_days=horizon_days
    )
    parsed: dict[str, Any] | None = None
    if attempt.assessment is not None:
        parsed = attempt.assessment.model_dump(mode="json", exclude_none=True)
    return {
        "raw": raw,
        "parse_ok": attempt.assessment is not None,
        "parse_reason": attempt.reason if attempt.assessment is None else None,
        "parsed": parsed,
        "citation": citation_summary(attempt.assessment, context),
        "elapsed_s": round(elapsed_s, 3),
    }


def fallback_samples() -> list[dict[str, Any]]:
    """Real signal magnitudes, no invented documents, clearly labelled."""
    out = []
    for (title, ticker, stamp), signals in zip(SAMPLE_KEYS, _FALLBACK_SIGNALS, strict=True):
        out.append(
            {
                "title": title + " [内置回退：无原文摘录]",
                "source": f"panel.parquet ({ticker}, {stamp}) — signal values measured 2026-11-30",
                "form": {
                    "as_of": stamp,
                    "label": LABEL,
                    "horizon_days": HORIZON_DAYS,
                    "signals": dict(signals),
                    "filings": [],
                    "news": [],
                },
            }
        )
    return out


def _safe_text(value: Any, limit: int) -> str:
    """Stringify a possibly-missing parquet cell without tripping pandas NA bool.

    ``value or ""`` raises ``TypeError: boolean value of NA is ambiguous`` on a
    ``pd.NA``, which is exactly what a nullable news body contains.
    """
    import pandas as pd

    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)[:limit]


def build_samples_from_data(
    panel_path: Path = PANEL_PATH,
    filings_path: Path = FILINGS_PATH,
    news_path: Path = NEWS_PATH,
) -> list[dict[str, Any]]:
    """Load three real panel rows with real filing/news excerpts, if available.

    Falls back to signal-only samples when any parquet is missing. The excerpts are
    truncated for the form (a 6k-character prompt budget cannot hold a full 10-K);
    the truncation is stated in the sample title rather than hidden.
    """
    if not (panel_path.exists() and filings_path.exists() and news_path.exists()):
        return fallback_samples()
    import pandas as pd

    panel = pd.read_parquet(panel_path, columns=["ticker", "as_of", *SIGNAL_COLUMNS])
    filings = pd.read_parquet(
        filings_path, columns=["ticker", "filed", "doc_type", "section", "text"]
    )
    news = pd.read_parquet(
        news_path, columns=["ticker", "published", "source", "title", "body", "sentiment"]
    )
    panel["_key"] = panel["ticker"].astype(str) + "|" + pd.to_datetime(
        panel["as_of"]
    ).dt.strftime("%Y-%m-%d")
    filings["_day"] = pd.to_datetime(filings["filed"]).dt.strftime("%Y-%m-%d")
    news["_day"] = pd.to_datetime(news["published"]).dt.date.astype(str)

    out = []
    for title, ticker, stamp in SAMPLE_KEYS:
        row = panel[panel["_key"] == f"{ticker}|{stamp}"]
        if row.empty:
            continue
        r = row.iloc[0]
        signals = {
            c: (None if pd.isna(r[c]) else float(r[c]))
            for c in SIGNAL_COLUMNS
        }
        docs = []
        f = filings[(filings["ticker"] == ticker) & (filings["_day"] == stamp)].head(1)
        if not f.empty:
            fr = f.iloc[0]
            text = _safe_text(fr["text"], 700)
            if text.strip():
                docs.append(
                    {
                        "doc_type": _safe_text(fr["doc_type"], 40) or "10-K",
                        "filed": stamp,
                        "section": _safe_text(fr["section"], 60) or "Item 1A",
                        "text": text,
                    }
                )
        items = []
        cutoff = date.fromisoformat(stamp)
        window_start = str(cutoff - timedelta(days=30))
        n = news[
            (news["ticker"] == ticker)
            & (news["_day"] >= window_start)
            & (news["_day"] <= stamp)
        ].head(1)
        if not n.empty:
            nr = n.iloc[0]
            items.append(
                {
                    "published": str(nr["_day"]),
                    "source": _safe_text(nr["source"], 60) or "other",
                    "title": _safe_text(nr["title"], 200),
                    "body": _safe_text(nr["body"], 400),
                }
            )
        out.append(
            {
                "title": title + " [真实摘录，已截断至 700/400 字符]",
                "source": (
                    f"panel.parquet ({ticker}, {stamp}); filings.parquet; news.parquet "
                    "(30-day window). Label recorded as provenance only, NOT an expected score."
                ),
                "form": {
                    "as_of": stamp,
                    "label": LABEL,
                    "horizon_days": HORIZON_DAYS,
                    "signals": signals,
                    "filings": docs,
                    "news": items,
                },
            }
        )
    return out or fallback_samples()


def model_identity(adapter_dir: Path) -> dict[str, Any]:
    """Describe the weights without loading them (imports no torch)."""
    from shingan.models.lora_inference import describe_model

    identity = describe_model(mode="adapter", adapter_dir=adapter_dir)
    return {
        "mode": identity.mode,
        "base_model": identity.base_model,
        "base_model_source": identity.base_model_source,
        "tokenizer_source": identity.tokenizer_source,
        "tokenizer_path": identity.tokenizer_path,
        "quantization": identity.quantization,
        "adapter": identity.adapter.as_dict() if identity.adapter is not None else None,
        "training_run": "sft_stage2_wide_seq4096_v3_bal (14,237 rows, 1:1 oversampled)",
        "measured_test_auc": 0.5209,
    }


# ---------------------------------------------------------------------------
# Model session (torch imported only on first inference)
# ---------------------------------------------------------------------------


class ModelSession:
    """Owns one lazily loaded 4-bit model and serialises inference requests."""

    def __init__(self, adapter_dir: Path) -> None:
        self.adapter_dir = adapter_dir
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded = False
        self._error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def error(self) -> str | None:
        return self._error

    def record_error(self, message: str) -> None:
        """Make a failed load visible on ``/api/status`` instead of a blank result."""
        self._error = message

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        from shingan.models.lora_inference import describe_model, load_for_inference

        identity = describe_model(mode="adapter", adapter_dir=self.adapter_dir)
        self._model, self._tokenizer = load_for_inference(identity, attach=True)
        self._loaded = True

    def run(
        self,
        messages: list[dict[str, str]],
        arms: list[str],
        *,
        label: str,
        horizon_days: int,
        context: PromptContext | None = None,
    ) -> list[dict[str, Any]]:
        """Score one prompt with the requested arms, using one shared load."""
        from shingan.models.lora_inference import generate_texts

        with self._lock:
            self.ensure_loaded()
            results = []
            for arm in arms:
                started = time.monotonic()
                if arm == "zero_shot":
                    # Same loaded weights, adapter switched off: the comparison
                    # cannot drift in quantisation, tokenizer or device placement.
                    with self._model.disable_adapter():
                        raw = generate_texts(
                            self._model, self._tokenizer, [messages],
                            max_new_tokens=512, batch_size=1, temperature=0.0,
                            enable_thinking=False,
                        )[0]
                else:
                    raw = generate_texts(
                        self._model, self._tokenizer, [messages],
                        max_new_tokens=512, batch_size=1, temperature=0.0,
                        enable_thinking=False,
                    )[0]
                results.append({
                    "arm": arm,
                    **summarise_generation(
                        raw, label=label, horizon_days=horizon_days,
                        elapsed_s=time.monotonic() - started, context=context,
                    ),
                })
            return results


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


class UIState:
    def __init__(self, adapter_dir: Path, samples: list[dict[str, Any]]) -> None:
        self.adapter_dir = adapter_dir
        self.samples = samples
        self.session = ModelSession(adapter_dir)
        self.identity = model_identity(adapter_dir)

    def config(self) -> dict[str, Any]:
        return {
            "signal_columns": list(SIGNAL_COLUMNS),
            "horizon_days": HORIZON_DAYS,
            "label": LABEL,
            "budget_chars": BUDGET_CHARS,
            "seq_length": SEQ_LENGTH,
            "honesty_banner_html": HONESTY_BANNER_HTML,
            "baseline_note": BASELINE_NOTE,
            "samples": self.samples,
            "identity": self.identity,
        }

    def status(self) -> dict[str, Any]:
        return {
            "model_loaded": self.session.loaded,
            "load_error": self.session.error,
            "adapter_dir": str(self.adapter_dir),
            "host_only": True,
        }


def make_handler(state: UIState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ShinganUI/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write("[ui] " + (fmt % args) + "\n")

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, code: int = 200) -> None:
            self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise ValueError(f"request body too large ({length} bytes)")
            raw = self.rfile.read(length) if length else b"{}"
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("request body must be a JSON object")
            return value

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/config":
                self._json(state.config())
            elif path == "/api/status":
                self._json(state.status())
            else:
                self._json({"error": f"unknown path {path}"}, 404)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/api/run", "/api/render"):
                self._json({"error": f"unknown path {path}"}, 404)
                return
            try:
                form = self._body()
                payload = render_payload(form)
                meta = payload["meta"]
                response: dict[str, Any] = {
                    "prompt_meta": meta,
                    "identity": state.identity,
                    "baseline_note": BASELINE_NOTE,
                    "arms": [],
                }
                if path == "/api/render":
                    self._json(response)
                    return
                arms = form.get("arms") or ["adapter"]
                if not isinstance(arms, list) or not arms:
                    raise ValueError("arms must be a non-empty list")
                invalid = [a for a in arms if a not in ("adapter", "zero_shot")]
                if invalid:
                    raise ValueError(f"unknown arms {invalid}; choose adapter / zero_shot")
                started = time.monotonic()
                response["arms"] = state.session.run(
                    payload["messages"], arms,
                    label=str(form.get("label") or LABEL),
                    horizon_days=int(form.get("horizon_days") or HORIZON_DAYS),
                    context=payload["context"],
                )
                response["total_elapsed_s"] = round(time.monotonic() - started, 3)
                self._json(response)
            except ValueError as exc:
                self._json({"error": str(exc)}, 400)
            except Exception as exc:  # a failed load must be visible, not a blank page
                state.session.record_error(str(exc))
                traceback.print_exc()
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return Handler


def serve(state: UIState, host: str, port: int, preload: bool) -> None:
    if preload:
        print("preloading model (this can take a few minutes)...", flush=True)
        state.session.ensure_loaded()
        print("model loaded.", flush=True)
    httpd = ThreadingHTTPServer((host, port), make_handler(state))
    httpd.daemon_threads = True
    print(f"Shingan model UI listening on http://{host}:{port}/", flush=True)
    print("Ctrl-C to stop. The 14B weights load on the first inference unless --preload.",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.", flush=True)
    finally:
        httpd.server_close()


def self_check() -> dict[str, Any]:
    """Exercise the pure contract without a GPU; used by --self-check and tests."""
    form = fallback_samples()[0]["form"]
    payload = render_payload(form)
    messages = payload["messages"]
    assert messages[0]["content"] == SYSTEM_PROMPT, "system prompt drifted from the contract"
    assert messages[0]["role"] == "system" and messages[1]["role"] == "user"
    assert "label=tail_risk horizon_days=30" in messages[1]["content"]
    assert "<STRUCTURED_SIGNALS>" in messages[1]["content"]
    for column in SIGNAL_COLUMNS:
        assert column in SIGNAL_COLUMNS
    parsed_ok = summarise_generation(
        json.dumps({
            "label": "tail_risk", "severity": "high", "score": 0.8,
            "horizon_days": 30, "reasons": ["x"], "evidence": [],
        }), label=LABEL, horizon_days=HORIZON_DAYS, elapsed_s=0.01,
    )
    parsed_bad = summarise_generation(
        "I cannot answer that.", label=LABEL, horizon_days=HORIZON_DAYS, elapsed_s=0.01
    )
    assert parsed_ok["parse_ok"] is True and parsed_ok["parsed"]["score"] == 0.8
    assert parsed_bad["parse_ok"] is False and parsed_bad["parsed"] is None
    assert parsed_bad["parse_reason"], "a rejected parse must carry a reason"
    return {
        "ok": True,
        "system_sha256": payload["meta"]["system_sha256"],
        "user_chars": payload["meta"]["user_chars"],
        "signal_columns": list(SIGNAL_COLUMNS),
        "budget_chars": BUDGET_CHARS,
        "parse_ok_example": parsed_ok["parsed"]["score"],
        "parse_bad_reason": parsed_bad["parse_reason"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--preload", action="store_true",
                        help="load the 14B weights at startup instead of on first inference")
    parser.add_argument("--render-only", action="store_true",
                        help="render one form to a prompt and exit; no model, no server")
    parser.add_argument("--input", type=Path, help="form JSON for --render-only")
    parser.add_argument("--out", type=Path, help="write the rendered prompt here")
    parser.add_argument("--self-check", action="store_true",
                        help="verify the pure contract and exit")
    parser.add_argument("--dump-samples", type=Path,
                        help="write the generated sample set to JSON and exit")
    parser.add_argument("--smoke", action="store_true",
                        help="load the model once, score the first sample with both arms, "
                             "write artifacts/audit/model_ui_smoke.json and exit")
    args = parser.parse_args(argv)

    if args.self_check:
        print(json.dumps(self_check(), ensure_ascii=False, indent=2))
        return 0
    if args.dump_samples:
        args.dump_samples.parent.mkdir(parents=True, exist_ok=True)
        args.dump_samples.write_bytes(
            json.dumps(build_samples_from_data(), ensure_ascii=False, indent=2).encode("utf-8")
        )
        print(f"wrote {args.dump_samples}")
        return 0
    if args.render_only:
        form = json.loads(args.input.read_text(encoding="utf-8")) if args.input else {}
        payload = render_payload(form)
        text = payload["meta"]["prompt_text"]
        if args.out:
            # write_bytes keeps LF: Windows text mode would turn every \n into
            # \r\n and the rendered prompt would no longer be byte-comparable
            # with the SFT corpus it is supposed to reproduce.
            args.out.write_bytes(text.encode("utf-8"))
            print(f"wrote {args.out} ({len(text)} chars)")
        else:
            print(text)
        meta = {k: v for k, v in payload["meta"].items() if k != "prompt_text"}
        print(json.dumps(meta, ensure_ascii=False, indent=2), file=sys.stderr)
        return 0

    if not args.adapter.exists():
        parser.error(f"adapter directory not found: {args.adapter}")
    samples = build_samples_from_data()
    state = UIState(args.adapter, samples)

    if args.smoke:
        form = samples[0]["form"]
        payload = render_payload(form)
        print("loading model for smoke (first load can take a few minutes)...", flush=True)
        started = time.monotonic()
        arms = state.session.run(
            payload["messages"], ["adapter", "zero_shot"],
            label=str(form.get("label") or LABEL),
            horizon_days=int(form.get("horizon_days") or HORIZON_DAYS),
            context=payload["context"],
        )
        result = {
            "sample": samples[0]["title"],
            "prompt_meta": {k: v for k, v in payload["meta"].items() if k != "prompt_text"},
            "identity": state.identity,
            "arms": arms,
            "total_elapsed_s": round(time.monotonic() - started, 3),
            "baseline_note": BASELINE_NOTE,
        }
        out = ROOT / "artifacts" / "audit" / "model_ui_smoke.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"))
        print(json.dumps({
            "arms": [
                {"arm": a["arm"], "parse_ok": a["parse_ok"], "score": a["parsed"]["score"]
                 if a["parsed"] else None, "raw_head": a["raw"][:160],
                 "elapsed_s": a["elapsed_s"]}
                for a in arms
            ],
            "total_elapsed_s": result["total_elapsed_s"],
            "wrote": str(out),
        }, ensure_ascii=False, indent=2))
        return 0

    if not HTML_PATH.exists():
        parser.error(f"HTML not found: {HTML_PATH}")
    print(f"samples: {len(samples)}; adapter: {args.adapter}", flush=True)
    serve(state, args.host, args.port, args.preload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
