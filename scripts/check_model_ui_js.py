"""Run the model test bench's browser JavaScript under node with a stub DOM.

Why this exists
---------------
The Python suite (tests/test_serve_model_ui.py) covers the HTTP handler and the
prompt contract, but it never executes the <script> in scripts/model_ui.html.
A key mismatch shipped there: docBlock() stored a NEWS textarea as inputs.text
while collectDocs() read g('body'), so the first click on any button threw
"TypeError: Cannot read properties of undefined (reading 'value')" -- the
default sample contains one news item.

This harness executes that script under node with a minimal DOM, calls
readForm() on a form containing BOTH a filing and a news item, and asserts the
collected payload. It also restores the broken key in a mutated copy of the
HTML and requires the check to FAIL: a guard that cannot detect the original
bug is not a guard.

Usage::

    ./.venv/Scripts/python.exe scripts/check_model_ui_js.py
    ./.venv/Scripts/python.exe scripts/check_model_ui_js.py --html scripts/model_ui.html
    ./.venv/Scripts/python.exe scripts/check_model_ui_js.py --node C:/path/to/node.exe

Exit 0 = pass, 1 = check failed or node unavailable. Output is one JSON object.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from shingan.data.builder import PROMPT_SIGNAL_COLUMNS  # noqa: E402

DEFAULT_HTML = ROOT / "scripts" / "model_ui.html"

FORM = {
    "as_of": "2020-02-21",
    "label": "tail_risk",
    "horizon_days": 30,
    "signals": dict.fromkeys(PROMPT_SIGNAL_COLUMNS) | {
        "debt_to_equity": 1.4857,
        "n_news_30d": 15.0,
    },
    "filings": [{
        "doc_type": "10-K", "filed": "2020-02-21", "section": "Item 1A",
        "text": "Risk factors discussed here.",
    }],
    "news": [{
        "published": "2020-02-01", "source": "reuters",
        "title": "Alcoa shares fall", "body": "Weak demand hit the quarter.",
    }],
}

# The mutation must be a single, exact substitution of the fixed lines. If the
# page is refactored, count(old) != 1 raises instead of silently passing.
BROKEN_KEY_A = (
    "inputs[bodyKey] = field(row2, bodyKey, data?.text ?? data?.body ?? '', 'textarea');",
    "inputs.text = field(row2, bodyKey, data?.text ?? data?.body ?? '', 'textarea');",
)
BROKEN_KEY_B = (
    "inputs[bodyKey].classList.add('wide');",
    "inputs.text.classList.add('wide');",
)

HARNESS = r"""
'use strict';
// ---- minimal DOM stub (real querySelectorAll is descendant-recursive) ------
class El {
  constructor(tag) {
    this.tag = tag; this.children = []; this.dataset = {}; this.style = {};
    this._value = ''; this.type = ''; this.textContent = ''; this.className = '';
    this.readOnly = false; this._innerHTML = '';
    this.classList = { add: (c) => { this.className = (this.className + ' ' + c).trim(); } };
  }
  set value(v) { this._value = (v === null || v === undefined) ? '' : String(v); }
  get value() { return this._value; }
  set innerHTML(v) { this._innerHTML = v; if (v === '') this.children = []; }
  get innerHTML() { return this._innerHTML; }
  append(...nodes) { for (const n of nodes) this.children.push(n); }
  descendants() {
    const out = [];
    for (const c of this.children) { out.push(c); out.push(...c.descendants()); }
    return out;
  }
  querySelectorAll(sel) {
    const all = this.descendants();
    if (sel === '.doc') return all.filter(c => c.className.split(' ').includes('doc'));
    if (sel === 'input[data-signal]')
      return all.filter(c => c.tag === 'input' && c.dataset.signal !== undefined);
    if (sel === 'input') return all.filter(c => c.tag === 'input');
    return [];
  }
}
const ids = {};
function mk(id) { const e = new El('div'); e.id = id; ids[id] = e; return e; }
for (const id of ['as_of','label','horizon_days','signals','filings','news','status',
                  'bannerText','banner','sampleSelect','result','promptMeta',
                  'promptText','identity','runBtn','compareBtn','renderBtn',
                  'loadSample','clearForm','addFiling','addNews']) mk(id);
const document = {
  createElement: (tag) => new El(tag),
  getElementById: (id) => ids[id] || mk(id),
};

// ---- page script, verbatim except for the trailing init() call -----------
__PAGE_SCRIPT__

// ---- exercise: build both document kinds, then read the form back --------
const FORM = __FORM_JSON__;
CONFIG = { signal_columns: __COLUMNS_JSON__ };
$('as_of').value = FORM.as_of;
$('label').value = FORM.label;
$('horizon_days').value = String(FORM.horizon_days);
buildSignals($('signals'), CONFIG.signal_columns, FORM.signals);
for (const f of FORM.filings) docBlock($('filings'), 'filing', f);
for (const n of FORM.news) docBlock($('news'), 'news', n);
let out;
try {
  out = { ok: true, form: readForm() };
} catch (e) {
  out = { ok: false, error: String(e) };
}
process.stdout.write('__RESULT__' + JSON.stringify(out) + '\n');
"""


def extract_script(html: str) -> str:
    """Pull the page's <script> out, minus the trailing init() (which fetches)."""
    match = re.search(r"<script>([\s\S]*?)</script>", html)
    if not match:
        raise ValueError("no <script> block found in the HTML")
    script = match.group(1)
    patched = re.sub(
        r"^\s*init\(\);\s*$", "// init() skipped by check_model_ui_js",
        script, flags=re.M,
    )
    if patched == script:
        raise ValueError("trailing init(); not found -- the page structure changed")
    return patched


def run_node(script: str, *, node: str, form: dict, columns: list[str]) -> dict:
    harness = (
        HARNESS.replace("__PAGE_SCRIPT__", script)
        .replace("__FORM_JSON__", json.dumps(form, ensure_ascii=False))
        .replace("__COLUMNS_JSON__", json.dumps(columns))
    )
    fd, path = tempfile.mkstemp(suffix=".js", prefix="shingan_ui_", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(harness)
        proc = subprocess.run([node, path], capture_output=True, text=True, timeout=60)
    finally:
        if os.path.exists(path):
            os.remove(path)
    marker = "__RESULT__"
    lines = [line for line in proc.stdout.splitlines() if line.startswith(marker)]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(
            f"node harness failed (exit {proc.returncode}): "
            f"{proc.stdout.strip()} {proc.stderr.strip()}"
        )
    return json.loads(lines[-1][len(marker):])


def check_html(html: str, *, node: str = "node") -> dict:
    """Assert the fixed page collects a news body, and that the old bug fails."""
    resolved = shutil.which(node)
    if not resolved:
        raise RuntimeError(f"node executable not found: {node!r}; pass --node <path>")
    columns = list(PROMPT_SIGNAL_COLUMNS)

    good = run_node(extract_script(html), node=resolved, form=FORM, columns=columns)
    form = good.get("form") or {}
    assertions = {
        "readForm_ok": good.get("ok") is True,
        "filing_text_collected": (
            len(form.get("filings", [])) == 1
            and form["filings"][0].get("text") == FORM["filings"][0]["text"]
        ),
        "news_body_collected": (
            len(form.get("news", [])) == 1
            and form["news"][0].get("body") == FORM["news"][0]["body"]
        ),
        "numeric_signal_roundtrip": (
            form.get("signals", {}).get("debt_to_equity") == 1.4857
        ),
        "empty_signal_is_null": form.get("signals", {}).get("altman_z") is None,
        "as_of_preserved": form.get("as_of") == "2020-02-21",
    }

    # Put the original bug back. If this copy still reads the form, the harness
    # is not actually exercising the DOM path and the guard is worthless.
    broken = html
    for old, new in (BROKEN_KEY_A, BROKEN_KEY_B):
        if broken.count(old) != 1:
            raise RuntimeError(
                f"mutation anchor not unique ({broken.count(old)} matches): {old}"
            )
        broken = broken.replace(old, new, 1)
    bad = run_node(extract_script(broken), node=resolved, form=FORM, columns=columns)
    assertions["mutation_detected"] = (
        bad.get("ok") is False and "undefined" in str(bad.get("error", ""))
    )

    return {
        "ok": all(assertions.values()),
        "assertions": assertions,
        "node": resolved,
        "good_error": good.get("error"),
        "mutation_error": bad.get("error"),
        "form": form,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--node", default="node")
    args = parser.parse_args(argv)
    try:
        report = check_html(args.html.read_text(encoding="utf-8"), node=args.node)
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
