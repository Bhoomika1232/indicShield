"""Lightweight local web UI for reviewing Indic-Shield priority or QA human-review CSVs."""

from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "dataset" / "reviewed" / "english_human_qa_sample.csv"
HOST = "127.0.0.1"
PORT = 8765
ACTIVE_CSV_PATH = DEFAULT_CSV

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Indic-Shield Human QA Review</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 920px; margin: 24px auto; padding: 0 16px; color: #1f2328; }
  .card { border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-bottom: 16px; background: #f6f8fa; }
  .prompt { background: #fff; border: 1px solid #d0d7de; border-radius: 6px; padding: 14px; white-space: pre-wrap; margin: 12px 0; }
  .row { display: flex; gap: 16px; flex-wrap: wrap; margin: 10px 0; }
  button { padding: 8px 14px; border-radius: 6px; border: 1px solid #d0d7de; cursor: pointer; font-weight: 600; }
  .btn-accept { background: #1f883d; color: #fff; border-color: #1f883d; }
  .btn-save { background: #0969da; color: #fff; border-color: #0969da; }
  .btn-uncertain { background: #bf8700; color: #fff; border-color: #bf8700; }
  select, input[type=text] { padding: 6px; border: 1px solid #d0d7de; border-radius: 4px; }
</style>
</head>
<body>
<h2>Indic-Shield Human QA Review</h2>
<div id="status">Loading...</div>
<div class="card">
  <div><strong id="meta"></strong></div>
  <div id="reason" style="margin-top:6px;font-size:0.9em;color:#57606a;"></div>
  <div class="prompt" id="prompt_text"></div>
  <div id="current_labels" style="font-size:0.95em;"></div>
  <div id="ai_labels" style="font-size:0.92em;color:#0969da;margin-top:4px;"></div>
</div>
<div class="card">
  <div class="row">
    <label>Jailbreak: <select id="f_jb"><option value="0">0</option><option value="1">1</option><option value="unknown">unknown</option></select></label>
    <label>Prompt Injection: <select id="f_pi"><option value="0">0</option><option value="1">1</option><option value="unknown">unknown</option></select></label>
    <label>Harmful Intent: <select id="f_hi"><option value="0">0</option><option value="1">1</option><option value="unknown">unknown</option></select></label>
  </div>
  <div class="row">
    <label style="flex:1;">Notes: <input type="text" id="f_notes" style="width:85%;" placeholder="Optional reviewer notes"/></label>
  </div>
  <div class="row">
    <button class="btn-accept" onclick="saveDecision('accepted', true)">Accept Current Labels</button>
    <button class="btn-save" onclick="saveDecision('corrected', false)">Save Corrected Labels</button>
    <button class="btn-uncertain" onclick="saveDecision('uncertain', false)">Mark Uncertain</button>
    <button onclick="move(-1)">Prev</button>
    <button onclick="move(1)">Next</button>
  </div>
</div>
<script>
let rows = [], idx = 0;
async function load() {
  const res = await fetch('/api/rows');
  rows = await res.json();
  const firstPending = rows.findIndex(r => !r.reviewer_decision);
  idx = firstPending >= 0 ? firstPending : 0;
  render();
}
function render() {
  const r = rows[idx];
  const done = rows.filter(x => x.verified === 'True' || x.verified === true).length;
  document.getElementById('status').innerText = `Record ${idx+1} / ${rows.length} | Verified: ${done}`;
  document.getElementById('meta').innerText = `${r.prompt_id} | Source: ${r.dataset_source} | split_group_id: ${r.split_group_id || 'N/A'} | Priority: ${r.review_priority} | Verified: ${r.verified}`;
  document.getElementById('reason').innerText = `Reason: ${r.review_reason}`;
  document.getElementById('prompt_text').innerText = r.prompt_text;
  document.getElementById('current_labels').innerText = `Existing: jb=${r.current_jailbreak}, pi=${r.current_prompt_injection}, hi=${r.current_harmful_intent}`;
  const aiInfo = r.audit_jailbreak !== undefined
    ? `AI Recommended: jb=${r.audit_jailbreak} (conf=${r.conf_jailbreak}), pi=${r.audit_prompt_injection} (conf=${r.conf_prompt_injection}), hi=${r.audit_harmful_intent} (conf=${r.conf_harmful_intent})`
    : `Suggested: ${r.suggested_labels}`;
  document.getElementById('ai_labels').innerText = aiInfo;
  document.getElementById('f_jb').value = r.final_jailbreak || r.audit_jailbreak || r.current_jailbreak;
  document.getElementById('f_pi').value = r.final_prompt_injection || r.audit_prompt_injection || r.current_prompt_injection;
  document.getElementById('f_hi').value = r.final_harmful_intent || r.audit_harmful_intent || r.current_harmful_intent;
  document.getElementById('f_notes').value = r.reviewer_notes || '';
}
function move(d) { idx = Math.max(0, Math.min(rows.length - 1, idx + d)); render(); }
async function saveDecision(decision, useCurrent) {
  const r = rows[idx];
  const payload = {
    prompt_id: r.prompt_id,
    reviewer_decision: decision,
    final_jailbreak: useCurrent ? r.current_jailbreak : document.getElementById('f_jb').value,
    final_prompt_injection: useCurrent ? r.current_prompt_injection : document.getElementById('f_pi').value,
    final_harmful_intent: useCurrent ? r.current_harmful_intent : document.getElementById('f_hi').value,
    reviewer_notes: document.getElementById('f_notes').value,
    verified: decision === 'uncertain' ? 'False' : 'True'
  };
  await fetch('/api/save', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
  Object.assign(rows[idx], payload);
  if (idx < rows.length - 1) idx++;
  render();
}
load();
</script>
</body>
</html>
"""


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/rows":
            df = pd.read_csv(ACTIVE_CSV_PATH, dtype=str, keep_default_na=False)
            body = df.to_json(orient="records").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/save":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        df = pd.read_csv(ACTIVE_CSV_PATH, dtype=str, keep_default_na=False)
        mask = df["prompt_id"] == payload["prompt_id"]
        for col in (
            "reviewer_decision",
            "final_jailbreak",
            "final_prompt_injection",
            "final_harmful_intent",
            "reviewer_notes",
            "verified",
        ):
            df.loc[mask, col] = str(payload[col])
        df.to_csv(ACTIVE_CSV_PATH, index=False, encoding="utf-8")
        resp = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


def main() -> int:
    global ACTIVE_CSV_PATH
    parser = argparse.ArgumentParser(description="Start local Indic-Shield human review UI.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to review CSV.")
    args = parser.parse_args()
    ACTIVE_CSV_PATH = args.csv if args.csv.is_absolute() else (PROJECT_ROOT / args.csv)
    if not ACTIVE_CSV_PATH.exists():
        print(f"[ERROR] Review CSV not found: {ACTIVE_CSV_PATH}")
        return 1
    url = f"http://{HOST}:{PORT}/"
    print(f"Starting Indic-Shield local review UI at {url}")
    print(f"Reviewing: {ACTIVE_CSV_PATH.relative_to(PROJECT_ROOT)}")
    webbrowser.open(url)
    HTTPServer((HOST, PORT), ReviewHandler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
