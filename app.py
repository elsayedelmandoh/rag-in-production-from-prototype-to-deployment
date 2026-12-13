"""Web UI over the same pipeline the evaluation measures.

    python app.py            # http://127.0.0.1:8000

Standard library only: one HTTP handler, one HTML page, one JSON endpoint. The
graph, retriever and guard all come from `rag/`, so what a user sees here is the
pipeline the numbers in docs/results.md were produced by.

The original requirements pinned Chainlit for this file. That stack does not
import in a clean install (chainlit -> literalai -> traceloop expects
opentelemetry.sdk._logs.export.LogExporter, which the current opentelemetry-sdk
no longer exports), so the UI ships dependency-free instead of shipping a file
that cannot start. See docs/architecture.md.
"""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rag.config import settings
from rag.models import get_guard_llm, get_llm
from rag.pipeline import build_guarded_graph
from rag.runtime import load_assets

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SDS assistant</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #0f1115; color: #e8eaed; }
  main { max-width: 780px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
  p.sub { color: #9aa0a6; margin: 0 0 24px; font-size: 14px; }
  form { display: flex; gap: 8px; }
  input[type=text] { flex: 1; padding: 12px 14px; border-radius: 10px; border: 1px solid #2a2f37;
    background: #161a20; color: #e8eaed; font-size: 15px; }
  button { padding: 12px 18px; border-radius: 10px; border: 0; background: #3b82f6; color: #fff;
    font-size: 15px; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .5; cursor: default; }
  #answer { margin-top: 24px; padding: 18px; border-radius: 12px; background: #161a20; border: 1px solid #232a33;
    white-space: pre-wrap; line-height: 1.55; min-height: 40px; }
  #sources { margin-top: 14px; font-size: 13px; color: #9aa0a6; white-space: pre-wrap; }
  .meta { margin-top: 10px; font-size: 12px; color: #6b7280; }
</style>
</head>
<body>
<main>
  <h1>SDS assistant</h1>
  <p class="sub">__CORPUS__ Answers come only from those documents.</p>
  <form id="f">
    <input id="q" type="text" autocomplete="off" placeholder="What PPE is required when handling STYRON 486M?">
    <button id="b" type="submit">Ask</button>
  </form>
  <div id="answer"></div>
  <div id="sources"></div>
  <div class="meta" id="meta"></div>
</main>
<script>
const DEMO = [
  "What is the relative density of STYRON 486M?",
  "What should be done if molten STYRON 486M contacts the skin?",
  "Above what temperature should STYRON 6300 be avoided?"
];
async function ask(question) {
  document.getElementById('q').value = question;
  document.getElementById('answer').textContent = 'Retrieving and answering...';
  document.getElementById('sources').textContent = '';
  document.getElementById('meta').textContent = '';
  const response = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question})});
  const data = await response.json();
  document.getElementById('answer').textContent = data.answer || '(no answer)';
  document.getElementById('sources').textContent = (data.sources || [])
    .map(s => `- ${s.product} | Section ${s.section}: ${s.section_title}`).join('\n');
  const timings = Object.entries(data.timings || {}).map(([k, v]) => `${k.replace('_ms','')} ${Math.round(v)}ms`).join(' · ');
  document.getElementById('meta').textContent = `${timings} · total ${data.total_ms}ms`;
}
const params = new URLSearchParams(location.search);
if (params.get('q')) {
  ask(params.get('q'));
}
if (params.get('demo')) {
  (async () => {
    for (const question of DEMO) {
      await ask(question);
      await new Promise(resolve => setTimeout(resolve, 2500));
    }
  })();
}
const form = document.getElementById('f');
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const question = document.getElementById('q').value.trim();
  if (!question) return;
  const button = document.getElementById('b');
  button.disabled = true;
  document.getElementById('answer').textContent = 'Retrieving and answering...';
  document.getElementById('sources').textContent = '';
  document.getElementById('meta').textContent = '';
  try {
    const response = await fetch('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question})});
    const data = await response.json();
    document.getElementById('answer').textContent = data.answer || '(no answer)';
    document.getElementById('sources').textContent = (data.sources || [])
      .map(s => `- ${s.product} | Section ${s.section}: ${s.section_title}`).join('\\n');
    const timings = Object.entries(data.timings || {}).map(([k, v]) => `${k.replace('_ms','')} ${Math.round(v)}ms`).join(' · ');
    document.getElementById('meta').textContent = `${timings} · total ${data.total_ms}ms` + (data.blocked ? ` · blocked: ${data.block_reason}` : '');
  } catch (error) {
    document.getElementById('answer').textContent = 'Request failed: ' + error;
  } finally {
    button.disabled = false;
  }
});
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    graph = None
    corpus_note = ""

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, PAGE.replace("__CORPUS__", Handler.corpus_note).encode(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        if self.path != "/api/ask":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        question = (payload.get("question") or "").strip()
        if not question:
            self._send(400, b'{"error":"question is required"}', "application/json")
            return
        started = time.perf_counter()
        result = Handler.graph.invoke({"question": question})
        body = json.dumps(
            {
                "question": question,
                "answer": result.get("answer", ""),
                "sources": result.get("sources", []),
                "timings": result.get("timings", {}),
                "blocked": result.get("blocked", False),
                "block_reason": result.get("block_reason", ""),
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
            }
        ).encode()
        self._send(200, body, "application/json")

    def log_message(self, fmt: str, *args) -> None:  # keep the console readable
        return


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    assets = load_assets()
    products = sorted({d.metadata["product_name"] for d in assets.documents})
    Handler.graph = build_guarded_graph(
        get_llm(), assets.store, guard_llm=get_guard_llm(), k=settings.top_k, chunks=assets.chunks
    )
    Handler.corpus_note = (
        f"{len(products)} safety data sheets, {len(assets.documents)} sections indexed."
    )
    print(f"{Handler.corpus_note} Serving on http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
