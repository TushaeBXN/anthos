#!/usr/bin/env python3
"""
anthos_server.py — Local OpenAI-Compatible API + Built-in Web Chat UI for Anthos v2.3.

Gives ANY local app (Open WebUI, VS Code / Continue, curl, Safari/Chrome, or your MacBook Pro
over home Wi-Fi with `--host 0.0.0.0`) full access to tool-powered Anthos:
  - Live zero-API-key `web_search` & `web_fetch`
  - Safe `python_calc` math evaluator
  - Hybrid vector (`nomic-embed-text`) + PDF/MD `knowledge/` RAG with source citations
  - Optional 2-pass `/verify` fact & math audit

Usage:
  anthos --serve                    # localhost:8088 (Web UI + OpenAI API)
  anthos --serve --host 0.0.0.0     # also reachable from your MacBook Pro / phone on LAN
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anthos_v2_agent import AnthosSession, REPO_ROOT

WEB_UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Anthos — Local Intelligence</title>
<style>
  :root { --bg:#0d1017; --panel:#151a24; --border:#252d3d; --text:#e8edf5; --muted:#8c98ad; --accent:#4ea1ff; --ok:#3dd68c; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; }
  header { padding:12px 18px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; gap:12px; }
  header h1 { margin:0; font-size:16px; font-weight:600; letter-spacing:0.2px; }
  header .sub { font-size:12px; color:var(--muted); }
  .controls { display:flex; align-items:center; gap:10px; font-size:13px; }
  .controls label { display:flex; align-items:center; gap:6px; cursor:pointer; color:var(--muted); }
  .controls button { background:#1e2636; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; cursor:pointer; font-size:12px; }
  .controls button:hover { border-color:var(--accent); }
  #chat { flex:1; overflow-y:auto; padding:20px; display:flex; flex-direction:column; gap:14px; max-width:920px; width:100%; margin:0 auto; }
  .msg { padding:12px 15px; border-radius:10px; line-height:1.52; white-space:pre-wrap; word-wrap:break-word; font-size:14px; }
  .user { align-self:flex-end; background:#1c2d4a; border:1px solid #2b4570; max-width:82%; }
  .bot { align-self:flex-start; background:var(--panel); border:1px solid var(--border); max-width:92%; }
  .meta { margin-top:8px; font-size:11px; color:var(--muted); display:flex; flex-wrap:wrap; gap:6px; }
  .pill { background:#1b2230; border:1px solid var(--border); border-radius:999px; padding:2px 8px; color:var(--ok); }
  form { padding:14px 18px; background:var(--panel); border-top:1px solid var(--border); display:flex; gap:10px; max-width:920px; width:100%; margin:0 auto; }
  textarea { flex:1; background:#0d1017; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-size:14px; font-family:inherit; resize:none; min-height:44px; max-height:140px; }
  textarea:focus { outline:none; border-color:var(--accent); }
  #send { background:var(--accent); color:#07111e; font-weight:600; border:none; border-radius:8px; padding:0 18px; cursor:pointer; font-size:14px; }
  #send:disabled { opacity:0.5; cursor:wait; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Anthos <span class="sub">· Anthos Intelligence (Local M4)</span></h1>
    <div class="sub">Live Web Search · Hybrid PDF/MD Knowledge RAG · Exact Math (`python_calc`)</div>
  </div>
  <div class="controls">
    <label><input type="checkbox" id="verify" /> 2-pass /verify</label>
    <button id="resetBtn" type="button">Reset</button>
  </div>
</header>
<main id="chat">
  <div class="msg bot">What are we working on today?</div>
</main>
<form id="form">
  <textarea id="input" rows="1" placeholder="Ask Anthos anything (Enter to send, Shift+Enter for newline)..."></textarea>
  <button id="send" type="submit">Send</button>
</form>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
const send = document.getElementById('send');
const verifyEl = document.getElementById('verify');
const sid = 'web-' + Math.random().toString(36).slice(2, 10);

function addMsg(role, text, meta) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  if (meta) {
    const m = document.createElement('div');
    m.className = 'meta';
    (meta.tools_used || []).forEach(t => {
      const s = document.createElement('span'); s.className = 'pill'; s.textContent = 'tool: ' + t; m.appendChild(s);
    });
    if ((meta.citations || []).length) {
      const s = document.createElement('span'); s.className = 'pill'; s.textContent = 'docs: ' + meta.citations.length; m.appendChild(s);
    }
    if (meta.stats) {
      const s = document.createElement('span'); s.textContent = meta.stats; m.appendChild(s);
    }
    div.appendChild(m);
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

document.getElementById('resetBtn').onclick = async () => {
  await fetch('/api/reset', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({session_id:sid}) });
  chat.innerHTML = '';
  addMsg('bot', 'What are we working on today?');
};

input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); document.getElementById('form').requestSubmit(); }
});

document.getElementById('form').onsubmit = async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  addMsg('user', text);
  const thinking = addMsg('bot', 'Thinking / checking tools...');
  send.disabled = true;
  try {
    const res = await fetch('/api/chat', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({ message:text, session_id:sid, verify:verifyEl.checked })
    });
    const data = await res.json();
    thinking.remove();
    addMsg('bot', data.reply || data.error || '(empty)', data);
  } catch (err) {
    thinking.textContent = 'Error: ' + err;
  } finally {
    send.disabled = false;
    input.focus();
  }
};
</script>
</body>
</html>
"""


class ServerState:
    def __init__(self, model: str, ollama_url: str, workspace: Path, num_ctx: int) -> None:
        self.model = model
        self.ollama_url = ollama_url
        self.workspace = workspace
        self.num_ctx = num_ctx
        self.lock = threading.Lock()
        self.sessions: dict[str, AnthosSession] = {}

    def get_session(self, sid: str, verify: bool = False) -> AnthosSession:
        with self.lock:
            s = self.sessions.get(sid)
            if s is None:
                s = AnthosSession(
                    model=self.model,
                    url=self.ollama_url,
                    workspace=self.workspace,
                    num_ctx=self.num_ctx,
                    verify_mode=verify,
                    non_interactive=True,
                )
                self.sessions[sid] = s
            else:
                s.verify_mode = verify
            return s

    def reset_session(self, sid: str) -> None:
        with self.lock:
            if sid in self.sessions:
                self.sessions[sid].reset()


def make_handler(state: ServerState):
    class AnthosHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[anthos-server] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = WEB_UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path in ("/v1", "/v1/"):
                self._send_json(200, {
                    "service": "Anthos v2.3 OpenAI-Compatible Local API",
                    "web_ui": "http://127.0.0.1:8088/",
                    "endpoints": ["/v1/models", "/v1/chat/completions", "/health"],
                    "model": "anthos-v2",
                })
                return
            if self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": "anthos-v2",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "anthos-intelligence",
                    }],
                })
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": state.model})
                return
            self._send_json(404, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            if self.path == "/api/reset":
                state.reset_session(str(body.get("session_id", "default")))
                self._send_json(200, {"ok": True})
                return

            if self.path == "/api/chat":
                msg = str(body.get("message", "")).strip()
                if not msg:
                    self._send_json(400, {"error": "Missing message"})
                    return
                sid = str(body.get("session_id", "default"))
                verify = bool(body.get("verify", False))
                sess = state.get_session(sid, verify=verify)
                res = sess.ask(msg)
                self._send_json(200, res)
                return

            if self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                if not isinstance(msgs, list) or not msgs:
                    self._send_json(400, {"error": "Missing messages array"})
                    return
                stream = bool(body.get("stream", False))
                verify = bool(body.get("verify", False))
                # Build fresh session seeded with prior conversation turns (preserving locked static prefix at index 0)
                sess = AnthosSession(
                    model=state.model,
                    url=state.ollama_url,
                    workspace=state.workspace,
                    num_ctx=state.num_ctx,
                    verify_mode=verify,
                    non_interactive=True,
                )
                prior = [m for m in msgs[:-1] if m.get("role") in ("user", "assistant")]
                sess.messages.extend({"role": m["role"], "content": str(m.get("content", ""))} for m in prior)
                last_user = str(msgs[-1].get("content", "")).strip()
                res = sess.ask(last_user)
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                now = int(time.time())
                model_name = str(body.get("model", "anthos-v2"))

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": res["reply"]}, "finish_reason": None}],
                    }
                    done = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": now,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(f"data: {json.dumps(done)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": now,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": res["reply"]},
                        "finish_reason": "stop",
                    }],
                    "anthos_meta": {
                        "tools_used": res["tools_used"],
                        "citations": res["citations"],
                        "stats": res["stats"],
                    },
                })
                return

            self._send_json(404, {"error": f"Unknown route: {self.path}"})

    return AnthosHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Anthos v2.3 Local OpenAI API + Web UI Server")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN access)")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--model", default="anthos-v2:latest")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--workspace", default=str(REPO_ROOT))
    ap.add_argument("--num-ctx", type=int, default=16384)
    a = ap.parse_args()

    state = ServerState(a.model, a.ollama_url, Path(a.workspace), a.num_ctx)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    print(f"Anthos Server listening on http://{a.host}:{a.port} (model={a.model})")
    print(f"  Web Chat UI : http://{a.host}:{a.port}/")
    print(f"  OpenAI API  : http://{a.host}:{a.port}/v1/chat/completions  (model: anthos-v2)")
    print("  Press Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Anthos server.")
        srv.server_close()


if __name__ == "__main__":
    main()
