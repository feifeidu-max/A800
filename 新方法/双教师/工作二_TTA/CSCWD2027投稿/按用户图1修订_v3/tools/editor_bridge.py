"""Serve one generated manuscript on loopback for direct browser editing."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / 'main.tex').read_text(encoding='utf-8')
DIGEST = hashlib.sha256(TEXT.encode()).hexdigest()
assert DIGEST == 'd1393e2b61f847be601caf414798e7c7a93f1572942b6c3c7910e2bf9940060e'
PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>论文稿件同步</title>
<style>body{font:16px sans-serif;max-width:1100px;margin:30px auto}textarea{width:100%;height:65vh;font:12px monospace}button{padding:10px 20px}#state{margin:12px 0}</style>
<h1>论文稿件同步</h1><p>作者新版图1与20篇参考文献修订稿。</p>
<button id="load">载入修订稿</button><div id="state">待载入</div>
<textarea aria-label="待同步的论文源码" readonly></textarea>
<script>document.getElementById('load').onclick=async()=>{const r=await fetch('/manuscript');const d=await r.json();document.querySelector('textarea').value=d.text;document.getElementById('state').textContent='已载入 '+d.text.length+' 字符';};</script></html>'''.encode()

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            payload, kind = PAGE, 'text/html; charset=utf-8'
        elif self.path == '/manuscript':
            payload = json.dumps({'text': TEXT, 'sha256': DIGEST}, ensure_ascii=True).encode()
            kind = 'application/json; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass

server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
receipt = {'url': 'http://127.0.0.1:%d/' % server.server_port, 'source_sha256': DIGEST}
with (ROOT / 'verification/editor_bridge_a1.json').open('x', encoding='utf-8') as f:
    json.dump(receipt, f, ensure_ascii=False, indent=2)
print(json.dumps(receipt), flush=True)
server.serve_forever()
