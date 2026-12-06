"""Serve the small main file and the figure payload for in-browser transfer."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    '/main': ROOT / 'final_single/main.tex',
    '/fig1': ROOT / 'final_single/fig1data.tex',
    '/qual': ROOT / 'final_single/qualdata.tex',
}
META = {k: {'path': str(v), 'sha256': hashlib.sha256(v.read_bytes()).hexdigest(), 'bytes': v.stat().st_size}
        for k, v in FILES.items()}
PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>论文同步负载</title>
<body><h1>论文同步负载</h1><pre id="meta"></pre>
<script>fetch('/meta').then(r=>r.json()).then(d=>document.getElementById('meta').textContent=JSON.stringify(d,null,2));</script>'''.encode()

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            payload, kind = PAGE, 'text/html; charset=utf-8'
        elif self.path == '/meta':
            payload, kind = json.dumps(META).encode(), 'application/json'
        elif self.path in FILES:
            body = FILES[self.path].read_text(encoding='utf-8')
            payload = json.dumps({'text': body}).encode()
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
print(json.dumps({'url': 'http://127.0.0.1:%d/' % server.server_port, 'files': META}), flush=True)
server.serve_forever()
