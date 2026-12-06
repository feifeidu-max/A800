"""Serve the single self-contained manuscript on loopback."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'final_single/main.tex'
DIGEST = hashlib.sha256(FILE.read_bytes()).hexdigest()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/main':
            payload = json.dumps({'text': FILE.read_text(encoding='utf-8')}).encode()
            kind = 'application/json; charset=utf-8'
        elif self.path == '/':
            payload, kind = b'<meta charset="utf-8"><h1>manuscript</h1>', 'text/html; charset=utf-8'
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
print(json.dumps({'url': 'http://127.0.0.1:%d/' % server.server_port, 'sha256': DIGEST,
                  'bytes': FILE.stat().st_size}), flush=True)
server.serve_forever()
