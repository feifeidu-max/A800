"""Serve the manuscript and save explicitly requested browser downloads on loopback."""
import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', required=True)
args = parser.parse_args()
root = Path(args.root).resolve()
verification = root / 'verification'
verification.mkdir(exist_ok=True)

class Handler(BaseHTTPRequestHandler):
    def send_headers(self, status, kind, length=0):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(length))
        self.send_header('Access-Control-Allow-Origin', 'https://www.overleaf.com')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()

    def do_OPTIONS(self):
        self.send_headers(204, 'text/plain')

    def do_GET(self):
        if self.path == '/main':
            target = root / 'main.tex'
            if not target.exists():
                self.send_headers(404, 'text/plain')
                return
            text = target.read_text(encoding='utf-8')
            data = text.encode('utf-8')
            payload = json.dumps({'name': 'main.tex', 'text': text, 'bytes': len(data),
                                  'sha256': hashlib.sha256(data).hexdigest()}).encode('utf-8')
        elif self.path == '/':
            payload = b'<!doctype html><meta charset="utf-8"><title>Manuscript revision transfer</title><p>Local manuscript transfer is ready.</p>'
        else:
            self.send_headers(404, 'text/plain')
            return
        self.send_headers(200, 'application/json' if self.path == '/main' else 'text/html', len(payload))
        self.wfile.write(payload)

    def do_POST(self):
        allowed = {'baseline.zip', 'remote-a1.zip', 'remote-a2.zip', 'remote-a3.zip',
                   'overleaf-a1.pdf', 'overleaf-a2.pdf', 'overleaf-a3.pdf',
                   'overleaf-a4.pdf', 'overleaf-a5.pdf', 'overleaf-a6.pdf',
                   'history-before.json', 'history-after.json',
                   'compile-a1.log', 'compile-a2.log', 'compile-a3.log',
                   'compile-a4.log', 'compile-a5.log', 'compile-a6.log'}
        name = self.path.removeprefix('/')
        length = int(self.headers.get('Content-Length', '0'))
        if name not in allowed or length < 1 or length > 10000000:
            self.send_headers(400, 'text/plain')
            return
        payload = self.rfile.read(length)
        target = verification / name
        try:
            with target.open('xb') as stream:
                stream.write(payload)
        except FileExistsError:
            self.send_headers(409, 'text/plain')
            return
        response = json.dumps({'name': name, 'bytes': len(payload),
                               'sha256': hashlib.sha256(payload).hexdigest()}).encode()
        self.send_headers(200, 'application/json', len(response))
        self.wfile.write(response)

    def log_message(self, *_):
        pass

server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
print(json.dumps({'url': f'http://127.0.0.1:{server.server_port}/', 'root': str(root)}), flush=True)
server.serve_forever()
