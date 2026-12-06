"""Transfer the revised manuscript and its browser downloads over loopback."""
import argparse
import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', required=True)
args = parser.parse_args()
root = Path(args.root).resolve()
verification = root / 'verification'
verification.mkdir(parents=True, exist_ok=True)

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, kind, data=b''):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Access-Control-Allow-Origin', 'https://www.overleaf.com')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_OPTIONS(self):
        self.respond(204, 'text/plain')

    def do_GET(self):
        if self.path == '/main':
            data = (root / 'main.tex').read_bytes()
            payload = json.dumps({'name': 'main.tex', 'text': data.decode('utf-8'),
                                  'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}).encode()
            self.respond(200, 'application/json', payload)
        elif self.path == '/':
            self.respond(200, 'text/html', b'<!doctype html><title>Manuscript transfer</title><p>Ready</p>')
        else:
            self.respond(404, 'text/plain')

    def do_POST(self):
        name = self.path.removeprefix('/')
        if not re.fullmatch(r'(?:remote-a[0-9]+\.zip|overleaf-a[0-9]+\.pdf|history-(?:before|after)\.json)', name):
            self.respond(400, 'text/plain')
            return
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length < 10000000:
            self.respond(400, 'text/plain')
            return
        data = self.rfile.read(length)
        try:
            with (verification / name).open('xb') as stream:
                stream.write(data)
        except FileExistsError:
            self.respond(409, 'text/plain')
            return
        payload = json.dumps({'name': name, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}).encode()
        self.respond(200, 'application/json', payload)

    def log_message(self, *_):
        pass

server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
print(json.dumps({'url': f'http://127.0.0.1:{server.server_port}/'}), flush=True)
server.serve_forever()
