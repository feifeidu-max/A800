"""Move only this revision's named assets between localhost and the project UI."""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('root', type=Path)
root = parser.parse_args().root.resolve()
allowed = {'main.tex': 'text/plain; charset=utf-8', 'registration_gains.pdf': 'application/pdf', 'qualitative_comparison.pdf': 'application/pdf'}
origin = 'https://www.overleaf.com'


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, data=b'', mime='text/plain'):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Origin', origin)
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_OPTIONS(self):
        self.reply(204)

    def do_GET(self):
        name = self.path.removeprefix('/')
        if name not in allowed or self.headers.get('Origin') != origin or not (root / name).is_file():
            return self.reply(404)
        self.reply(200, (root / name).read_bytes(), allowed[name])

    def do_POST(self):
        match = re.fullmatch(r'/baseline/(v[0-9]+)', self.path)
        n = int(self.headers.get('Content-Length', '0'))
        if not match or self.headers.get('Origin') != origin or not 3000 < n < 180000:
            return self.reply(400)
        data = self.rfile.read(n)
        if b'\\documentclass' not in data[:1000] or b'\\end{document}' not in data:
            return self.reply(422)
        folder = root / 'inputs' / match[1]
        try:
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / 'main.tex').open('xb') as stream:
                stream.write(data)
        except FileExistsError:
            return self.reply(409)
        self.reply(201, json.dumps({'bytes': len(data), 'version': match[1]}).encode(), 'application/json')

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
print(f'http://127.0.0.1:{server.server_port}', flush=True)
server.serve_forever()
