"""Serve only the two paper text files to the authenticated Overleaf page."""
import argparse
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
root = parser.parse_args().directory.resolve()
origin = 'https://www.overleaf.com'
files = {'main.tex', 'intro_versions.md'}

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data=b''):
        self.send_response(status)
        self.send_header('Content-Type', 'text/plain; charset=utf-8')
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
        if self.headers.get('Origin') != origin or name not in files or not (root/name).is_file():
            return self.reply(404)
        self.reply(200, (root/name).read_bytes())

    def do_POST(self):
        # A changed cloud version can supply the one affected text file, never a project archive.
        match = re.fullmatch(r'/align/(v[0-9]+)/(main\.tex|intro_versions\.md)', self.path)
        n = int(self.headers.get('Content-Length', '0'))
        if not match or self.headers.get('Origin') != origin or not 0 < n < 240000:
            return self.reply(400)
        directory = root / 'inbound' / match[1] / match[2].replace('.', '_')
        try:
            directory.mkdir(parents=True, exist_ok=False)
            with (directory / match[2]).open('xb') as f:
                f.write(self.rfile.read(n))
        except FileExistsError:
            return self.reply(409)
        self.reply(201)

    def log_message(self, *_):
        pass

server = ThreadingHTTPServer(('127.0.0.1',0), Handler)
print(f'http://127.0.0.1:{server.server_port}', flush=True)
server.serve_forever()
