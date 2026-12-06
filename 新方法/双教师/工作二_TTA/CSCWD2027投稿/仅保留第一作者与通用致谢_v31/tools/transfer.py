"""Exchange only the chosen CSCWD manuscript artifacts with the Overleaf editor."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
origin = 'https://www.overleaf.com'
allowed = {'main.tex', 'registration_gains.pdf', 'qualitative_comparison.pdf', 'intro_versions.md'}

class Paper(BaseHTTPRequestHandler):
    def answer(self, status, data=b'', mime='text/plain'):
        self.send_response(status)
        for k,v in {'Content-Type':mime, 'Content-Length':str(len(data)), 'Cache-Control':'no-store', 'Access-Control-Allow-Origin':origin, 'Access-Control-Allow-Methods':'GET, POST, OPTIONS', 'Access-Control-Allow-Headers':'Content-Type', 'Access-Control-Allow-Private-Network':'true'}.items(): self.send_header(k,v)
        self.end_headers()
        if data: self.wfile.write(data)
    def do_OPTIONS(self):
        self.answer(204)
    def do_GET(self):
        name=self.path.removeprefix('/')
        if self.headers.get('Origin')!=origin or name not in allowed or not (root/name).is_file(): return self.answer(404)
        self.answer(200,(root/name).read_bytes(),'application/pdf' if name.endswith('.pdf') else 'text/plain; charset=utf-8')
    def do_POST(self):
        m=re.fullmatch(r'/receive/(v[0-9]+(?:-[a-z0-9]+)?)/(main\.tex|paper\.pdf|intro_versions\.md)',self.path)
        n=int(self.headers.get('Content-Length','0'))
        if not m or self.headers.get('Origin')!=origin or not 0<n<18000000: return self.answer(400)
        data=self.rfile.read(n)
        if len(data)!=n or (m[2].endswith('.pdf') and not data.startswith(b'%PDF-')) or (m[2].endswith('.tex') and b'\\documentclass' not in data[:1500]): return self.answer(422)
        directory=root/'inbound'/m[1]/m[2].replace('.','_')
        try:
            directory.mkdir(parents=True,exist_ok=False)
            with (directory/m[2]).open('xb') as f: f.write(data)
        except FileExistsError: return self.answer(409)
        self.answer(201)
    def log_message(self,*_): pass

server=ThreadingHTTPServer(('127.0.0.1',0),Paper)
print(f'http://127.0.0.1:{server.server_port}',flush=True)
server.serve_forever()
