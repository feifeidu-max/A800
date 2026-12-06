from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json

ROOT = Path('C:/Ai/a800/新方法/双教师')
SRC = ROOT / 'output/PDCAT_submit_20261029/ol_push/main.tex'
OUT = ROOT / 'output/PDCAT_camera_ready/recheck_20261109'
POST = {'/final.pdf': OUT / 'du_pdcat_final_v56.pdf',
        '/final.zip': OUT / 'cloud_input_04/project_v56.zip',
        '/final_compile.json': OUT / 'evidence/compile_v56.json'}
for p in POST.values():
    p.parent.mkdir(parents=True, exist_ok=True)


class H(BaseHTTPRequestHandler):
    def cors(self):
        self.send_header('Access-Control-Allow-Origin', 'https://www.overleaf.com')
        self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Cache-Control', 'no-store')

    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.end_headers()

    def do_GET(self):
        if self.path != '/main.tex':
            self.send_error(404); return
        b = SRC.read_bytes()
        self.send_response(200); self.cors()
        self.send_header('Content-Length', str(len(b))); self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        p = POST.get(self.path)
        if p is None:
            self.send_error(404); return
        n = int(self.headers.get('Content-Length', 0))
        b = self.rfile.read(n)
        if p.exists():
            self.send_error(409, 'exists'); return
        p.write_bytes(b)
        self.send_response(200); self.cors(); self.end_headers()
        self.wfile.write(json.dumps({'saved': p.name, 'bytes': n}).encode())

    def log_message(self, *a):
        pass


print('relay on 127.0.0.1:8768', flush=True)
HTTPServer(('127.0.0.1', 8768), H).serve_forever()
