from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json

FILES = {
    'du_pdcat.pdf': Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/du_pdcat_v57.pdf'),
    'PDCAT2026_source_v57.zip': Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/PDCAT2026_source_v57.zip'),
    'fig1_final.pdf': Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/fig1_final.pdf'),
    'fig2_final.pdf': Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/fig2_final.pdf'),
    'fig3_final.pdf': Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/fig3_final.pdf'),
}


class H(BaseHTTPRequestHandler):
    def cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Cache-Control', 'no-store')

    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.end_headers()

    def do_GET(self):
        name = self.path[len('/f/'):] if self.path.startswith('/f/') else ''
        p = FILES.get(name)
        if not p or not p.exists():
            self.send_error(404); return
        b = p.read_bytes()
        self.send_response(200); self.cors()
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        self.rfile.read(n)
        self.send_response(200); self.cors(); self.end_headers()

    def log_message(self, *a):
        pass


print('files relay on 127.0.0.1:8769', flush=True)
HTTPServer(('127.0.0.1', 8769), H).serve_forever()
