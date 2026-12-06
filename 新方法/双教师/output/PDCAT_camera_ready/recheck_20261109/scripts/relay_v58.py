from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SRC = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_submit_20261029/ol_push/main.tex')


class H(BaseHTTPRequestHandler):
    def cors(self):
        self.send_header('Access-Control-Allow-Origin', 'https://www.overleaf.com')
        self.send_header('Access-Control-Allow-Private-Network', 'true')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')

    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.end_headers()

    def do_GET(self):
        if self.path != '/main.tex':
            self.send_error(404); return
        b = SRC.read_bytes()
        self.send_response(200); self.cors()
        self.send_header('Content-Length', str(len(b))); self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


print('relay 8770 ready', flush=True)
HTTPServer(('127.0.0.1', 8770), H).serve_forever()
