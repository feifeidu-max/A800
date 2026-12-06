from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

BASE = Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109/evidence/registration')
FILES = {
    '/receipt.jpg': BASE / 'receipt_detail.jpg',
    '/receipt-summary.jpg': BASE / 'receipt_summary.jpg',
}


class H(BaseHTTPRequestHandler):
    def cors(self):
        for k, v in (('Access-Control-Allow-Origin', '*'),
                     ('Access-Control-Allow-Private-Network', 'true'),
                     ('Access-Control-Allow-Headers', '*'),
                     ('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')):
            self.send_header(k, v)

    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.end_headers()

    def do_GET(self):
        p = FILES.get(self.path)
        if not p or not p.exists():
            self.send_error(404); return
        b = p.read_bytes()
        self.send_response(200); self.cors()
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Content-Length', str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def log_message(self, *a):
        pass


print('relay 8775 ready', flush=True)
HTTPServer(('127.0.0.1', 8775), H).serve_forever()
