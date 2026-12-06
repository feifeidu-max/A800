from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json

ROOT=Path('C:/Ai/a800/新方法/双教师')
SRC=ROOT/'output/PDCAT_submit_20261029/ol_push'
OUT=ROOT/'output/PDCAT_camera_ready/recheck_20261109'
GET_FILES={'/main.tex':SRC/'main.tex','/fig1_final.pdf':SRC/'fig1_final.pdf'}
POST_FILES={'/compiled_final.pdf':OUT/'du_pdcat_rechecked_final.pdf','/cloud_final.zip':OUT/'cloud_input_03/project_rechecked_final.zip','/compile_final.json':OUT/'evidence/compile_final.json','/build_final.log':OUT/'evidence/build_final.log','/compiled.pdf':OUT/'du_pdcat_rechecked.pdf','/cloud.zip':OUT/'cloud_input_02/project_rechecked.zip','/compile.json':OUT/'evidence/compile_result.json','/build.log':OUT/'evidence/build.log'}
for p in POST_FILES.values():
    p.parent.mkdir(parents=True,exist_ok=True)
class Handler(BaseHTTPRequestHandler):
    def headers_cors(self):
        self.send_header('Access-Control-Allow-Origin','https://www.overleaf.com')
        self.send_header('Access-Control-Allow-Private-Network','true')
        self.send_header('Access-Control-Allow-Headers','Content-Type')
        self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
        self.send_header('Cache-Control','no-store')
    def do_OPTIONS(self):
        self.send_response(204); self.headers_cors(); self.end_headers()
    def do_GET(self):
        p=GET_FILES.get(self.path)
        if not p:
            self.send_error(404); return
        b=p.read_bytes()
        self.send_response(200); self.headers_cors(); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        p=POST_FILES.get(self.path)
        if not p:
            self.send_error(404); return
        n=int(self.headers.get('Content-Length',0)); b=self.rfile.read(n)
        if p.exists():
            self.send_error(409,'Output already exists'); return
        p.write_bytes(b)
        self.send_response(200); self.headers_cors(); self.end_headers(); self.wfile.write(json.dumps({'saved':p.name,'bytes':n}).encode())
    def log_message(self,*args):
        pass
print('Local source relay ready on 127.0.0.1:8767',flush=True)
HTTPServer(('127.0.0.1',8767),Handler).serve_forever()
