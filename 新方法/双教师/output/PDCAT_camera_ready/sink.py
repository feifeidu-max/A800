"""Tiny local sink: the browser POSTs a blob here and it is written to disk.

Used because the Overleaf build artifact is only reachable from the page's
own origin (cookie-protected), not from a local HTTP client.
"""
import http.server
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "incoming.bin"
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765


class Handler(http.server.BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Cache-Control", "no-store")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(n)
        with open(OUT, "wb") as f:
            f.write(data)
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(str(len(data)).encode())

    def log_message(self, *a):
        pass


print(f"sink on 127.0.0.1:{PORT} -> {os.path.abspath(OUT)}", flush=True)
http.server.HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
