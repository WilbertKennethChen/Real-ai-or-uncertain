"""Serve the local project demo. No static-file browsing or submission logging."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scripts.validation import compare
from .inference import Predictor
from .preprocessing import MAX_BYTES


def handler(predictor, report):
    page = Path(__file__).with_name("demo.html").read_bytes()
    summary = json.dumps(report, allow_nan=False).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; "
                             "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                             "frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            host = f"127.0.0.1:{self.server.server_port}"
            return (self.headers.get("Host") == host and
                    self.headers.get("Origin", f"http://{host}") == f"http://{host}")

        def do_GET(self):
            if not self.local():
                self.reply(403, b"{}")
            elif self.path == "/":
                self.reply(200, page, "text/html")
            elif self.path == "/validation":
                self.reply(200, summary)
            else:
                self.reply(404, b"{}")

        def do_POST(self):
            if not self.local() or self.headers.get("X-Local-Screen") != "1":
                return self.reply(403, b"{}")
            if self.path != "/predict":
                return self.reply(404, b"{}")
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_BYTES:
                return self.reply(413, b'{"reason":"size_limit"}')
            self.connection.settimeout(15)
            data = self.rfile.read(size)
            if len(data) != size:
                return self.reply(400, b"{}")
            result = predictor.predict(data, known_out_of_scope=self.headers.get("X-Excluded") == "1")
            self.reply(200, json.dumps(result, allow_nan=False).encode())

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), handler(Predictor(), compare())) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/  |  Ctrl+C to stop", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
