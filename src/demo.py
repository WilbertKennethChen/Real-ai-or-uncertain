"""Serve the local project demo. No static-file browsing or submission logging."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scripts.validation import compare
from .calibrate import sigmoid
from .decision_policy import Thresholds, decide
from .inference import Predictor
from .preprocessing import MAX_BYTES

WEB = Thresholds(.15, .80)


def screen(predictor, data, excluded):
    result = predictor.predict(data, known_out_of_scope=excluded, debug=True)
    result["thresholds"] = {"pass": WEB.t_pass, "flag": WEB.t_flag}
    result["policy_version"] += "-demo-15-80"
    score = result["manipulation_score"]
    if score is not None:
        verdict = decide(score, WEB, short_side=min(result["width"], result["height"]))
        result.update(decision=verdict.decision, reason=verdict.reason)
        logits = result.pop("local_logits")
        global_logit = result.pop("global_logit")
        boxes = result.pop("local_boxes")
        result["crops"] = [{"box": box, "score": sigmoid(logit)}
                           for box, logit in zip(boxes, logits, strict=True)]
        if logits:
            best = max(range(len(logits)), key=logits.__getitem__)
            result.update(best_box=boxes[best], local_wins=logits[best] > global_logit)
    return result


def handler(predictor, report):
    assets = {url: (Path(__file__).with_name(name).read_bytes(), mime)
              for url, name, mime in [("/", "demo.html", "text/html"),
                                      ("/screen.css", "screen.css", "text/css"),
                                      ("/screen.js", "screen.js", "text/javascript")]}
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
                             "script-src 'self'; style-src 'self' 'unsafe-inline'; "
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
            elif self.path in assets:
                self.reply(200, *assets[self.path])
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
            result = screen(predictor, data, self.headers.get("X-Excluded") == "1")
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
