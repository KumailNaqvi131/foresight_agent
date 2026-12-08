#!/usr/bin/env python3
"""Minimal stand-in for llama.cpp's `llama-server` used to test the real backend code path
(process spawn, health check, OpenAI-compatible chat/embeddings, shutdown) without weights."""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("-m")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int)
ap.add_argument("-c")
ap.add_argument("-ngl")
ap.add_argument("--embedding", action="store_true")
ap.add_argument("--pooling")
ap.add_argument("--mmproj")
args, _ = ap.parse_known_args()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            self._send({"status": "ok", "data": [{"id": "fake"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions":
            last = req["messages"][-1]["content"]
            n_images = sum(1 for p in last if isinstance(p, dict) and p.get("type") == "image_url") \
                if isinstance(last, list) else 0
            text = json.dumps({"echo_model": args.m, "ctx": args.c, "ngl": args.ngl,
                               "images": n_images, "mmproj": args.mmproj})
            self._send({"choices": [{"message": {"role": "assistant", "content": text}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        elif self.path == "/v1/embeddings":
            if not args.embedding:
                self._send({"error": "embeddings disabled"}, 501)
                return
            inp = req["input"] if isinstance(req["input"], list) else [req["input"]]
            data = [{"index": i, "embedding": [float(len(t)), 1.0, 0.5]} for i, t in enumerate(inp)]
            self._send({"data": data})
        else:
            self._send({"error": "not found"}, 404)


ThreadingHTTPServer((args.host, args.port), H).serve_forever()
sys.exit(0)
