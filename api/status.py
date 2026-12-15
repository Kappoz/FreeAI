"""Vercel health endpoint."""
from http.server import BaseHTTPRequestHandler
import os
from pathlib import Path

os.environ.setdefault('FREEAI_CHECKPOINT', str(Path(__file__).with_name('model.pt')))
import scratch_ai


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = (b'{"ok":true,"model":"FreeAI scratch GPT","ready":true,'
                b'"training":false,"characters":0}')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
