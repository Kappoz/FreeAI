"""Vercel serverless chat endpoint for the exported scratch-trained model."""
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path

os.environ.setdefault('FREEAI_CHECKPOINT', str(Path(__file__).with_name('model.pt')))
import scratch_ai


class handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print('[chat] ' + fmt % args)

    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > 100_000:
                raise ValueError('Message is empty or too large.')
            payload = json.loads(self.rfile.read(size))
            messages = payload.get('messages') or []
            if not isinstance(messages, list) or not messages:
                raise ValueError('Write a message first.')
            recent = messages[-7:]
            prompt = 'Continue this short helpful assistant conversation. Be clear and accurate.\n'
            prompt += str(payload.get('context', ''))[-1800:] + '\n'
            for message in recent:
                if isinstance(message, dict) and message.get('role') in ('user', 'assistant'):
                    role = 'Question' if message['role'] == 'user' else 'Answer'
                    prompt += role + ': ' + str(message.get('content', ''))[:1000] + '\n'
            prompt += 'Answer:'
            reply = scratch_ai.generate(prompt, max_chars=120, device='cpu')
            self.send_json(200, {'reply': reply or 'The small model could not form a reply. Try a shorter question.'})
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_json(400, {'error': str(exc)})
        except Exception as exc:
            print('[chat] model error:', repr(exc))
            self.send_json(503, {'error': 'The model could not answer. Confirm the model was trained and redeployed.'})

    def send_json(self, status, value):
        body = json.dumps(value).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
