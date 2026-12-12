"""Local-only browser interface; no third-party packages."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def serve(assistant, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self.reply(200, Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8')
            else:
                self.reply(404, b'Not found', 'text/plain')

        def do_POST(self):
            if self.path != '/ask':
                self.reply(404, b'Not found', 'text/plain'); return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 16000:
                    raise ValueError('Invalid request size')
                question = json.loads(self.rfile.read(size))['question']
                if not isinstance(question, str) or not 0 < len(question.strip()) <= 1000:
                    raise ValueError('Enter a question of 1 to 1000 characters')
                result = assistant.ask(question)
                self.reply(200, json.dumps(result).encode(), 'application/json')
            except (ValueError, KeyError, TypeError):
                self.reply(400, b'{"error":"Invalid question or request"}', 'application/json')
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'ResolveAI running at http://127.0.0.1:{port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
