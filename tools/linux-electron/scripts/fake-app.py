"""Minimal stand-in for app.py to test BackendManager spawn/ready/cleanup."""
import http.server
import os
import sys
import time

port = int(sys.argv[sys.argv.index('--port') + 1]) if '--port' in sys.argv else 18081
print(f"FlowHMR web demo ready:  http://127.0.0.1:{port}", flush=True)
# Note: real app.py prints ready BEFORE binding. Delay bind to exercise our polling.
time.sleep(0.4)

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ok":true}')
    def log_message(self, *args):
        pass

# Print the key we received so the test can verify env propagation.
with open(os.environ.get('FAKE_APP_KEY_OUT', '/dev/null'), 'w') as f:
    f.write(os.environ.get('FLOWHMR_DESKTOP_CHARACTER_KEY', ''))
http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()
