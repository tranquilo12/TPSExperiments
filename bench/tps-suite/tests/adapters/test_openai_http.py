import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from tps_suite.adapters.openai_http import OpenAIHTTP

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_GET(self):
        assert self.path=='/health'; self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        assert self.path=='/v1/chat/completions'; body=json.loads(self.rfile.read(int(self.headers['Content-Length']))); self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({'body':body,'authorization':self.headers.get('Authorization')}).encode())

def test_http():
    s=ThreadingHTTPServer(('127.0.0.1',0),Handler); thread=Thread(target=s.serve_forever,daemon=True); thread.start()
    try:
        c=OpenAIHTTP(f'http://127.0.0.1:{s.server_port}',api_key='test')
        assert c.health()=={'status':'ok'}
        r=c.generate(model='example',messages=[{'role':'user','content':'hello'}]); assert r['body']['model']=='example' and r['authorization']=='Bearer test'; c.close()
    finally: s.shutdown(); thread.join(); s.server_close()
