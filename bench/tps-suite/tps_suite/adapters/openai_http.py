"""Standard-library client for a local OpenAI-compatible server."""
from __future__ import annotations
import json
from urllib.request import Request, urlopen

class OpenAIHTTP:
    def __init__(self, base_url, *, api_key=None, timeout=60):
        self.base_url = base_url.rstrip('/')
        self.api_key, self.timeout = api_key, timeout
    def _request(self, path, payload=None):
        headers = {'Accept': 'application/json'}
        if self.api_key: headers['Authorization'] = f'Bearer {self.api_key}'
        data = None
        if payload is not None:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(payload, allow_nan=False).encode()
        with urlopen(Request(self.base_url + path, data=data, headers=headers), timeout=self.timeout) as response:
            return json.load(response)
    def health(self): return self._request('/health')
    def generate(self, **kwargs): return self._request('/v1/chat/completions', kwargs)
    def close(self): pass
