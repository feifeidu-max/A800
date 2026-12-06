"""Read-only network environment diagnostic: proxy variable names only, DNS test."""
import json
import os
import socket
import urllib.request

out = {'proxy_var_names': sorted(k for k in os.environ
                                 if 'proxy' in k.lower() and 'no_proxy' not in k.lower()),
       'no_proxy_present': any(k.lower() == 'no_proxy' for k in os.environ)}
try:
    out['dns'] = socket.getaddrinfo('files.pythonhosted.org', 443)[:2]
    out['dns'] = [list(x[:3]) for x in out['dns']]
except Exception as exc:
    out['dns_error'] = repr(exc)
try:
    req = urllib.request.Request('https://files.pythonhosted.org/', method='HEAD')
    with urllib.request.urlopen(req, timeout=20) as r:
        out['http_status'] = r.status
except Exception as exc:
    out['http_error'] = repr(exc)[:300]
print(json.dumps(out, ensure_ascii=False, indent=2))
