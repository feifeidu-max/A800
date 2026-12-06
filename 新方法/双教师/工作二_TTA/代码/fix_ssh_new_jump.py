# -*- coding: utf-8 -*-
"""Repoint the SSH config at the new jump host (frp-leg.com real IP) with a password-aware
ProxyCommand, so plain `ssh a800` keeps working without any environment variables."""
import io
import os
import re

P = os.path.expanduser("~/.ssh/config")
text = io.open(P, encoding="utf-8", newline="").read()

# 1) insert gpu-jump-ip right after the gpu-jump block
if "Host gpu-jump-ip" not in text:
    anchor = "Host A800-via-pi"
    assert anchor in text, "anchor A800-via-pi not found"
    block = (
        "Host gpu-jump-ip\n"
        "    HostName 157.148.128.227\n"
        "    Port 38936\n"
        "    User gpu-jump\n"
        "    PreferredAuthentications password\n"
        "    PubkeyAuthentication no\n"
        "    ServerAliveInterval 60\n"
        "    ServerAliveCountMax 3\n\n"
    )
    text = text.replace(anchor, block + anchor, 1)

# 2) a800: route through the new jump with a password-aware ProxyCommand
old = "    ProxyJump a800-jump\n"
assert old in text, "a800 ProxyJump line not found"
text = text.replace(old, '    ProxyCommand "C:/Users/feifei/.ssh/a800_proxy.sh" %h %p\n', 1)

# 3) the -via-pi aliases must use the real-IP jump as well (the domain resolves to a fake IP here)
text = text.replace("    ProxyJump gpu-jump\n", "    ProxyJump gpu-jump-ip\n")

io.open(P, "w", encoding="utf-8", newline="").write(text)
print("config updated")
print("\n".join(l for l in text.splitlines() if l.startswith("Host ") or "ProxyJump" in l or "ProxyCommand" in l))
