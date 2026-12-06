import ast
import json
from pathlib import Path
import shlex
import subprocess
import sys

source = Path(__file__).with_name("a800_yezefeng_admin.py").read_text(encoding="utf-8")
tree = ast.parse(source)
wrapper = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "REMOTE_WRAPPER" for target in node.targets))
credentials = json.load(sys.stdin)
code = r'''
import grp
import json
import os
import pwd
import pexpect
import shlex
import spwd
import subprocess
import tempfile

assert os.geteuid() == 0
old = pwd.getpwnam("yezefeng")
try:
    pwd.getpwnam("linzefeng")
except KeyError:
    pass
else:
    raise SystemExit("REFUSED: linzefeng already exists")
assert old.pw_uid == 1017 and old.pw_dir == "/home/yezefeng", "Unexpected source account"
active = subprocess.run(["pgrep", "-u", str(old.pw_uid)], stdout=subprocess.PIPE, text=True)
assert active.returncode == 1, "REFUSED: source user has running processes: " + active.stdout
before_shadow = tuple(spwd.getspnam(old.pw_name))[1:]
before_groups = os.getgrouplist(old.pw_name, old.pw_gid)
before_home = os.stat(old.pw_dir)
subprocess.run(["/usr/sbin/usermod", "--login", "linzefeng", "yezefeng"], check=True)
new = pwd.getpwnam("linzefeng")
assert tuple(new)[1:] == tuple(old)[1:]
assert tuple(spwd.getspnam("linzefeng"))[1:] == before_shadow, "Password or expiry changed"
assert os.getgrouplist(new.pw_name, new.pw_gid) == before_groups
assert os.stat(new.pw_dir) == before_home
try:
    pwd.getpwnam("yezefeng")
except KeyError:
    pass
else:
    raise AssertionError("Old login still exists")
print("RENAMED=" + json.dumps({"login": new.pw_name, "uid": new.pw_uid, "gid": new.pw_gid, "group": grp.getgrgid(new.pw_gid).gr_name, "home": new.pw_dir, "shell": new.pw_shell}))
print("PASSWORD_GROUPS_HOME_UNCHANGED", flush=True)
key = open("/etc/ssh/ssh_host_ed25519_key.pub", encoding="utf-8").read().split()
with tempfile.NamedTemporaryFile(mode="w", prefix="linzefeng_sshcheck_", encoding="utf-8") as hosts:
    hosts.write("127.0.0.1 " + key[0] + " " + key[1] + "\n")
    hosts.flush()
    check = "import os,pwd; assert os.getuid()==1017; assert pwd.getpwuid(os.getuid()).pw_name=='linzefeng'; print('SSH_LOGIN_OK'); print('HOME='+os.environ['HOME'])"
    args = ["-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + hosts.name, "-o", "GlobalKnownHostsFile=/dev/null", "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", "NumberOfPasswordPrompts=1", "-o", "ConnectTimeout=10", "linzefeng@127.0.0.1", "python3 -c " + shlex.quote(check)]
    child = pexpect.spawn("ssh", args, encoding="utf-8", timeout=25, env={**os.environ, "LC_ALL": "C"})
    child.expect(r"(?i)password:\s*")
    child.waitnoecho(timeout=5)
    child.sendline(LOGIN_PASSWORD_PLACEHOLDER)
    child.expect(pexpect.EOF)
    output = child.before
    child.close()
    print(output, end="")
    assert child.exitstatus == 0 and "SSH_LOGIN_OK" in output
print("VERIFIED_SUCCESS")
'''
code = code.replace("LOGIN_PASSWORD_PLACEHOLDER", repr(credentials["login_password"]))
result = subprocess.run(["ssh", "-o", "ConnectTimeout=25", "a800", "python3 -c " + shlex.quote(wrapper)], input=json.dumps({"password": credentials["root_password"], "code": code}), text=True, encoding="utf-8")
sys.exit(result.returncode)
