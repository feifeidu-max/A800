import base64
import json
import subprocess
import sys

REMOTE_WRAPPER = r'''
import base64
import json
import os
import pexpect
import shlex
import sys

request = json.load(sys.stdin)
payload = base64.b64encode(request["code"].encode("utf-8")).decode("ascii")
command = "python3 -c " + shlex.quote("import base64; exec(base64.b64decode(%r))" % payload)
child = pexpect.spawn("su", ["-", "root", "-c", command], encoding="utf-8", timeout=60, env={**os.environ, "LC_ALL": "C"})
index = child.expect([r"(?i)password:\s*", pexpect.EOF, pexpect.TIMEOUT])
if index != 0:
    print("ADMIN_LOGIN_FAILED: root password prompt unavailable")
    sys.exit(10)
child.waitnoecho(timeout=5)
child.sendline(request["password"])
try:
    child.expect(pexpect.EOF, timeout=90)
except pexpect.TIMEOUT:
    print("ADMIN_COMMAND_TIMEOUT")
    child.close(force=True)
    sys.exit(11)
print(child.before, end="")
child.close()
sys.exit(child.exitstatus if child.exitstatus is not None else 12)
'''

INSPECT_CODE = r'''
import json
import os
import pwd
import subprocess

assert os.geteuid() == 0
print("ADMIN_UID=" + str(os.geteuid()))
for path in ("/home", "/home/yezefeng", "/yezefeng"):
    if os.path.lexists(path):
        s = os.lstat(path)
        print(json.dumps({"path": path, "uid": s.st_uid, "gid": s.st_gid, "mode": oct(s.st_mode & 0o7777), "islink": os.path.islink(path)}, ensure_ascii=False))
    else:
        print("ABSENT=" + path)
for name in ("yezefeng", "lanzheng", "jiangyuchen"):
    try:
        u = pwd.getpwnam(name)
        print(json.dumps({"name": name, "uid": u.pw_uid, "gid": u.pw_gid, "home": u.pw_dir, "shell": u.pw_shell}))
    except KeyError:
        print("NO_ACCOUNT=" + name)
result = subprocess.run(["/usr/sbin/sshd", "-T", "-C", "user=yezefeng,host=localhost,addr=127.0.0.1"], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
print("SSHD_CHECK_RC=" + str(result.returncode))
keys = {"passwordauthentication", "usepam", "allowusers", "denyusers", "allowgroups", "denygroups", "authenticationmethods", "chrootdirectory", "forcecommand"}
for line in result.stdout.splitlines():
    if line.split()[0] in keys:
        print(line)
print(result.stderr.strip())
'''

CREATE_CODE = r'''
import grp
import json
import os
import pexpect
import pwd
import secrets
import shlex
import string
import subprocess
import tempfile

assert os.geteuid() == 0
name = "yezefeng"
home = "/home/yezefeng"
for database in (pwd.getpwnam, grp.getgrnam):
    try:
        database(name)
    except KeyError:
        continue
    raise SystemExit("REFUSED: account or group already exists")
if os.path.lexists(home) or os.path.islink("/home"):
    raise SystemExit("REFUSED: home directory already exists or /home is a symlink")
alphabet = string.ascii_letters + string.digits + "!@%_-"
while True:
    initial_password = "".join(secrets.choice(alphabet) for _ in range(20))
    if all((any(c.islower() for c in initial_password), any(c.isupper() for c in initial_password), any(c.isdigit() for c in initial_password), any(c in "!@%_-" for c in initial_password))):
        break
subprocess.run(["/usr/sbin/useradd", "--create-home", "--user-group", "--home-dir", home, "--shell", "/bin/bash", name], check=True)
subprocess.run(["/usr/sbin/chpasswd"], input=name + ":" + initial_password + "\n", text=True, check=True)
os.chmod(home, 0o700)
u = pwd.getpwnam(name)
assert u.pw_uid != 0 and u.pw_dir == home and u.pw_shell == "/bin/bash"
assert os.stat(home).st_uid == u.pw_uid
assert os.getgrouplist(name, u.pw_gid) == [u.pw_gid]
print("ACCOUNT_CREATED=" + json.dumps({"username": name, "uid": u.pw_uid, "gid": u.pw_gid, "home": home, "shell": u.pw_shell, "home_mode": oct(os.stat(home).st_mode & 0o777)}, ensure_ascii=False), flush=True)
print("INITIAL_PASSWORD=" + initial_password, flush=True)
subprocess.run(["/usr/bin/passwd", "--status", name], check=True)
sudo = subprocess.run(["/usr/bin/sudo", "-n", "-l", "-U", name], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
print("SUDO_CHECK_RC=" + str(sudo.returncode))
print(sudo.stdout.strip())
host_key = open("/etc/ssh/ssh_host_ed25519_key.pub", encoding="utf-8").read().split()
with tempfile.NamedTemporaryFile(mode="w", prefix="yezefeng_sshcheck_", encoding="utf-8") as known_hosts:
    known_hosts.write("127.0.0.1 " + host_key[0] + " " + host_key[1] + "\n")
    known_hosts.flush()
    check_code = "import os; from pathlib import Path; assert os.getuid()==%d; assert Path.home()==Path(%r); p=Path.home()/'.account_login_check'; p.write_text('ok'); p.unlink(); print('SSH_LOGIN_OK'); print('LOGIN_USER=%s'); print('HOME_WRITABLE_OK')" % (u.pw_uid, home, name)
    command = "python3 -c " + shlex.quote(check_code)
    args = ["-o", "StrictHostKeyChecking=yes", "-o", "UserKnownHostsFile=" + known_hosts.name, "-o", "GlobalKnownHostsFile=/dev/null", "-o", "HostKeyAlgorithms=ssh-ed25519", "-o", "PreferredAuthentications=password", "-o", "PubkeyAuthentication=no", "-o", "NumberOfPasswordPrompts=1", "-o", "ConnectTimeout=10", name + "@127.0.0.1", command]
    child = pexpect.spawn("ssh", args, encoding="utf-8", timeout=30, env={**os.environ, "LC_ALL": "C"})
    index = child.expect([r"(?i)password:\s*", pexpect.EOF, pexpect.TIMEOUT])
    if index != 0:
        print("SSH_LOGIN_FAILED=" + child.before)
        child.close(force=True)
        raise SystemExit(20)
    child.waitnoecho(timeout=5)
    child.sendline(initial_password)
    child.expect(pexpect.EOF, timeout=30)
    output = child.before
    child.close()
    print(output, end="")
    if child.exitstatus != 0 or "SSH_LOGIN_OK" not in output:
        raise SystemExit(21)
print("VERIFIED_SUCCESS", flush=True)
'''

if len(sys.argv) != 2 or sys.argv[1] not in ("inspect", "create"):
    raise SystemExit("usage: a800_yezefeng_admin.py inspect|create")
password = sys.stdin.read().rstrip("\r\n")
if not password:
    raise SystemExit("root password must be supplied on standard input")
remote_command = "python3 -c " + __import__("shlex").quote(REMOTE_WRAPPER)
code = INSPECT_CODE if sys.argv[1] == "inspect" else CREATE_CODE
result = subprocess.run(["ssh", "-o", "ConnectTimeout=25", "a800", remote_command], input=json.dumps({"password": password, "code": code}), text=True, encoding="utf-8")
sys.exit(result.returncode)
