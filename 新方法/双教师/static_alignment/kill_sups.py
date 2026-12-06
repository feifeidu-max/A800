import os, signal, subprocess
ps = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout.splitlines()
killed = 0
for line in ps:
    if "supervise_chain" in line and "kill_sups" not in line:
        pid = int(line.split()[0])
        try:
            os.kill(pid, signal.SIGTERM)
            print("killed", pid, line[:130])
            killed += 1
        except Exception as e:
            print("err", pid, e)
print("total killed:", killed)