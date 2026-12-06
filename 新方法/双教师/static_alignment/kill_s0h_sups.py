import os, signal
import subprocess
# find and kill s0h/s0hon supervisors only (by cmdline), leave s0g supervisor alone
ps = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout.splitlines()
for line in ps:
    if "supervise_chain" in line and any(a in line for a in (" s0h ", " s0hon ")):
        pid = int(line.split()[0])
        try:
            os.kill(pid, signal.SIGTERM)
            print("killed", pid, line[:120])
        except Exception as e:
            print("err", pid, e)
print("done")