import os, signal, subprocess
# Kill all CURRENT formal-cell processes + schedulers, without self-matching.
TOKENS = ["s0h_formal_regis", "s0hon_formal_regis", "s0g_formal_regis",
          "mega_schedule", "supervise_chain"]
me = os.path.basename(__file__)
ps = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout.splitlines()
killed = []
for line in ps:
    if me in line:
        continue
    if any(t in line for t in TOKENS):
        pid = int(line.split()[0])
        try:
            os.kill(pid, signal.SIGTERM)
            killed.append(pid)
            print("kill", pid, line[:140])
        except Exception as e:
            print("err", pid, e)
print("total:", len(killed))