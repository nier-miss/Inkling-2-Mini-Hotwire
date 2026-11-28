import os
"""llama.cpp at a 32,768 window, to match the Strata 32k config cell for cell.

The 131,072 window is unusable right now on this desktop (the display holds ~1.7 GiB,
so the prefill paged: a 20-line prompt took over 300 s). Comparing Strata at 32k
against llama.cpp at 131k would be measuring the windows, not the engines.
"""
import json
import random
import subprocess
import time
import urllib.request

EXE = os.environ.get("LLAMA_SERVER", "llama-server")   # set LLAMA_SERVER to a full path if needed
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Inkling-2-Mini-Hotwire-IQ3_S.gguf")
PORT = 8095
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama-32k.json")


def build(n, seed=11):
    rng = random.Random(seed)
    w = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()

    def line():
        return "log entry %d: %s" % (rng.randrange(10 ** 6), " ".join(rng.choice(w) for _ in range(14)))

    ls = [line() for _ in range(n)]
    ls[len(ls) // 2] = "log entry: passcode BLUE-7421 stored here."
    return "Here is a logbook.\n" + "\n".join(ls) + "\n\nThe passcode is stated once above. Reply with just the passcode."


def ask(text, mt=300, timeout=1500):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": text}],
                       "max_tokens": mt, "seed": 42, "temperature": 1.0,
                       "chat_template_kwargs": {"reasoning_effort": "low"}}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
time.sleep(4)
proc = subprocess.Popen(
    [EXE, "-m", MODEL, "-ngl", "99", "-c", "32768", "-fa", "on", "--jinja",
     "--parallel", "1", "--host", "127.0.0.1", "--port", str(PORT), "-ub", "512",
     "--reasoning-effort", "low"],
    stdout=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "srv-32k.log"), "w"),
    stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_CONSOLE)

for _ in range(120):
    time.sleep(2)
    try:
        urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % PORT, timeout=3)
        break
    except Exception:
        pass

t0 = time.time()
ask(build(20), mt=16)
print("warmup %.1fs -- server is genuinely serving" % (time.time() - t0), flush=True)

results = []
for target in (4096, 24576):
    j = ask(build(int(target / 26.91)))
    t, u = j["timings"], j["usage"]
    c = j["choices"][0]["message"].get("content") or ""
    row = {"target": target, "prompt_tokens": u["prompt_tokens"],
           "prefill": round(t["prompt_per_second"], 1), "decode": round(t["predicted_per_second"], 1),
           "needle": "BLUE-7421" in c}
    results.append(row)
    print(json.dumps(row), flush=True)

json.dump(results, open(OUT, "w"), indent=1)
print("written", OUT, flush=True)
