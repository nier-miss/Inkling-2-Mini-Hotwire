"""llama.cpp at the depths Strata was just measured at, same prompt generator.

Needed because the existing llama.cpp ladder only covered 49k/73k/98k. Without 4k
and 24k cells there is nothing to compare the 32k Strata config against.
"""
import json
import os
import random
import subprocess
import time
import urllib.request

EXE = os.environ.get("LLAMA_SERVER", "llama-server")   # set LLAMA_SERVER to a full path if needed
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Inkling-2-Mini-Hotwire-IQ3_S.gguf")
PORT = 8095
PER = 26.91
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama-ladder-short.json")


def build(n, seed=11):
    rng = random.Random(seed)
    w = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()

    def line():
        return "log entry %d: %s" % (rng.randrange(10 ** 6), " ".join(rng.choice(w) for _ in range(14)))

    ls = [line() for _ in range(n)]
    ls[len(ls) // 2] = "log entry: passcode BLUE-7421 stored here."
    return "Here is a logbook.\n" + "\n".join(ls) + "\n\nThe passcode is stated once above. Reply with just the passcode."


proc = subprocess.Popen(
    [EXE, "-m", MODEL, "-ngl", "99", "-c", "131072", "-fa", "on", "--jinja",
     "--parallel", "1", "--host", "127.0.0.1", "--port", str(PORT), "-ub", "512",
     "--reasoning-effort", "low"],
    stdout=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "srv-short.log"), "w"),
    stderr=subprocess.STDOUT,
    creationflags=subprocess.CREATE_NEW_CONSOLE,
)

ready = False
for _ in range(90):
    time.sleep(2)
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % PORT, timeout=3) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        pass
print("server ready:", ready, flush=True)

results = []
if ready:
    for target in (4096, 24576):
        body = json.dumps({"model": "x", "messages": [{"role": "user", "content": build(int(target / PER))}],
                           "max_tokens": 300, "seed": 42, "temperature": 1.0,
                           "chat_template_kwargs": {"reasoning_effort": "low"}}).encode()
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1200) as r:
            j = json.loads(r.read())
        t, u = j["timings"], j["usage"]
        c = j["choices"][0]["message"].get("content") or ""
        row = {"target": target, "prompt_tokens": u["prompt_tokens"],
               "prefill": round(t.get("prompt_per_second", 0), 1),
               "decode": round(t.get("predicted_per_second", 0), 1),
               "needle": "BLUE-7421" in c}
        results.append(row)
        print(json.dumps(row), flush=True)

json.dump(results, open(OUT, "w"), indent=1)
print("written", OUT, flush=True)
proc.terminate()
