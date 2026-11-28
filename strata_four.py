"""Run the remaining three Hotwire quants through Strata at its 32k setting.

Each quant: stop anything serving, launch Strata with that file, wait until it really
serves (a warmup completion, not just /v1/models), then measure 4k and 24k prompts
with the same generator used for the llama.cpp cells.
"""
import json
import os
import random
import subprocess
import time
import urllib.request

CTRL = os.environ.get("STRATA_CONTROL",
                          os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Strata", "control"))
PY = os.path.join(CTRL, "python", "python.exe")
CLI = os.path.join(CTRL, "strata.py")
D = os.path.dirname(os.path.abspath(__file__))
PORT = 8080
MODEL_ID = "inkling-2-mini-custom-inkling-2-mini-hotwire"
OUT = os.path.join(D, "strata-four.json")

QUANTS = ["IQ3_XXS", "Q2_K_XL", "IQ2_S"]


def build(n, seed=11):
    rng = random.Random(seed)
    w = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()

    def line():
        return "log entry %d: %s" % (rng.randrange(10 ** 6), " ".join(rng.choice(w) for _ in range(14)))

    ls = [line() for _ in range(n)]
    ls[len(ls) // 2] = "log entry: passcode BLUE-7421 stored here."
    return "Here is a logbook.\n" + "\n".join(ls) + "\n\nThe passcode is stated once above. Reply with just the passcode."


def ask(model_id, text, mt=300, timeout=1500):
    body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": text}],
                       "max_tokens": mt, "seed": 42, "temperature": 1.0,
                       "reasoning_effort": "low"}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stop_all():
    subprocess.run([PY, CLI, "launch", "--stop"], cwd=CTRL, capture_output=True, timeout=180)
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(5)


rows = []
for quant in QUANTS:
    path = os.path.join(D, "Inkling-2-Mini-Hotwire-%s.gguf" % quant)
    label = "Inkling 2 Mini Hotwire %s" % quant
    mid = MODEL_ID + "-" + quant.lower().replace("_", "-")
    print("=== %s" % quant, flush=True)
    stop_all()
    subprocess.run([PY, CLI, "launch", "--model-path", path, "--custom-label", label,
                    "--context", "32k", "--vision", "off", "--tune", "skip",
                    "--access", "local", "--port", str(PORT), "--no-tui", "--yes"],
                   cwd=CTRL, capture_output=True, timeout=900)
    ready = False
    for _ in range(60):
        time.sleep(3)
        try:
            ask(mid, "hi", mt=8, timeout=120)
            ready = True
            break
        except Exception:
            pass
    if not ready:
        print("  NOT READY", flush=True)
        rows.append({"quant": quant, "error": "not ready"})
        continue
    for target in (4096, 24576):
        j = ask(mid, build(int(target / 26.91)))
        t, u = j["timings"], j["usage"]
        c = j["choices"][0]["message"].get("content") or ""
        row = {"quant": quant, "target": target, "prompt_tokens": u["prompt_tokens"],
               "prefill": round(t["prompt_per_second"], 1), "decode": round(t["predicted_per_second"], 1),
               "needle": "BLUE-7421" in c}
        rows.append(row)
        print("  " + json.dumps(row), flush=True)

json.dump(rows, open(OUT, "w"), indent=1)
print("written", OUT, flush=True)
stop_all()
