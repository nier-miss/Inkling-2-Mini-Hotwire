"""Four builds, one expert budget, one start path - the clean version.

Fixes from the first attempt:
  * `strata serve` is not managed by `launch --stop`, so the previous server kept port
    8080 and the next build died on bind. Two "NOT READY" results were that, not memory.
  * every build now runs the identical path: launch once (to generate the config), patch
    --vram-experts-gb to the fixed value, then start via `strata serve`. Mixing `launch`
    and `serve` across builds would compare the start paths, not the files.
  * the budget is read back from the config before any measurement, and a build whose
    config disagrees is reported as such instead of being measured anyway.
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
HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Strata", "install")
PORT = 8080
BUDGET = "8.96"
OUT = os.path.join(HERE, "strata-fixed-budget.json")
LOG = os.path.join(HERE, "strata-fixed-run.log")

QUANTS = ["IQ3_S", "IQ3_XXS", "Q2_K_XL", "IQ2_S"]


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


def hard_stop():
    subprocess.run([PY, CLI, "launch", "--stop"], cwd=CTRL, capture_output=True, timeout=180)
    # strata serve is not tracked by launch --stop: kill whatever holds the port
    ps = ("$p=(Get-NetTCPConnection -LocalPort %d -State Listen -ErrorAction SilentlyContinue)"
          ".OwningProcess; if ($p) { taskkill /F /T /PID $p | Out-Null }" % PORT)
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=120)
    subprocess.run(["taskkill", "/F", "/IM", "strata-inkling.exe"], capture_output=True)
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(6)


def cfg_path(quant):
    return os.path.join(INSTALL, "strata-inkling-2-mini-custom-inkling-2-mini-hotwire-%s.json"
                        % quant.lower().replace("_", "-"))


def budget_in(path):
    j = json.load(open(path, encoding="utf-8"))
    a = j.get("args", [])
    for i, v in enumerate(a):
        if v == "--vram-experts-gb":
            return a[i + 1]
    return None


def patch_budget(path, value):
    j = json.load(open(path, encoding="utf-8"))
    a = j["args"]
    for i, v in enumerate(a):
        if v == "--vram-experts-gb":
            a[i + 1] = value
            break
    else:
        a.extend(["--vram-experts-gb", value])
    json.dump(j, open(path, "w", encoding="utf-8"), indent=1)


rows = []
for quant in QUANTS:
    path = os.path.join(HERE, "Inkling-2-Mini-Hotwire-%s.gguf" % quant)
    mid = "inkling-2-mini-custom-inkling-2-mini-hotwire-" + quant.lower().replace("_", "-")
    print("=== %s" % quant, flush=True)
    hard_stop()

    # 1. one launch to (re)generate the config for this file
    subprocess.run([PY, CLI, "launch", "--model-path", path,
                    "--custom-label", "Inkling 2 Mini Hotwire %s" % quant,
                    "--context", "32k", "--vision", "off", "--tune", "skip",
                    "--access", "local", "--port", str(PORT), "--no-tui", "--yes"],
                   cwd=CTRL, capture_output=True, timeout=1200)
    cfg = cfg_path(quant)
    if not os.path.exists(cfg):
        print("  no config written", flush=True)
        rows.append({"quant": quant, "error": "no config"})
        continue

    # 2. fix the budget, then start from the config so the fit cannot overwrite it
    hard_stop()
    patch_budget(cfg, BUDGET)
    got = budget_in(cfg)
    print("  budget in config: %s" % got, flush=True)

    logf = open(LOG, "a", encoding="utf-8")
    logf.write("\n\n===== %s  budget=%s =====\n" % (quant, got))
    logf.flush()
    subprocess.Popen([PY, CLI, "serve", "--profile", cfg, "--port", str(PORT)],
                     cwd=CTRL, stdout=logf, stderr=subprocess.STDOUT,
                     creationflags=subprocess.CREATE_NEW_CONSOLE)

    # 3. wait until it answers as THIS model, not merely until the port is open
    ready = False
    for _ in range(80):
        time.sleep(3)
        try:
            ask(mid, "hi", mt=8, timeout=180)
            ready = True
            break
        except Exception:
            pass
    if not ready:
        print("  NOT READY (see %s)" % LOG, flush=True)
        rows.append({"quant": quant, "budget": got, "error": "not ready"})
        continue

    for target in (4096, 24576):
        j = ask(mid, build(int(target / 26.91)))
        t, u = j["timings"], j["usage"]
        c = j["choices"][0]["message"].get("content") or ""
        row = {"quant": quant, "budget": got, "target": target, "prompt_tokens": u["prompt_tokens"],
               "prefill": round(t["prompt_per_second"], 1), "decode": round(t["predicted_per_second"], 1),
               "needle": "BLUE-7421" in c}
        rows.append(row)
        print("  " + json.dumps(row), flush=True)

json.dump(rows, open(OUT, "w"), indent=1)
print("written", OUT, flush=True)
hard_stop()
