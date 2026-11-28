"""The four builds with ONE expert budget, so the table measures the files, not the fit.

Strata's automatic fit gave each quant a different --vram-experts-gb (8.96 / 8.20 / 7.46 /
6.70), which made the earlier table partly a measurement of the fit. This holds it at
8.96 GB - the largest of the four budgets - for every build.

Each run: launch with --set, VERIFY the value in the written run config, and if the launch
ignored it, patch the config and start through `strata serve --profile` (which runs the
config as written instead of re-fitting). Nothing is recorded for a build whose config
still disagrees with 8.96.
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


def stop_all():
    subprocess.run([PY, CLI, "launch", "--stop"], cwd=CTRL, capture_output=True, timeout=180)
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
    time.sleep(5)


def cfg_path(quant):
    slug = quant.lower().replace("_", "-")
    return os.path.join(INSTALL, "strata-inkling-2-mini-custom-inkling-2-mini-hotwire-%s.json" % slug)


def budget_in(path):
    j = json.load(open(path, encoding="utf-8"))
    a = j.get("args", [])
    for i, v in enumerate(a):
        if v == "--vram-experts-gb":
            return a[i + 1]
    return None


def wait_ready(mid, tries=70):
    for _ in range(tries):
        time.sleep(3)
        try:
            ask(mid, "hi", mt=8, timeout=180)
            return True
        except Exception:
            pass
    return False


rows = []
for quant in QUANTS:
    path = os.path.join(HERE, "Inkling-2-Mini-Hotwire-%s.gguf" % quant)
    label = "Inkling 2 Mini Hotwire %s" % quant
    mid = "inkling-2-mini-custom-inkling-2-mini-hotwire-" + quant.lower().replace("_", "-")
    print("=== %s" % quant, flush=True)
    stop_all()

    subprocess.run([PY, CLI, "launch", "--model-path", path, "--custom-label", label,
                    "--context", "32k", "--vision", "off", "--tune", "skip",
                    "--set", "vram_experts_gb=%s" % BUDGET,
                    "--access", "local", "--port", str(PORT), "--no-tui", "--yes"],
                   cwd=CTRL, capture_output=True, timeout=1200)

    cfg = cfg_path(quant)
    got = budget_in(cfg) if os.path.exists(cfg) else None
    print("  config budget after launch: %s" % got, flush=True)

    if got not in (BUDGET, float(BUDGET)):
        # the launch ignored the override: write it and start from the config instead
        j = json.load(open(cfg, encoding="utf-8"))
        a = j["args"]
        for i, v in enumerate(a):
            if v == "--vram-experts-gb":
                a[i + 1] = BUDGET
                break
        else:
            a.extend(["--vram-experts-gb", BUDGET])
        json.dump(j, open(cfg, "w", encoding="utf-8"), indent=1)
        print("  patched config to %s, starting via strata serve" % BUDGET, flush=True)
        stop_all()
        subprocess.Popen([PY, CLI, "serve", "--profile", cfg, "--port", str(PORT)],
                         cwd=CTRL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=subprocess.CREATE_NEW_CONSOLE)
        got = budget_in(cfg)

    if not wait_ready(mid):
        print("  NOT READY", flush=True)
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
stop_all()
