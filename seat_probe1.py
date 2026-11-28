"""One focused seat probe: does the rebuilt IQ3_S still hold a deep prompt?

Boots at a given window, sends a prompt at 3/4 depth, prints the timing. Designed to
distinguish "slow" from "crashed" - a connection reset means the server died.
"""
import json
import os
import random
import subprocess
import sys
import time
import urllib.request

D = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get("LLAMA_SERVER", "llama-server")   # set LLAMA_SERVER to the full path if not on PATH
PORT = 8092
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "Inkling-2-Mini-Hotwire-IQ3_S.gguf")
WINDOW = int(sys.argv[2]) if len(sys.argv) > 2 else 163840


def post(path, payload, timeout=900):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path, timeout=5):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=timeout) as r:
        return json.loads(r.read())


def ready(timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if get("/health", 3).get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def vram():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def build(target):
    rng = random.Random(7)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()
    line = lambda: "log entry %d: %s" % (rng.randrange(10**6), " ".join(rng.choice(words) for _ in range(14)))
    tail = "\n\nThe passcode is stated once above. What is it? Reply with just the passcode."
    probe = "Here is a logbook.\n" + "\n".join(line() for _ in range(100)) + tail
    n = len(post("/tokenize", {"content": probe})["tokens"])
    per = max(1.0, n / 100.0)
    lines = [line() for _ in range(max(100, int(target / per)))]
    lines[len(lines) // 2] = "log entry: passcode BLUE-7421 stored here."
    return "Here is a logbook.\n" + "\n".join(lines) + tail


depth = int(WINDOW * 0.75)
print("model %s window %d target depth %d" % (os.path.basename(MODEL), WINDOW, depth), flush=True)
proc = subprocess.Popen([EXE, "-m", MODEL, "-ngl", "99", "-c", str(WINDOW), "-fa", "on", "--jinja",
                         "--parallel", "1", "--host", "127.0.0.1", "--port", str(PORT), "-ub", "512",
                         "--reasoning-effort", "low"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    if not ready():
        print("FAILED TO LOAD"); sys.exit(1)
    print("loaded, vram %d MiB" % vram(), flush=True)
    text = build(depth)
    t0 = time.time()
    try:
        r = post("/v1/chat/completions", {"model": "x", "messages": [{"role": "user", "content": text}],
                                          "max_tokens": 400, "seed": 42, "temperature": 1.0,
                                          "chat_template_kwargs": {"reasoning_effort": "low"}}, timeout=900)
        tm = r.get("timings") or {}
        print(json.dumps({
            "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
            "prefill": round(tm.get("prompt_per_second") or 0, 1),
            "decode": round(tm.get("predicted_per_second") or 0, 1),
            "wall_s": round(time.time() - t0, 1),
            "needle": "BLUE-7421" in (r["choices"][0]["message"].get("content") or ""),
            "alive_after": proc.poll() is None,
            "vram_after": vram(),
        }))
    except Exception as e:
        print("REQUEST FAILED after %.0f s: %r | server alive: %s"
              % (time.time() - t0, e, proc.poll() is None))
finally:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
