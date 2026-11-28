"""Find the deepest working configuration on this box.

Failure mode to beat: at a 163,840 window a 122,880-token prompt resets after 300-470 s
while the server stays alive - consistent with the prefill buffers exhausting VRAM
(load leaves ~620 MiB free of 16,303) rather than a slow answer.

-ub sizes the physical batch and therefore the compute buffers. Smaller -ub = less
VRAM per pass = deeper context may fit, at some cost in prefill speed.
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
MODEL = os.path.join(D, "Inkling-2-Mini-Hotwire-IQ3_S.gguf")
PORT = 8093

# (window, depth, ub)
CASES = [
    (163840, 122880, 256),
    (163840, 122880, 128),
    (196608, 147456, 256),
]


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
    rng = random.Random(11)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()
    def line():
        return "log entry %d: %s" % (rng.randrange(10**6), " ".join(rng.choice(words) for _ in range(14)))
    tail = "\n\nThe passcode is stated once above. Reply with just the passcode."
    probe = "Here is a logbook.\n" + "\n".join(line() for _ in range(100)) + tail
    per = len(post("/tokenize", {"content": probe})["tokens"]) / 100.0
    lines = [line() for _ in range(max(100, int(target / per)))]
    lines[len(lines) // 2] = "log entry: passcode BLUE-7421 stored here."
    return "Here is a logbook.\n" + "\n".join(lines) + tail


out = []
for window, depth, ub in CASES:
    print("=== window %d depth %d ub %d (idle vram %d)" % (window, depth, ub, vram()), flush=True)
    proc = subprocess.Popen([EXE, "-m", MODEL, "-ngl", "99", "-c", str(window), "-fa", "on", "--jinja",
                             "--parallel", "1", "--host", "127.0.0.1", "--port", str(PORT),
                             "-ub", str(ub), "--reasoning-effort", "low"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rec = {"window": window, "depth": depth, "ub": ub}
    try:
        if not ready():
            rec["result"] = "load failed"
        else:
            rec["vram_load"] = vram()
            text = build(depth)
            t0 = time.time()
            try:
                r = post("/v1/chat/completions",
                         {"model": "x", "messages": [{"role": "user", "content": text}],
                          "max_tokens": 300, "seed": 42, "temperature": 1.0,
                          "chat_template_kwargs": {"reasoning_effort": "low"}}, timeout=900)
                tm = r.get("timings") or {}
                rec.update({"result": "ok",
                            "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                            "prefill": round(tm.get("prompt_per_second") or 0, 1),
                            "decode": round(tm.get("predicted_per_second") or 0, 1),
                            "wall_s": round(time.time() - t0, 1),
                            "vram_peak": vram()})
            except Exception as e:
                rec.update({"result": "FAILED after %.0f s: %s" % (time.time() - t0, type(e).__name__)})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        time.sleep(5)
    print(json.dumps(rec), flush=True)
    out.append(rec)

json.dump(out, open(os.path.join(D, "context-matrix.json"), "w"), indent=1)
print("\n%-8s %-8s %-4s %-10s %-8s %-8s" % ("window", "depth", "ub", "result", "prefill", "decode"))
for r in out:
    print("%-8s %-8s %-4s %-10s %-8s %-8s" % (r["window"], r["depth"], r["ub"], r.get("result"),
                                               r.get("prefill", ""), r.get("decode", "")))
