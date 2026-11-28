"""Seat measurement for each Hotwire build, running locally on rig 1 (localhost only)."""
import os
import json, os, random, subprocess, time, urllib.request

D = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get("LLAMA_SERVER", "llama-server")   # set LLAMA_SERVER to the full path if not on PATH
PORT = 8090
PASSCODE = "BLUE-7421"
CASES = [
    ("IQ3_S",   "Inkling-2-Mini-Hotwire-IQ3_S.gguf",   196608),
    ("IQ3_XXS", "Inkling-2-Mini-Hotwire-IQ3_XXS.gguf", 212992),
    ("Q2_K_XL", "Inkling-2-Mini-Hotwire-Q2_K_XL.gguf", 212992),
    ("IQ2_S",   "Inkling-2-Mini-Hotwire-IQ2_S.gguf",   229376),
]

def post(path, payload, timeout=600):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path),
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def get(path, timeout=10):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=timeout) as r:
        return json.loads(r.read())

def wait_ready(timeout=300):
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
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None

def count_tokens(text):
    try:
        return len(post("/tokenize", {"content": text}, timeout=180).get("tokens", []))
    except Exception:
        return None

def build_prompt(target):
    """Linear: calibrate tokens-per-line once, then build to size. One final check."""
    rng = random.Random(1234)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray".split()
    def mkline():
        return "log entry %d: %s" % (rng.randrange(10**6), " ".join(rng.choice(words) for _ in range(14)))
    tail = "\n\nWhat is the coded passcode mentioned in the log? Reply with just the passcode."
    # calibrate on 100 lines
    probe = "Here is a logbook.\n" + "\n".join(mkline() for _ in range(100)) + tail
    pn = count_tokens(probe) or 1700
    per_line = max(1.0, pn / 100.0)
    n = max(100, int(target / per_line))
    lines = [mkline() for _ in range(n)]
    mid = len(lines) // 2
    lines[mid] = "log entry: passcode %s stored here." % PASSCODE
    txt = "Here is a logbook.\n" + "\n".join(lines) + tail
    return txt, count_tokens(txt)

results = []
for label, fn, window in CASES:
    depth = int(window * 0.75)
    print("=== %s window %d target %d (vram %s)" % (label, window, depth, vram()), flush=True)
    proc = subprocess.Popen(
        [EXE, "-m", os.path.join(D, fn), "-ngl", "99", "-c", str(window), "-fa", "on", "--jinja",
         "--parallel", "1", "--host", "127.0.0.1", "--port", str(PORT), "-ub", "512",
         "--reasoning-effort", "low"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rec = {"build": label, "window": window, "depth_target": depth}
    try:
        if not wait_ready():
            rec["error"] = "did not load"
        else:
            rec["vram_mib"] = vram()
            text, tok = build_prompt(depth)
            rec["prompt_tokens"] = tok
            r = post("/v1/chat/completions", {
                "model": "x", "messages": [{"role": "user", "content": text}],
                "max_tokens": 800, "seed": 42, "temperature": 1.0,
                "chat_template_kwargs": {"reasoning_effort": "low"}})
            tm = r.get("timings") or {}
            rec.update({"tokens": (r.get("usage") or {}).get("prompt_tokens"),
                        "frac": round(((r.get("usage") or {}).get("prompt_tokens") or 0) / window, 3),
                        "prefill": round(tm.get("prompt_per_second") or 0, 1),
                        "decode": round(tm.get("predicted_per_second") or 0, 1),
                        "needle": PASSCODE in (r["choices"][0]["message"].get("content") or ""),
                        "finish": r["choices"][0].get("finish_reason")})
    except Exception as e:
        rec["error"] = repr(e)[:160]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=25)
        except Exception:
            proc.kill()
        time.sleep(5)
    print(json.dumps(rec), flush=True)
    results.append(rec)

json.dump(results, open(os.path.join(D, "seat-hotwire.json"), "w"), indent=1)
print("\n%-9s %8s %9s %8s %7s %6s" % ("build", "window", "tokens", "prefill", "decode", "needle"))
for r in results:
    print("%-9s %8s %9s %8s %7s %6s" % (r["build"], r.get("window"), r.get("tokens"),
                                        r.get("prefill"), r.get("decode"), r.get("needle")))
