import os
"""Matched-depth ladder against the llama.cpp figures, same prompt generator.

llama.cpp IQ3_S measured (window 131072, q8 KV, projector off):
    49,569 tok -> 1,533.6 / 69.4
    73,555 tok -> 1,311.2 / 64.3
    98,047 tok ->   988.9 / 49.1

This walks the same depths on Strata so the two engines can be compared cell for cell.
Usage: strata_ladder.py [output.json]
"""
import json
import random
import sys
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "inkling-2-mini-custom-inkling-2-mini-hotwire-iq3-s"
PER_LINE = 26.91          # calibrated on this server: 200 lines -> 5,382 tokens
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata-ladder.json")


def build(nlines, seed=11):
    rng = random.Random(seed)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima".split()

    def line():
        return "log entry %d: %s" % (rng.randrange(10 ** 6), " ".join(rng.choice(words) for _ in range(14)))

    ls = [line() for _ in range(nlines)]
    ls[len(ls) // 2] = "log entry: passcode BLUE-7421 stored here."
    tail = "\n\nThe passcode is stated once above. Reply with just the passcode."
    return "Here is a logbook.\n" + "\n".join(ls) + tail


def ask(text, max_tokens=300):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}],
                       "max_tokens": max_tokens, "seed": 42, "temperature": 1.0,
                       "reasoning_effort": "low"}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


results = []
for target in (49625, 73555):
    n = int(target / PER_LINE)
    j = ask(build(n))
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
