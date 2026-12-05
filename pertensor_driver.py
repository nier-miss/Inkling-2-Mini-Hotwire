"""Per-tensor attribution driver: 17 single-tensor partials (the Q8_0 three,
layers 5/6/11, are excluded by construction - their control payloads are
byte-identical to A, contribution exactly zero, proven in
control-target-diffmap.txt).

For each layer: build the single-tensor partial (rebuild_partial.py, verified
against the audited control), score it on the thread instrument, record the
sha256, the pooled Mean KLD and the four cumulative prefix rows, then delete
the 11.4 GB partial. blk.4 is re-run through the same path so its second score
doubles as a determinism check against the smoke test.

Output: pertensor-results.jsonl (one record per layer) + kl-pertensor-blk*.log
"""
import json
import os
import re
import subprocess

REPO = os.path.dirname(os.path.abspath(__file__))
# Set these to your local pinned toolchain (build venv + llama.cpp perplexity
# build); the public receipt documents the instrument, not local paths.
VENV = os.environ.get("INKLING_BUILD_VENV", "python")
ENGINE = os.environ.get("LLAMA_PERPLEXITY", "llama-perplexity")
LAYERS = [4, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
OUT_JSONL = os.path.join(REPO, "pertensor-results.jsonl")

ENV = dict(os.environ)
ENV.pop("PYTHONPATH", None)
ENV.pop("PYTHONHOME", None)

ROW_RE = re.compile(r"^\s*(\d)\s+[\d.]+ ±\s+[\d.]+\s+[-\d.]+ ±\s+[\d.]+\s+([-\d.]+) ±", re.M)
MEAN_RE = re.compile(r"Mean    KLD:\s+([0-9.]+) ±\s+([0-9.]+)")


def parse_log(text):
    m = MEAN_RE.search(text)
    rows = {int(c): float(k) for c, k in ROW_RE.findall(text)}
    return (float(m.group(1)), float(m.group(2)), rows) if m else (None, None, rows)


if os.path.exists(OUT_JSONL):
    os.remove(OUT_JSONL)

for L in LAYERS:
    gguf = os.path.join(REPO, "control-iq3s-pertensor-blk%d.gguf" % L)
    log = os.path.join(REPO, "kl-pertensor-blk%d.log" % L)

    b = subprocess.run(
        [VENV, os.path.join(REPO, "rebuild_partial.py"),
         os.path.join(REPO, "ista-iq3s.gguf"), gguf,
         os.path.join(REPO, "sc117_plan.json"),
         os.path.join(REPO, "control-iq3s-matched-storage.gguf"), str(L)],
        cwd=REPO, env=ENV, capture_output=True, text=True)
    if b.returncode != 0:
        rec = {"layer": L, "status": "BUILD_FAIL", "stderr_tail": b.stderr[-400:]}
        print("BLK%d BUILD FAIL" % L, flush=True)
        with open(OUT_JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        continue
    sha = re.search(r"partial sha256 ([0-9a-f]{64})", b.stdout)
    sha = sha.group(1) if sha else None

    s = subprocess.run(
        [ENGINE, "-m", gguf, "-f", os.path.join(REPO, "corpus-refusal.txt"),
         "--chunks", "4", "-c", "512", "-b", "512", "-ub", "512",
         "-ngl", "99", "--seed", "0", "--kl-divergence", "--kl-divergence-base",
         os.path.join(REPO, "ref-bf16-refusal-20261130.logits")],
        cwd=REPO, capture_output=True, text=True)
    open(log, "w", encoding="utf-8").write(s.stdout)
    kld, sd, rows = parse_log(s.stdout)
    rec = {"layer": L, "status": "OK", "sha256": sha, "kld": kld, "sd": sd, "prefix": rows}
    if kld is None:
        rec["status"] = "SCORE_FAIL"
        print("BLK%d SCORE FAIL" % L, flush=True)
    else:
        print("BLK%d KLD %s (+%.6f vs A)" % (L, kld, kld - 0.040602), flush=True)
    with open(OUT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    os.remove(gguf)

print("DRIVER DONE: %d layers" % LAYERS.__len__(), flush=True)
