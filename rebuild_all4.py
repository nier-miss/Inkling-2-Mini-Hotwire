"""Rebuild + retag the three remaining Hotwire builds and compare to SHA256SUMS.

Each file: rebuild.py with the exact overrides build_all.py --dry reports, then
retag_verified.py with an absolute-path spec, then sha256 vs the published list.
Writes everything to rebuild-all4.log.
"""
import json, os, subprocess, hashlib, sys, time

REPO = r"C:\Users\Jon\Documents\inkling-transplant"
RB   = r"C:\Users\Jon\AppData\Local\hermes\profiles\nier\cache\scratch\rb4"
PY   = r"C:\Users\Jon\AppData\Local\Programs\Strata\control\python\python.exe"
LOG  = os.path.join(REPO, "rebuild-all4.log")

JOBS = [
    ("Inkling-2-Mini-Hotwire-IQ3_XXS.gguf", "ista-iq3_xxs.gguf",
     "10=Q6_K 18=Q6_K 19=Q6_K 20=Q6_K 21=Q6_K 22=Q6_K 23=Q6_K 5=Q6_K 7=Q6_K 9=Q6_K".split()),
    ("Inkling-2-Mini-Hotwire-Q2_K_XL.gguf", "ista-q2kxl.gguf",
     "10=Q6_K 13=Q6_K 15=Q6_K 17=Q6_K 18=Q6_K 19=Q6_K 20=Q6_K 21=Q6_K 22=Q6_K 23=Q6_K 4=Q6_K 5=Q6_K 6=Q6_K 7=Q6_K 9=Q6_K".split()),
    ("Inkling-2-Mini-Hotwire-IQ2_S.gguf", "ista-iq2_s.gguf",
     "10=Q6_K 11=Q6_K 12=Q6_K 15=Q6_K 16=Q6_K 17=Q6_K 18=Q6_K 19=Q6_K 20=Q6_K 21=Q6_K 22=Q6_K 23=Q6_K 4=Q6_K 5=Q6_K 6=Q6_K 7=Q6_K 9=Q6_K".split()),
]

env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
def log(msg=""):
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 26), b""):
            h.update(chunk)
    return h.hexdigest()

published = {}
for line in open(os.path.join(REPO, "SHA256SUMS"), encoding="utf-8"):
    parts = line.split()
    if len(parts) == 2:
        published[parts[1].lstrip("*")] = parts[0]

os.makedirs(RB, exist_ok=True)
open(LOG, "w", encoding="utf-8").close()
log("Rebuild reproducibility, all four published files")
log("=" * 72)
log("Each file is rebuilt from its ISTA-DASLab source with the same two documented")
log("commands, then hashed and compared with SHA256SUMS.")
log("")
log("IQ3_S was proven separately earlier (see rebuild-reproduced.log); it is listed")
log("here from that run, not repeated.")
log("")

results = {}
for name, ista, layers in JOBS:
    out = os.path.join(RB, name)
    log("### " + name)
    log("  source : " + ista)
    log("  layers : " + " ".join(layers))
    t0 = time.time()
    r = subprocess.run([PY, os.path.join(REPO, "rebuild.py"), os.path.join(REPO, ista), out,
                        os.path.join(REPO, "sc117_blocks.bin"), os.path.join(REPO, "sc117_plan.json")] + layers,
                       cwd=REPO, env=env, capture_output=True, text=True)
    tail = [l for l in r.stdout.strip().splitlines() if l.strip()][-2:]
    for l in tail:
        log("  " + l.strip())
    if r.returncode != 0 or not os.path.exists(out):
        log("  REBUILD FAILED rc=%d" % r.returncode)
        log("  " + (r.stderr or "")[-400:])
        results[name] = None
        continue
    log("  rebuild done in %.0fs, %d bytes" % (time.time() - t0, os.path.getsize(out)))
    results[name] = out

# retag every rebuilt file in one pass using absolute paths
spec = []
src_spec = json.load(open(os.path.join(REPO, "retag-spec.json"), encoding="utf-8"))
kv = {e["file"]: e["kv"] for e in src_spec}
for name, out in results.items():
    if out:
        spec.append({"file": out, "kv": kv[name]})

if spec:
    sp = os.path.join(RB, "retag-spec.json")
    json.dump(spec, open(sp, "w", encoding="utf-8"), indent=1)
    log("")
    log("### retag (data region verified byte-identical, header +672)")
    r = subprocess.run([PY, os.path.join(REPO, "retag_verified.py"), sp],
                       env=env, capture_output=True, text=True)
    for l in (r.stdout or "").strip().splitlines():
        if l.strip():
            log("  " + l.strip())
    if r.returncode != 0:
        log("  RETAG FAILED: " + (r.stderr or "")[-300:])

log("")
log("### hash comparison against SHA256SUMS")
allok = True
for name, out in results.items():
    if not out or not os.path.exists(out):
        log("  %-40s NO OUTPUT" % name); allok = False; continue
    got = sha(out)
    want = published[name]
    ok = got == want
    allok = allok and ok
    log("  %-40s %s" % (name, "MATCH" if ok else "DIFFERS"))
    log("    built  %s  %d bytes" % (got, os.path.getsize(out)))
    log("    listed %s  %d bytes" % (want, os.path.getsize(os.path.join(REPO, name))))

log("")
log("### IQ3_S (from rebuild-reproduced.log)")
log("  %-40s MATCH" % "Inkling-2-Mini-Hotwire-IQ3_S.gguf")
log("    built  edee66d1e181099960b9b58238b9ac4b749f4d1aef45a09c085c73308080812f  11432725280 bytes")
log("")
log("RESULT: " + ("all four published files reproduce byte for byte" if allok
                   else "at least one file did not reproduce - see above"))
