"""Does the upstream vision projector work with a Hotwire build?

Boots llama-server with --mmproj, sends one image, prints the reply. If this fails the
model repo should ship text-only rather than a projector nobody verified.
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request

EXE = os.environ.get("LLAMA_SERVER", "llama-server")   # set LLAMA_SERVER to the full path if not on PATH
D = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(D, "Inkling-2-Mini-Hotwire-IQ3_S.gguf")
MMPROJ = os.path.join(D, "mmproj-Inkling-2-Mini-BF16.gguf")
if len(sys.argv) < 2:
    print("usage: vision_test.py <image.png>")
    raise SystemExit(2)
IMG = sys.argv[1]
PORT = 8086


def wait_ready(proc, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


print("image:", IMG, os.path.getsize(IMG), "bytes")
proc = subprocess.Popen(
    [EXE, "-m", MODEL, "--mmproj", MMPROJ, "-ngl", "99", "-c", "4096", "-fa", "on", "--jinja",
     "--host", "127.0.0.1", "--port", str(PORT), "-ub", "512"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    ok = wait_ready(proc)
    print("server ready:", ok)
    if not ok:
        sys.exit(1)
    b64 = base64.b64encode(open(IMG, "rb").read()).decode()
    body = {
        "model": "x",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "In two sentences, describe what this image shows."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        ]}],
        "max_tokens": 200, "temperature": 1.0,
    }
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        j = json.loads(r.read())
    print("REPLY:", (j["choices"][0]["message"].get("content") or "")[:400].replace("\n", " "))
finally:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
