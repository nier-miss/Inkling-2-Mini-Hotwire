"""Dump GGUF KV metadata using retag.read() (works even on newer quant types unknown to gguf-py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retag import read

if len(sys.argv) < 2:
    raise SystemExit("usage: dump_kv.py <file.gguf> [...]")

for name in sys.argv[1:]:
    print("=" * 24, os.path.basename(name))
    ver, kv, tensors, data_start, header_end = read(name)
    print("  version=%d | kv=%d | tensors=%d | data_start=%d" % (ver, len(kv), len(tensors), data_start))
    for k, t, v in kv:
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], list):
            s = "[array of %d items]" % len(v[1])
        else:
            s = str(v)[:140]
        print("  %-34s %s" % (k, s))
