"""Dump the GGUF KV metadata of a file, to check what attribution travels inside it.

Run with the Strata python: it needs gguf-py, which only that interpreter has.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patchgen

for name in sys.argv[1:]:
    print("=" * 24, os.path.basename(name))
    hdr = patchgen.parse_header(name)
    kv = hdr["kv"] if isinstance(hdr, dict) and "kv" in hdr else hdr
    if isinstance(kv, dict):
        for k, v in kv.items():
            print("  %-34s %s" % (k, str(v)[:120]))
    else:
        print("  unexpected structure:", type(hdr))
