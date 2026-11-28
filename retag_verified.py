"""Retag with proof: rewrite the header, copy the data block, then compare every byte.

Unlike retag.py this does not trust the copy. It re-reads both files and compares
the entire tensor-data region chunk by chunk before the new file replaces the old
one. If a single byte differs, the original is left alone.
"""
import hashlib
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retag import read, retag

CHUNK = 64 << 20


def compare_data(a, b, a_start, b_start):
    """Byte-compare [a_start:] of a against [b_start:] of b. Returns (same, bytes, first_diff)."""
    sa, sb = os.path.getsize(a) - a_start, os.path.getsize(b) - b_start
    if sa != sb:
        return False, 0, "length differs: %d vs %d" % (sa, sb)
    done = 0
    with open(a, "rb") as fa, open(b, "rb") as fb:
        fa.seek(a_start)
        fb.seek(b_start)
        while True:
            ca = fa.read(CHUNK)
            cb = fb.read(CHUNK)
            if not ca and not cb:
                return True, done, None
            if ca != cb:
                for i, (x, y) in enumerate(zip(ca, cb)):
                    if x != y:
                        return False, done, "byte %d (file offset %d)" % (i, done + i)
                return False, done, "chunk length mismatch"
            done += len(ca)


def retag_verified(src, changes):
    tmp = src + ".retag"
    before = os.path.getsize(src)
    _, _, _, ds_old, _ = read(src)
    retag(src, tmp, changes)
    _, kv, tensors, ds_new, _ = read(tmp)
    ok, nbytes, why = compare_data(src, tmp, ds_old, ds_new)
    print("  data region: %s  (%d bytes compared)" % ("identical" if ok else "DIFFERS -> " + str(why), nbytes))
    if not ok:
        os.remove(tmp)
        print("  original left untouched")
        return False
    shutil.move(tmp, src)
    print("  replaced in place, size %d -> %d (+%d header)" % (before, os.path.getsize(src), os.path.getsize(src) - before))
    return True


if __name__ == "__main__":
    import json
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    allok = True
    for entry in spec:
        print(entry["file"])
        allok &= retag_verified(os.path.join(os.path.dirname(os.path.abspath(__file__)), entry["file"]), entry["kv"])
        print()
    print("ALL PASS" if allok else "FAILURES - see above")
    sys.exit(0 if allok else 1)
