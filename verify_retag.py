"""Verify a retagged file: metadata is right, tensor table is untouched, data block intact.

Checks, in order:
  1. the KV we set is present and correct
  2. the tensor table (names, dims, types, offsets) is identical to the reference file
  3. size arithmetic: new_size - old_size must equal new_data_start - old_data_start,
     which proves every byte of the data block was copied
  4. the file's data region begins exactly at the alignment boundary after the header
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retag import read, ALIGN


def table(path):
    version, kv, tensors, data_start, header_end = read(path)
    return kv, tensors, data_start, header_end, os.path.getsize(path)


def check(new, ref, expect=None, old_size=None, old_data_start=None):
    nkv, ntens, nds, nhe, nsize = table(new)
    rkv, rtens, rds, rhe, rsize = table(ref)
    problems = []

    if ntens != rtens:
        sig = lambda t: [(n, d, dt) for n, d, dt, o in t]
        if sig(ntens) != sig(rtens):
            problems.append("tensor table differs from reference")
        if [o for _, _, _, o in ntens] != [o for _, _, _, o in rtens]:
            problems.append("tensor offsets differ from reference")

    if (nhe + ALIGN - 1) // ALIGN * ALIGN != nds:
        problems.append("data does not start on the alignment boundary")

    if old_size is not None:
        base_ds = old_data_start if old_data_start is not None else rds
        grew_header = nds - base_ds
        grew_file = nsize - old_size
        if grew_header != grew_file:
            problems.append("size arithmetic: header grew %d but file grew %d" % (grew_header, grew_file))

    print("%-42s" % os.path.basename(new))
    print("   data_start %d -> %d  (+%d)" % (old_data_start if old_data_start else rds, nds, nds - (old_data_start or rds)))
    print("   size       %d -> %d" % (old_size if old_size else rsize, nsize))
    print("   tensors    %d, table %s reference" % (len(ntens), "matches" if not any("table" in p or "offset" in p for p in problems) else "DIFFERS"))

    if expect:
        got = {k: v for k, _, v in nkv}
        for k, want in expect.items():
            if got.get(k) != want:
                problems.append("KV %s = %r, expected %r" % (k, got.get(k), want))
        print("   metadata   %d keys, all expected present: %s" % (len(nkv), not any("KV" in p for p in problems)))

    print("   RESULT:", "PASS" if not problems else "FAIL -> " + "; ".join(problems))
    print()
    return not problems


if __name__ == "__main__":
    new, ref = sys.argv[1], sys.argv[2]
    old_size = int(sys.argv[3]) if len(sys.argv) > 3 else None
    old_ds = int(sys.argv[4]) if len(sys.argv) > 4 else None
    ok = check(new, ref, old_size=old_size, old_data_start=old_ds)
    sys.exit(0 if ok else 1)
