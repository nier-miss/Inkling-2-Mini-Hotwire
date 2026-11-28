"""Retag GGUF metadata without touching tensor data.

Why this exists: Apache-2.0 section 4(b) requires modified files to carry a
prominent notice that they were changed. Our four Hotwire files are ISTA's
quantisation with 20 tensors replaced, but they carried ISTA's header verbatim -
general.name literally read "Inkling 2 Mini GSQ-RCO", which is both a licence
defect and a hazard: a user could load an abliterated file believing it aligned.

How it works: GGUF tensor offsets are relative to the end of the header, not to
the start of the file, so the header can grow without touching a single offset.
We rewrite the header, re-pad to the alignment boundary, then stream the tensor
block across byte for byte.

    retag.py --check  <file>                  # round-trip test, writes nothing
    retag.py --set key=value ... --out <file> <src>
"""
import argparse
import os
import struct
import sys

ALIGN = 32

# GGUF value type ids
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR = 0, 1, 2, 3, 4, 5, 6, 7, 8
T_ARR, T_U64, T_I64, T_F64 = 9, 10, 11, 12

SCALARS = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I",
           T_I32: "<i", T_F32: "<f", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


def read(path):
    """Return (version, kv as [(key, type, value)], tensors as [(name, dims, type, offset)], data_start)."""
    size = os.path.getsize(path)
    f = open(path, "rb")
    if f.read(4) != b"GGUF":
        raise SystemExit("not a GGUF: %s" % path)
    version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

    def rstr():
        (n,) = struct.unpack("<Q", f.read(8))
        if n > size:
            raise SystemExit("corrupt string length %d" % n)
        return f.read(n).decode("utf-8", "replace")

    def rval(t, depth=0):
        if t in SCALARS:
            return struct.unpack(SCALARS[t], f.read(struct.calcsize(SCALARS[t])))[0]
        if t == T_BOOL:
            return struct.unpack("<B", f.read(1))[0] != 0
        if t == T_STR:
            return rstr()
        if t == T_ARR:
            if depth:
                raise SystemExit("nested arrays are not supported")
            et, cnt = struct.unpack("<IQ", f.read(12))
            if cnt > 50_000_000:
                raise SystemExit("corrupt array length %d" % cnt)
            return (et, [rval(et, depth + 1) for _ in range(cnt)])
        raise SystemExit("unknown value type %d" % t)

    kv = []
    for _ in range(n_kv):
        k = rstr()
        (t,) = struct.unpack("<I", f.read(4))
        kv.append([k, t, rval(t)])

    tensors = []
    for _ in range(n_tensors):
        name = rstr()
        (nd,) = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        (dt,) = struct.unpack("<I", f.read(4))
        (off,) = struct.unpack("<Q", f.read(8))
        tensors.append([name, dims, dt, off])

    header_end = f.tell()
    f.close()
    data_start = (header_end + ALIGN - 1) // ALIGN * ALIGN
    return version, kv, tensors, data_start, header_end


def write_header(version, kv, tensors):
    out = [b"GGUF", struct.pack("<IQQ", version, len(tensors), len(kv))]

    def s(x):
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def v(t, val):
        if t in SCALARS:
            return struct.pack(SCALARS[t], val)
        if t == T_BOOL:
            return struct.pack("<B", 1 if val else 0)
        if t == T_STR:
            return s(val)
        if t == T_ARR:
            et, items = val
            body = b"".join(v(et, it) for it in items)
            return struct.pack("<IQ", et, len(items)) + body
        raise SystemExit("cannot serialise type %d" % t)

    for k, t, val in kv:
        out.append(s(k))
        out.append(struct.pack("<I", t))
        out.append(v(t, val))
    for name, dims, dt, off in tensors:
        out.append(s(name))
        out.append(struct.pack("<I", len(dims)))
        out.extend(struct.pack("<Q", d) for d in dims)
        out.append(struct.pack("<I", dt))
        out.append(struct.pack("<Q", off))
    return b"".join(out)


def retag(src, dst, changes, keep_data=True):
    version, kv, tensors, data_start, header_end = read(src)
    before = {k: val for k, _, val in kv}
    changed = []
    for key, value in changes.items():
        hit = False
        for row in kv:
            if row[0] == key:
                if row[2] != value:
                    changed.append((key, row[2], value))
                row[1], row[2] = T_STR, value
                hit = True
                break
        if not hit:
            kv.append([key, T_STR, value])
            changed.append((key, None, value))

    blob = write_header(version, kv, tensors)
    pad = (-len(blob)) % ALIGN
    tmp = dst + ".part"
    with open(tmp, "wb") as out:
        out.write(blob)
        out.write(b"\0" * pad)
        if keep_data:
            with open(src, "rb") as f:
                f.seek(data_start)
                while True:
                    chunk = f.read(64 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
    os.replace(tmp, dst)
    return version, len(kv), len(tensors), data_start, header_end, changed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out")
    a = ap.parse_args()

    if a.check:
        version, kv, tensors, data_start, header_end = read(a.src)
        blob = write_header(version, kv, tensors)
        pad = (-len(blob)) % ALIGN
        with open(a.src, "rb") as f:
            original = f.read(header_end)
        rebuilt = blob.rstrip(b"\0") if False else blob
        same = original == rebuilt
        print("v%d | %d kv | %d tensors" % (version, len(kv), len(tensors)))
        print("original header bytes : %d" % len(original))
        print("rebuilt  header bytes : %d" % len(blob))
        print("byte-identical        :", same)
        print("data_start            : %d (header_end %d, pad %d)" % (data_start, header_end, pad))
        if not same:
            for i, (x, y) in enumerate(zip(original, blob)):
                if x != y:
                    print("first difference at byte %d: %02x vs %02x" % (i, x, y))
                    break
        sys.exit(0 if same else 1)

    changes = {}
    for pair in a.set:
        k, _, v = pair.partition("=")
        changes[k] = v
    if not a.out:
        raise SystemExit("--out is required")
    r = retag(a.src, a.out, changes)
    print("wrote %s" % a.out)
    for k, old, new in r[5]:
        print("  %-24s %s -> %s" % (k, str(old)[:40] if old is not None else "(absent)", new[:60]))
