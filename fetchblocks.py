"""Steps 1-3 of the transplant: fetch only the edited tensors out of the source GGUF.

Fetches the source's GGUF header with an HTTP Range request, parses it, then
fetches just the edited tensor blocks - 116 MB instead of the whole 23 GB file.

Usage:
    python fetchblocks.py <hf-resolve-url> <out-blocks.bin> <out-plan.json> \
        [--layers 4-23] [--tensor-name blk.{n}.attn_output.weight] [--header-bytes 40000000]

Writes:
    <out-blocks.bin>   concatenated source blocks, in ascending layer order
    <out-plan.json>    {"<layer>": {"name": ..., "start": <abs byte in source>, "size": ...}, ...}

`start` is an absolute byte offset in the SOURCE file (header included), which is
what patchgen.py does not need but a human does when auditing the fetch.
"""
import argparse, json, struct, sys, urllib.request

CHUNK = 1 << 20


def u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def parse_header(buf):
    assert buf[:4] == b"GGUF", "not a GGUF file"
    ver = struct.unpack_from("<I", buf, 4)[0]
    n_tensors = u64(buf, 8)
    n_kv = u64(buf, 16)
    o = 24

    def rs(o):
        (k,) = struct.unpack_from("<Q", buf, o)
        o += 8
        return buf[o:o + k].decode("utf-8", "replace"), o + k

    def rv(o, t):
        fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in fixed:
            return o + fixed[t]
        if t == 8:
            _, o = rs(o)
            return o
        if t == 9:
            (at,) = struct.unpack_from("<I", buf, o)
            (nn,) = struct.unpack_from("<Q", buf, o + 4)
            o += 12
            for _ in range(nn):
                o = rv(o, at)
            return o
        raise ValueError("unknown kv type %d" % t)

    for _ in range(n_kv):
        _, o = rs(o)                                   # key
        (t,) = struct.unpack_from("<I", buf, o)        # value type
        o = rv(o + 4, t)                               # value, returns next offset

    tens = {}
    for _ in range(n_tensors):
        name, o = rs(o)
        (nd,) = struct.unpack_from("<I", buf, o)
        o += 4
        dims = [u64(buf, o + 8 * i) for i in range(nd)]
        o += 8 * nd
        qt = struct.unpack_from("<I", buf, o)[0]
        off = u64(buf, o + 4)
        o += 12
        tens[name] = (qt, dims, off)
    data_start = (o + 31) // 32 * 32
    return ver, tens, data_start


def http_range(url, start, end):
    req = urllib.request.Request(url, headers={
        "Range": "bytes=%d-%d" % (start, end - 1),
        "User-Agent": "inkling-transplant/1.0",
    })
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    if len(data) != end - start:
        raise RuntimeError("short read: wanted %d got %d" % (end - start, len(data)))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("blocks_out")
    ap.add_argument("plan_out")
    ap.add_argument("--layers", default="4-23", help="inclusive, e.g. 4-23")
    ap.add_argument("--tensor-name", default="blk.{n}.attn_output.weight")
    ap.add_argument("--header-bytes", type=int, default=40_000_000)
    a = ap.parse_args()

    lo, hi = (int(x) for x in a.layers.split("-"))
    names = [(n, a.tensor_name.format(n=n)) for n in range(lo, hi + 1)]

    print("fetching %d bytes of header ..." % a.header_bytes, flush=True)
    head = http_range(a.url, 0, a.header_bytes)
    ver, tens, data_start = parse_header(head)
    print("GGUF v%d, %d tensors, data_start %d" % (ver, len(tens), data_start))

    types = set()
    slots = []
    for layer, name in names:
        if name not in tens:
            sys.exit("ABORT: %s not in source" % name)
        qt, dims, off = tens[name]
        types.add(qt)
        slots.append((layer, name, qt, dims, off))
    if len(types) != 1:
        sys.exit("ABORT: source slots use mixed types %s - this tool assumes one" % sorted(types))
    qt = types.pop()

    # size from the block table, not from the neighbour gap
    from gguf import quants, GGMLQuantizationType as QT
    q = QT(qt)
    bs, ts = quants.GGML_QUANT_SIZES[q]
    dims = slots[0][3]
    n_el = 1
    for d in dims:
        n_el *= d
    if n_el % bs:
        sys.exit("ABORT: %d elements is not a multiple of block size %d" % (n_el, bs))
    size = (n_el // bs) * ts
    print("slot type %s, dims %s, %d bytes each, %d slots = %d bytes"
          % (q.name, dims, size, len(slots), size * len(slots)))
    for _, name, t2, d2, _ in slots:
        if t2 != qt or d2 != dims:
            sys.exit("ABORT: %s differs in type/shape" % name)

    plan = {}
    with open(a.blocks_out, "wb") as out:
        for i, (layer, name, _qt, _dims, off) in enumerate(slots, 1):
            start = data_start + off
            block = http_range(a.url, start, start + size)
            out.write(block)
            plan[str(layer)] = {"name": name, "start": start, "size": size}
            print("  [%2d/%d] layer %d  %d..%d" % (i, len(slots), layer, start, start + size), flush=True)

    json.dump(plan, open(a.plan_out, "w"), indent=1)
    total = size * len(slots)
    print("wrote %s (%d bytes) and %s" % (a.blocks_out, total, a.plan_out))


if __name__ == "__main__":
    main()
