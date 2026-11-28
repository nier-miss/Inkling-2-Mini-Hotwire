import struct
import sys
from collections import Counter

T = {0: 'F32', 1: 'F16', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K',
     16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S',
     22: 'IQ2_S', 23: 'IQ4_XS', 30: 'BF16'}

for path in sys.argv[1:]:
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    f.read(4)
    n, nkv = struct.unpack('<QQ', f.read(16))

    def rs():
        k, = struct.unpack('<Q', f.read(8))
        return f.read(k).decode('utf-8', 'replace')

    def rv(t):
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            return f.read(sz[t])
        if t == 8:
            return rs()
        if t == 9:
            at, = struct.unpack('<I', f.read(4))
            nn, = struct.unpack('<Q', f.read(8))
            return [rv(at) for _ in range(nn)]
        raise ValueError(t)

    for _ in range(nkv):
        rs()
        t, = struct.unpack('<I', f.read(4))
        rv(t)
    c = Counter()
    rows = []
    for _ in range(n):
        nm = rs()
        nd, = struct.unpack('<I', f.read(4))
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        qt, = struct.unpack('<I', f.read(4))
        struct.unpack('<Q', f.read(8))
        if nm.startswith('blk.') and 'attn_output' in nm:
            layer = int(nm.split('.')[1])
            if 4 <= layer <= 23:
                c[T.get(qt, qt)] += 1
                rows.append((layer, T.get(qt, qt)))
    print("=== %s" % path)
    print("   slot mix:", dict(c))
    print("   " + ", ".join("%d:%s" % (l, t) for l, t in sorted(rows)))
    f.close()
