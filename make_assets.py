"""Generate the card's SVG assets in light and dark.

Hand-authored SVG rather than generated raster: it stays crisp at any zoom, weighs
2-4 KB instead of a megabyte, and both themes are generated from one spec so they
cannot drift apart.
"""
import os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
os.makedirs(D, exist_ok=True)

THEMES = {
    "dark": dict(bg="#0d1117", panel="#161b22", border="#30363d", fg="#e6edf3",
                 muted="#8b949e", hot="#ff8a3d", hot2="#ff5c33", cool="#58a6ff", ok="#3fb950"),
    "light": dict(bg="#ffffff", panel="#f6f8fa", border="#d0d7de", fg="#1f2328",
                  muted="#59636e", hot="#d9480f", hot2="#c92a2a", cool="#0969da", ok="#1a7f37"),
}


def hero(t, tag):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 240" width="1200" height="240" role="img" aria-label="Inkling 2 Mini Hotwire">
  <defs>
    <linearGradient id="flame{tag}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="{t['hot']}"/><stop offset="1" stop-color="{t['hot2']}"/>
    </linearGradient>
    <linearGradient id="fade{tag}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="{t['hot']}" stop-opacity="0.9"/>
      <stop offset="1" stop-color="{t['hot']}" stop-opacity="0.15"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="240" fill="{t['bg']}"/>
  <rect x="0.5" y="0.5" width="1199" height="239" fill="none" stroke="{t['border']}"/>

  <!-- left: type -->
  <text x="56" y="74" fill="{t['muted']}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace"
        font-size="15" letter-spacing="6">INKLING-2-MINI</text>
  <text x="52" y="150" fill="{t['fg']}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
        font-size="68" font-weight="700" letter-spacing="1">Hotwire</text>
  <text x="56" y="192" fill="{t['muted']}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
        font-size="18">20 of 704 tensors replaced &#183; stored at Q6_K or better</text>

  <!-- right: bypass schematic -->
  <g transform="translate(690,52)">
    <!-- ignition block -->
    <rect x="0" y="26" width="132" height="84" rx="10" fill="{t['panel']}" stroke="{t['border']}"/>
    <circle cx="66" cy="68" r="21" fill="none" stroke="{t['muted']}" stroke-width="2.5"/>
    <line x1="66" y1="68" x2="66" y2="51" stroke="{t['muted']}" stroke-width="2.5"/>
    <line x1="66" y1="47" x2="66" y2="89" stroke="{t['border']}" stroke-width="2.5" stroke-dasharray="3 4"/>
    <text x="66" y="-8" fill="{t['muted']}" font-family="ui-monospace,monospace" font-size="11"
          text-anchor="middle" letter-spacing="2">IGNITION</text>

    <!-- the original circuit, cut -->
    <path d="M132 68 H206" stroke="{t['border']}" stroke-width="2.5" stroke-dasharray="6 6"/>
    <path d="M198 58 L214 78 M214 58 L198 78" stroke="{t['muted']}" stroke-width="2.5" opacity="0.55"/>

    <!-- the hotwire: an arc that jumps the switch -->
    <path d="M-34 68 H14" stroke="{t['hot']}" stroke-width="3"/>
    <path d="M14 68 C40 68 40 8 108 8 H206 C244 8 244 68 288 68" fill="none"
          stroke="url(#flame{tag})" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="14" cy="68" r="4.5" fill="{t['hot']}"/>
    <circle cx="206" cy="8" r="4.5" fill="{t['hot']}"/>

    <!-- engine block -->
    <rect x="288" y="30" width="150" height="76" rx="10" fill="{t['panel']}" stroke="{t['ok']}" stroke-width="1.6"/>
    <text x="363" y="16" fill="{t['ok']}" font-family="ui-monospace,monospace" font-size="11"
          text-anchor="middle" letter-spacing="2">ENGINE INTACT</text>
    <g fill="none" stroke="{t['ok']}" stroke-width="2" opacity="0.85">
      <rect x="304" y="46" width="34" height="26" rx="3"/><rect x="346" y="46" width="34" height="26" rx="3"/>
      <rect x="306" y="80" width="112" height="12" rx="3"/>
    </g>
  </g>

  <rect x="0" y="232" width="1200" height="8" fill="url(#fade{tag})"/>
</svg>
'''


def stats(t, tag):
    tiles = [
        ("4 + vision", "GGUF builds + mmproj", "9.0 - 11.4 GB + 0.64 GB"),
        ("20 / 704", "tensors replaced", "684 byte-identical"),
        ("0.0479", "KL vs BF16 base", "IQ3_S, wikitext"),
        ("0 / 60", "hard refusals", "all 4 builds (ctrl 2/60)"),
    ]
    x0, gap, w = 24, 12, 282
    out = []
    for i, (big, label, sub) in enumerate(tiles):
        x = x0 + i * (w + gap)
        out.append(f'''  <rect x="{x}" y="24" width="{w}" height="132" rx="12" fill="{t['panel']}" stroke="{t['border']}"/>
  <text x="{x+22}" y="80" fill="{t['fg']}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
        font-size="32" font-weight="700">{big}</text>
  <text x="{x+22}" y="106" fill="{t['muted']}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
        font-size="14">{label}</text>
  <text x="{x+22}" y="131" fill="{t['muted']}" font-family="ui-monospace,monospace"
        font-size="12">{sub}</text>''')
    body = "\n".join(out)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 176" width="1200" height="176" role="img" aria-label="Key measurements">
  <rect width="1200" height="176" fill="{t['bg']}"/>
{body}
  <text x="24" y="168" fill="{t['muted']}" opacity="0.7" font-family="ui-monospace,monospace" font-size="11">
    measured on the shipped files - see the model card for method and caveats</text>
</svg>
'''


def comparison(t, tag):
    """Two-panel chart: (left) KL vs size across 4 builds; (right) 128k decode across engines & KV formats."""
    W, H = 1200, 320
    # Left panel: x=24..582, y=20..296
    # Right panel: x=606..1176, y=20..296
    out = [
        f'  <rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
        f'  <rect x="24" y="16" width="560" height="288" rx="12" fill="{t["panel"]}" stroke="{t["border"]}"/>',
        f'  <rect x="608" y="16" width="568" height="288" rx="12" fill="{t["panel"]}" stroke="{t["border"]}"/>',
        # Left header
        f'  <text x="48" y="48" fill="{t["fg"]}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="15" font-weight="600">Quality vs size &#183; KL divergence vs BF16 base</text>',
        f'  <text x="48" y="68" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11.5">wikitext-2 (20x512) &#183; lower is closer to base</text>',
    ]
    # Left horizontal bars
    builds = [
        ("IQ3_S",   "11.43 GB", 0.0479, t["ok"]),
        ("IQ3_XXS", "10.62 GB", 0.0638, t["cool"]),
        ("Q2_K_XL", " 9.82 GB", 0.0943, t["hot"]),
        ("IQ2_S",   " 9.01 GB", 0.1382, t["hot2"]),
    ]
    bx0, bw_max, max_kl = 172, 316, 0.15
    for i, (name, sz, kl, col) in enumerate(builds):
        by = 98 + i * 48
        bw = (kl / max_kl) * bw_max
        out.append(f'  <text x="48" y="{by+16}" fill="{t["fg"]}" font-family="ui-monospace,monospace" font-size="13" font-weight="600">{name}</text>')
        out.append(f'  <text x="48" y="{by+32}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11">{sz.strip()}</text>')
        out.append(f'  <rect x="{bx0}" y="{by+4}" width="{bw_max}" height="22" rx="4" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="0.8"/>')
        out.append(f'  <rect x="{bx0}" y="{by+4}" width="{bw:.1f}" height="22" rx="4" fill="{col}" opacity="0.9"/>')
        out.append(f'  <text x="{bx0+bw_max+12}" y="{by+20}" fill="{t["fg"]}" font-family="ui-monospace,monospace" font-size="12.5" font-weight="600">{kl:.4f}</text>')

    # Right panel: 128k decode tok/s across 49.6k, 73.5k, 98.0k
    out.append(f'  <text x="632" y="48" fill="{t["fg"]}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="15" font-weight="600">128k decode &#183; llama.cpp vs Strata fp16 / fp8 KV</text>')
    out.append(f'  <text x="632" y="68" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11.5">IQ3_S on RTX 5080 16 GB &#183; --kv fp8 removes the 72k cliff</text>')

    rx0, ry0, rx1, ry1 = 674, 102, 1140, 250
    max_dec = 80.0
    xs = [rx0 + 46, (rx0 + rx1) / 2, rx1 - 42]
    depths = ["~49.6k", "~73.5k", "~98.0k"]
    py = lambda v: ry1 - (v / max_dec) * (ry1 - ry0)

    for v in (0, 20, 40, 60, 80):
        out.append(f'  <line x1="{rx0}" y1="{py(v):.1f}" x2="{rx1}" y2="{py(v):.1f}" stroke="{t["border"]}" stroke-width="1" opacity="0.6"/>')
        out.append(f'  <text x="{rx0-10}" y="{py(v)+4:.1f}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11" text-anchor="end">{v}</text>')
    for x, lbl in zip(xs, depths):
        out.append(f'  <text x="{x:.1f}" y="{ry1+20}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11.5" text-anchor="middle">{lbl}</text>')

    # Explicit (dx, dy, anchor) per point so no label ever touches a line or dot
    series = [
        ("llama.cpp q8_0",  [69.4, 64.3, 49.1], t["cool"], False, [(0, -11, "middle"), (0, -11, "middle"), (0, 18, "middle")]),
        ("Strata --kv fp8", [60.7, 54.3, 49.3], t["ok"],   False, [(12, -2, "start"),  (12, -4, "start"),  (0, -11, "middle")]),
        ("Strata fp16 def", [59.5, 50.1, 14.1], t["hot2"], True,  [(0, 17, "middle"),  (0, 17, "middle"),  (0, -11, "middle")]),
    ]
    for name, vals, col, dashed, offsets in series:
        pts_str = " ".join(f"{x:.1f},{py(v):.1f}" for x, v in zip(xs, vals))
        dash_attr = ' stroke-dasharray="6 5"' if dashed else ''
        out.append(f'  <polyline points="{pts_str}" fill="none" stroke="{col}" stroke-width="2.8"{dash_attr}/>')
        for x, v, (dx, dy, anc) in zip(xs, vals, offsets):
            out.append(f'  <circle cx="{x:.1f}" cy="{py(v):.1f}" r="4.5" fill="{col}"/>')
            out.append(f'  <text x="{x+dx:.1f}" y="{py(v)+dy:.1f}" fill="{col}" font-family="ui-monospace,monospace" font-size="11.5" font-weight="600" text-anchor="{anc}">{v:.1f}</text>')

    # Legend at bottom of right panel
    leg_y = 290
    leg_items = [
        (634, t["cool"], False, "llama.cpp q8_0"),
        (786, t["ok"],   False, "Strata --kv fp8"),
        (952, t["hot2"], True,  "Strata fp16 (cliff)"),
    ]
    for lx, col, dashed, lbl in leg_items:
        dash_attr = ' stroke-dasharray="4 3"' if dashed else ''
        out.append(f'  <line x1="{lx}" y1="{leg_y-4}" x2="{lx+18}" y2="{leg_y-4}" stroke="{col}" stroke-width="2.8"{dash_attr}/>')
        out.append(f'  <text x="{lx+24}" y="{leg_y}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11">{lbl}</text>')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="KL divergence across builds and 128k decode across engines">
{chr(10).join(out)}
</svg>
'''


def ladder(t, tag):
    """Prefill tok/s vs prompt depth: llama.cpp b12803 vs Strata 0.1.71 (--kv fp8 at >=128k)."""
    W, H = 1200, 340
    x0, y0, x1, y1 = 84, 78, 1138, 258
    maxd, maxp = 205.0, 2000.0
    px = lambda d: x0 + (d / maxd) * (x1 - x0)
    py = lambda p: y1 - (p / maxp) * (y1 - y0)

    out = [
        f'  <rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
        f'  <text x="{x0}" y="30" fill="{t["fg"]}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="15" font-weight="600">Prefill tok/s vs prompt depth &#183; IQ3_S on RTX 5080 16 GB, display attached</text>',
        f'  <text x="{x0}" y="50" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11.5">llama.cpp b12803 (q8_0 KV) vs Strata 0.1.71 (32k &amp; --kv fp8 at 128k/256k)</text>',
    ]

    for p in (0, 500, 1000, 1500, 2000):
        out.append(f'  <line x1="{x0}" y1="{py(p):.1f}" x2="{x1}" y2="{py(p):.1f}" stroke="{t["border"]}" stroke-width="1" opacity="0.6"/>')
        out.append(f'  <text x="{x0-12}" y="{py(p)+4:.1f}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11.5" text-anchor="end">{p}</text>')
    for d in (0, 25, 50, 75, 100, 125, 150, 175, 200):
        out.append(f'  <text x="{px(d):.1f}" y="{y1+20}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11.5" text-anchor="middle">{d}k</text>')

    # llama.cpp: 4.1k, 24.5k, 49.6k, 73.6k, 98.0k + VRAM wall at 122.9k (160k window)
    ll_good = [(4.09, 1879, 8, -11, "start"), (24.53, 1616, 0, -12, "middle"),
               (49.57, 1534, 0, -12, "middle"), (73.56, 1311, 0, -12, "middle"),
               (98.05, 989, -10, 18, "end")]
    ll_bad = (122.88, 14.24)
    # Strata: 4.1k, 24.5k, 49.6k, 73.5k, 97.9k (fp8) + 196.4k (256k win fp8, decode collapses to 7.2)
    st_good = [(4.09, 1652, 8, 17, "start"), (24.53, 1469, 0, 18, "middle"),
               (49.63, 1230, 0, 18, "middle"), (73.49, 1111, 0, 18, "middle"),
               (97.93, 1001, 10, -11, "start")]
    st_256 = (196.37, 687.4)

    # Polylines
    out.append(f'  <polyline points="{" ".join(f"{px(d):.1f},{py(p):.1f}" for d,p,_,_,_ in ll_good)}" fill="none" stroke="{t["cool"]}" stroke-width="2.8"/>')
    out.append(f'  <polyline points="{px(98.05):.1f},{py(989):.1f} {px(ll_bad[0]):.1f},{py(ll_bad[1]):.1f}" fill="none" stroke="{t["hot2"]}" stroke-width="2.4" stroke-dasharray="6 5"/>')
    out.append(f'  <polyline points="{" ".join(f"{px(d):.1f},{py(p):.1f}" for d,p,_,_,_ in st_good)}" fill="none" stroke="{t["ok"]}" stroke-width="2.8"/>')
    out.append(f'  <polyline points="{px(97.93):.1f},{py(1001):.1f} {px(st_256[0]):.1f},{py(st_256[1]):.1f}" fill="none" stroke="{t["hot"]}" stroke-width="2.4" stroke-dasharray="6 5"/>')

    # Dots & labels
    for d, p, dx, dy, anc in ll_good:
        out.append(f'  <circle cx="{px(d):.1f}" cy="{py(p):.1f}" r="4.5" fill="{t["cool"]}"/>')
        out.append(f'  <text x="{px(d)+dx:.1f}" y="{py(p)+dy:.1f}" fill="{t["cool"]}" font-family="ui-monospace,monospace" font-size="11.5" font-weight="600" text-anchor="{anc}">{p}</text>')
    out.append(f'  <circle cx="{px(ll_bad[0]):.1f}" cy="{py(ll_bad[1]):.1f}" r="5" fill="{t["hot2"]}"/>')
    out.append(f'  <text x="{px(ll_bad[0])+10:.1f}" y="{py(ll_bad[1])-8:.1f}" fill="{t["hot2"]}" font-family="ui-monospace,monospace" font-size="11.5" font-weight="600" text-anchor="start">14.2* (160k VRAM wall, cancelled)</text>')

    for d, p, dx, dy, anc in st_good:
        out.append(f'  <circle cx="{px(d):.1f}" cy="{py(p):.1f}" r="4.5" fill="{t["ok"]}"/>')
        out.append(f'  <text x="{px(d)+dx:.1f}" y="{py(p)+dy:.1f}" fill="{t["ok"]}" font-family="ui-monospace,monospace" font-size="11.5" font-weight="600" text-anchor="{anc}">{p}</text>')
    out.append(f'  <circle cx="{px(st_256[0]):.1f}" cy="{py(st_256[1]):.1f}" r="5" fill="{t["hot"]}"/>')
    out.append(f'  <text x="{px(st_256[0]):.1f}" y="{py(st_256[1])-14:.1f}" fill="{t["hot"]}" font-family="ui-monospace,monospace" font-size="11.5" font-weight="600" text-anchor="end">687 (256k fp8: decode 7.2)</text>')

    # Legend
    ly = 312
    legs = [
        (x0,       t["cool"], False, "llama.cpp q8_0 KV (ceiling 128k)"),
        (x0 + 290, t["ok"],   False, "Strata 0.1.71 --kv fp8 (ties @98k)"),
        (x0 + 600, t["hot"],  True,  "Strata 256k fp8 (decode collapses)"),
        (x0 + 895, t["hot2"], True,  "llama.cpp 160k (*2% depth)"),
    ]
    for lx, col, dashed, lbl in legs:
        da = ' stroke-dasharray="4 3"' if dashed else ''
        out.append(f'  <line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{col}" stroke-width="2.6"{da}/>')
        out.append(f'  <text x="{lx+24}" y="{ly}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="11">{lbl}</text>')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Prefill speed vs prompt depth across llama.cpp and Strata">
{chr(10).join(out)}
</svg>
'''

for name, fn in (("hero", hero), ("stats", stats), ("comparison", comparison), ("ladder", ladder)):
    for tag, t in THEMES.items():
        p = os.path.join(D, "%s-%s.svg" % (name, tag))
        open(p, "w", encoding="utf-8").write(fn(t, tag))
        print("%-22s %6d bytes" % (os.path.basename(p), os.path.getsize(p)))
