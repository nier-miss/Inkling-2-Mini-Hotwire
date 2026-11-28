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
    <text x="66" y="10" fill="{t['muted']}" font-family="ui-monospace,monospace" font-size="11"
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
        ("4", "quantisations", "9.0 - 11.4 GB"),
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
        font-size="34" font-weight="700">{big}</text>
  <text x="{x+22}" y="106" fill="{t['muted']}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
        font-size="14">{label}</text>
  <text x="{x+22}" y="131" fill="{t['muted']}" font-family="ui-monospace,monospace"
        font-size="12.5">{sub}</text>''')
    body = "\n".join(out)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 176" width="1200" height="176" role="img" aria-label="Key measurements">
  <rect width="1200" height="176" fill="{t['bg']}"/>
{body}
  <text x="24" y="168" fill="{t['muted']}" opacity="0.7" font-family="ui-monospace,monospace" font-size="11">
    measured on the shipped files - see the model card for method and caveats</text>
</svg>
'''


def ladder(t, tag):
    """Prefill vs window, showing the cliff. Data straight from context-ladder.log."""
    pts = [(65536, 1534), (98304, 1311), (131072, 989), (163840, 14.24)]
    W, H = 1200, 300
    x0, y0, x1, y1 = 90, 84, 1130, 234
    maxw, maxp = 180000, 1600
    px = lambda w: x0 + (w / maxw) * (x1 - x0)
    py = lambda p: y1 - (p / maxp) * (y1 - y0)
    grid = []
    for p in (0, 400, 800, 1200, 1600):
        grid.append(f'  <line x1="{x0}" y1="{py(p):.1f}" x2="{x1}" y2="{py(p):.1f}" stroke="{t["border"]}" stroke-width="1" opacity="0.6"/>')
        grid.append(f'  <text x="{x0-14}" y="{py(p)+4:.1f}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="12" text-anchor="end">{p}</text>')
    for w in (65536, 98304, 131072, 163840):
        grid.append(f'  <text x="{px(w):.1f}" y="{y1+24}" fill="{t["muted"]}" font-family="ui-monospace,monospace" font-size="12" text-anchor="middle">{w//1024}k</text>')
    good = " ".join(f"{px(w):.1f},{py(p):.1f}" for w, p in pts[:3])
    dots = []
    for i, (w, p) in enumerate(pts):
        c = t["hot"] if i < 3 else t["hot2"]
        dots.append(f'  <circle cx="{px(w):.1f}" cy="{py(p):.1f}" r="6" fill="{c}"/>')
        label = f"{p:.0f}" if p >= 100 else f"{p:.1f}*"
        dots.append(f'  <text x="{px(w):.1f}" y="{py(p)-14:.1f}" fill="{c}" font-family="ui-monospace,monospace" font-size="13" text-anchor="middle">{label}</text>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Prefill falls off a cliff above a 131072 window">
  <rect width="{W}" height="{H}" fill="{t['bg']}"/>
{"".join(chr(10)+g for g in grid)}
  <polyline points="{good}" fill="none" stroke="{t['hot']}" stroke-width="3"/>
  <polyline points="{px(131072):.1f},{py(989):.1f} {px(163840):.1f},{py(14.24):.1f}" fill="none"
            stroke="{t['hot2']}" stroke-width="3" stroke-dasharray="6 6"/>
{"".join(chr(10)+d for d in dots)}
  <text x="{x0}" y="30" fill="{t['fg']}" font-family="ui-sans-serif,system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif" font-size="15" font-weight="600">Prefill tok/s against window &#183; RTX 5080 16 GB, display attached</text>
  <text x="{px(163840):.1f}" y="{py(14.24)+34:.1f}" fill="{t['hot2']}" font-family="ui-monospace,monospace" font-size="11.5" text-anchor="middle">VRAM wall (*2% depth, cancelled)</text>
</svg>
'''

for name, fn in (("hero", hero), ("stats", stats), ("ladder", ladder)):
    for tag, t in THEMES.items():
        p = os.path.join(D, "%s-%s.svg" % (name, tag))
        open(p, "w", encoding="utf-8").write(fn(t, tag))
        print("%-22s %6d bytes" % (os.path.basename(p), os.path.getsize(p)))
