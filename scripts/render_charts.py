#!/usr/bin/env python3
"""Render the README and BENCHMARKS charts as SVG, light and dark.

  scripts/render_charts.py        # writes docs/img/*.svg

The numbers are the medians published in docs/BENCHMARKS.md.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
FONT = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif'
W = 860

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  border="#d9d9d9", new="#257de0", opt="#f47230", base="#9a9a9a"),
    "dark": dict(surface="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 border="#3a3a3a", new="#338ced", opt="#e76624", base="#7a7a7a"),
}

NAMES = {"new": "v1.3.0 (2x Spark TP=2)", "opt": "v1.2.0 (2x Spark TP=2)", "base": "Previous build (1x p6)"}

TILES = [
    ("Code, one stream (2x TP=2)", "119 tok/s", "113 on v1.2 · 75 on p6"),
    ("Code, 32 streams combined", "565 tok/s", "479 on v1.2 · 265 on p6"),
    ("Cold prefill, 131K prompt", "4,485 tok/s", "29.2 s · 4,543 plain"),
    ("tool-eval-bench hardmode", "91 / 100", "bar 88 · 71+ GB free/node"),
]

DECODE_C1 = [("Code", 74.7, 112.9, 119.0), ("Math", 81.6, 122.5, 127.4), ("Prose", 60.1, 81.4, 93.9)]

PREFILL = [("2K tokens", 4206.4, 4621.6, 4621.2), ("8K tokens", 4021.2, 4597.9, 4719.6),
           ("32K tokens", 3898.7, 4580.5, 4639.6), ("131K tokens", 3481.2, 4378.3, 4484.8)]

CONC = [1, 4, 8, 16, 32]
CODE_AGG = {"base": [74.0, 188.5, 268.4, 365.5, 265.2],
            "opt": [111.8, 267.8, 356.5, 446.0, 479.0],
            "new": [117.6, 291.1, 406.7, 533.7, 564.7]}


def text(x, y, s, fill, size=12, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{s}</text>')


def num(v):
    return f"{v:,.0f}" if v >= 1000 else f"{v:.1f}"


def legend(t, x, y, keys):
    out = []
    for k in keys:
        out.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{t[k]}"/>')
        out.append(text(x + 16, y, NAMES[k], t["ink2"]))
        x += 16 + 7 * len(NAMES[k]) + 20
    return out


def bar(x, y, w, h, fill):
    r = min(4, w)
    return (f'<path d="M{x},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{fill}"/>')


def hbars3(t, y0, title, subtitle, rows, xmax, ticks):
    left, right, band, thick = 110, W - 70, 66, 15
    out = [text(0, y0 + 16, title, t["ink"], 15, weight=600),
           text(0, y0 + 36, subtitle, t["ink2"])]
    out += legend(t, 0, y0 + 62, ["new", "opt", "base"])
    top = y0 + 80
    sx = lambda v: left + (right - left) * v / xmax
    bottom = top + band * len(rows)
    for v in ticks:
        out.append(f'<line x1="{sx(v):.1f}" y1="{top}" x2="{sx(v):.1f}" y2="{bottom}" stroke="{t["grid"]}"/>')
        out.append(text(sx(v), bottom + 16, f"{v:,}", t["ink2"], 11, "middle"))
    for i, (name, base, opt, new) in enumerate(rows):
        y = top + i * band + (band - 3 * thick - 4) / 2
        out.append(text(left - 12, y + 1.5 * thick + 5, name, t["ink"], 13, "end"))
        for j, (k, v) in enumerate((("new", new), ("opt", opt), ("base", base))):
            by = y + j * (thick + 2)
            out.append(bar(left, by, sx(v) - left, thick, t[k]))
            out.append(text(sx(v) + 6, by + 11.5, num(v), t["ink"] if k == "new" else t["ink2"], 12,
                            weight=600 if k == "new" else 400))
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="{t["axis"]}"/>')
    return out, bottom + 28


def tiles(t):
    gap, n = 12, len(TILES)
    w = (W - gap * (n - 1)) / n
    out = []
    for i, (label, value, note) in enumerate(TILES):
        x = i * (w + gap)
        out.append(f'<rect x="{x + .5:.1f}" y="0.5" width="{w - 1:.1f}" height="103" rx="8" fill="none" stroke="{t["border"]}"/>')
        out.append(text(x + 14, 26, label, t["ink2"], 11.5))
        out.append(text(x + 14, 62, value, t["ink"], 27, weight=600))
        out.append(text(x + 14, 86, note, t["ink2"], 11.5))
    return out, 104


def lines(t, y0, title, subtitle):
    left, right, top, h = 48, W - 220, y0 + 84, 250
    ymax, bottom = 620, y0 + 84 + 250
    xs = {1: 0, 4: 2, 8: 3, 16: 4, 32: 5}
    sx = lambda c: left + (right - left) * xs[c] / 5
    sy = lambda v: bottom - h * v / ymax
    out = [text(0, y0 + 16, title, t["ink"], 15, weight=600),
           text(0, y0 + 36, subtitle, t["ink2"])]
    out += legend(t, 0, y0 + 62, ["new", "opt", "base"])
    for v in range(0, 601, 100):
        out.append(f'<line x1="{left}" y1="{sy(v):.1f}" x2="{right}" y2="{sy(v):.1f}" stroke="{t["axis"] if v == 0 else t["grid"]}"/>')
        out.append(text(left - 8, sy(v) + 4, str(v), t["ink2"], 11, "end"))
    for c in CONC:
        out.append(text(sx(c), bottom + 18, str(c), t["ink2"], 11, "middle"))
    out.append(text((left + right) / 2, bottom + 38, "Concurrent requests (log scale)", t["ink2"], 11, "middle"))
    for k in ("base", "opt", "new"):
        pts = [(sx(c), sy(v)) for c, v in zip(CONC, CODE_AGG[k])]
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{t[k]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{t[k]}" stroke="{t["surface"]}" stroke-width="2"/>')
        x, y = pts[-1]
        dy = {"new": 4, "opt": 4, "base": 4}[k]
        out.append(text(x + 12, y + dy, f"{CODE_AGG[k][-1]:.0f}  {NAMES[k]}", t["ink"] if k == "new" else t["ink2"], 12,
                        weight=600 if k == "new" else 400))
    return out, bottom + 52


def svg(body, height, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height:.0f}" width="{W}" '
            f'height="{height:.0f}" font-family=\'{FONT}\' role="img" aria-label="{label}">\n'
            + "\n".join(body) + "\n</svg>\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        body, y = tiles(t)
        chart, end = hbars3(t, y + 28, "Single-stream decode speed, tokens per second",
                            "Median of 3 runs, greedy decoding, thinking off. Longer bars are faster.",
                            DECODE_C1, 140, [0, 20, 40, 60, 80, 100, 120, 140])
        (OUT / f"hero-{mode}.svg").write_text(svg(body + chart, end, "Headline results for v1.3.0 on 2x DGX Spark TP=2 vs v1.2.0 and 1x"))

        chart, end = lines(t, 0, "Combined output across concurrent requests, tokens per second",
                           "Code workload, median of 3 runs, greedy decoding, 512 output tokens per request.")
        (OUT / f"concurrency-{mode}.svg").write_text(svg(chart, end, "Aggregate decode throughput by concurrency"))

        chart, end = hbars3(t, 0, "Cold prefill speed by prompt size, tokens per second",
                            "Median of 3 runs, prompt cache off, one request at a time.",
                            PREFILL, 5200, [0, 1000, 2000, 3000, 4000, 5000])
        (OUT / f"prefill-{mode}.svg").write_text(svg(chart, end, "Cold prefill throughput by prompt size"))
    print(*sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
