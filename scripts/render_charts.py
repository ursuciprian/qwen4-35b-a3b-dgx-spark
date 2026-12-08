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

NAMES = {"new": "v1.1.0", "base": "Previous build", "opt": "v1.1.0 with opt-in drafter"}

TILES = [
    ("Code, one stream", "98 tok/s", "75 on the previous build"),
    ("Code, 16 streams combined", "443 tok/s", "401 at 32 (was 375 in v1.0)"),
    ("Cold prefill, 131K-token prompt", "4,044 tok/s", "32 s · 4,144 without drafts"),
    ("tool-eval-bench hardmode", "90 / 100", "pass bar 88 · 31 s boot"),
]

DECODE_C1 = [("Code", 74.7, 97.9), ("Math", 81.6, 103.0), ("Prose", 60.1, 74.0)]

PREFILL = [("2K tokens", 4206.4, 4417.1), ("8K tokens", 4021.2, 4308.4),
           ("32K tokens", 3898.7, 4267.6), ("131K tokens", 3481.2, 4043.7)]

CONC = [1, 4, 8, 16, 32]
CODE_AGG = {"base": [74.0, 188.5, 268.4, 365.5, 265.2],
            "new": [96.8, 236.3, 333.3, 442.7, 400.7],
            "opt": [135.4, 275.0, 277.5, 312.7, 403.9]}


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
        x += 16 + 7 * len(NAMES[k]) + 24
    return out


def bar(x, y, w, h, fill):
    r = min(4, w)
    return (f'<path d="M{x},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r} '
            f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{fill}"/>')


def hbars(t, y0, title, subtitle, rows, xmax, ticks):
    left, right, band, thick = 110, W - 70, 50, 16
    out = [text(0, y0 + 16, title, t["ink"], 15, weight=600),
           text(0, y0 + 36, subtitle, t["ink2"])]
    out += legend(t, 0, y0 + 62, ["new", "base"])
    top = y0 + 80
    sx = lambda v: left + (right - left) * v / xmax
    bottom = top + band * len(rows)
    for v in ticks:
        out.append(f'<line x1="{sx(v):.1f}" y1="{top}" x2="{sx(v):.1f}" y2="{bottom}" stroke="{t["grid"]}"/>')
        out.append(text(sx(v), bottom + 16, f"{v:,}", t["ink2"], 11, "middle"))
    for i, (name, base, new) in enumerate(rows):
        y = top + i * band + (band - 2 * thick - 2) / 2
        out.append(text(left - 12, y + thick + 5, name, t["ink"], 13, "end"))
        for j, (k, v) in enumerate((("new", new), ("base", base))):
            by = y + j * (thick + 2)
            out.append(bar(left, by, sx(v) - left, thick, t[k]))
            out.append(text(sx(v) + 6, by + 12, num(v), t["ink"] if k == "new" else t["ink2"], 12,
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
        out.append(text(x + 16, 26, label, t["ink2"]))
        out.append(text(x + 16, 62, value, t["ink"], 28, weight=600))
        out.append(text(x + 16, 86, note, t["ink2"]))
    return out, 104


def lines(t, y0, title, subtitle):
    left, right, top, h = 48, W - 215, y0 + 84, 240
    ymax, bottom = 500, y0 + 84 + 240
    xs = {1: 0, 4: 2, 8: 3, 16: 4, 32: 5}
    sx = lambda c: left + (right - left) * xs[c] / 5
    sy = lambda v: bottom - h * v / ymax
    out = [text(0, y0 + 16, title, t["ink"], 15, weight=600),
           text(0, y0 + 36, subtitle, t["ink2"])]
    out += legend(t, 0, y0 + 62, ["new", "opt", "base"])
    for v in range(0, ymax + 1, 100):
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
        dy = {"opt": -6, "new": 12, "base": 4}[k]
        out.append(text(x + 12, y + dy, f"{CODE_AGG[k][-1]:.0f}  {NAMES[k]}", t["ink"] if k == "new" else t["ink2"], 12,
                        weight=600 if k == "new" else 400))
    x, y = sx(16), sy(CODE_AGG["new"][3])
    out.append(text(x, y - 12, f"{CODE_AGG['new'][3]:.0f}", t["ink"], 12, "middle", 600))
    return out, bottom + 52


def svg(body, height, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height:.0f}" width="{W}" '
            f'height="{height:.0f}" font-family=\'{FONT}\' role="img" aria-label="{label}">\n'
            + "\n".join(body) + "\n</svg>\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        body, y = tiles(t)
        chart, end = hbars(t, y + 28, "Single-stream decode speed, tokens per second",
                           "Median of 3 runs, greedy decoding, thinking off. Longer bars are faster.",
                           DECODE_C1, 120, [0, 20, 40, 60, 80, 100, 120])
        (OUT / f"hero-{mode}.svg").write_text(svg(body + chart, end, "Headline results for v1.1.0 on one DGX Spark"))

        chart, end = lines(t, 0, "Combined output across concurrent requests, tokens per second",
                           "Code workload, median of 3 runs, greedy decoding, 512 output tokens per request.")
        (OUT / f"concurrency-{mode}.svg").write_text(svg(chart, end, "Aggregate decode throughput by concurrency"))

        chart, end = hbars(t, 0, "Cold prefill speed by prompt size, tokens per second",
                           "Median of 3 runs, prompt cache off, one request at a time.",
                           PREFILL, 5000, [0, 1000, 2000, 3000, 4000, 5000])
        (OUT / f"prefill-{mode}.svg").write_text(svg(chart, end, "Cold prefill throughput by prompt size"))
    print(*sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
