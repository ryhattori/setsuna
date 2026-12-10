"""Draw the SETSUNA README banner (docs/banner.svg) and render it (docs/banner.png).

    python tools/make_banner.py [out_dir]

Same ground, palette and type as the DEPTH banner. The mark: one imaging frame, the calcium sample it yields, and the
spikes SETSUNA places inside it on a sub-frame grid. The right side repeats the idea along a recording: a slow, stepped
trace sampled once per frame, and spikes placed precisely between the frame samples, one frame opened up to show the
sub-frame grid. Drawn at 2x for high-DPI screens; the README points at the PNG so the name renders the same everywhere.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "docs"
SVG, PNG = OUT / "banner.svg", OUT / "banner.png"
SCALE = 2
FONT = "Segoe UI, Inter, system-ui, Helvetica Neue, Arial, sans-serif"
JP = "Yu Gothic UI, Meiryo, Hiragino Sans, Noto Sans CJK JP, sans-serif"

# --- the recording drawn on the right: spike times (s) and a GCaMP-like response -------------------------------------
SPIKES = (0.30, 0.34, 1.12, 1.95, 1.99, 2.04, 3.05)
T0, T1, FPS = 0.0, 3.6, 5.0                    # 3.6 s at 5 Hz: 18 frames
X0, X1, YB = 770.0, 1150.0, 176.0              # plot area on the banner: left, right, trace baseline
AMP, TAU_R, TAU_D = 24.0, 0.03, 0.45
OPEN = 9                                       # the frame shown opened up (index from 0)


def ca(t: float) -> float:
    return sum(AMP * (1 - math.exp(-(t - s) / TAU_R)) * math.exp(-(t - s) / TAU_D) for s in SPIKES if t >= s)


def X(t: float) -> float:
    return X0 + (t - T0) / (T1 - T0) * (X1 - X0)


def recording() -> str:
    g = []
    T = 1 / FPS
    n = int(round((T1 - T0) * FPS))
    # frame bands, alternate faint, and the opened frame lit
    for k in range(n):
        a, b = X(k * T), X((k + 1) * T)
        if k == OPEN:
            g.append(f'<rect x="{a:.1f}" y="96" width="{b - a:.1f}" height="128" rx="3" fill="url(#beam)" fill-opacity="0.16" '
                     f'stroke="#7dc0ff" stroke-opacity="0.55" stroke-width="1"/>')
        elif k % 2 == 0:
            g.append(f'<rect x="{a:.1f}" y="100" width="{b - a:.1f}" height="120" fill="#7dc0ff" fill-opacity="0.035"/>')
    # true calcium (faint, continuous) and the frame-sampled trace (steps + dots)
    pts = " ".join(f"{X(t):.1f},{YB - ca(t):.1f}" for t in [T0 + i * (T1 - T0) / 400 for i in range(401)])
    g.append(f'<polyline points="{pts}" fill="none" stroke="#9aa5b1" stroke-opacity="0.35" stroke-width="1.2"/>')
    step, dots = [], []
    for k in range(n):
        tc = (k + 0.5) * T
        y = YB - ca(tc)
        step.append(f"{X(k * T):.1f},{y:.1f} {X((k + 1) * T):.1f},{y:.1f}")
        dots.append(f'<circle cx="{X(tc):.1f}" cy="{y:.1f}" r="2.6" fill="#d6dde6"/>')
    g.append(f'<polyline points="{" ".join(step)}" fill="none" stroke="#c7d0da" stroke-opacity="0.85" stroke-width="1.6" '
             f'stroke-linejoin="round"/>')
    g += dots
    # SETSUNA's spikes: placed within the frame, with a soft glow
    for s in SPIKES:
        x = X(s)
        g.append(f'<line x1="{x:.1f}" y1="196" x2="{x:.1f}" y2="214" stroke="#4a9eff" stroke-opacity="0.35" stroke-width="5" '
                 f'stroke-linecap="round"/>')
        g.append(f'<line x1="{x:.1f}" y1="196" x2="{x:.1f}" y2="214" stroke="#9fd0ff" stroke-width="2" stroke-linecap="round"/>')
    # sub-frame comb under the opened frame
    a, b = X(OPEN * T), X((OPEN + 1) * T)
    for i in range(33):
        x = a + (b - a) * i / 32
        h = 6 if i % 8 == 0 else 3
        g.append(f'<line x1="{x:.2f}" y1="{224 - h:.1f}" x2="{x:.2f}" y2="224" stroke="#7dc0ff" stroke-opacity="0.6" stroke-width="0.6"/>')
    g.append(f'<text x="{(a + b) / 2:.1f}" y="240" font-family="{FONT}" font-size="10.5" fill="#7dc0ff" text-anchor="middle" '
             f'fill-opacity="0.85">1 frame</text>')
    return "\n    ".join(g)


def mark() -> str:
    """The badge (256 x 256 units): one frame, its sample, and spikes placed inside it on a sub-frame grid."""
    m = []
    m.append('<rect x="8" y="8" width="240" height="240" rx="52" fill="url(#badge)" stroke="#ffffff" stroke-opacity="0.07"/>')
    # the frame: a lit band
    m.append('<rect x="78" y="44" width="100" height="168" rx="10" fill="url(#beam)" fill-opacity="0.18" stroke="#7dc0ff" '
             'stroke-opacity="0.7" stroke-width="2.5"/>')
    # calcium transient through the badge, sampled once in the frame
    SP = (96, 106, 141)                        # spike x positions inside the frame; the transient follows them
    def c(x):
        v = 0.0
        for sx in SP:
            t = (x - sx) / 120
            if t >= 0:
                v += 34 * (1 - math.exp(-t / 0.05)) * math.exp(-t / 0.9)
        return v
    pts = " ".join(f"{x:.1f},{150 - c(x):.1f}" for x in range(36, 222, 3))
    m.append(f'<polyline points="{pts}" fill="none" stroke="#d6dde6" stroke-opacity="0.9" stroke-width="5" '
             'stroke-linecap="round" stroke-linejoin="round"/>')
    m.append(f'<circle cx="128" cy="{150 - c(128):.1f}" r="9" fill="#eef3f8"/>')
    # spikes placed inside the frame
    for x in SP:
        m.append(f'<line x1="{x}" y1="168" x2="{x}" y2="196" stroke="#4a9eff" stroke-opacity="0.45" stroke-width="11" stroke-linecap="round"/>')
        m.append(f'<line x1="{x}" y1="168" x2="{x}" y2="196" stroke="#bfe0ff" stroke-width="5" stroke-linecap="round"/>')
    # sub-frame grid along the bottom of the frame
    for i in range(17):
        x = 82 + 92 * i / 16
        h = 10 if i % 4 == 0 else 5
        m.append(f'<line x1="{x:.1f}" y1="{206 - h}" x2="{x:.1f}" y2="206" stroke="#7dc0ff" stroke-opacity="0.75" stroke-width="1.6"/>')
    return "\n    ".join(m)


def banner() -> str:
    hl = lambda ch: f'<tspan fill="#7dc0ff" font-weight="700">{ch}</tspan>'   # noqa: E731
    line1 = f'{hl("S")}pike {hl("E")}stimation with {hl("T")}emporal {hl("S")}uper-resolution,'
    line2 = f'{hl("U")}niversal across {hl("N")}euron types and {hl("A")}cquisition settings'
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<!-- SETSUNA README banner. Written by tools/make_banner.py: edit that script, not this file. -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 300" width="1200" height="300">
  <defs>
    <linearGradient id="ground" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1d2a3a"/>
      <stop offset="1" stop-color="#0b1118"/>
    </linearGradient>
    <linearGradient id="badge" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1d2a3a"/>
      <stop offset="1" stop-color="#0b1118"/>
    </linearGradient>
    <linearGradient id="beam" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#7dc0ff"/>
      <stop offset="1" stop-color="#3d86ff"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#4a9eff" stop-opacity="0.30"/>
      <stop offset="0.55" stop-color="#4a9eff" stop-opacity="0.08"/>
      <stop offset="1" stop-color="#4a9eff" stop-opacity="0"/>
    </radialGradient>
  </defs>

  <rect width="1200" height="300" rx="20" fill="url(#ground)"/>
  <circle cx="{X(OPEN / FPS + 0.1):.1f}" cy="160" r="170" fill="url(#glow)"/>

  <!-- a recording sampled once per frame, and the spikes placed between the samples; one frame opened up -->
  <g>
    {recording()}
  </g>

  <!-- the mark, on its badge -->
  <g transform="translate(56,74) scale(0.5977)">
    {mark()}
  </g>

  <g font-family="{FONT}">
    <text x="247" y="143" font-size="68" font-weight="700" fill="#eef3f8" letter-spacing="3">SETSUNA</text>
    <text x="584" y="141" font-family="{JP}" font-size="30" fill="#7dc0ff" fill-opacity="0.75">刹那</text>
    <rect x="251" y="162" width="44" height="3" rx="1.5" fill="#4a9eff"/>
    <text x="251" y="194" font-size="18" fill="#9aa5b1">{line1}</text>
    <text x="251" y="220" font-size="18" fill="#9aa5b1">{line2}</text>
  </g>

  <rect x="0.5" y="0.5" width="1199" height="299" rx="19.5" fill="none" stroke="#ffffff" stroke-opacity="0.08"/>
</svg>
'''


def main() -> int:
    from PySide6.QtGui import QGuiApplication, QImage, QPainter    # noqa: PLC0415
    from PySide6.QtSvg import QSvgRenderer                         # noqa: PLC0415
    OUT.mkdir(parents=True, exist_ok=True)
    SVG.write_text(banner(), encoding="utf-8", newline="\n")
    app = QGuiApplication.instance() or QGuiApplication([])        # noqa: F841
    r = QSvgRenderer(str(SVG))
    if not r.isValid():
        print("invalid SVG"); return 1
    s = r.defaultSize()
    img = QImage(s.width() * SCALE, s.height() * SCALE, QImage.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    for h in (QPainter.Antialiasing, QPainter.SmoothPixmapTransform, QPainter.TextAntialiasing):
        p.setRenderHint(h, True)
    r.render(p); p.end()
    img.save(str(PNG), "PNG")
    print(f"wrote {PNG}  {img.width()} x {img.height()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
