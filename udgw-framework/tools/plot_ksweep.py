"""Plot pre-registered k-sweep curves (F1 and clDice vs module k) as clean SVGs."""
from __future__ import annotations

import json
from pathlib import Path


def make_svg(target: str, title: str, rows: list[dict], k_phys: float, out: Path) -> None:
    rows = sorted(rows, key=lambda r: r["k"])
    W, H = 980, 470
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:12px;fill:#222}.ax{stroke:#333;stroke-width:1}.grid{stroke:#e6e6e6;stroke-width:1}</style>',
        f'<text x="{W/2}" y="24" text-anchor="middle" font-size="15" font-weight="bold">{title}: test-time module k sweep on native target images (same M1 weights, no input resize)</text>',
    ]
    panels = [("F1 score", "f1_t05", "f1_mspec", "ms"), ("clDice (topology)", "cl_dice_t05", "cl_dice_mspec", "cl")]
    kmin, kmax = 0.25, 3.2
    for pi, (ptitle, k1, km, _) in enumerate(panels):
        x0, y0, pw, ph = 70 + pi * 470, 62, 385, 280
        v05 = [r[k1] for r in rows]
        vms = [r[km] for r in rows]
        ymin = min(v05 + vms) - 0.006
        ymax = max(v05 + vms) + 0.006

        def X(k):
            return x0 + (k - kmin) / (kmax - kmin) * pw

        def Y(v):
            return y0 + ph - (v - ymin) / (ymax - ymin) * ph

        # training k range shading [0.3, 1.6]
        sx1, sx2 = max(kmin, 0.3), min(kmax, 1.6)
        parts.append(f'<rect x="{X(sx1):.1f}" y="{y0}" width="{X(sx2)-X(sx1):.1f}" height="{ph}" fill="#f2f5f8"/>')
        parts.append(f'<text x="{(X(sx1)+X(sx2))/2:.1f}" y="{y0+ph-8}" text-anchor="middle" font-size="10" fill="#667">training k∈[0.3,1.6]</text>')

        parts.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" font-size="14" font-weight="bold">{ptitle}</text>')
        for gv in [ymin + i * (ymax - ymin) / 4 for i in range(5)]:
            y = Y(gv)
            parts.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}"/>')
            parts.append(f'<text x="{x0-6}" y="{y+4:.1f}" text-anchor="end">{gv:.3f}</text>')
        for kv in (0.4, 1.0, 1.6, 2.2, 2.8):
            x = X(kv)
            parts.append(f'<text x="{x:.1f}" y="{y0+ph+18}" text-anchor="middle">{kv:.1f}</text>')
        parts.append(f'<line class="ax" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}"/>')
        parts.append(f'<line class="ax" x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}"/>')
        parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+36}" text-anchor="middle">module conditioning k (input k = ppd_target / ppd_DRIVE)</text>')

        pts_ms = " ".join(f"{X(r['k']):.1f},{Y(r[km]):.1f}" for r in rows)
        pts_05 = " ".join(f"{X(r['k']):.1f},{Y(r[k1]):.1f}" for r in rows)
        parts.append(f'<polyline points="{pts_ms}" fill="none" stroke="#d9822b" stroke-width="2.2" stroke-dasharray="5,4"/>')
        parts.append(f'<polyline points="{pts_05}" fill="none" stroke="#1f6fb2" stroke-width="2.4"/>')

        # k_phys vertical line and markers
        xp = X(k_phys)
        parts.append(f'<line x1="{xp:.1f}" y1="{y0}" x2="{xp:.1f}" y2="{y0+ph}" stroke="#c0392b" stroke-width="1.8" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{xp-4:.1f}" y="{y0+16}" text-anchor="end" fill="#c0392b" font-size="11">k_phys={k_phys:.3f}</text>')
        for r in rows:
            if r["is_k_phys"]:
                for key, col in ((km, "#d9822b"), (k1, "#1f6fb2")):
                    parts.append(f'<circle cx="{X(r["k"]):.1f}" cy="{Y(r[key]):.1f}" r="5.5" fill="{col}" stroke="#c0392b" stroke-width="2"/>')

        ly = y0 + ph + 56
        parts.append(f'<line x1="{x0}" y1="{ly-4}" x2="{x0+24}" y2="{ly-4}" stroke="#1f6fb2" stroke-width="2.2"/>')
        parts.append(f'<text x="{x0+30}" y="{ly}">t = 0.5</text>')
        parts.append(f'<line x1="{x0+90}" y1="{ly-4}" x2="{x0+114}" y2="{ly-4}" stroke="#d9822b" stroke-width="2.2" stroke-dasharray="5,4"/>')
        parts.append(f'<text x="{x0+120}" y="{ly}">matched sp = 0.9728</text>')
    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")


def main():
    s = json.loads(Path("runs/m1_ksweep/summary.json").read_text(encoding="utf-8"))
    for t, name in (("STARE", "STARE"), ("CHASEDB1", "CHASEDB1")):
        kp = next(r["k"] for r in s[t] if r["is_k_phys"])
        make_svg(t, name, s[t], kp, Path(f"runs/m1_ksweep/{name}_k_sweep.svg"))


if __name__ == "__main__":
    main()
