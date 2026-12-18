"""Regenerate the README interval plot from the published simulation tables."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "shock_recall_tests/results/profit_intervals.csv"
SVG = ROOT / "docs/intervals.svg"
LABELS = {
    "csi1000": "CSI 1000",
    "outside1": "Outside 1",
    "csi300": "CSI 300",
    "csi500": "CSI 500",
    "outside0": "Outside 0",
}


def plot():
    with CSV.open(newline="") as f:
        data = {r["market"]: r for r in csv.DictReader(f)
                if r["cost"] == "net" and r["contrast"] == "v3_minus_base"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="910" height="337" viewBox="0 0 910 337" role="img">',
             '<title>Change in simulated annualized net return, percentage points</title>',
             '<desc>All five paired 95% intervals include zero. Points compare adding ShockRecall with Alpha158 alone.</desc>',
             '<rect width="910" height="337" rx="12" fill="#f6f8fa"/>',
             '<g font-family="Arial, sans-serif" font-size="15" fill="#142e43">',
             '<text x="24" y="34" font-size="20" font-weight="700">Change in annualized net return</text>',
             '<text x="24" y="57" fill="#475b71">Simulated portfolios · ShockRecall + Alpha158 minus Alpha158 · percentage points</text>',
             '<text x="646" y="88" font-weight="bold">Estimate [95% interval]</text>']

    def x(value):
        return 446 + 30 * value

    for tick in range(-10, 7, 2):
        pos = x(tick)
        color = "#50677d" if tick == 0 else "#d7e0e8"
        parts.append(f'<path d="M{pos} 96 V292" stroke="{color}"/>')
        parts.append(f'<text x="{pos}" y="315" text-anchor="middle" fill="#475b71">{tick}</text>')
    for i, (key, label) in enumerate(LABELS.items()):
        r = data[key]
        value, low, high = [100 * float(r[name]) for name in ("annual", "annual_low", "annual_high")]
        y = 114 + i * 40
        color = "#006c69" if i < 2 else "#355d90"
        parts.extend([
            f'<text x="24" y="{y+5}" font-weight="bold">{label}</text>',
            f'<path d="M{x(low):.2f} {y} H{x(high):.2f}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>',
            f'<circle cx="{x(value):.2f}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>',
            f'<text x="646" y="{y+5}" font-family="monospace">{value:+.2f}  [{low:+.2f}, {high:+.2f}]</text>',
        ])
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if SVG.read_text() != plot():
            raise SystemExit("Run python checks/plot.py to regenerate docs/intervals.svg")
    else:
        SVG.parent.mkdir(exist_ok=True)
        SVG.write_text(plot())
