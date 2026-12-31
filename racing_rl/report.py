"""Generate a portable HTML report without plotting dependencies."""
import json
from pathlib import Path
from html import escape


def chart(rows, key, title, color):
    points = [(float(r["steps"]), float(r[key]))
              for r in rows if r.get(key) is not None]
    if not points:
        return ""
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    if xmin == xmax:
        xmax = xmin + 1
    if ymin == ymax:
        ymin, ymax = ymin - 0.5, ymax + 0.5
    coords = [(65 + 610*(x-xmin)/(xmax-xmin), 195 - 155 *
               (y-ymin)/(ymax-ymin)) for x, y in points]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>' for x, y in coords)
    return f"""<section><h2>{escape(title)}</h2>
    <svg viewBox="0 0 720 235" role="img" aria-label="{escape(title)}">
    <path d="M65 35 V195 H680" fill="none" stroke="#8391a0"/>
    <g fill="#b9c7d3" font-size="12">
    <text x="5" y="44">{ymax:.2f}</text><text x="5" y="198">{ymin:.2f}</text>
    <text x="65" y="216">{xmin:.0f}</text><text x="620" y="216">{xmax:.0f}</text>
    <text x="320" y="231">Environment steps</text></g>
    <polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.5"/>{dots}
    </svg></section>"""


def make_report(input_path, output_path):
    rows = [json.loads(line) for line in Path(input_path).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Metrics log is empty")
    rows.sort(key=lambda r: r["steps"])
    charts = "".join(chart(rows, key, title, color) for key, title, color in (
        ("mean_return", "Mean evaluation return", "#4ed4b5"),
        ("completion_rate", "Lap completion rate", "#ffc362"),
        ("mean_lap_s", "Mean completed lap time (seconds)", "#79afff"),
        ("crash_rate", "Crash rate", "#ff806e")))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <title>Racing RL training report</title><style>
    body{{background:#101923;color:#e4edf4;font:16px system-ui;margin:30px auto;max-width:800px;padding:0 16px}}
    section{{background:#1c2936;border-radius:12px;padding:16px;margin:16px 0}}
    h2{{font-size:18px;margin:0}}svg{{width:100%}}p{{color:#b9c7d3}}</style>
    <h1>Racing RL training report</h1><p>{len(rows)} evaluation checkpoints</p>{charts}</html>"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
