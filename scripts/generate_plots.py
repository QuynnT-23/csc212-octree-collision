#!/usr/bin/env python3
"""Generate clean publication-grade SVG benchmark plots from benchmarks/results.csv."""

import csv
import math
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "benchmarks", "results.csv")
OUT_DIR = os.path.join(ROOT, "benchmarks", "plots")

METHODS = [
    ("Octree(16,d7)", "#0ea5e9", "circle", "Octree (cap=16, d=7)"),
    ("Grid(R=32)", "#f59e0b", "square", "Uniform Grid (R=32)"),
    ("Grid(R=64)", "#10b981", "diamond", "Uniform Grid (R=64)"),
    ("BruteForce", "#ef4444", "triangle", "Brute Force O(N^2)"),
]


def load_rows(path):
    data = defaultdict(lambda: defaultdict(dict))
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scen = row["scenario"]
            method = row["method"]
            n = int(row["n"])
            data[scen][method][n] = {
                "rebuild_ms": float(row["rebuild_ms"]),
                "query_ms": float(row["query_ms"]),
                "total_ms": float(row["total_ms"]),
                "memory_kb": float(row["memory_bytes"]) / 1024.0,
                "units": int(row["structure_units"]),
                "checks": int(row["candidate_checks"]),
                "pairs": int(row["pairs"]),
            }
    return data


def esc(s):
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def marker_svg(kind, x, y, color):
    if kind == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{color}" stroke="#0f172a" stroke-width="1.2"/>'
    if kind == "square":
        return f'<rect x="{x-3.8:.1f}" y="{y-3.8:.1f}" width="7.6" height="7.6" fill="{color}" stroke="#0f172a" stroke-width="1.2"/>'
    if kind == "diamond":
        pts = f"{x:.1f},{y-4.8:.1f} {x+4.8:.1f},{y:.1f} {x:.1f},{y+4.8:.1f} {x-4.8:.1f},{y:.1f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#0f172a" stroke-width="1.2"/>'
    pts = f"{x:.1f},{y-4.6:.1f} {x+4.4:.1f},{y+3.8:.1f} {x-4.4:.1f},{y+3.8:.1f}"
    return f'<polygon points="{pts}" fill="{color}" stroke="#0f172a" stroke-width="1.2"/>'


def nice_ticks(max_val, count=5):
    if max_val <= 0:
        return [0.0, 1.0]
    raw_step = (max_val * 1.08) / count
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    ticks = [0.0]
    v = 0.0
    while v < max_val * 1.04:
        v = round(v + step, 6)
        ticks.append(v)
    return ticks


def render_two_panel_line(data, metric, y_label, title, out_name, show_budget=False):
    W, H = 860, 420
    panels = [("Uniform", 68, 420), ("Clustered", 482, 834)]
    top, bottom = 78, 336
    ns = [500, 1000, 2500, 5000, 10000]
    x_min, x_max = 0, 11800

    all_vals = []
    for scen, _, _ in panels:
        for m, _, _, _ in METHODS:
            for n in ns:
                if n in data[scen][m]:
                    all_vals.append(data[scen][m][n][metric])
    y_ticks = nice_ticks(max(all_vals) if all_vals else 1.0, 5)
    y_max = y_ticks[-1]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0b1120"/>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;}</style>',
        f'<text x="{W/2:.0f}" y="30" text-anchor="middle" fill="#f8fafc" font-size="17" font-weight="700">{esc(title)}</text>',
    ]

    for scen, x0, x1 in panels:
        def sx(n):
            return x0 + (n - x_min) / (x_max - x_min) * (x1 - x0)

        def sy(v):
            return bottom - (v / y_max) * (bottom - top)

        out.append(f'<rect x="{x0}" y="{top}" width="{x1-x0}" height="{bottom-top}" fill="#111a2e" stroke="#334155" stroke-width="1"/>')
        out.append(f'<text x="{(x0+x1)/2:.0f}" y="{top-14}" text-anchor="middle" fill="#bae6fd" font-size="13.5" font-weight="600">{scen} Distribution</text>')

        for tv in y_ticks:
            yy = sy(tv)
            out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
            lbl = f"{tv:.1f}" if y_max < 10 else f"{tv:.0f}"
            out.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{lbl}</text>')

        for n in [0, 2500, 5000, 7500, 10000]:
            xx = sx(n)
            out.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{bottom}" stroke="#1e293b" stroke-width="1"/>')
            out.append(f'<text x="{xx:.1f}" y="{bottom+17}" text-anchor="middle" fill="#94a3b8" font-size="11">{n:,}</text>')

        if show_budget and 16.67 <= y_max:
            by = sy(16.67)
            out.append(f'<line x1="{x0}" y1="{by:.1f}" x2="{x1}" y2="{by:.1f}" stroke="#fbbf24" stroke-width="1.3" stroke-dasharray="5,4"/>')
            out.append(f'<text x="{x1-6}" y="{by-5:.1f}" text-anchor="end" fill="#fde68a" font-size="10.5">60 FPS Budget (16.67 ms)</text>')

        for m, color, kind, _ in METHODS:
            pts = []
            for n in ns:
                if n in data[scen][m]:
                    pts.append((sx(n), sy(data[scen][m][n][metric]), n, data[scen][m][n][metric]))
            if len(pts) >= 2:
                poly = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
                out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly}"/>')
            for px, py, n, val in pts:
                out.append(marker_svg(kind, px, py, color))
                if n == 10000 or (m == "BruteForce" and n == 5000):
                    dx = 7
                    anch = "start"
                    dy = 3.5
                    if scen == "Uniform" and n == 10000:
                        if m == "Octree(16,d7)":
                            dy = -21 if metric == "query_ms" else 2
                        elif m == "Grid(R=32)":
                            dy = -10
                        elif m == "Grid(R=64)":
                            dy = 2
                    elif scen == "Clustered" and n == 10000 and metric == "total_ms":
                        if m == "Octree(16,d7)":
                            dy = -3
                        elif m == "Grid(R=64)":
                            dy = 8
                    out.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anch}" fill="{color}" font-size="10" font-weight="600">{val:.2f} ms</text>')

        out.append(f'<text x="{(x0+x1)/2:.0f}" y="{bottom+36}" text-anchor="middle" fill="#cbd5e1" font-size="11.5">Object Count (N)</text>')

    out.append(f'<text x="18" y="{(top+bottom)/2:.0f}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" transform="rotate(-90 18 {(top+bottom)/2:.0f})">{esc(y_label)}</text>')

    lx = 105
    ly = H - 20
    for m, color, kind, label in METHODS:
        out.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{color}" stroke-width="2.6"/>')
        out.append(marker_svg(kind, lx + 9, ly - 4, color))
        out.append(f'<text x="{lx+24}" y="{ly}" fill="#e2e8f0" font-size="11.5">{esc(label)}</text>')
        lx += 168

    out.append("</svg>")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, out_name), "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def render_memory_chart(data):
    W, H = 860, 420
    panels = [("Uniform", 78, 424), ("Clustered", 488, 834)]
    top, bottom = 78, 336
    ns = [500, 1000, 2500, 5000, 10000]
    x_min, x_max = 0, 11800
    log_min, log_max = math.log10(8.0), math.log10(11000.0)
    mem_methods = [m for m in METHODS if m[0] != "BruteForce"]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0b1120"/>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;}</style>',
        f'<text x="{W/2:.0f}" y="30" text-anchor="middle" fill="#f8fafc" font-size="17" font-weight="700">Spatial Index Memory Footprint vs. Object Count (Log Scale)</text>',
    ]

    for scen, x0, x1 in panels:
        def sx(n):
            return x0 + (n - x_min) / (x_max - x_min) * (x1 - x0)

        def sy(kb):
            lv = (math.log10(max(kb, 8.0)) - log_min) / (log_max - log_min)
            return bottom - lv * (bottom - top)

        out.append(f'<rect x="{x0}" y="{top}" width="{x1-x0}" height="{bottom-top}" fill="#111a2e" stroke="#334155" stroke-width="1"/>')
        out.append(f'<text x="{(x0+x1)/2:.0f}" y="{top-14}" text-anchor="middle" fill="#bae6fd" font-size="13.5" font-weight="600">{scen} Distribution</text>')

        for tv, tlbl in [(10, "10 KB"), (50, "50 KB"), (100, "100 KB"), (500, "500 KB"), (1000, "1 MB"), (5000, "5 MB")]:
            yy = sy(tv)
            out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
            out.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{tlbl}</text>')

        for n in [0, 2500, 5000, 7500, 10000]:
            xx = sx(n)
            out.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{bottom}" stroke="#1e293b" stroke-width="1"/>')
            out.append(f'<text x="{xx:.1f}" y="{bottom+17}" text-anchor="middle" fill="#94a3b8" font-size="11">{n:,}</text>')

        for m, color, kind, _ in mem_methods:
            pts = [(sx(n), sy(data[scen][m][n]["memory_kb"]), n, data[scen][m][n]["memory_kb"]) for n in ns]
            poly = " ".join(f"{px:.1f},{py:.1f}" for px, py, _, _ in pts)
            out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{poly}"/>')
            for px, py, n, kb in pts:
                out.append(marker_svg(kind, px, py, color))
                if n in (500, 10000):
                    lbl = f"{kb/1024:.1f} MB" if kb >= 1024 else f"{kb:.0f} KB"
                    dx = 7
                    anch = "start"
                    dy = 15 if (m == "Octree(16,d7)" and n == 500) else (-9 if n == 500 else 3.5)
                    out.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anch}" fill="{color}" font-size="10" font-weight="600">{lbl}</text>')

        out.append(f'<text x="{(x0+x1)/2:.0f}" y="{bottom+36}" text-anchor="middle" fill="#cbd5e1" font-size="11.5">Object Count (N)</text>')

    out.append(f'<text x="18" y="{(top+bottom)/2:.0f}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" transform="rotate(-90 18 {(top+bottom)/2:.0f})">Memory Consumption</text>')

    lx = 180
    ly = H - 20
    for m, color, kind, label in mem_methods:
        out.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{color}" stroke-width="2.6"/>')
        out.append(marker_svg(kind, lx + 9, ly - 4, color))
        out.append(f'<text x="{lx+24}" y="{ly}" fill="#e2e8f0" font-size="11.5">{esc(label)}</text>')
        lx += 185

    out.append("</svg>")
    with open(os.path.join(OUT_DIR, "memory_vs_n.svg"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def render_clustered_10k_breakdown(data):
    W, H = 860, 390
    x0, x1, top, bottom = 84, 484, 74, 312
    mx0, mx1 = 556, 834
    methods = [("Octree(16,d7)", "Octree\n(16, d=7)"), ("Grid(R=32)", "Uniform Grid\n(R=32)"), ("Grid(R=64)", "Uniform Grid\n(R=64)")]
    y_max = 8.0

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#0b1120"/>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;}</style>',
        f'<text x="{W/2:.0f}" y="28" text-anchor="middle" fill="#f8fafc" font-size="17" font-weight="700">Clustered Workload Breakdown at N = 10,000 Bodies</text>',
        f'<rect x="{x0}" y="{top}" width="{x1-x0}" height="{bottom-top}" fill="#111a2e" stroke="#334155" stroke-width="1"/>',
        f'<rect x="{mx0}" y="{top}" width="{mx1-mx0}" height="{bottom-top}" fill="#111a2e" stroke="#334155" stroke-width="1"/>',
        f'<text x="{(x0+x1)/2:.0f}" y="{top-14}" text-anchor="middle" fill="#bae6fd" font-size="13.5" font-weight="600">Build vs. Query Time (ms)</text>',
        f'<text x="{(mx0+mx1)/2:.0f}" y="{top-14}" text-anchor="middle" fill="#bae6fd" font-size="13.5" font-weight="600">Memory Usage (MB)</text>',
    ]

    for tv in [0, 2, 4, 6, 8]:
        yy = bottom - (tv / y_max) * (bottom - top)
        out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{tv} ms</text>')

    m_max = 7.0
    for mv in [0, 2, 4, 6]:
        yy = bottom - (mv / m_max) * (bottom - top)
        out.append(f'<line x1="{mx0}" y1="{yy:.1f}" x2="{mx1}" y2="{yy:.1f}" stroke="#1e293b" stroke-width="1"/>')
        out.append(f'<text x="{mx0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11">{mv} MB</text>')

    bar_w = 64
    for idx, (m, m_lbl) in enumerate(methods):
        r = data["Clustered"][m][10000]
        cx = x0 + (idx + 0.5) * (x1 - x0) / 3.0
        bx = cx - bar_w / 2.0
        build_h = (r["rebuild_ms"] / y_max) * (bottom - top)
        query_h = (r["query_ms"] / y_max) * (bottom - top)

        out.append(f'<rect x="{bx:.1f}" y="{bottom-build_h:.1f}" width="{bar_w}" height="{build_h:.1f}" fill="#38bdf8"/>')
        out.append(f'<rect x="{bx:.1f}" y="{bottom-build_h-query_h:.1f}" width="{bar_w}" height="{query_h:.1f}" fill="#f97316"/>')
        out.append(f'<text x="{cx:.1f}" y="{bottom-build_h-query_h-8:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="700">{r["total_ms"]:.2f} ms</text>')
        for li, part in enumerate(m_lbl.split("\n")):
            out.append(f'<text x="{cx:.1f}" y="{bottom+17+li*14}" text-anchor="middle" fill="#cbd5e1" font-size="11">{esc(part)}</text>')

        mcx = mx0 + (idx + 0.5) * (mx1 - mx0) / 3.0
        mbx = mcx - 24
        mb = r["memory_kb"] / 1024.0
        mh = (mb / m_max) * (bottom - top)
        mcol = "#0ea5e9" if idx == 0 else ("#f59e0b" if idx == 1 else "#10b981")
        out.append(f'<rect x="{mbx:.1f}" y="{bottom-mh:.1f}" width="48" height="{mh:.1f}" fill="{mcol}"/>')
        mlbl = f"{r['memory_kb']:.0f} KB" if mb < 1.0 else f"{mb:.2f} MB"
        out.append(f'<text x="{mcx:.1f}" y="{bottom-mh-8:.1f}" text-anchor="middle" fill="{mcol}" font-size="11" font-weight="700">{mlbl}</text>')
        for li, part in enumerate(m_lbl.split("\n")):
            out.append(f'<text x="{mcx:.1f}" y="{bottom+17+li*14}" text-anchor="middle" fill="#cbd5e1" font-size="11">{esc(part)}</text>')

    out.append(f'<rect x="170" y="{H-24}" width="14" height="12" fill="#38bdf8"/>')
    out.append(f'<text x="190" y="{H-14}" fill="#e2e8f0" font-size="11.5">Build / Rebuild (ms)</text>')
    out.append(f'<rect x="335" y="{H-24}" width="14" height="12" fill="#f97316"/>')
    out.append(f'<text x="355" y="{H-14}" fill="#e2e8f0" font-size="11.5">Collision Query (ms)</text>')

    out.append("</svg>")
    with open(os.path.join(OUT_DIR, "clustered_10k_breakdown.svg"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main():
    data = load_rows(CSV_PATH)
    render_two_panel_line(data, "total_ms", "Total Broad-Phase Time (ms/frame)", "Total Broad-Phase Time vs. Object Count", "frame_time_vs_n.svg", show_budget=True)
    render_two_panel_line(data, "query_ms", "Collision Query Time (ms/frame)", "Collision Query Time vs. Object Count", "query_time_vs_n.svg", show_budget=False)
    render_memory_chart(data)
    render_clustered_10k_breakdown(data)
    print("Generated 4 SVG plots in:", OUT_DIR)


if __name__ == "__main__":
    main()
