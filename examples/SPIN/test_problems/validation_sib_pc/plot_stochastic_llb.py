#!/usr/bin/env python3

import csv
import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TRAJ = HERE / "toy_llb_stochastic_stats"
CSV_PATH = HERE / "stochastic_llb_fdt_stats.csv"
SVG_PATH = HERE / "stochastic_llb_fdt_stats.svg"
PNG_PATH = HERE / "stochastic_llb_fdt_stats.png"


def build_and_run():
    subprocess.run(
        [
            "c++",
            "-std=c++11",
            "-O2",
            f"-I{ROOT / 'src'}",
            str(HERE / "toy_llb_stochastic_stats.cpp"),
            str(ROOT / "src" / "spin_llb_integrator.cpp"),
            str(ROOT / "src" / "spin_llg_integrator.cpp"),
            "-o",
            str(TRAJ),
        ],
        check=True,
    )
    CSV_PATH.write_text(subprocess.check_output([str(TRAJ)], text=True))


def read_rows():
    with CSV_PATH.open() as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def polyline(rows, xkey, ykey, xmap, ymap):
    return " ".join(f"{xmap(r[xkey]):.2f},{ymap(r[ykey]):.2f}" for r in rows)


def make_svg(rows):
    width, height = 1120, 860
    margin_left, margin_right = 80, 28
    plot_w = width - margin_left - margin_right
    top1, top2, plot_h = 64, 450, 270
    xmin, xmax = rows[0]["t"], rows[-1]["t"]
    var_max = max(max(r["long_var"], r["long_var_exact"]) for r in rows) * 1.15

    def xmap(x):
        return margin_left + plot_w * (x - xmin) / (xmax - xmin)

    def yvar(v):
        return top1 + plot_h * (1.0 - v / var_max)

    def yz(v):
        return top2 + plot_h * (1.05 - v) / 1.10

    colors = {
        "exact": "#111827",
        "sib": "#2563eb",
        "pc": "#dc2626",
        "var": "#a16207",
        "grid": "#e5e7eb",
        "axis": "#374151",
    }

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111827}.small{font-size:13px}.label{font-size:15px}.title{font-size:20px;font-weight:700}.axis{stroke:#374151;stroke-width:1.2}.grid{stroke:#e5e7eb;stroke-width:1}.line{fill:none;stroke-width:2.1;stroke-linejoin:round;stroke-linecap:round}.dash{stroke-dasharray:8 5}.dot{stroke-dasharray:2 5}</style>',
        '<text x="76" y="32" class="title">Stochastic LLB FDT statistics</text>',
        '<text x="76" y="54" class="small">Longitudinal OU variance and transverse zero-field isotropy; fixed RNG seeds</text>',
    ]

    for top, ymin, ymax, ymap, ylabel in [
        (top1, 0.0, var_max, yvar, "longitudinal variance"),
        (top2, 0.0, 1.0, yz, "transverse statistics"),
    ]:
        for i in range(6):
            x = margin_left + plot_w * i / 5
            tick = xmin + (xmax - xmin) * i / 5
            svg.append(f'<line class="grid" x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+plot_h}"/>')
            svg.append(f'<text class="small" x="{x-10:.2f}" y="{top+plot_h+22}">{tick:.0f}</text>')
        for i in range(5):
            val = ymin + (ymax-ymin) * i / 4
            y = ymap(val)
            svg.append(f'<line class="grid" x1="{margin_left}" y1="{y:.2f}" x2="{margin_left+plot_w}" y2="{y:.2f}"/>')
            svg.append(f'<text class="small" text-anchor="end" x="{margin_left-10}" y="{y+4:.2f}">{val:.3g}</text>')
        svg.append(f'<rect x="{margin_left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" class="axis"/>')
        svg.append(f'<text class="label" transform="translate(22,{top+plot_h/2:.2f}) rotate(-90)">{ylabel}</text>')
        svg.append(f'<text class="label" x="{margin_left+plot_w/2-24:.2f}" y="{top+plot_h+48}">time (ps)</text>')

    svg.append(f'<polyline class="line" stroke="{colors["var"]}" points="{polyline(rows,"t","long_var",xmap,yvar)}"/>')
    svg.append(f'<polyline class="line dash" stroke="{colors["exact"]}" points="{polyline(rows,"t","long_var_exact",xmap,yvar)}"/>')
    svg.append(f'<polyline class="line" stroke="{colors["sib"]}" points="{polyline(rows,"t","sib_z2",xmap,yz)}"/>')
    svg.append(f'<polyline class="line" stroke="{colors["pc"]}" points="{polyline(rows,"t","pc_z2",xmap,yz)}"/>')
    ref = " ".join(f"{xmap(r['t']):.2f},{yz(1.0/3.0):.2f}" for r in rows)
    svg.append(f'<polyline class="line dash" stroke="{colors["exact"]}" points="{ref}"/>')
    svg.append(f'<polyline class="line dot" stroke="{colors["sib"]}" points="{polyline(rows,"t","sib_mean_z",xmap,yz)}"/>')
    svg.append(f'<polyline class="line dot" stroke="{colors["pc"]}" points="{polyline(rows,"t","pc_mean_z",xmap,yz)}"/>')

    legend = [
        (820, 92, colors["var"], "", "var(M) sample"),
        (820, 116, colors["exact"], "dash", "OU exact"),
        (820, 478, colors["sib"], "", "SIB &lt;sz^2&gt;"),
        (820, 502, colors["pc"], "", "PC &lt;sz^2&gt;"),
        (820, 526, colors["exact"], "dash", "uniform 1/3"),
        (820, 550, colors["sib"], "dot", "SIB &lt;sz&gt;"),
        (820, 574, colors["pc"], "dot", "PC &lt;sz&gt;"),
    ]
    for x, y, color, cls, label in legend:
        svg.append(f'<line class="line {cls}" x1="{x}" y1="{y}" x2="{x+44}" y2="{y}" stroke="{color}"/>')
        svg.append(f'<text class="small" x="{x+54}" y="{y+4}">{label}</text>')

    svg.append("</svg>\n")
    SVG_PATH.write_text("\n".join(svg))


def make_png_if_possible():
    converter = shutil.which("rsvg-convert")
    if not converter:
        return None
    subprocess.run([converter, str(SVG_PATH), "-o", str(PNG_PATH)], check=True)
    return PNG_PATH


def main():
    build_and_run()
    rows = read_rows()
    make_svg(rows)
    print(SVG_PATH)
    png_path = make_png_if_possible()
    if png_path:
        print(png_path)
    print(CSV_PATH)


if __name__ == "__main__":
    main()
