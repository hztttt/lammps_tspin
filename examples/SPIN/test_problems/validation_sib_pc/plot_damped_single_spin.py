#!/usr/bin/env python3

import csv
import math
import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TRAJ = HERE / "toy_llg_trajectory"
CSV_PATH = HERE / "damped_1000spin_long.csv"
SVG_PATH = HERE / "damped_1000spin_long.svg"
PNG_PATH = HERE / "damped_1000spin_long.png"
FIRST100_SVG_PATH = HERE / "damped_1000spin_first100.svg"
FIRST100_PNG_PATH = HERE / "damped_1000spin_first100.png"


def build_and_run():
    subprocess.run(
        [
            "c++",
            "-std=c++11",
            "-O2",
            f"-I{ROOT / 'src'}",
            str(HERE / "toy_llg_trajectory.cpp"),
            str(ROOT / "src" / "spin_llg_integrator.cpp"),
            "-o",
            str(TRAJ),
        ],
        check=True,
    )
    data = subprocess.check_output([str(TRAJ)], text=True)
    CSV_PATH.write_text(data)


def read_rows():
    with CSV_PATH.open() as fh:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def polyline(rows, xkey, ykey, xmap, ymap):
    return " ".join(f"{xmap(r[xkey]):.2f},{ymap(r[ykey]):.2f}" for r in rows)


def nice_max(value):
    if value <= 0:
        return 1.0
    exp = math.floor(math.log10(value))
    base = value / (10**exp)
    if base <= 2:
        nice = 2
    elif base <= 5:
        nice = 5
    else:
        nice = 10
    return nice * (10**exp)


def make_svg(rows, svg_path, title, subtitle, xkey="t", xlabel="time"):
    width, height = 1120, 780
    margin_left, margin_right = 76, 28
    top1, plot_h = 64, 250
    top2 = 420
    plot_w = width - margin_left - margin_right
    xmin = min(r[xkey] for r in rows)
    xmax = max(r[xkey] for r in rows)
    errmax = nice_max(max(max(r["sib_err"], r["pc_err"]) for r in rows))

    colors = {
        "exact": "#111827",
        "sib": "#2563eb",
        "pc": "#dc2626",
        "sx": "#111827",
        "sy": "#047857",
        "sz": "#7c3aed",
        "grid": "#e5e7eb",
        "axis": "#374151",
    }

    def xmap(x):
        if xmax == xmin:
            return margin_left
        return margin_left + plot_w * (x - xmin) / (xmax - xmin)

    def yspin(v):
        return top1 + plot_h * (1.05 - v) / 2.1

    def yerr(v):
        return top2 + plot_h * (1.0 - v / errmax)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111827}.small{font-size:13px}.label{font-size:15px}.title{font-size:20px;font-weight:700}.axis{stroke:#374151;stroke-width:1.2}.grid{stroke:#e5e7eb;stroke-width:1}.line{fill:none;stroke-width:2.1;stroke-linejoin:round;stroke-linecap:round}.dash{stroke-dasharray:8 5}.dot{stroke-dasharray:2 5}</style>',
        f'<text x="76" y="32" class="title">{title}</text>',
        f'<text x="76" y="54" class="small">{subtitle}</text>',
    ]

    for top, ymin, ymax, ymap, ylabel in [
        (top1, -1.0, 1.0, yspin, "average spin components"),
        (top2, 0.0, errmax, yerr, "RMS L2 error vs analytic"),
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
            svg.append(f'<text class="small" text-anchor="end" x="{margin_left-10}" y="{y+4:.2f}">{val:.2g}</text>')
        svg.append(f'<rect x="{margin_left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" class="axis"/>')
        svg.append(f'<text class="label" transform="translate(22,{top+plot_h/2:.2f}) rotate(-90)">{ylabel}</text>')
        svg.append(f'<text class="label" x="{margin_left+plot_w/2-24:.2f}" y="{top+plot_h+48}">{xlabel}</text>')

    component_specs = [
        ("exact_x", "Sx exact", colors["sx"], ""),
        ("sib_x", "Sx SIB", colors["sx"], "dash"),
        ("pc_x", "Sx PC", colors["sx"], "dot"),
        ("exact_y", "Sy exact", colors["sy"], ""),
        ("sib_y", "Sy SIB", colors["sy"], "dash"),
        ("pc_y", "Sy PC", colors["sy"], "dot"),
        ("exact_z", "Sz exact", colors["sz"], ""),
        ("sib_z", "Sz SIB", colors["sz"], "dash"),
        ("pc_z", "Sz PC", colors["sz"], "dot"),
    ]
    for key, _label, color, cls in component_specs:
        svg.append(
            f'<polyline class="line {cls}" stroke="{color}" points="{polyline(rows, xkey, key, xmap, yspin)}"/>'
        )

    for key, label, color, cls in [
        ("sib_err", "SIB error", colors["sib"], ""),
        ("pc_err", "PC error", colors["pc"], ""),
    ]:
        svg.append(
            f'<polyline class="line {cls}" stroke="{color}" points="{polyline(rows, xkey, key, xmap, yerr)}"/>'
        )

    legend = [
        (760, 84, colors["sx"], "", "Sx exact"),
        (760, 108, colors["sy"], "", "Sy exact"),
        (760, 132, colors["sz"], "", "Sz exact"),
        (900, 84, colors["axis"], "", "exact"),
        (900, 108, colors["axis"], "dash", "SIB"),
        (900, 132, colors["axis"], "dot", "PC"),
        (900, 444, colors["sib"], "", "SIB error"),
        (900, 468, colors["pc"], "", "PC error"),
    ]
    for x, y, color, cls, label in legend:
        svg.append(f'<line class="line {cls}" x1="{x}" y1="{y}" x2="{x+44}" y2="{y}" stroke="{color}"/>')
        svg.append(f'<text class="small" x="{x+54}" y="{y+4}">{label}</text>')

    svg.append("</svg>\n")
    svg_path.write_text("\n".join(svg))


def make_png_if_possible(svg_path, png_path):
    converter = shutil.which("rsvg-convert")
    if not converter:
        return None
    subprocess.run([converter, str(svg_path), "-o", str(png_path)], check=True)
    return png_path


def main():
    build_and_run()
    rows = read_rows()
    natoms = int(rows[0].get("natoms", 1))
    field_t = rows[0]["field_T"]
    gamma = rows[0]["gamma_rad_per_ps_T"]
    dt_fs = rows[1]["t_fs"] - rows[0]["t_fs"] if len(rows) > 1 else 0.0
    make_svg(
        rows,
        SVG_PATH,
        f"Damped LLG ensemble ({natoms} spins): physical-time analytic vs SIB/PC",
        (
            f"B={field_t:g} T, gamma={gamma:.6g} rad/ps/T, alpha=0.1, "
            f"dt={dt_fs:g} fs, tmax=1000 ps"
        ),
        xlabel="time (ps)",
    )
    first100 = [row for row in rows if row["step"] <= 100]
    make_svg(
        first100,
        FIRST100_SVG_PATH,
        f"First 100 steps, damped LLG ensemble ({natoms} spins)",
        (
            f"B={field_t:g} T, gamma={gamma:.6g} rad/ps/T, alpha=0.1, "
            f"dt={dt_fs:g} fs; first 100 steps = 2 ps"
        ),
        xkey="step",
        xlabel="step",
    )
    png_path = make_png_if_possible(SVG_PATH, PNG_PATH)
    first100_png_path = make_png_if_possible(FIRST100_SVG_PATH, FIRST100_PNG_PATH)
    print(SVG_PATH)
    if png_path:
        print(png_path)
    print(FIRST100_SVG_PATH)
    if first100_png_path:
        print(first100_png_path)
    print(CSV_PATH)


if __name__ == "__main__":
    main()
