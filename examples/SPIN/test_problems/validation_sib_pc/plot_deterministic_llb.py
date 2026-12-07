#!/usr/bin/env python3

import csv
import math
import shutil
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TRAJ = HERE / "toy_llb_trajectory"
CSV_PATH = HERE / "deterministic_llb_1000spin.csv"
SVG_PATH = HERE / "deterministic_llb_1000spin.svg"
PNG_PATH = HERE / "deterministic_llb_1000spin.png"
FIRST100_SVG_PATH = HERE / "deterministic_llb_first100.svg"
FIRST100_PNG_PATH = HERE / "deterministic_llb_first100.png"


def build_and_run():
    subprocess.run(
        [
            "c++",
            "-std=c++11",
            "-O2",
            f"-I{ROOT / 'src'}",
            str(HERE / "toy_llb_trajectory.cpp"),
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


def make_svg(rows, svg_path, title, subtitle, xkey="t", xlabel="time (ps)"):
    width, height = 1120, 940
    margin_left, margin_right = 78, 28
    plot_w = width - margin_left - margin_right
    top1, top2, top3, plot_h = 64, 350, 635, 210
    xmin = min(r[xkey] for r in rows)
    xmax = max(r[xkey] for r in rows)
    mmax = max(max(r["exact_m"], r["sib_m"], r["pc_m"], r["m_eq"]) for r in rows) * 1.05
    errmax = nice_max(max(max(r["sib_err"], r["pc_err"]) for r in rows))

    colors = {
        "sx": "#111827",
        "sy": "#047857",
        "sz": "#7c3aed",
        "m": "#a16207",
        "sib": "#2563eb",
        "pc": "#dc2626",
        "grid": "#e5e7eb",
        "axis": "#374151",
    }

    def xmap(x):
        if xmax == xmin:
            return margin_left
        return margin_left + plot_w * (x - xmin) / (xmax - xmin)

    def y_range(v, top, ymin, ymax):
        return top + plot_h * (ymax - v) / (ymax - ymin)

    def yvec(v):
        return y_range(v,top1,-1.35,1.35)

    def ymag(v):
        return y_range(v,top2,0.0,mmax)

    def yerr(v):
        return y_range(v,top3,0.0,errmax)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#111827}.small{font-size:13px}.label{font-size:15px}.title{font-size:20px;font-weight:700}.axis{stroke:#374151;stroke-width:1.2}.grid{stroke:#e5e7eb;stroke-width:1}.line{fill:none;stroke-width:2.0;stroke-linejoin:round;stroke-linecap:round}.dash{stroke-dasharray:8 5}.dot{stroke-dasharray:2 5}</style>',
        f'<text x="76" y="32" class="title">{title}</text>',
        f'<text x="76" y="54" class="small">{subtitle}</text>',
    ]

    panels = [
        (top1, -1.35, 1.35, yvec, "average moment components"),
        (top2, 0.0, mmax, ymag, "average moment modulus"),
        (top3, 0.0, errmax, yerr, "RMS vector error"),
    ]
    for top, ymin, ymax, ymap, ylabel in panels:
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

    for key, color, cls in [
        ("exact_x", colors["sx"], ""),
        ("sib_x", colors["sx"], "dash"),
        ("pc_x", colors["sx"], "dot"),
        ("exact_y", colors["sy"], ""),
        ("sib_y", colors["sy"], "dash"),
        ("pc_y", colors["sy"], "dot"),
        ("exact_z", colors["sz"], ""),
        ("sib_z", colors["sz"], "dash"),
        ("pc_z", colors["sz"], "dot"),
    ]:
        svg.append(f'<polyline class="line {cls}" stroke="{color}" points="{polyline(rows,xkey,key,xmap,yvec)}"/>')

    for key, color, cls in [
        ("exact_m", colors["m"], ""),
        ("sib_m", colors["m"], "dash"),
        ("pc_m", colors["m"], "dot"),
    ]:
        svg.append(f'<polyline class="line {cls}" stroke="{color}" points="{polyline(rows,xkey,key,xmap,ymag)}"/>')

    for key, color in [("sib_err", colors["sib"]), ("pc_err", colors["pc"])]:
        svg.append(f'<polyline class="line" stroke="{color}" points="{polyline(rows,xkey,key,xmap,yerr)}"/>')

    legend = [
        (760, 84, colors["sx"], "", "Mx exact"),
        (760, 108, colors["sy"], "", "My exact"),
        (760, 132, colors["sz"], "", "Mz exact"),
        (900, 84, colors["axis"], "", "exact"),
        (900, 108, colors["axis"], "dash", "SIB"),
        (900, 132, colors["axis"], "dot", "PC"),
        (900, 370, colors["m"], "", "|m| exact"),
        (900, 655, colors["sib"], "", "SIB error"),
        (900, 679, colors["pc"], "", "PC error"),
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
    alpha = rows[0]["alpha_perp"]
    rate = rows[0]["lambda_parallel"]
    meq = rows[0]["m_eq"]
    subtitle = (
        f"B={field_t:g} T, gamma={gamma:.6g} rad/ps/T, alpha_perp={alpha:g}, "
        f"lambda_parallel={rate:g} 1/ps, m_eq={meq:g}, dt={dt_fs:g} fs"
    )
    make_svg(
        rows,
        SVG_PATH,
        f"Deterministic LLB ensemble ({natoms} spins): analytic vs SIB/PC",
        subtitle + ", tmax=500 ps",
    )
    first100 = [row for row in rows if row["step"] <= 100]
    make_svg(
        first100,
        FIRST100_SVG_PATH,
        f"First 100 steps, deterministic LLB ensemble ({natoms} spins)",
        subtitle + "; first 100 steps = 2 ps",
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
