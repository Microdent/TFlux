#!/usr/bin/env python3
"""The paper's figures, drawn from our results and from yours side by side.

    python3 analysis/figures.py [RESULTS] [--title TEXT]

It reads our results in reference/tables/ and yours in RESULTS/tables/ (default results/tables/), which the report
writes; `./run.sh figures` runs the report first. It writes to RESULTS/figures/, each figure as PDF and PNG:
- fig4_gpu_comparison: Figure 4. Throughput (a) and energy efficiency (b) of TFlux and of cuTensorNet (solid) and
  cuTENSOR (hatched) on the three GPUs, per circuit and as geometric mean. The whiskers span the paths of a circuit.
- fig5a_roofline: Figure 5(a). The roofline normalized to each card: cuTensorNet on path 1 of every circuit (E1, with
  the memory traffic of data/nsight-compute/gpu_traffic.csv) and TFlux on the same four paths (large circles) and on
  their 51 regions (small circles), with the rates of all six engines added (E3, with the HBM bytes of
  data/rtl-simulation/regions.csv).
- fig5b_slice_rank: Figure 5(b). Throughput on path 1 of m20 versus slice rank: TFlux on six engines, up to rank
  30 (larger slices need the HBM of several engines), and cuTensorNet on the GPUs (E2). Rank 28 comes from E1.

Our results are on the left, yours on the right, on the same axes; --title names the right side. A bar needs all
paths of its circuit, and the geometric mean needs all four circuits; the script names what it leaves out. A path
whose slice values are wrong counts as not measured.
"""
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CIRCUITS = ["m10", "m12", "m20", "zcz"]
GPUS = ["rtx3090", "a100", "rtx_pro_6000"]
# The bars of a circuit in Figure 4, left to right: both libraries on every GPU, then TFlux.
SYSTEMS = [(f"{gpu}/{software}", gpu, software) for gpu in GPUS for software in ("cutensornet", "cutensor")]
SYSTEMS.append(("TFlux", "TFlux", ""))
NAME = {"rtx3090": "RTX 3090", "a100": "A100", "rtx_pro_6000": "RTX PRO 6000", "TFlux": "TFlux (V80)"}
COLOR = {"rtx3090": "#eb6834", "a100": "#1baf7a", "rtx_pro_6000": "#eda100", "TFlux": "#2a78d6"}
MARKER = {"rtx3090": "s", "a100": "^", "rtx_pro_6000": "D", "TFlux": "o"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2dc"
SIDES = [("ours", "Our results (reference/tables/)"), ("yours", "Your results (results/tables/)")]

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK, "hatch.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def read(directory, name):
    """The rows of DIRECTORY/NAME.csv, or none if it does not exist."""
    path = directory / f"{name}.csv"
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(text):
    """A positive finite number, or None for an empty or missing cell."""
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def lighten(color, share=0.55):
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(int(c + (255 - c) * share) for c in (red, green, blue))


def clean(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)


def per_path(tables):
    """{system: {"thr": {path: TFLOP/s}, "eff": {path: GFLOP/J}}} of the paths of workloads/main whose slice
    values are correct."""
    values = {key: {"thr": {}, "eff": {}} for key, _, _ in SYSTEMS}
    rows = {name: [r for r in tables[name] if r.get("set") == "main" and r.get("values_correct") == "yes"]
            for name in ("time", "power", "gpu")}
    for row in rows["time"]:
        if number(row.get("tflops")):
            values["TFlux"]["thr"][row["path"]] = number(row["tflops"])
    for row in rows["power"]:
        if number(row.get("gflop_per_j")):
            values["TFlux"]["eff"][row["path"]] = number(row["gflop_per_j"])
    for row in rows["gpu"]:
        key = f"{row.get('gpu')}/{row.get('software')}"
        if key in values:
            for kind, column in (("thr", "gpu_tflops"), ("eff", "gpu_gflop_per_j")):
                if number(row.get(column)):
                    values[key][kind][row["path"]] = number(row[column])
    return values


def bars(by_path, circuits):
    """Per circuit (geomean, lowest, highest) or None if a path is missing, then the geomean over the circuits."""
    out = []
    for paths in circuits.values():
        found = [by_path[p] for p in paths if p in by_path]
        out.append((geomean(found), min(found), max(found)) if len(found) == len(paths) else None)
    means = [bar[0] for bar in out if bar]
    out.append((geomean(means), None, None) if len(means) == len(circuits) else None)
    return out


def figure4(sides, circuits, out):
    labels = [f"{'ZCZ' if c == 'zcz' else c}\n({len(paths)} path{'s' if len(paths) > 1 else ''})"
              for c, paths in circuits.items()] + ["Geomean"]
    drawn = {side: {key: {kind: bars(values[key][kind], circuits) for kind in ("thr", "eff")}
                    for key, _, _ in SYSTEMS} for side, values in sides.items()}
    top = {"thr": 9.0, "eff": 33.0}
    for side in drawn.values():
        for key in side.values():
            for kind, row in key.items():
                for bar in filter(None, row):
                    top[kind] = max(top[kind], 1.12 * max(v for v in bar if v))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 2.35), sharex=True, sharey="row")
    width = 0.118
    for column, (side, title) in enumerate(SIDES):
        for ax, kind, label, tag in ((axes[0][column], "thr", "TFLOP/s", "(a)"),
                                     (axes[1][column], "eff", "GFLOP/J", "(b)")):
            for i, (key, color_key, software) in enumerate(SYSTEMS):
                color, hatched = COLOR[color_key], software == "cutensor"
                for x, bar in enumerate(drawn[side][key][kind]):
                    if bar is None:
                        continue
                    x += (i - 3) * width
                    mean, low, high = bar
                    ax.bar(x, mean, width * 0.88, color=lighten(color) if hatched else color,
                           edgecolor=color if hatched else "none", hatch="/////" if hatched else None,
                           linewidth=0.4, zorder=3)
                    if low is not None and high - low > 1e-9:
                        ax.plot([x, x], [low, high], color=INK, linewidth=0.5, zorder=4)
                        for y in (low, high):
                            ax.plot([x - width * 0.22, x + width * 0.22], [y, y], color=INK, linewidth=0.5,
                                    zorder=4)
                    if key == "TFlux":
                        ax.text(x + 0.05, (high or mean) + top[kind] * 0.022,
                                f"{mean:.2f}" if kind == "thr" else f"{mean:.1f}",
                                ha="center", va="bottom", fontsize=5.8, zorder=5)
            clean(ax)
            ax.set_xlim(-0.52, 4.56)
            ax.set_ylim(0, top[kind])
            ax.yaxis.set_major_locator(MultipleLocator(2 if kind == "thr" else 10))
            if not any(any(drawn[side][key][kind]) for key, _, _ in SYSTEMS):
                ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center", va="center", color=MUTED)
            ax.axvline(3.5, color=GRID, linewidth=0.8)
            ax.tick_params(axis="x", length=0, pad=2)
            ax.text(0.012, 0.98, tag, transform=ax.transAxes, fontsize=7.5, va="top")
            if column == 0:
                ax.set_ylabel(label, labelpad=2)
        axes[0][column].set_title(title, pad=3)
        axes[1][column].set_xticks(range(5))
        axes[1][column].set_xticklabels(labels, linespacing=0.95)
    handles = [Patch(facecolor=COLOR[g], edgecolor="none", label=NAME[g]) for g in GPUS + ["TFlux"]]
    handles += [Patch(facecolor=MUTED, edgecolor="none", label="cuTensorNet (solid)"),
                Patch(facecolor=lighten(MUTED), edgecolor=MUTED, hatch="/////", linewidth=0.4,
                      label="cuTENSOR (hatched)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handlelength=1.5, handletextpad=0.5)
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.15, top=0.8, hspace=0.14, wspace=0.06)
    save(fig, out / "fig4_gpu_comparison")
    return drawn


def rank_series(tables):
    """{system: {rank: TFLOP/s}} on path 1 of m20: TFlux on six engines, cuTensorNet on the GPUs."""
    series = {}
    for row in tables["slice_size"]:
        if row.get("path") != "m20-path1" or not number(row.get("tflops")):
            continue
        system = row.get("system")
        if (system == "TFlux" and row.get("engines") == "6") or (
            system in GPUS and row.get("software") == "cutensornet"
        ):
            series.setdefault(system, {})[int(row["slice_rank"])] = number(row["tflops"])
    return series


def figure5b(sides, out):
    series = {side: rank_series(tables) for side, tables in sides.items()}
    top = max([5.9] + [1.1 * v for s in series.values() for ranks in s.values() for v in ranks.values()])
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 1.75), sharey=True)
    for ax, (side, title) in zip(axes, SIDES):
        for system in GPUS + ["TFlux"]:
            ranks = sorted(series[side].get(system, {}))
            if ranks:
                ax.plot(ranks, [series[side][system][r] for r in ranks], color=COLOR[system], linewidth=1.1,
                        marker=MARKER[system], markersize=3.2, markeredgecolor="white", markeredgewidth=0.4,
                        zorder=3)
        ax.axvline(30.5, color=MUTED, linewidth=0.5, linestyle=(0, (3, 2)), zorder=1)
        ax.text(30.4, top * 0.98, "six TFlux\nengines", fontsize=5.0, color=MUTED, va="top", ha="right",
                linespacing=0.95)
        if not series[side]:
            ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center", va="center", color=MUTED)
        ax.set_xticks([25, 27, 29, 31])
        ax.set_xlim(24.6, 32.4)
        ax.set_ylim(0, top)
        ax.set_xlabel("Slice rank (m20)")
        clean(ax)
        ax.set_title(title, pad=3)
    axes[0].set_ylabel("Throughput (TFLOP/s)")
    handles = [Line2D([], [], color=COLOR[s], marker=MARKER[s], markersize=3.6, linewidth=1.0,
                      markeredgecolor="white", markeredgewidth=0.4, label=NAME[s]) for s in GPUS + ["TFlux"]]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02),
               columnspacing=1.0, handlelength=1.5, handletextpad=0.4)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.22, top=0.78, wspace=0.08)
    save(fig, out / "fig5b_slice_rank")
    return series


def figure5a(sides, out):
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=True)
    roof = [10 ** (k / 20) for k in range(-40, 30)]
    drawn = {}
    for ax, (side, title) in zip(axes, SIDES):
        ax.plot(roof, [min(1.0, x) for x in roof], color=INK, linewidth=1.0, zorder=2)
        ax.axvline(1.0, color=MUTED, linewidth=0.5, linestyle=(0, (3, 2)), zorder=1)
        drawn[side] = set()
        # TFlux on the regions (small), then the GPUs and TFlux on the whole paths (region empty).
        for system, regions, size, order in [("TFlux", True, 6.5, 3)] + [(g, False, 15, 4) for g in GPUS] + [
            ("TFlux", False, 16, 5)
        ]:
            points = [(number(r.get("intensity_over_ridge")), number(r.get("fraction_of_peak")))
                      for r in sides[side]["roofline"] if r.get("system") == system and bool(r.get("region")) == regions]
            points = [p for p in points if None not in p]
            if points:
                drawn[side].add(system)
                ax.scatter(*zip(*points), s=size, marker=MARKER[system], facecolor=COLOR[system], edgecolor="white",
                           linewidth=0.35 if regions else 0.45 if system == "TFlux" else 0.4, zorder=order)
        if not drawn[side]:
            ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center", va="center", color=MUTED)
        ax.text(0.024, 1.35, "bandwidth-\nbound", fontsize=5.3, color=MUTED, ha="left", va="top", linespacing=0.95)
        ax.text(21, 0.0125, "compute-\nbound", fontsize=5.3, color=MUTED, ha="right", va="bottom", linespacing=0.95)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.02, 25)
        ax.set_ylim(0.01, 1.6)
        ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.set_yticks([0.01, 0.1, 1], ["1%", "10%", "100%"])
        ax.minorticks_off()
        ax.set_xlabel("Arithmetic intensity / ridge point")
        clean(ax, grid=None)
        ax.set_title(title, pad=3)
    axes[0].set_ylabel("Fraction of peak")
    handles = [Line2D([], [], linestyle="none", marker=MARKER[s], markersize=size, markerfacecolor=COLOR[s],
                      markeredgecolor="white", markeredgewidth=0.4, label=label)
               for s, size, label in [(g, 3.6, f"{NAME[g]}, cuTensorNet") for g in GPUS]
               + [("TFlux", 4.0, "TFlux (V80), paths"), ("TFlux", 2.6, "TFlux (V80), regions")]]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02),
               columnspacing=0.9, handlelength=1.0, handletextpad=0.3)
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.2, top=0.8, wspace=0.08)
    save(fig, out / "fig5a_roofline")
    return drawn


def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print(f"wrote {stem}.pdf and .png")


def left_out(values, drawn, series, roofline, circuits):
    """Lines that name what is missing in your results."""
    lines, absent = [], []
    for key, _, _ in SYSTEMS:
        if not any(values[key].values()):
            absent.append(key)
            continue
        for kind, what in (("thr", "throughput"), ("eff", "energy efficiency")):
            missing = [c for c, bar in zip(list(circuits) + ["geomean"], drawn[key][kind]) if bar is None]
            if missing:
                lines.append(f"Figure 4, {key} {what}: left out {', '.join(missing)}")
    if absent:
        lines.append(f"Figure 4, not measured: {', '.join(absent)}")
    absent = [system for system in GPUS + ["TFlux"] if system not in roofline]
    if absent:
        lines.append(f"Figure 5(a), not measured: {', '.join(absent)}")
    absent = [system for system in GPUS + ["TFlux"] if system not in series]
    if absent:
        lines.append(f"Figure 5(b), not measured: {', '.join(absent)}")
    return lines


def main():
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print(__doc__)
        return 0
    args = sys.argv[1:]
    if "--title" in args:
        at = args.index("--title")
        SIDES[1] = ("yours", args[at + 1])
        del args[at:at + 2]
    results = Path(args[0]) if args else ROOT / "results"
    index = json.loads((ROOT / "workloads" / "main" / "index.json").read_text())["paths"]
    circuits = {c: [p for p in index if p.split("-")[0] == c] for c in CIRCUITS}
    sides = {side: {name: read(directory, name) for name in ("time", "power", "gpu", "slice_size", "roofline")}
             for side, directory in (("ours", ROOT / "reference" / "tables"), ("yours", results / "tables"))}
    out = results / "figures"
    values = {side: per_path(tables) for side, tables in sides.items()}
    drawn = figure4(values, circuits, out)
    roofline = figure5a(sides, out)
    series = figure5b(sides, out)
    for line in left_out(values["yours"], drawn["yours"], series["yours"], roofline["yours"], circuits):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
