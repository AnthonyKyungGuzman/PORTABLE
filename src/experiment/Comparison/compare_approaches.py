"""
Cross-approach comparison built ONLY from the `<TEST>_comparison_data.json` files written by
`rebuild_comparison_from_logs.py` (no simulator, no other raw files needed).

For each cloth shape (square / diamond) it writes, into the output directory:

    <shape>_heatmaps.{png,pdf}                      mean particle strain maps side by side with a shared colour
                                                    scale; circles mark where the rovers grasp the cloth
    <shape>_table.txt / <shape>_table.tex           only with --tables: metrics table, one column per approach
                                                    (best value in bold in .tex)

Run from anywhere:

    python compare_approaches.py --input ../../logs --output-dir ./comparison_out
    python compare_approaches.py --input logs/MAPPO logs/follower --tests diamond --labels MAPPO_diamond=MAPPO \\
        PPO_Leader_Follower_coord_diamond="PPO leader-follower"

`--input` takes files and/or directories (searched recursively for `*_comparison_data.json`). A test belongs to a
shape when its name contains "square" or "diamond" (case-insensitive); other tests are skipped.

Every plotting function is importable and takes explicit `labels` / `title` / axis-label arguments, so the wording of any
figure can be changed without touching this file.

Grasp points (heat-map circles): the rovers' start positions from the environments
(env/ClothTransportContinuousActionsTest -> corners + edge rovers, env/ClothTransportContinuousActionsTestDiamond ->
its fixed 6-rover layout) are snapped to the nearest particle of the cloth's reference layout, the same way the
environment picks the particle each rover holds (`find_closest_particle`). Override with `--grasp-points x,y x,y ...`.
"""

import argparse
import glob
import importlib.util
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
NA = "NA"
SHAPES = ("square", "diamond")


def _load_style():
    """latex_style.py loaded by path: the experiment package's __init__ imports the whole simulator."""
    path = os.path.join(HERE, "latex_style.py")
    spec = importlib.util.spec_from_file_location("latex_style", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


latex_style = _load_style()
LatexStyleConfig, apply_latex_style = latex_style.LatexStyleConfig, latex_style.apply_latex_style


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@dataclass
class Run:
    test: str                 # e.g. MAPPO_diamond
    shape: str                # square | diamond
    label: str                # legend / column label
    path: str
    data: dict

    @property
    def summary(self) -> dict:
        return self.data["summary"]

    @property
    def plots(self) -> dict:
        return self.data["strain_plots"]


def shape_of(test: str) -> Optional[str]:
    low = test.lower()
    return next((s for s in SHAPES if s in low), None)


def default_label(test: str) -> str:
    name = re.sub(r"[_\-]?(square|diamond)[_\-]?", "_", test, flags=re.IGNORECASE).strip("_-")
    return (name or test).replace("_", " ")


def find_json_files(inputs: Sequence[str]) -> List[str]:
    files = []
    for item in inputs:
        if os.path.isdir(item):
            files += glob.glob(os.path.join(item, "**", "*_comparison_data.json"), recursive=True)
        elif os.path.isfile(item):
            files.append(item)
        else:
            print(f"warning: {item} does not exist, skipped")
    return sorted(set(os.path.abspath(f) for f in files))


def load_runs(inputs: Sequence[str], labels: Optional[Dict[str, str]] = None) -> Dict[str, List[Run]]:
    """{shape: [Run, ...]} in a stable order (sorted by path unless the caller reorders)."""
    labels = labels or {}
    runs: Dict[str, List[Run]] = {s: [] for s in SHAPES}
    for path in find_json_files(inputs):
        with open(path) as f:
            data = json.load(f)
        test = data.get("name", os.path.basename(path).replace("_comparison_data.json", ""))
        shape = shape_of(test)
        if shape is None:
            print(f"skipped {test}: name has neither 'square' nor 'diamond'")
            continue
        runs[shape].append(Run(test, shape, labels.get(test, default_label(test)), path, data))
    return runs


def is_na(v) -> bool:
    return v is None or isinstance(v, str) or (isinstance(v, float) and not math.isfinite(v))


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
# (summary key, label, std key or None, better: "high" | "low" | None)
METRICS = [
    ("n_episodes", "Episodes", None, None),
    ("success_rate", "Success rate (\\%)", None, "high"),
    ("mean_min_robot_dist", "Min robot distance (m)", "std_min_robot_dist", "high"),
    ("mean_max_robot_dist", "Max robot distance (m)", "std_max_robot_dist", "low"),
    ("mean_min_obs_dist", "Min obstacle distance (m)", "std_min_obs_dist", "high"),
    ("mean_min_strain", "Min strain", "std_min_strain", None),
    ("mean_max_strain", "Max strain", "std_max_strain", "low"),
    ("strain_drift_pct", "Strain drift (\\%)", "strain_drift_pct_std", "low"),
    ("overall_min_robot_dist", "Overall min robot distance (m)", None, "high"),
    ("overall_max_robot_dist", "Overall max robot distance (m)", None, "low"),
    ("overall_min_strain", "Overall min strain", None, None),
    ("overall_max_strain", "Overall max strain", None, "low"),
]


def _num(v, tex=False) -> str:
    if is_na(v):
        return NA
    if float(v).is_integer() and abs(v) < 1e6:
        return str(int(v))
    s = f"{v:.4g}"
    if "e" in s:
        mant, exp = s.split("e")
        s = f"{mant}\\times10^{{{int(exp)}}}" if tex else f"{mant}e{int(exp):+d}"
        return f"${s}$" if tex else s
    return s


def _cell(summary: dict, key: str, std_key: Optional[str], tex=False) -> str:
    v = summary.get(key)
    if is_na(v):
        return NA
    text = _num(v, tex)
    if std_key and not is_na(summary.get(std_key)):
        text += (r" $\pm$ " if tex else " +/- ") + _num(summary[std_key], tex)
    return text


def _best_index(runs: Sequence[Run], key: str, better: Optional[str]) -> Optional[int]:
    vals = [r.summary.get(key) for r in runs]
    valid = [(v, i) for i, v in enumerate(vals) if not is_na(v)]
    if not better or len(valid) < 2 or len({v for v, _ in valid}) == 1:      # nothing to highlight on a tie
        return None
    return (max if better == "high" else min)(valid)[1]


def tex_escape(text: str) -> str:
    return (text.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#"))


def build_table_txt(runs: Sequence[Run], title: str) -> str:
    header = ["Metric"] + [r.label for r in runs]
    rows = [[label.replace("\\%", "%")] + [_cell(r.summary, key, std) for r in runs] for key, label, std, _ in METRICS]
    widths = [max(len(row[c]) for row in [header] + rows) for c in range(len(header))]

    def fmt(row):
        return "| " + " | ".join(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
                                 for i, cell in enumerate(row)) + " |"

    rule = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    return "\n".join([title, rule, fmt(header), rule] + [fmt(r) for r in rows] + [rule])


def build_table_tex(runs: Sequence[Run], caption: str, label: str) -> str:
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * len(runs) + "}", r"\toprule",
             "Metric & " + " & ".join(tex_escape(r.label) for r in runs) + r" \\", r"\midrule"]
    for key, name, std, better in METRICS:
        best = _best_index(runs, key, better)
        cells = []
        for i, r in enumerate(runs):
            cell = _cell(r.summary, key, std, tex=True)
            cells.append(rf"\textbf{{{cell}}}" if i == best else cell)
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
def _save(fig, out_dir: str, name: str, formats: Sequence[str], dpi: int) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fmt in formats:
        path = os.path.join(out_dir, f"{name}.{fmt}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _na_axes(ax, text=NA):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color="gray")
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# Heat maps + grasp points
# ---------------------------------------------------------------------------
# Rover start positions (x, y) of env/ClothTransportContinuousActionsTestDiamond/rover_manager.py
DIAMOND_ROVER_XY = np.array([[0.05, 0.0], [-1.45, 0.5625], [-1.45, -0.5625],
                             [-0.7, -0.2625], [-1.6, 0.0], [-0.7, 0.2625]])


def square_rover_xy(layout_xy: np.ndarray, num_rovers: int = 6) -> np.ndarray:
    """
    Start positions of env/ClothTransportContinuousActionsTest/rover_manager.py: the first 4 rovers on the cloth corners
    (TR, TL, BL, BR), the rest spread evenly along the edges, adding one per edge in the order Right, Top, Left, Bottom.
    """
    (x0, y0), (x1, y1) = layout_xy.min(0), layout_xy.max(0)
    corners = np.array([[x1, y1], [x0, y1], [x0, y0], [x1, y0]])
    xy = list(corners[:num_rovers])
    extra = max(num_rovers - 4, 0)
    per_edge = [extra // 4 + (1 if i < extra % 4 else 0) for i in range(4)]
    edges = [(corners[3], corners[0]), (corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[3])]
    for (a, b), n in zip(edges, per_edge):
        xy += [a + (b - a) * j / (n + 1) for j in range(1, n + 1)]
    return np.array(xy)


def grasp_points(shape: str, layout_xy: np.ndarray, num_rovers: int = 6) -> np.ndarray:
    """Rover start positions snapped to the nearest cloth particle (how the env chooses the grasped particle)."""
    rover_xy = DIAMOND_ROVER_XY[:num_rovers] if shape == "diamond" else square_rover_xy(layout_xy, num_rovers)
    idx = np.argmin(np.linalg.norm(layout_xy[None] - rover_xy[:, None], axis=-1), axis=1)
    return layout_xy[idx]


def _layout(runs) -> Optional[np.ndarray]:
    for run in runs:
        sm = run.plots["spatial_map"]
        if not is_na(sm):
            return np.asarray(sm["particle_positions"])[:, :2]
    return None


def rover_label(rover_ids, test, k) -> str:
    """Label of rover `k` in `test`: the per-approach entry, else the global one, else the rover index."""
    rover_ids = rover_ids or {}
    per_test = rover_ids.get(test)
    if isinstance(per_test, dict) and k in per_test:
        return str(per_test[k])
    return str(rover_ids.get(k, k))


def parse_rover_ids(items) -> dict:
    """['0=L', '1=F', 'MAPPO_diamond:1=A'] -> {0: 'L', 1: 'F', 'MAPPO_diamond': {1: 'A'}}."""
    out = {}
    for item in items or []:
        target, sep, text = item.partition("=")
        if not sep or not text:
            raise SystemExit(f"--rovers-id expects INDEX=LABEL or TEST:INDEX=LABEL, got '{item}'")
        test, colon, index = target.rpartition(":")
        try:
            k = int(index)
        except ValueError:
            raise SystemExit(f"--rovers-id: '{index}' is not a rover index in '{item}'")
        if colon:
            out.setdefault(test, {})[k] = text
        else:
            out[k] = text
    return out


def plot_heatmaps(runs, style, shape, title=None, cbar_label="Mean particle strain", cmap="viridis",
                  vmax_percentile=99.0, shared_scale=True, grasp_xy=None, grasp_radius=0.03, num_rovers=6,
                  show_rover_ids=True, rover_ids=None, label_offset=0.07, xlabel="x (m)", ylabel="y (m)",
                  panel_title_size=25, axis_label_size=25, tick_size=20, cbar_label_size=30, cbar_tick_size=30,
                  rover_label_size=20, suptitle_size=25):
    """
    Spatial strain maps side by side. With `shared_scale` every panel uses the same colour limits, taken from the
    (100-p)-th and p-th percentiles of the particle strain over all panels, p = `vmax_percentile` (100 = full range;
    lower values stop a few extreme particles from washing out the map; values beyond the limits saturate). Hollow rings mark the grasped particles; each rover's label is printed outside its ring.
    `rover_ids` sets those labels: {rover index: text} for every approach, and/or {test name: {rover index: text}}
    for one approach (e.g. {0: "L", "MAPPO_diamond": {1: "A"}}); rovers without an entry show their index.
    Font sizes (points): panel titles, axis labels, axis numbers, colour-bar label / numbers, rover letters, figure title.
    """
    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n + 1.4, 4.8), squeeze=False)
    axes = axes[0]
    values = [None if is_na(r.plots["spatial_map"]) else np.asarray(r.plots["spatial_map"]["particle_strain"])
              for r in runs]
    finite = [v for v in values if v is not None]

    def limits(v):
        lo, hi = np.percentile(v, [100 - vmax_percentile, vmax_percentile])
        return (float(lo), float(hi)) if hi > lo else (float(lo) - 1e-6, float(hi) + 1e-6)

    global_lim = limits(np.concatenate(finite)) if finite else (0.0, 1.0)

    layout = _layout(runs)
    if grasp_xy is None and layout is not None:
        grasp_xy = grasp_points(shape, layout, num_rovers)

    mappable = None
    for ax, run, val in zip(axes, runs, values):
        ax.set_title(run.label, fontsize=panel_title_size)
        if val is None:
            _na_axes(ax)
            continue
        xy = np.asarray(run.plots["spatial_map"]["particle_positions"])[:, :2]
        vmin, vmax = global_lim if shared_scale else limits(val)
        tri = mtri.Triangulation(xy[:, 0], xy[:, 1])
        mappable = ax.tripcolor(tri, val, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")
        if not shared_scale:
            cb = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04, extend="both")
            cb.ax.tick_params(labelsize=cbar_tick_size)
        if grasp_xy is not None:
            centre = xy.mean(axis=0)
            for k, (gx, gy) in enumerate(grasp_xy):
                # hollow ring (the map stays visible through it) with a white halo for contrast on any colour
                ax.add_patch(Circle((gx, gy), grasp_radius, facecolor="none", edgecolor="white", linewidth=3.0,
                                    zorder=3))
                ax.add_patch(Circle((gx, gy), grasp_radius, facecolor="none", edgecolor="black", linewidth=1.2,
                                    zorder=4))
                if show_rover_ids:                    # id printed outside the ring, away from the cloth centre
                    d = np.array([gx, gy]) - centre
                    d = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-9 else np.array([0.0, 1.0])
                    tx, ty = np.array([gx, gy]) + d * (grasp_radius + label_offset)
                    ax.plot([gx + d[0] * grasp_radius, tx], [gy + d[1] * grasp_radius, ty], color="black",
                            linewidth=0.8, zorder=4)
                    text = rover_label(rover_ids, run.test, k)
                    ax.text(tx + d[0] * 0.02, ty + d[1] * 0.02, text, ha="center", va="center", fontsize=rover_label_size, zorder=5,
                            bbox=dict(boxstyle="circle,pad=0.15" if len(text) == 1 else "round,pad=0.25", fc="white",
                                      ec="black", lw=0.6))
        pad = grasp_radius + label_offset + 0.08 if grasp_xy is not None else 0.0     # room for the outside labels
        ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
        ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
        ax.set_aspect("equal")
        ax.set_xlabel(xlabel, fontsize=axis_label_size)
        ax.set_ylabel(ylabel if ax is axes[0] else "", fontsize=axis_label_size)
        ax.tick_params(axis="both", labelsize=tick_size)
    if shared_scale and mappable is not None:
        cb = fig.colorbar(mappable, ax=list(axes), fraction=0.02, pad=0.02, extend="both")
        cb.set_label(cbar_label, fontsize=cbar_label_size)
        cb.ax.tick_params(labelsize=cbar_tick_size)
    if title:
        fig.suptitle(title, fontsize=suptitle_size)
    return fig


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def compare_shape(runs: List[Run], shape: str, out_dir: str, style: LatexStyleConfig, formats=("png", "pdf"),
                  dpi=300, heatmap_kwargs=None, names: Optional[Dict[str, str]] = None,
                  tables: bool = False) -> List[str]:
    """Writes the strain heat maps of one shape (and its metrics tables when `tables` is True).
    `names` overrides the shape's display name (default: capitalised)."""
    pretty = (names or {}).get(shape, shape.capitalize())
    written = []

    if tables:
        os.makedirs(out_dir, exist_ok=True)
        for name, text in ((f"{shape}_table.txt", build_table_txt(runs, f"Comparison of approaches - {pretty} cloth")),
                           (f"{shape}_table.tex", build_table_tex(runs, f"Comparison of approaches on the "
                                                                        f"{pretty.lower()} cloth.",
                                                                  f"tab:comparison_{shape}"))):
            path = os.path.join(out_dir, name)
            with open(path, "w") as f:
                f.write(text + "\n")
            written.append(path)

    fig = plot_heatmaps(runs, style, shape, **(heatmap_kwargs or {}))
    written += _save(fig, out_dir, f"{shape}_heatmaps", formats, dpi)
    return written


def _parse_kv(items: Optional[Sequence[str]]) -> Dict[str, str]:
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        if not value:
            raise SystemExit(f"expected TEST=LABEL, got '{item}'")
        out[key] = value
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", nargs="+", required=True, help="comparison_data.json files and/or directories to search")
    p.add_argument("--output-dir", required=True, help="where tables and figures are written")
    p.add_argument("--tests", nargs="*", choices=SHAPES, default=list(SHAPES), help="shapes to compare")
    p.add_argument("--labels", nargs="*", help="TEST=Label overrides, e.g. MAPPO_diamond=MAPPO (also sets the order "
                                               "when --order is not given)")
    p.add_argument("--order", nargs="*", help="TEST names in the order they should appear")
    p.add_argument("--shape-names", nargs="*", help="display names, e.g. square=Square diamond=Diamond")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--usetex", action="store_true", help="render text with LaTeX (needs a LaTeX install)")
    p.add_argument("--font-size", type=int, default=10)
    p.add_argument("--tables", action="store_true", help="also write <shape>_table.{txt,tex} (overwrites existing "
                                                         "tables in --output-dir)")
    p.add_argument("--vmax-percentile", type=float, default=99.0, help="heat-map colour limit = this percentile of "
                                                                       "|strain| (100 = absolute max)")
    p.add_argument("--per-panel-scale", action="store_true", help="each heat map gets its own colour scale")
    p.add_argument("--num-rovers", type=int, default=6, help="rovers grasping the cloth (for the circles)")
    p.add_argument("--rovers-id", nargs="*", help="labels printed next to each rover's ring instead of its index: "
                   "INDEX=LABEL for every approach (e.g. 0=L 1=F 2=F 3=F) and/or TEST:INDEX=LABEL for one approach "
                   "(e.g. MAPPO_diamond:0=A); rovers without a label show their index")
    p.add_argument("--heatmap-font-sizes", nargs=5, type=float, metavar=("TITLE", "AXIS_LABEL", "TICKS", "CBAR_LABEL",
                   "CBAR_TICKS"), default=[25, 25, 20, 20, 20],
                   help="heat-map font sizes in points: panel titles, axis labels, axis numbers, colour-bar label, "
                        "colour-bar numbers")
    p.add_argument("--grasp-radius", type=float, default=0.03, help="ring radius in metres")
    p.add_argument("--grasp-points", nargs="*", help="explicit x,y grasp points, overriding the env-derived ones")
    args = p.parse_args()

    labels = _parse_kv(args.labels)
    style = apply_latex_style(LatexStyleConfig(use_tex=args.usetex, font_size=args.font_size))
    runs = load_runs(args.input, labels)
    order = args.order or list(labels)

    grasp = None
    if args.grasp_points:
        grasp = np.array([[float(v) for v in pt.split(",")] for pt in args.grasp_points])

    for shape in args.tests:
        shape_runs = runs[shape]
        if not shape_runs:
            print(f"no {shape} runs found, skipped")
            continue
        if order:
            rank = {t: i for i, t in enumerate(order)}
            shape_runs.sort(key=lambda r: rank.get(r.test, len(rank)))
        print(f"{shape}: " + ", ".join(f"{r.label} ({r.test})" for r in shape_runs))
        written = compare_shape(
            shape_runs, shape, args.output_dir, style, tuple(args.formats), args.dpi,
            heatmap_kwargs=dict(panel_title_size=args.heatmap_font_sizes[0], axis_label_size=args.heatmap_font_sizes[1],
                                tick_size=args.heatmap_font_sizes[2], cbar_label_size=args.heatmap_font_sizes[3],
                                cbar_tick_size=args.heatmap_font_sizes[4], vmax_percentile=args.vmax_percentile, shared_scale=not args.per_panel_scale,
                                grasp_xy=grasp, rover_ids=parse_rover_ids(args.rovers_id), grasp_radius=args.grasp_radius, num_rovers=args.num_rovers),
            names=_parse_kv(args.shape_names), tables=args.tables)
        for path in written:
            print("  wrote", path)


if __name__ == "__main__":
    main()
