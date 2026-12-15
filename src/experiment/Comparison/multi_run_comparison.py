"""
Cross-approach comparison — loads several saved `ComparisonBuffer` runs (one
per approach, e.g. all-leader / leader-follower-no-comm / leader-follower-comm
/ MAPPO) produced by `experiment/RL_leader_and_PPO/eval_comparison.py` (or its
`Ctrl_&_PPO`/`MAPPO_Decentralized` counterparts, once they save the same
`_episodes.npz` / `_strain_raw.npz` files) and builds, from saved data alone
(no simulator needed):

  1. one plot overlaying the pooled strain distribution of every approach
     (`plot_multi_strain_distribution`)
  2. one figure with one spatial strain-heatmap subplot per approach, sharing
     a colorbar/scale for a fair visual comparison (`plot_multi_strain_heatmaps`)
  3. a comparison table across approaches with the requested metrics, with the
     best value per metric highlighted (`build_comparison_table`)

Every plot/table takes a `LatexStyleConfig` (see `latex_style.py`) plus
explicit title/label/legend keyword arguments, so the look and wording can be
changed per call without editing this file. See the `if __name__ == "__main__"`
block at the bottom for a full worked example.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

from experiment.RL_leader_and_PPO.comparison_recorder import ComparisonBuffer
from experiment.Comparison.latex_style import LatexStyleConfig, apply_latex_style


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@dataclass
class RunSpec:
    """One approach to compare: where its saved ComparisonBuffer files live."""
    label:       str            # display name, e.g. "Leader-Follower (comm)"
    directory:   str            # directory containing <comparison_name>_episodes.npz
    comparison_name: str        # the file prefix used when it was saved


def load_runs(runs: List[RunSpec]) -> "Dict[str, ComparisonBuffer]":
    """
    Loads one `ComparisonBuffer` per `RunSpec`, keyed by `run.label`. Pure
    disk I/O -- no simulator, agent, or registry involved (see
    `ComparisonBuffer.load`).
    """
    buffers: Dict[str, ComparisonBuffer] = {}
    for run in runs:
        buffers[run.label] = ComparisonBuffer.load(
            run.directory, filename=run.comparison_name, name=run.label
        )
    return buffers


# ---------------------------------------------------------------------------
# 1. Pooled strain distribution, all approaches overlaid
# ---------------------------------------------------------------------------
def plot_multi_strain_distribution(
    buffers: "Dict[str, ComparisonBuffer]",
    out_path: str,
    style: LatexStyleConfig = None,
    title: str = "Cloth Strain Distribution by Approach",
    xlabel: str = "Strain (dimensionless)",
    ylabel: str = "Density",
    labels: Dict[str, str] = None,
    bins: int = 60,
    kind: str = "hist",             # "hist" (step histograms) or "kde"
    width: str = "double",
    show: bool = False,
):
    """
    Overlays the pooled strain distribution (idea #1, see comparison_recorder.py)
    of every approach in `buffers` on one axis, as either semi-transparent
    step histograms or smooth KDE curves.

    Args:
        buffers: {label: ComparisonBuffer}, as returned by `load_runs`.
        labels:  optional {buffer_label: legend_label} override, if you want
            the legend text to differ from the dict/RunSpec keys.
        kind:    "hist" for step histograms (shows the raw distribution shape
            and tails plainly), "kde" for smoothed density curves (cleaner
            when overlaying many approaches at once).
    """
    style = apply_latex_style(style)
    labels = labels or {}

    fig, ax = plt.subplots(figsize=style.figsize(width))

    any_data = False
    for i, (name, buf) in enumerate(buffers.items()):
        if not buf._pooled_strain:
            continue
        pooled = np.concatenate(buf._pooled_strain)
        if pooled.size == 0:
            continue
        any_data = True
        color = style.color(i)
        legend_label = labels.get(name, name)

        if kind == "kde":
            xs, density = _gaussian_kde(pooled)
            ax.plot(xs, density, color=color, label=legend_label, linewidth=style.line_width)
            ax.fill_between(xs, density, color=color, alpha=0.15)
        else:
            ax.hist(pooled, bins=bins, density=True, histtype="step", linewidth=style.line_width,
                    color=color, label=legend_label)

    if not any_data:
        plt.close(fig)
        return None

    ax.axvline(0.0, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path if out_path.endswith((".png", ".pdf")) else out_path + ".png")
    if not out_path.endswith(".pdf"):
        fig.savefig(os.path.splitext(out_path)[0] + ".pdf")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def _gaussian_kde(samples: np.ndarray, n_points: int = 400, bandwidth: float = None):
    """Minimal Gaussian KDE (no scipy dependency) for `plot_multi_strain_distribution(kind='kde')`."""
    samples = samples[np.isfinite(samples)]
    n = samples.shape[0]
    std = samples.std()
    bandwidth = bandwidth or (1.06 * std * n ** (-1 / 5) if std > 0 else 1e-3)  # Silverman's rule
    xs = np.linspace(samples.min() - 3 * bandwidth, samples.max() + 3 * bandwidth, n_points)
    diffs = (xs[:, None] - samples[None, :]) / bandwidth
    density = np.exp(-0.5 * diffs ** 2).sum(axis=1) / (n * bandwidth * np.sqrt(2 * np.pi))
    return xs, density


# ---------------------------------------------------------------------------
# 2. Spatial strain heatmaps, one subplot per approach
# ---------------------------------------------------------------------------
def plot_multi_strain_heatmaps(
    buffers: "Dict[str, ComparisonBuffer]",
    out_path: str,
    style: LatexStyleConfig = None,
    suptitle: str = "Aggregate Cloth Strain Map by Approach",
    subplot_titles: Dict[str, str] = None,
    reduction: str = "mean",         # "mean" or "max", see ComparisonBuffer.plot_strain_spatial_map
    ncols: int = 2,
    cmap: str = "coolwarm",
    shared_scale: bool = True,
    show: bool = False,
):
    """
    One figure, one subplot per approach, each showing the same aggregate
    per-edge strain map `ComparisonBuffer.plot_strain_spatial_map` computes
    (idea #5), but laid out side by side for a direct visual comparison.

    Args:
        subplot_titles: optional {buffer_label: subplot title} override.
        shared_scale: if True (default), every subplot uses the same
            colorbar range (the max absolute strain across ALL approaches),
            so color intensity is directly comparable between subplots.
    """
    style = apply_latex_style(style)
    subplot_titles = subplot_titles or {}

    # ── compute each approach's per-particle strain map ───────────────────
    per_run_data = {}
    for name, buf in buffers.items():
        if not buf._episode_mean_edge_strain or buf._edges is None or buf._edge_positions is None:
            continue
        stacked = np.stack(buf._episode_mean_edge_strain, axis=0)  # (n_episodes, n_edges)
        if reduction == "max":
            edge_strain = np.abs(stacked).max(axis=0) * np.sign(stacked.mean(axis=0))
        else:
            edge_strain = stacked.mean(axis=0)

        positions = buf._edge_positions
        n_particles = positions.shape[0]
        p_sum = np.zeros(n_particles, dtype=np.float64)
        p_count = np.zeros(n_particles, dtype=np.float64)
        for e_idx, (v1, v2) in enumerate(buf._edges):
            p_sum[v1] += edge_strain[e_idx]
            p_sum[v2] += edge_strain[e_idx]
            p_count[v1] += 1
            p_count[v2] += 1
        p_count[p_count == 0] = 1
        particle_strain = p_sum / p_count

        per_run_data[name] = (positions, particle_strain, stacked.shape[0])

    if not per_run_data:
        return None

    n = len(per_run_data)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols

    vmax = 1e-6
    if shared_scale:
        vmax = max(np.abs(v).max() for _, v, _ in per_run_data.values())
        vmax = vmax if vmax > 0 else 1e-6

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=style.figsize("double", height_mm=style.default_height_mm * nrows * 1.35),
        squeeze=False,
        layout="constrained",  # reserves space for per-axes titles automatically, avoids overlap
    )
    fig.get_layout_engine().set(h_pad=0.35, w_pad=0.2, hspace=0.08, wspace=0.05)
    axes_flat = axes.flatten()

    last_sc = None
    for i, (name, (positions, particle_strain, n_episodes)) in enumerate(per_run_data.items()):
        ax = axes_flat[i]
        run_vmax = vmax if shared_scale else max(np.abs(particle_strain).max(), 1e-6)
        last_sc = ax.scatter(
            positions[:, 0], positions[:, 1],
            c=particle_strain, cmap=cmap, vmin=-run_vmax, vmax=run_vmax, s=14, zorder=2,
        )
        ax.set_aspect("equal")
        ax.set_title(subplot_titles.get(name, f"{name} ({n_episodes} episodes)"))
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")

    for j in range(len(per_run_data), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(suptitle)
    if last_sc is not None:
        fig.colorbar(last_sc, ax=axes_flat[:len(per_run_data)], label="Avg. particle strain", shrink=0.85)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path if out_path.endswith((".png", ".pdf")) else out_path + ".png")
    if not out_path.endswith(".pdf"):
        fig.savefig(os.path.splitext(out_path)[0] + ".pdf")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 3. Cross-approach comparison table, best value highlighted
# ---------------------------------------------------------------------------
# Default direction per metric key (as returned by ComparisonBuffer.get_summary()):
# "higher"    = larger is better (e.g. success rate, safety margins/distances),
# "lower"     = smaller is better (e.g. peak strain, collisions),
# "abs_lower" = smallest MAGNITUDE is better (e.g. strain drift, which can be
#               positive or negative -- close to 0% is what's desired, not
#               "as negative as possible").
DEFAULT_METRIC_DIRECTION: Dict[str, str] = {
    "mean_min_robot_dist":   "higher",  # farther from other robots at closest approach = safer
    "mean_max_robot_dist":   "lower",   # tighter formation spread
    "mean_min_obs_dist":     "higher",  # more obstacle clearance = safer
    "overall_min_robot_dist": "higher",
    "overall_max_robot_dist": "lower",
    "success_rate":           "higher",
    "mean_min_strain":        "higher",  # closer to 0 (least compressed) is "higher" i.e. less negative
    "mean_max_strain":        "lower",   # less peak stretch is better
    "overall_min_strain":     "higher",
    "overall_max_strain":     "lower",
    "strain_drift_pct":       "abs_lower",  # closest to 0% = most stable cloth tension over the episode
    "n_collided":             "lower",
    "collision_rate":         "lower",
}


def _pick_winner(values: Dict[str, float], direction: str) -> Optional[str]:
    """Returns the key of the best value in `values` per `direction`
    ("higher" / "lower" / "abs_lower"), ignoring NaNs. None if all NaN."""
    finite = {n: v for n, v in values.items() if v == v}
    if not finite:
        return None
    if direction == "abs_lower":
        return min(finite, key=lambda n: abs(finite[n]))
    if direction == "lower":
        return min(finite, key=finite.get)
    return max(finite, key=finite.get)  # "higher" (default)

# Default row set + display names + formatting digits for the comparison table.
DEFAULT_TABLE_ROWS: List[Tuple[str, str, int]] = [
    ("mean_min_robot_dist",   "Mean min robot distance (m)",    4),
    ("mean_max_robot_dist",   "Mean max robot distance (m)",    4),
    ("mean_min_obs_dist",     "Mean min obstacle distance (m)", 4),
    ("overall_min_robot_dist", "Overall min robot distance (m)", 4),
    ("overall_max_robot_dist", "Overall max robot distance (m)", 4),
    ("success_rate",          "Success rate (\\%)",              2),
    ("mean_min_strain",       "Mean min strain",                 4),
    ("mean_max_strain",       "Mean max strain",                 4),
    ("overall_min_strain",    "Overall min strain",              4),
    ("overall_max_strain",    "Overall max strain",              4),
    ("strain_drift_pct",      "Strain drift, initial to final (\\%)", 2),
]


def _metric_std_key(metric: str) -> Optional[str]:
    """Maps a mean_* metric key to its std_* companion, if the summary has one."""
    if metric.startswith("mean_"):
        return "std_" + metric[len("mean_"):]
    return None


def build_comparison_table(
    buffers: "Dict[str, ComparisonBuffer]",
    rows: List[Tuple[str, str, int]] = None,
    direction: Dict[str, str] = None,
    caption: str = "Comparison of approaches",
    label: str = "tab:approach_comparison",
) -> str:
    """
    Builds a LaTeX `booktabs` table with one column per approach and one row
    per metric, bolding the best value in each row (per `direction`).

    Args:
        buffers:   {label: ComparisonBuffer}, as returned by `load_runs`.
        rows:      list of (summary_key, display_name, decimal_digits);
            defaults to `DEFAULT_TABLE_ROWS`. Pass your own subset/order/
            wording to customize which metrics appear and how they're labeled.
        direction: {summary_key: "higher"|"lower"}, overrides/extends
            `DEFAULT_METRIC_DIRECTION` for this call only.
        caption, label: LaTeX `\\caption{}`/`\\label{}` text.

    Returns:
        A complete `\\begin{table}...\\end{table}` string, ready to paste
        into a LaTeX document (`\\usepackage{booktabs}` required).
    """
    rows = rows or DEFAULT_TABLE_ROWS
    direction_map = {**DEFAULT_METRIC_DIRECTION, **(direction or {})}

    names = list(buffers.keys())
    summaries = {name: buf.get_summary() for name, buf in buffers.items()}

    BS, DBS = "\\", "\\\\"

    def _fmt(v, digits):
        if v is None or v != v:  # NaN
            return "---"
        return f"{v:.{digits}f}"

    def _escape(s: str) -> str:
        return s.replace("_", r"\_")

    n_cols = len(names)
    col_spec = "l" + "c" * n_cols

    lines = [
        f"{BS}begin{{table}}[ht]",
        f"    {BS}centering",
        f"    {BS}caption{{{caption}}}",
        f"    {BS}label{{{label}}}",
        f"    {BS}begin{{tabular}}{{{col_spec}}}",
        f"        {BS}toprule",
        "        " + BS + "textbf{Metric} & " +
        " & ".join(f"{BS}textbf{{{_escape(n)}}}" for n in names) + f" {DBS}",
        f"        {BS}midrule",
    ]

    for key, display, digits in rows:
        values = {name: summaries[name].get(key, float("nan")) for name in names}
        std_key = _metric_std_key(key)
        stds = {name: summaries[name].get(std_key, float("nan")) for name in names} if std_key else None

        winner = _pick_winner(values, direction_map.get(key, "higher"))

        cells = []
        for name in names:
            v = values[name]
            cell = _fmt(v, digits)
            if stds is not None and stds[name] == stds[name]:
                cell += f" {BS}pm {_fmt(stds[name], digits)}"
            cell = f"${cell}$"
            if name == winner:
                cell = f"{BS}textbf{{{cell}}}"
            cells.append(cell)

        lines.append(f"        {display} & " + " & ".join(cells) + f" {DBS}")

    lines += [
        f"        {BS}bottomrule",
        f"    {BS}end{{tabular}}",
        f"{BS}end{{table}}",
    ]
    return "\n".join(lines)


def build_comparison_table_text(
    buffers: "Dict[str, ComparisonBuffer]",
    rows: List[Tuple[str, str, int]] = None,
    direction: Dict[str, str] = None,
) -> str:
    """
    Plain-text companion to `build_comparison_table` for quick terminal
    inspection -- same winner-per-row logic, marked with a trailing `*`
    instead of LaTeX bolding.
    """
    rows = rows or DEFAULT_TABLE_ROWS
    direction_map = {**DEFAULT_METRIC_DIRECTION, **(direction or {})}

    names = list(buffers.keys())
    summaries = {name: buf.get_summary() for name, buf in buffers.items()}

    name_width = max(len(n) for n in names) + 2
    metric_width = max(len(d) for _, d, _ in rows) + 2

    header = f"{'Metric':<{metric_width}}" + "".join(f"{n:<{name_width}}" for n in names)
    lines = [header, "-" * len(header)]

    for key, display, digits in rows:
        values = {name: summaries[name].get(key, float("nan")) for name in names}
        winner = _pick_winner(values, direction_map.get(key, "higher"))

        row = f"{display:<{metric_width}}"
        for name in names:
            v = values[name]
            cell = "---" if v != v else f"{v:.{digits}f}"
            if name == winner:
                cell += "*"
            row += f"{cell:<{name_width}}"
        lines.append(row)

    lines.append("")
    lines.append("(* marks the best value in each row)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Worked example / CLI
# ---------------------------------------------------------------------------
def run_comparison(
    runs: List[RunSpec],
    out_dir: str,
    style: LatexStyleConfig = None,
    distribution_kwargs: dict = None,
    heatmap_kwargs: dict = None,
    table_rows: List[Tuple[str, str, int]] = None,
    table_direction: Dict[str, str] = None,
    table_caption: str = "Comparison of transport approaches",
    table_label: str = "tab:approach_comparison",
):
    """
    Convenience entry point tying `load_runs` + all three outputs together.
    Writes `strain_distribution.{png,pdf}`, `strain_heatmaps.{png,pdf}`,
    `comparison_table.tex`, and `comparison_table.txt` into `out_dir`.
    """
    style = apply_latex_style(style)
    buffers = load_runs(runs)
    os.makedirs(out_dir, exist_ok=True)

    plot_multi_strain_distribution(
        buffers, os.path.join(out_dir, "strain_distribution"), style=style,
        **(distribution_kwargs or {}),
    )
    plot_multi_strain_heatmaps(
        buffers, os.path.join(out_dir, "strain_heatmaps"), style=style,
        **(heatmap_kwargs or {}),
    )

    latex_table = build_comparison_table(
        buffers, rows=table_rows, direction=table_direction,
        caption=table_caption, label=table_label,
    )
    with open(os.path.join(out_dir, "comparison_table.tex"), "w") as f:
        f.write(latex_table)

    text_table = build_comparison_table_text(buffers, rows=table_rows, direction=table_direction)
    with open(os.path.join(out_dir, "comparison_table.txt"), "w") as f:
        f.write(text_table)
    print(text_table)

    return buffers


if __name__ == "__main__":
    # ── Worked example: the 4-approach comparison this module was built for ──
    # Point each RunSpec at the directory/comparison_name a saved
    # eval_comparison.py run wrote to (params.paths.evaluation_metrics +
    # "/comparisons/<comparison_name>"), then run this file directly:
    #
    #   cd src/
    #   python -m experiment.Comparison.multi_run_comparison
    #
    # Adjust the four RunSpecs below (or build your own List[RunSpec] and
    # call run_comparison(...) from another script) to match your actual
    # logs/ paths and --comparison_name values.

    runs = [
        RunSpec(
            label="All-Leader",
            directory="logs/leader/evaluation/metrics/comparisons/PPO_square_baseline_leaders",
            comparison_name="PPO_square_baseline_leaders",
        ),
        RunSpec(
            label="Leader-Follower (no coord.)",
            directory="logs/follower/evaluation/metrics/comparisons/PPO_Leader_Follower_no_coord_square",
            comparison_name="PPO_Leader_Follower_no_coord_square",
        ),
        RunSpec(
            label="PORTABLE",
            directory="logs/follower_origi/evaluation/metrics/comparisons/PPO_Leader_Follower_coord_square",
            comparison_name="PPO_Leader_Follower_coord_square",
        ),
        RunSpec(
            label="MAPPO",
            directory="logs/MAPPO/evaluation/metrics/comparisons/MAPPO_square",
            comparison_name="MAPPO_square",
        ),
    ]

    # Every knob below is here to be edited: font sizes/palette (style),
    # titles/axis labels (the *_kwargs dicts), which metrics appear in the
    # table and their display names/precision (table_rows).
    style = LatexStyleConfig(font_size=10, title_size=12)

    run_comparison(
        runs,
        out_dir="logs/comparisons/all_approaches",
        style=style,
        distribution_kwargs=dict(
            title="Cloth Strain Distribution Across Transport Strategies",
            xlabel=r"Strain $\varepsilon$ (dimensionless)",
            ylabel="Density",
            kind="hist",
        ),
        heatmap_kwargs=dict(
            suptitle="Aggregate Cloth Strain by Transport Strategy",
            reduction="mean",
            ncols=2,
        ),
        table_caption="Transport Strategy Comparison",
        table_label="tab:transport_strategy_comparison",
    )
