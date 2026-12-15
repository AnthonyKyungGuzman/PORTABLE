"""
Rebuilds the comparison data of every approach from the raw per-episode files
already stored in its log folder, as if the comparison evaluation
(`experiment/*/eval_comparison.py`) had just finished running.

Run it directly, from this folder (any working directory works):

    python rebuild_comparison_from_logs.py                    # every approach / test
    python rebuild_comparison_from_logs.py --approach MAPPO   # one approach
    python rebuild_comparison_from_logs.py --test MAPPO_diamond
    python rebuild_comparison_from_logs.py --rebuild          # recompute even finished tests
    python rebuild_comparison_from_logs.py --logs-dir ../../logs/pretrained   # runs of the released weights

Input  (per approach):  logs/<APPROACH>/evaluation/strain/data/<TEST>_ep<N>_strain.npz
                        logs/<APPROACH>/evaluation/trajectories/data/<TEST>_ep<N>_trajectory.npz
                        logs/<APPROACH>/evaluation/*.log            (only for values printed at the end of a run)
Output (per test):      logs/<APPROACH>/evaluation/metrics/comparisons/<TEST>/
                          <TEST>_summary.json        aggregate metrics ("NA" where not obtainable)
                          <TEST>_report.txt / _table.tex
                          <TEST>_episodes.npz        per-episode scalars
                          <TEST>_strain_raw.npz      pooled strain / per-edge means / mesh
                          <TEST>_strain_{boxplot,distribution,spatial_map,by_outcome}.png
                          <TEST>_comparison_data.json   EVERYTHING above in one file (summary, per-episode
                                                        values and the data behind every strain plot)

What can be recovered from the raw files
  * cloth strain (min/max/drift, boxplot, distribution, spatial map)  -> exact, from the strain files
  * robot-to-robot min/max distance (2D centre distance)               -> from the rover trajectories
                                                                          (within ~0.01-0.06 m of the value
                                                                          recorded live)
  * min obstacle distance -> exact for the decentralized MAPPO approach (the env's own geometric distance).
                             The leader/follower approaches recorded a sensor-gated value that cannot be
                             rebuilt, so it is taken from the end-of-run report in the .log files when
                             available, otherwise NA.
  * success rate / collisions -> not stored per episode (they come from the simulator's contact and goal
                             flags); taken from the end-of-run report in the .log files when available,
                             otherwise NA. The "strain by outcome" plot needs them per episode, so it is NA
                             for rebuilt tests.

Tests whose comparison folder already holds recorded results (`<TEST>_episodes.npz`) are NOT recomputed (their
files are the ground truth and are left untouched): only the consolidated `_comparison_data.json` is added from
them. Use --rebuild to force recomputation from the raw files.
"""

import argparse
import glob
import importlib.util
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import matplotlib.cbook
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
LOGS_DIR = os.path.join(SRC_DIR, "logs")

ROVER_RADIUS = 0.178                      # env/*/kobuki/kobuki.py: ROVER_BASE.RADIUS
NA = "NA"
FILE_RE = re.compile(r"^(?P<test>.+)_ep(?P<ep>\d+)_(?P<kind>strain|trajectory)\.npz$")
GEOMETRIC_OBS_APPROACH_RE = re.compile(r"mappo", re.IGNORECASE)


# The experiment package's __init__ imports every experiment (simulator, agents...), so the recorder is
# loaded straight from its file instead.
def _load_recorder():
    path = os.path.join(SRC_DIR, "experiment", "RL_leader_and_PPO", "comparison_recorder.py")
    spec = importlib.util.spec_from_file_location("comparison_recorder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                     # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


recorder = _load_recorder()
ComparisonBuffer, EpisodeStats = recorder.ComparisonBuffer, recorder.EpisodeStats


class RebuiltBuffer(ComparisonBuffer):
    """ComparisonBuffer whose summary can carry values the episodes alone cannot give (log-derived / NA)."""

    def __init__(self, name):
        super().__init__(name)
        self.overrides = {}
        self.per_episode_outcomes = False               # success/collided of each episode are unknown

    def get_summary(self):
        summary = super().get_summary()
        summary.update(self.overrides)
        return summary


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def discover_tests(eval_dir):
    """{test: {episode: {"strain": path, "trajectory": path}}} from the raw per-episode files."""
    tests = {}
    for sub in ("strain", "trajectories"):
        for path in glob.glob(os.path.join(eval_dir, sub, "data", "*.npz")):
            m = FILE_RE.match(os.path.basename(path))
            if m:
                tests.setdefault(m["test"], {}).setdefault(int(m["ep"]), {})[m["kind"]] = path
    return tests


def parse_log_reports(eval_dir):
    """
    {test: [report, ...]} (oldest first) from the reports printed at the end of each comparison run in the
    approach's .log files. Only the fields that cannot be rebuilt from the raw files are kept.
    """
    reports = {}
    block_re = re.compile(r"=== Comparison results: (\S+) \((\d+) episodes\) ===(.*?)(?=\n\[|\Z)", re.DOTALL)
    for log in sorted(glob.glob(os.path.join(eval_dir, "*.log"))):
        with open(log, errors="replace") as f:
            text = f.read()
        for m in block_re.finditer(text):
            body = m[3]
            report = {"log": os.path.basename(log), "n_episodes": int(m[2])}
            obs = re.search(r"Mean min obstacle distance \(m\):\s*(\S+) \+/- (\S+)", body)
            succ = re.search(r"Success rate \(%\):\s*(\S+)\s+\((\d+)/(\d+)\)", body)
            if obs:
                report["obs"] = (float(obs[1]), float(obs[2]))
            if succ:
                report["success_rate"], report["n_success"] = float(succ[1]), int(succ[2])
            reports.setdefault(m[1], []).append(report)
    return reports


def find_topology(num_edges):
    """Cloth mesh (edges, reference particle layout) from any recorded run with the same edge count."""
    pattern = os.path.join(LOGS_DIR, "*", "evaluation", "metrics", "comparisons", "*", "*_strain_raw.npz")
    for path in sorted(glob.glob(pattern)):
        with np.load(path) as raw:
            if "edges" in raw and "edge_positions" in raw and raw["edges"].shape[0] == num_edges:
                return raw["edges"], raw["edge_positions"], os.path.relpath(path, LOGS_DIR)
    return None


# ---------------------------------------------------------------------------
# Raw episode data -> per-step signals
# ---------------------------------------------------------------------------
def trajectory_signals(path, with_obstacle_dist):
    """Per-step min/max robot distance and min obstacle distance (inf where not computable)."""
    z = np.load(path)
    pos = z["rover_trajectories"][:, :, :2].astype(np.float64)               # [T, R, 2]
    n = pos.shape[1]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)           # [T, R, R]
    dist[:, np.arange(n), np.arange(n)] = np.inf
    flat = dist.reshape(len(pos), -1)
    min_robot = flat.min(axis=1)
    max_robot = np.where(np.isinf(flat), -np.inf, flat).max(axis=1)

    min_obs = np.full(len(pos), np.inf)
    if with_obstacle_dist:
        parts = []
        if z["box_positions"].size:                      # boxes: distance to the rectangle, minus rover radius
            centres = z["box_positions"][0, :, :2]
            half = np.array([z["box_length"] / 2, z["box_width"] / 2])
            diff = pos[:, :, None] - centres[None, None]
            parts.append(np.linalg.norm(diff - np.clip(diff, -half, half), axis=-1) - ROVER_RADIUS)
        if z["cylinder_positions"].size:                 # cylinders: centre distance minus both radii
            centres = z["cylinder_positions"][0, :, :2]
            centre_dist = np.linalg.norm(pos[:, :, None] - centres[None, None], axis=-1)
            parts.append(centre_dist - ROVER_RADIUS - float(z["cyl_radius"]))
        if parts:
            min_obs = np.concatenate(parts, axis=-1).reshape(len(pos), -1).min(axis=1)
    return min_robot, max_robot, min_obs


def load_episode(paths, with_obstacle_dist):
    out = {"strain": None, "signals": None}
    if "strain" in paths:
        out["strain"] = np.load(paths["strain"])["strain"]
    if "trajectory" in paths:
        out["signals"] = trajectory_signals(paths["trajectory"], with_obstacle_dist)
    return out


# ---------------------------------------------------------------------------
# Consolidated data
# ---------------------------------------------------------------------------
def na(obj):
    """JSON-safe copy of `obj` with every NaN/inf replaced by "NA"."""
    if isinstance(obj, dict):
        return {k: na(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [na(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return na(obj.tolist())
    if isinstance(obj, np.generic):
        return na(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return NA
    return obj


def _is_na(v):
    return isinstance(v, str) or v is None or (isinstance(v, float) and not math.isfinite(v))


def outcomes_known(buffer):
    """Whether each episode's success/collision flag is known (recorded runs) and not a placeholder."""
    return getattr(buffer, "per_episode_outcomes", True)


def strain_plot_data(buffer, bins=80):
    """The data behind each strain plot, so they can be redrawn / overlaid across approaches later."""
    eps = buffer._episodes
    min_s = np.array([e.min_strain for e in eps], dtype=np.float64)
    max_s = np.array([e.max_strain for e in eps], dtype=np.float64)

    def box(values):
        values = values[~np.isnan(values)]
        if values.size == 0:
            return NA
        s = matplotlib.cbook.boxplot_stats(values, whis=1.5)[0]
        return {"n": int(values.size), "median": s["med"], "q1": s["q1"], "q3": s["q3"], "whisker_low": s["whislo"],
                "whisker_high": s["whishi"], "mean": s["mean"], "fliers": s["fliers"]}

    data = {"boxplot": {"min_strain": box(min_s), "max_strain": box(max_s)}}

    # outcome: per-episode max strain split by success / collision (needs per-episode outcomes)
    if outcomes_known(buffer) and np.any(~np.isnan(max_s)):
        success = np.array([e.success for e in eps], dtype=bool)
        collided = np.array([e.collided for e in eps], dtype=bool)
        valid = ~np.isnan(max_s)
        data["outcome"] = {"max_strain_success": max_s[valid & success], "max_strain_failure": max_s[valid & ~success],
                           "max_strain_collided": max_s[valid & collided],
                           "max_strain_collision_free": max_s[valid & ~collided]}
    else:
        data["outcome"] = NA

    if buffer._pooled_strain:
        pooled = np.concatenate(buffer._pooled_strain)
        density, edges = np.histogram(pooled, bins=bins, density=True)
        data["distribution"] = {"n_samples": int(pooled.size), "mean": float(pooled.mean()), "bin_edges": edges,
                                "density": density}
    else:
        data["distribution"] = NA

    if buffer._episode_mean_edge_strain and buffer._edges is not None and buffer._edge_positions is not None:
        edge_strain = np.stack(buffer._episode_mean_edge_strain).mean(axis=0)
        total = np.zeros(len(buffer._edge_positions))
        count = np.zeros(len(buffer._edge_positions))
        for end in (0, 1):
            np.add.at(total, buffer._edges[:, end], edge_strain)
            np.add.at(count, buffer._edges[:, end], 1)
        data["spatial_map"] = {"reduction": "mean", "n_episodes": len(buffer._episode_mean_edge_strain),
                               "edge_strain": edge_strain, "particle_strain": total / np.maximum(count, 1),
                               "particle_positions": buffer._edge_positions, "edges": buffer._edges}
    else:
        data["spatial_map"] = NA
    return data


def episode_arrays(buffer, episode_ids):
    eps = buffer._episodes
    arrays = {
        "episode_ids": np.asarray(episode_ids),
        "min_robot_dist": [e.min_robot_dist for e in eps], "max_robot_dist": [e.max_robot_dist for e in eps],
        "min_obs_dist": [e.min_obs_dist for e in eps], "min_strain": [e.min_strain for e in eps],
        "max_strain": [e.max_strain for e in eps], "initial_strain": [e.initial_strain for e in eps],
        "final_strain": [e.final_strain for e in eps], "episode_length": [e.episode_length for e in eps],
    }
    if outcomes_known(buffer):
        arrays["success"] = [e.success for e in eps]
        arrays["collided"] = [e.collided for e in eps]
    return arrays


# ---------------------------------------------------------------------------
# Text outputs
# ---------------------------------------------------------------------------
def build_report(summary, notes):
    def num(key, digits=4):
        v = summary.get(key)
        return NA if _is_na(v) else f"{v:.{digits}f}"

    def pm(mean_key, std_key, digits=4):
        return NA if _is_na(summary.get(mean_key)) or _is_na(summary.get(std_key)) \
            else f"{summary[mean_key]:.{digits}f} +/- {summary[std_key]:.{digits}f}"

    success = NA if _is_na(summary.get("success_rate")) else \
        f"{summary['success_rate']:.2f}  ({summary['n_success']}/{summary['n_episodes']})"
    lines = [
        f"=== Comparison results: {summary['name']} ({summary['n_episodes']} episodes) ===",
        f"Mean min robot distance (m):   {pm('mean_min_robot_dist', 'std_min_robot_dist')}",
        f"Mean max robot distance (m):   {pm('mean_max_robot_dist', 'std_max_robot_dist')}",
        f"Mean min obstacle distance (m):{pm('mean_min_obs_dist', 'std_min_obs_dist')}",
        f"Overall min robot distance (m):{num('overall_min_robot_dist')}",
        f"Overall max robot distance (m):{num('overall_max_robot_dist')}",
        f"Success rate (%):              {success}",
        f"Mean min strain:               {pm('mean_min_strain', 'std_min_strain')}",
        f"Mean max strain:               {pm('mean_max_strain', 'std_max_strain')}",
        f"Overall min strain:            {num('overall_min_strain')}",
        f"Overall max strain:            {num('overall_max_strain')}",
        f"Strain drift (initial->final, %):{pm('strain_drift_pct', 'strain_drift_pct_std', 2)}",
    ]
    lines += [f"Note: {n}" for n in notes]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# One test
# ---------------------------------------------------------------------------
def write_outputs(buffer, out_dir, test, approach, episode_ids, notes, sources, write_recorded_files):
    """Writes the report/table/plots/consolidated json (and, when `write_recorded_files`, the buffer files)."""
    os.makedirs(out_dir, exist_ok=True)
    summary = buffer.get_summary()
    summary["approach"] = approach

    if write_recorded_files:
        buffer.save(out_dir, filename=test)
        # the buffer stores unknown outcomes as False; drop them (and add the episode ids) instead of
        # leaving misleading values behind
        episodes_path = os.path.join(out_dir, f"{test}_episodes.npz")
        with np.load(episodes_path) as f:
            arrays = {k: f[k] for k in f.files}
        if not outcomes_known(buffer):
            arrays.pop("success"), arrays.pop("collided")
        arrays["episode_ids"] = np.asarray(episode_ids)
        np.savez(episodes_path, **arrays)

    plot_fns = {"strain_distribution": buffer.plot_strain_distribution,
                "strain_boxplot": buffer.plot_episode_strain_boxplot,
                "strain_spatial_map": buffer.plot_strain_spatial_map}
    if outcomes_known(buffer):                       # needs per-episode outcomes, NA otherwise
        plot_fns["strain_by_outcome"] = buffer.plot_strain_by_outcome
    plots = {"strain_by_outcome": NA}
    for key, plot_fn in plot_fns.items():
        if write_recorded_files:
            plot_fn(out_dir, filename=f"{test}_{key}")
        exists = os.path.exists(os.path.join(out_dir, f"{test}_{key}.png"))
        plots[key] = f"{test}_{key}.png" if exists else NA

    report = build_report(summary, notes)
    latex = buffer.to_latex_table(caption=f"Comparison results — {test}").replace("$---$", NA)

    data = {"name": test, "approach": approach, "summary": summary, "notes": notes, "sources": sources,
            "episodes": episode_arrays(buffer, episode_ids), "strain_plots": strain_plot_data(buffer),
            "plot_files": plots}
    outputs = {f"{test}_comparison_data.json": json.dumps(na(data)),
               f"{test}_summary.json": json.dumps(na(summary), indent=2),
               f"{test}_report.txt": report, f"{test}_table.tex": latex}
    for name, text in outputs.items():
        if write_recorded_files or name.endswith("_comparison_data.json"):
            with open(os.path.join(out_dir, name), "w") as f:
                f.write(text)
    print(report)


def rebuild_test(test, episodes, log_reports, approach, out_dir, obs_mode, workers):
    ids = sorted(episodes)
    geometric = obs_mode == "geometric" or (obs_mode == "auto" and bool(GEOMETRIC_OBS_APPROACH_RE.search(approach)))
    notes, sources = [], {"strain_files": sum("strain" in e for e in episodes.values()),
                          "trajectory_files": sum("trajectory" in e for e in episodes.values())}

    buffer = RebuiltBuffer(test)
    np.random.seed(0)                                   # reproducible pooled-strain subsampling
    committed, topology_src = [], None
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(ids), workers * 2):   # bounded prefetch: an episode's strain is tens of MB
            chunk = ids[start:start + workers * 2]
            for ep, data in zip(chunk, pool.map(lambda e: load_episode(episodes[e], geometric), chunk)):
                strain, sig = data["strain"], data["signals"]
                if strain is None and sig is None:
                    continue
                if strain is not None and buffer._edges is None and topology_src is None:
                    topology = find_topology(strain.shape[1])
                    if topology:
                        buffer.set_strain_topology(topology[0], topology[1])
                        topology_src = topology[2]
                buffer.commit(EpisodeStats.from_episode(
                    min_robot_dist_steps=torch.from_numpy(sig[0]) if sig else None,
                    max_robot_dist_steps=torch.from_numpy(sig[1]) if sig else None,
                    min_obs_dist_steps=torch.from_numpy(sig[2]) if sig else None,
                    strain_history=strain))
                if strain is not None:
                    buffer.add_strain_episode(strain)
                committed.append(ep)
            if sys.stdout.isatty():
                print(f"  {test}: {len(committed)}/{len(ids)} episodes", end="\r")
    print(f"  {test}: {len(committed)}/{len(ids)} episodes loaded")
    if not committed:
        return

    n = len(committed)
    if n != ids[-1] + 1:
        notes.append(f"episode ids are not contiguous: {len(set(range(ids[-1] + 1)) - set(committed))} of "
                     f"0..{ids[-1]} have no data (see 'episode_ids')")
    if sources["strain_files"] != n:
        notes.append(f"strain data available for {sources['strain_files']}/{n} episodes")
    if sources["trajectory_files"] != n:
        notes.append(f"trajectory data (robot distances) available for {sources['trajectory_files']}/{n} episodes")
    if topology_src:
        sources["strain_mesh_from"] = topology_src
        notes.append(f"strain spatial map uses the cloth mesh recorded in {topology_src} (the mesh is identical "
                     f"in every run; it is not stored in the per-episode strain files)")
    elif sources["strain_files"]:
        notes.append("cloth mesh not found in any recorded run: strain spatial map is NA")

    # values the episode files cannot give: use the end-of-run report of the same run, or NA
    nan = float("nan")
    report = next((r for r in reversed(log_reports.get(test, [])) if r["n_episodes"] == n), None)
    buffer.overrides = {"success_rate": nan, "n_success": nan, "n_collided": nan}
    if report and "success_rate" in report:
        buffer.overrides.update(success_rate=report["success_rate"], n_success=report["n_success"])
        sources["success_rate_from"] = report["log"]
        notes.append(f"success rate taken from the end-of-run report in {report['log']} (per-episode outcomes are "
                     f"not stored, so 'strain by outcome' is NA)")
    else:
        notes.append("success rate is NA: goal/collision flags are not stored in the raw files and no "
                     "end-of-run report of this run was found in the logs")
    if geometric:
        notes.append("min obstacle distance: geometric rover-obstacle distance from the trajectories")
    elif report and "obs" in report:
        buffer.overrides.update(mean_min_obs_dist=report["obs"][0], std_min_obs_dist=report["obs"][1])
        sources["obstacle_dist_from"] = report["log"]
        notes.append(f"min obstacle distance taken from the end-of-run report in {report['log']}")
    else:
        buffer.overrides.update(mean_min_obs_dist=nan, std_min_obs_dist=nan)
        notes.append("min obstacle distance is NA: it was recorded from the agents' sensor state and cannot be "
                     "rebuilt from the trajectories (use --obs-dist geometric for the geometric distance)")

    write_outputs(buffer, out_dir, test, approach, committed, notes, sources, write_recorded_files=True)


def consolidate_recorded_test(test, approach, recorded_dir, out_dir):
    """The test already has recorded results: keep them untouched and only add the consolidated json."""
    buffer = ComparisonBuffer.load(recorded_dir, filename=test, name=test)
    notes = ["recorded results (from the original evaluation run); the existing files were left untouched"]
    write_outputs(buffer, out_dir, test, approach, list(range(buffer.n_episodes)), notes,
                  {"recorded_files": f"{test}_episodes.npz / {test}_strain_raw.npz"}, write_recorded_files=False)


# ---------------------------------------------------------------------------
def main():
    global LOGS_DIR
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approach", nargs="*", help="only these logs/<APPROACH> folders")
    parser.add_argument("--test", nargs="*", help="only these tests (file prefixes, e.g. MAPPO_diamond)")
    parser.add_argument("--rebuild", action="store_true",
                        help="recompute tests that already have recorded results (overwrites their files)")
    parser.add_argument("--obs-dist", choices=("auto", "geometric", "na"), default="auto",
                        help="min obstacle distance: geometric from trajectories, or NA/log report (auto: "
                             "geometric for MAPPO approaches only)")
    parser.add_argument("--workers", type=int, default=4, help="parallel episode loaders")
    parser.add_argument("--logs-dir", default=LOGS_DIR,
                        help="folder holding one sub-folder per approach (default: src/logs; use src/logs/pretrained "
                             "for runs evaluated with the released weights)")
    parser.add_argument("--out-root", help="write to <out-root>/<APPROACH>/evaluation/metrics/comparisons/<TEST> "
                                           "instead of the logs folder (nothing in logs is touched)")
    args = parser.parse_args()
    LOGS_DIR = os.path.abspath(args.logs_dir)

    approaches = sorted(d for d in os.listdir(LOGS_DIR) if os.path.isdir(os.path.join(LOGS_DIR, d, "evaluation")))
    for approach in approaches:
        if args.approach and approach not in args.approach:
            continue
        eval_dir = os.path.join(LOGS_DIR, approach, "evaluation")
        tests = discover_tests(eval_dir)
        if not tests:
            continue
        log_reports = parse_log_reports(eval_dir)
        for test, episodes in sorted(tests.items()):
            if args.test and test not in args.test:
                continue
            recorded_dir = os.path.join(eval_dir, "metrics", "comparisons", test)
            out_dir = os.path.join(args.out_root or LOGS_DIR, approach, "evaluation", "metrics", "comparisons", test)
            recorded = os.path.exists(os.path.join(recorded_dir, f"{test}_episodes.npz"))
            print(f"\n##### {approach} / {test}  ->  {out_dir}")
            if recorded and not args.rebuild:
                consolidate_recorded_test(test, approach, recorded_dir, out_dir)
            else:
                rebuild_test(test, episodes, log_reports, approach, out_dir, args.obs_dist, args.workers)


if __name__ == "__main__":
    main()
