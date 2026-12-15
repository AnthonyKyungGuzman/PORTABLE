"""
ComparisonBuffer — aggregate per-episode robot/obstacle-distance and cloth-strain
statistics across an evaluation run, for comparing different algorithms/checkpoints
against each other on the same metrics.

Usage pattern
-------------
1. Create one `ComparisonBuffer(name=...)` at the start of the evaluation run.
2. At the end of every episode call `buffer.commit(episode_stats)` with an
   `EpisodeStats` built from that episode's data (see `EpisodeStats.from_episode`).
3. Once the run is done, call `buffer.get_summary()` for the aggregate metrics
   (mean +/- std, overall min/max, success rate, strain drift, ...), and/or
   `buffer.save(...)`/`buffer.to_latex_table(...)`/`buffer.to_text_report(...)`
   to persist the results under a name so multiple algorithms can be compared.

This file intentionally does not depend on `coord_layer_train.py`/`episode_recorder.py`
so it can be reused by any eval loop (leader+follower, decentralized, etc.) as long as
that loop can supply per-episode robot/obstacle distances, strain history, and a
success flag.
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# EpisodeStats — everything recorded for a single episode
# ---------------------------------------------------------------------------
@dataclass
class EpisodeStats:
    """Summary statistics for a single evaluation episode."""

    episode_length:   int   = 0
    success:          bool  = False
    collided:         bool  = False

    # robot-to-robot distance (m), over the episode
    min_robot_dist:   float = float("nan")   # episode-min of the per-step min distance
    max_robot_dist:   float = float("nan")   # episode-max of the per-step max distance

    # obstacle distance (m), over the episode (nan if obstacles were never detected)
    min_obs_dist:     float = float("nan")

    # cloth strain (dimensionless), over the episode
    min_strain:       float = float("nan")
    max_strain:       float = float("nan")
    initial_strain:   float = float("nan")   # mean strain at the first recorded step
    final_strain:     float = float("nan")   # mean strain at the last recorded step

    @classmethod
    def from_episode(
        cls,
        min_robot_dist_steps:  Optional[torch.Tensor] = None,  # (T,)
        max_robot_dist_steps:  Optional[torch.Tensor] = None,  # (T,)
        min_obs_dist_steps:    Optional[torch.Tensor] = None,  # (T,)  inf = no detection
        strain_history:        Optional[np.ndarray]   = None,  # (T, n_edges)
        success:                bool = False,
        collided:                bool = False,
    ) -> "EpisodeStats":
        stats = cls(success=success, collided=collided)

        if min_robot_dist_steps is not None and min_robot_dist_steps.numel() > 0:
            vals = min_robot_dist_steps.float()
            stats.min_robot_dist = float(vals.min())
            stats.episode_length = max(stats.episode_length, vals.shape[0])

        if max_robot_dist_steps is not None and max_robot_dist_steps.numel() > 0:
            vals = max_robot_dist_steps.float()
            vals = vals[vals != float("inf")]
            if vals.numel() > 0:
                stats.max_robot_dist = float(vals.max())

        if min_obs_dist_steps is not None and min_obs_dist_steps.numel() > 0:
            vals = min_obs_dist_steps.float()
            vals = vals[vals != float("inf")]
            if vals.numel() > 0:
                stats.min_obs_dist = float(vals.min())

        if strain_history is not None and strain_history.size > 0:
            stats.min_strain = float(strain_history.min())
            stats.max_strain = float(strain_history.max())
            stats.initial_strain = float(strain_history[0].mean())
            stats.final_strain = float(strain_history[-1].mean())
            stats.episode_length = max(stats.episode_length, strain_history.shape[0])

        return stats


# ---------------------------------------------------------------------------
# ComparisonBuffer
# ---------------------------------------------------------------------------
class ComparisonBuffer:
    """
    Stores one `EpisodeStats` per evaluated episode and aggregates them into
    the metrics needed to compare algorithms: mean +/- std of per-episode
    min/max robot distance, mean +/- std of per-episode min obstacle
    distance, overall (global) min/max robot distance, success rate, mean
    +/- std of per-episode min/max strain, overall min/max strain, and the
    percentage difference between initial and final cloth strain.
    """

    # Cap on how many raw strain samples are pooled per episode before histogramming
    # (idea #1) -- keeps memory bounded on long episodes / many episodes without
    # meaningfully changing the shape of the pooled distribution.
    MAX_POOLED_SAMPLES_PER_EPISODE = 20_000

    def __init__(self, name: str):
        self.name = name
        self._episodes: List[EpisodeStats] = []

        # ── raw data for distribution plots (ideas #1, #2, #5, #6) ─────────
        self._pooled_strain: List[np.ndarray] = []       # each: flattened (T*n_edges,) or subsampled
        self._episode_mean_edge_strain: List[np.ndarray] = []  # each: (n_edges,) time-mean per episode
        self._edge_positions: Optional[np.ndarray] = None      # (n_particles, 2or3) reference layout
        self._edges: Optional[np.ndarray] = None                # (n_edges, 2) particle index pairs

    # ── episode lifecycle ────────────────────────────────────────────────

    def commit(self, stats: EpisodeStats):
        self._episodes.append(stats)

    def add_strain_episode(self, strain_history: np.ndarray):
        """
        Feeds one episode's raw per-step, per-edge strain (shape [T, n_edges])
        into the buffer's distribution accumulators:
          - a (sub-sampled) flat pool of every strain value seen this episode,
            for the pooled strain distribution across all episodes (idea #1).
          - this episode's time-mean per edge, for the aggregate spatial map
            averaged across episodes (idea #5).

        Safe to call once per episode; a no-op if `strain_history` is empty.
        """
        if strain_history is None or strain_history.size == 0:
            return

        flat = strain_history.reshape(-1)
        if flat.shape[0] > self.MAX_POOLED_SAMPLES_PER_EPISODE:
            idx = np.random.choice(flat.shape[0], size=self.MAX_POOLED_SAMPLES_PER_EPISODE, replace=False)
            flat = flat[idx]
        self._pooled_strain.append(flat.astype(np.float32))

        self._episode_mean_edge_strain.append(strain_history.mean(axis=0).astype(np.float32))

    def set_strain_topology(self, edges: np.ndarray, reference_positions: np.ndarray):
        """
        Records the cloth mesh topology (edge -> particle index pairs) and a
        reference particle layout (e.g. the rest/initial positions) used to
        plot the aggregate per-edge strain map across episodes (idea #5).
        Topology and rest layout are the same every episode, so this only
        needs to be called once (subsequent calls overwrite, which is a no-op
        in practice since the mesh doesn't change between episodes).
        """
        self._edges = np.asarray(edges)
        self._edge_positions = np.asarray(reference_positions)

    @property
    def n_episodes(self) -> int:
        return len(self._episodes)

    # ── aggregation ──────────────────────────────────────────────────────

    @staticmethod
    def _mean_std(values: List[float]):
        clean = [v for v in values if v == v]  # drop NaNs
        if not clean:
            return float("nan"), float("nan")
        arr = np.asarray(clean, dtype=np.float64)
        std = float(arr.std(ddof=1)) if len(clean) > 1 else 0.0
        return float(arr.mean()), std

    def get_summary(self) -> Dict[str, float]:
        """
        Returns a flat dict with the requested comparison metrics:

          mean_min_robot_dist / std_min_robot_dist
          mean_max_robot_dist / std_max_robot_dist
          mean_min_obs_dist   / std_min_obs_dist
          overall_min_robot_dist
          overall_max_robot_dist
          success_rate                       (%)
          mean_min_strain / std_min_strain
          mean_max_strain / std_max_strain
          overall_min_strain
          overall_max_strain
          strain_drift_pct                   (%, (final-initial)/|initial| averaged per episode)
          n_episodes / n_success / n_collided
        """
        n = self.n_episodes
        summary: Dict[str, float] = {"name": self.name, "n_episodes": n}

        min_r = [e.min_robot_dist for e in self._episodes]
        max_r = [e.max_robot_dist for e in self._episodes]
        min_o = [e.min_obs_dist for e in self._episodes]
        min_s = [e.min_strain for e in self._episodes]
        max_s = [e.max_strain for e in self._episodes]

        summary["mean_min_robot_dist"], summary["std_min_robot_dist"] = self._mean_std(min_r)
        summary["mean_max_robot_dist"], summary["std_max_robot_dist"] = self._mean_std(max_r)
        summary["mean_min_obs_dist"],   summary["std_min_obs_dist"]   = self._mean_std(min_o)
        summary["mean_min_strain"],     summary["std_min_strain"]     = self._mean_std(min_s)
        summary["mean_max_strain"],     summary["std_max_strain"]     = self._mean_std(max_s)

        finite_min_r = [v for v in min_r if v == v]
        finite_max_r = [v for v in max_r if v == v]
        finite_min_s = [v for v in min_s if v == v]
        finite_max_s = [v for v in max_s if v == v]

        summary["overall_min_robot_dist"] = float(np.min(finite_min_r)) if finite_min_r else float("nan")
        summary["overall_max_robot_dist"] = float(np.max(finite_max_r)) if finite_max_r else float("nan")
        summary["overall_min_strain"]     = float(np.min(finite_min_s)) if finite_min_s else float("nan")
        summary["overall_max_strain"]     = float(np.max(finite_max_s)) if finite_max_s else float("nan")

        # ── strain drift: % change from initial to final strain, per episode, averaged ──
        drifts = []
        for e in self._episodes:
            if e.initial_strain == e.initial_strain and e.final_strain == e.final_strain:
                denom = abs(e.initial_strain) if abs(e.initial_strain) > 1e-8 else 1e-8
                drifts.append((e.final_strain - e.initial_strain) / denom * 100.0)
        summary["strain_drift_pct"], summary["strain_drift_pct_std"] = self._mean_std(drifts)

        n_success = sum(1 for e in self._episodes if e.success)
        n_collided = sum(1 for e in self._episodes if e.collided)
        summary["n_success"] = n_success
        summary["n_collided"] = n_collided
        summary["success_rate"] = (n_success / n * 100.0) if n > 0 else float("nan")

        return summary

    # ── persistence ──────────────────────────────────────────────────────

    def save(self, directory: str, filename: str = None):
        """
        Saves the raw per-episode stats, the aggregate summary, and (if
        present) the raw strain-distribution data to disk:
          - <filename>_summary.json  : aggregate metrics (get_summary())
          - <filename>_episodes.npz  : per-episode scalar arrays
          - <filename>_strain_raw.npz: pooled strain samples, per-episode
            per-edge means, and mesh topology/reference layout -- everything
            plot_strain_distribution()/plot_episode_strain_boxplot()/
            plot_strain_spatial_map()/plot_strain_by_outcome() need, so they
            can be regenerated later via `ComparisonBuffer.load(...)` without
            re-running the simulation. Only written if strain data was ever
            recorded (`add_strain_episode()` was called at least once).
        """
        os.makedirs(directory, exist_ok=True)
        filename = filename or self.name

        summary = self.get_summary()
        with open(os.path.join(directory, f"{filename}_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        per_episode = {
            "min_robot_dist": np.array([e.min_robot_dist for e in self._episodes]),
            "max_robot_dist": np.array([e.max_robot_dist for e in self._episodes]),
            "min_obs_dist":   np.array([e.min_obs_dist for e in self._episodes]),
            "min_strain":     np.array([e.min_strain for e in self._episodes]),
            "max_strain":     np.array([e.max_strain for e in self._episodes]),
            "initial_strain": np.array([e.initial_strain for e in self._episodes]),
            "final_strain":   np.array([e.final_strain for e in self._episodes]),
            "success":        np.array([e.success for e in self._episodes]),
            "collided":       np.array([e.collided for e in self._episodes]),
            "episode_length": np.array([e.episode_length for e in self._episodes]),
        }
        np.savez(os.path.join(directory, f"{filename}_episodes.npz"), **per_episode)

        saved_paths = f"{filename}_summary.json / _episodes.npz"

        if self._pooled_strain or self._episode_mean_edge_strain:
            # Pooled strain: ragged (each episode may have subsampled to a different
            # length), so store as one concatenated array + per-episode boundary
            # offsets rather than an object array (keeps it a portable, non-pickle npz).
            pooled_concat = (np.concatenate(self._pooled_strain)
                              if self._pooled_strain else np.array([], dtype=np.float32))
            pooled_lengths = np.array([a.shape[0] for a in self._pooled_strain], dtype=np.int64)

            raw = {
                "pooled_strain_concat":   pooled_concat,
                "pooled_strain_lengths":  pooled_lengths,
                "episode_mean_edge_strain": (
                    np.stack(self._episode_mean_edge_strain, axis=0)
                    if self._episode_mean_edge_strain else np.zeros((0, 0), dtype=np.float32)
                ),
            }
            if self._edges is not None:
                raw["edges"] = self._edges
            if self._edge_positions is not None:
                raw["edge_positions"] = self._edge_positions

            np.savez(os.path.join(directory, f"{filename}_strain_raw.npz"), **raw)
            saved_paths += " / _strain_raw.npz"

        print(f"ComparisonBuffer '{self.name}': saved {self.n_episodes} episodes -> "
              f"{directory}/{saved_paths}")

        return summary

    @classmethod
    def load(cls, directory: str, filename: str = None, name: str = None) -> "ComparisonBuffer":
        """
        Reconstructs a `ComparisonBuffer` from files written by `save()`, so
        the strain distribution plots (and the summary/report/table) can be
        regenerated purely from saved data, with no simulator involved:

            buffer = ComparisonBuffer.load(out_dir, comparison_name)
            buffer.plot_strain_distribution(out_dir)
            buffer.plot_episode_strain_boxplot(out_dir)
            buffer.plot_strain_spatial_map(out_dir)
            buffer.plot_strain_by_outcome(out_dir)

        `<filename>_episodes.npz` is required; `<filename>_strain_raw.npz` is
        optional (only present if strain was recorded during the run) -- its
        absence just means the strain-distribution plots will be skipped.
        """
        filename = filename or name or "comparison"
        episodes_path = os.path.join(directory, f"{filename}_episodes.npz")
        if not os.path.exists(episodes_path):
            raise FileNotFoundError(
                f"ComparisonBuffer.load: no '{filename}_episodes.npz' found in {directory}"
            )

        buffer = cls(name=name or filename)

        with np.load(episodes_path) as ep:
            n = len(ep["min_robot_dist"]) if "min_robot_dist" in ep else 0
            for i in range(n):
                stats = EpisodeStats(
                    episode_length=int(ep["episode_length"][i]) if "episode_length" in ep else 0,
                    success=bool(ep["success"][i]) if "success" in ep else False,
                    collided=bool(ep["collided"][i]) if "collided" in ep else False,
                    min_robot_dist=float(ep["min_robot_dist"][i]) if "min_robot_dist" in ep else float("nan"),
                    max_robot_dist=float(ep["max_robot_dist"][i]) if "max_robot_dist" in ep else float("nan"),
                    min_obs_dist=float(ep["min_obs_dist"][i]) if "min_obs_dist" in ep else float("nan"),
                    min_strain=float(ep["min_strain"][i]) if "min_strain" in ep else float("nan"),
                    max_strain=float(ep["max_strain"][i]) if "max_strain" in ep else float("nan"),
                    initial_strain=float(ep["initial_strain"][i]) if "initial_strain" in ep else float("nan"),
                    final_strain=float(ep["final_strain"][i]) if "final_strain" in ep else float("nan"),
                )
                buffer.commit(stats)

        raw_path = os.path.join(directory, f"{filename}_strain_raw.npz")
        if os.path.exists(raw_path):
            with np.load(raw_path) as raw:
                if "pooled_strain_concat" in raw and "pooled_strain_lengths" in raw:
                    offset = 0
                    for length in raw["pooled_strain_lengths"]:
                        length = int(length)
                        buffer._pooled_strain.append(raw["pooled_strain_concat"][offset:offset + length])
                        offset += length

                if "episode_mean_edge_strain" in raw and raw["episode_mean_edge_strain"].size > 0:
                    buffer._episode_mean_edge_strain = list(raw["episode_mean_edge_strain"])

                if "edges" in raw and "edge_positions" in raw:
                    buffer.set_strain_topology(edges=raw["edges"], reference_positions=raw["edge_positions"])

        print(f"ComparisonBuffer '{buffer.name}': loaded {buffer.n_episodes} episodes <- "
              f"{directory}/{filename}_episodes.npz"
              + (" / _strain_raw.npz" if os.path.exists(raw_path) else ""))

        return buffer

    # ── strain distribution plots ───────────────────────────────────────

    def plot_strain_distribution(
        self,
        directory: str,
        filename: str = None,
        bins: int = 80,
        show: bool = False,
        dpi: int = 300,
    ):
        """
        Idea #1 -- pooled strain histogram across every recorded step of every
        episode. Answers "what does the cloth strain distribution look like
        over the whole evaluation run", as opposed to a single episode.
        Requires `add_strain_episode()` to have been called at least once.
        """
        if not self._pooled_strain:
            return None

        os.makedirs(directory, exist_ok=True)
        filename = filename or f"{self.name}_strain_distribution"

        pooled = np.concatenate(self._pooled_strain)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(pooled, bins=bins, color="#2980b9", alpha=0.85, density=True)
        ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.axvline(float(pooled.mean()), color="#c0392b", linewidth=1.5,
                   label=f"mean = {pooled.mean():.4f}")
        ax.set_title(f"Pooled Strain Distribution — {self.name} "
                     f"({len(self._pooled_strain)} episodes, {pooled.size} samples)")
        ax.set_xlabel("Strain (dimensionless)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(directory, filename)
        fig.savefig(out_path + ".png", dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

        return out_path + ".png"

    def plot_episode_strain_boxplot(
        self,
        directory: str,
        filename: str = None,
        show: bool = False,
        dpi: int = 300,
    ):
        """
        Idea #2 -- boxplot of per-episode min/max strain across all episodes,
        showing episode-to-episode variability (which episodes were unusually
        taut/slack) on top of the aggregate mean +/- std already reported.
        """
        min_s = np.array([e.min_strain for e in self._episodes], dtype=np.float64)
        max_s = np.array([e.max_strain for e in self._episodes], dtype=np.float64)
        min_s = min_s[~np.isnan(min_s)]
        max_s = max_s[~np.isnan(max_s)]

        if min_s.size == 0 and max_s.size == 0:
            return None

        os.makedirs(directory, exist_ok=True)
        filename = filename or f"{self.name}_strain_boxplot"

        fig, ax = plt.subplots(figsize=(5, 5))
        data = [v for v in (min_s, max_s) if v.size > 0]
        labels = [l for l, v in zip(["min strain", "max strain"], (min_s, max_s)) if v.size > 0]
        bp = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)
        colors = ["#2980b9", "#c0392b"][:len(data)]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)

        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_title(f"Per-episode Strain Range — {self.name} ({len(data[0]) if data else 0} episodes)")
        ax.set_ylabel("Strain (dimensionless)")
        ax.grid(True, linestyle="--", alpha=0.3, axis="y")

        plt.tight_layout()
        out_path = os.path.join(directory, filename)
        fig.savefig(out_path + ".png", dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

        return out_path + ".png"

    def plot_strain_spatial_map(
        self,
        directory: str,
        filename: str = None,
        show: bool = False,
        dpi: int = 300,
        reduction: str = "mean",
    ):
        """
        Idea #5 -- aggregate per-edge strain (averaged, or max'd, across every
        episode's per-episode time-mean) mapped onto the cloth's reference
        particle layout. Shows which part of the cloth is structurally most
        stressed across the whole evaluation run, rather than a single
        episode/timestep. Requires `set_strain_topology()` and at least one
        `add_strain_episode()` call.

        Args:
            reduction: "mean" or "max" -- how to combine per-episode means
                across episodes into the final per-edge value plotted.
        """
        if not self._episode_mean_edge_strain or self._edges is None or self._edge_positions is None:
            return None

        os.makedirs(directory, exist_ok=True)
        filename = filename or f"{self.name}_strain_spatial_map"

        stacked = np.stack(self._episode_mean_edge_strain, axis=0)  # (n_episodes, n_edges)
        if reduction == "max":
            edge_strain = np.abs(stacked).max(axis=0) * np.sign(stacked.mean(axis=0))
        else:
            edge_strain = stacked.mean(axis=0)

        positions = self._edge_positions
        n_particles = positions.shape[0]
        particle_strain_sum = np.zeros(n_particles, dtype=np.float64)
        particle_strain_count = np.zeros(n_particles, dtype=np.float64)
        for e_idx, (v1, v2) in enumerate(self._edges):
            particle_strain_sum[v1] += edge_strain[e_idx]
            particle_strain_sum[v2] += edge_strain[e_idx]
            particle_strain_count[v1] += 1
            particle_strain_count[v2] += 1
        particle_strain_count[particle_strain_count == 0] = 1
        particle_strain = particle_strain_sum / particle_strain_count

        vmax = np.abs(particle_strain).max()
        vmax = vmax if vmax > 0 else 1e-6

        fig, ax = plt.subplots(figsize=(6, 6))
        sc = ax.scatter(
            positions[:, 0], positions[:, 1],
            c=particle_strain, cmap="coolwarm", vmin=-vmax, vmax=vmax, s=18, zorder=2,
        )
        ax.set_aspect("equal")
        ax.set_title(f"Aggregate Strain Map ({reduction}) — {self.name} "
                     f"({stacked.shape[0]} episodes)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(True, linestyle="--", alpha=0.3)
        fig.colorbar(sc, ax=ax, label="Avg. particle strain")

        plt.tight_layout()
        out_path = os.path.join(directory, filename)
        fig.savefig(out_path + ".png", dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

        return out_path + ".png"

    def plot_strain_by_outcome(
        self,
        directory: str,
        filename: str = None,
        bins: int = 40,
        show: bool = False,
        dpi: int = 300,
    ):
        """
        Idea #6 -- overlaid histograms of per-episode max strain, split by
        episode outcome (success vs. failure, collided vs. collision-free),
        to see whether high strain correlates with worse outcomes.
        """
        max_s = np.array([e.max_strain for e in self._episodes], dtype=np.float64)
        success = np.array([e.success for e in self._episodes], dtype=bool)
        collided = np.array([e.collided for e in self._episodes], dtype=bool)

        valid = ~np.isnan(max_s)
        if valid.sum() == 0:
            return None

        os.makedirs(directory, exist_ok=True)
        filename = filename or f"{self.name}_strain_by_outcome"

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

        # ── success vs. failure ──────────────────────────────────────────
        ax = axes[0]
        succ_vals = max_s[valid & success]
        fail_vals = max_s[valid & ~success]
        if succ_vals.size > 0:
            ax.hist(succ_vals, bins=bins, alpha=0.6, color="#1d8f5c",
                    label=f"success (n={succ_vals.size})", density=True)
        if fail_vals.size > 0:
            ax.hist(fail_vals, bins=bins, alpha=0.6, color="#c0392b",
                    label=f"failure (n={fail_vals.size})", density=True)
        ax.set_title("Max strain by episode outcome")
        ax.set_xlabel("Max strain (episode)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)

        # ── collision vs. collision-free ─────────────────────────────────
        ax = axes[1]
        coll_vals = max_s[valid & collided]
        clean_vals = max_s[valid & ~collided]
        if clean_vals.size > 0:
            ax.hist(clean_vals, bins=bins, alpha=0.6, color="#2980b9",
                    label=f"collision-free (n={clean_vals.size})", density=True)
        if coll_vals.size > 0:
            ax.hist(coll_vals, bins=bins, alpha=0.6, color="#e67e22",
                    label=f"collided (n={coll_vals.size})", density=True)
        ax.set_title("Max strain by collision outcome")
        ax.set_xlabel("Max strain (episode)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)

        fig.suptitle(f"{self.name} — strain vs. episode outcome ({valid.sum()} episodes)")
        plt.tight_layout()
        out_path = os.path.join(directory, filename)
        fig.savefig(out_path + ".png", dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

        return out_path + ".png"

    # ── reporting ────────────────────────────────────────────────────────

    def to_text_report(self) -> str:
        s = self.get_summary()

        def _pm(mu_key, sd_key, digits=4):
            mu, sd = s.get(mu_key, float("nan")), s.get(sd_key, float("nan"))
            return f"{mu:.{digits}f} +/- {sd:.{digits}f}"

        lines = [
            f"=== Comparison results: {s['name']} ({s['n_episodes']} episodes) ===",
            f"Mean min robot distance (m):   {_pm('mean_min_robot_dist', 'std_min_robot_dist')}",
            f"Mean max robot distance (m):   {_pm('mean_max_robot_dist', 'std_max_robot_dist')}",
            f"Mean min obstacle distance (m):{_pm('mean_min_obs_dist', 'std_min_obs_dist')}",
            f"Overall min robot distance (m):{s['overall_min_robot_dist']:.4f}",
            f"Overall max robot distance (m):{s['overall_max_robot_dist']:.4f}",
            f"Success rate (%):              {s['success_rate']:.2f}  ({s['n_success']}/{s['n_episodes']})",
            f"Mean min strain:               {_pm('mean_min_strain', 'std_min_strain')}",
            f"Mean max strain:               {_pm('mean_max_strain', 'std_max_strain')}",
            f"Overall min strain:            {s['overall_min_strain']:.4f}",
            f"Overall max strain:            {s['overall_max_strain']:.4f}",
            f"Strain drift (initial->final, %):{s['strain_drift_pct']:.2f} +/- {s['strain_drift_pct_std']:.2f}",
        ]
        return "\n".join(lines)

    def to_latex_table(self, caption: str = None, label: str = None, digits: int = 4) -> str:
        s = self.get_summary()
        caption = caption or f"Comparison results — {self.name}"
        label = label or f"tab:comparison_{self.name}"

        BS, DBS = "\\", "\\\\"

        def _f(v, d=digits):
            if v != v:  # NaN
                return "---"
            return f"{v:.{d}f}"

        def _row(display, mu, sd):
            return f"        {display} & ${_f(mu)}$ & ${_f(sd)}$ {DBS}"

        def _wide(display, val):
            return f"        {display} & {BS}multicolumn{{2}}{{c}}{{${val}$}} {DBS}"

        rows = [
            ("Mean min robot distance (m)", s["mean_min_robot_dist"], s["std_min_robot_dist"]),
            ("Mean max robot distance (m)", s["mean_max_robot_dist"], s["std_max_robot_dist"]),
            ("Mean min obstacle distance (m)", s["mean_min_obs_dist"], s["std_min_obs_dist"]),
            ("Mean min strain", s["mean_min_strain"], s["std_min_strain"]),
            ("Mean max strain", s["mean_max_strain"], s["std_max_strain"]),
        ]

        lines = [
            f"{BS}begin{{table}}[ht]",
            f"    {BS}centering",
            f"    {BS}caption{{{caption}}}",
            f"    {BS}label{{{label}}}",
            f"    {BS}begin{{tabular}}{{lcc}}",
            f"        {BS}toprule",
            f"        {BS}textbf{{Metric}} & {BS}textbf{{Mean}} & {BS}textbf{{Std}} {DBS}",
            f"        {BS}midrule",
        ]
        for display, mu, sd in rows:
            lines.append(_row(display, mu, sd))

        lines.append(f"        {BS}midrule")
        lines.append(_wide("Overall min robot distance (m)", _f(s["overall_min_robot_dist"])))
        lines.append(_wide("Overall max robot distance (m)", _f(s["overall_max_robot_dist"])))
        lines.append(_wide("Overall min strain", _f(s["overall_min_strain"])))
        lines.append(_wide("Overall max strain", _f(s["overall_max_strain"])))
        lines.append(_wide("Strain drift, initial to final (\\%)", _f(s["strain_drift_pct"], 2)))
        lines.append(_wide("Success rate (\\%)", _f(s["success_rate"], 2)))
        lines += [
            f"        {BS}bottomrule",
            f"    {BS}end{{tabular}}",
            f"{BS}end{{table}}",
        ]
        return "\n".join(lines)
