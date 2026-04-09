"""
Experiment Buffer — collect the first N episode trajectories regardless of outcome
================================================================
Usage pattern
-------------
1. Create one `EpisodeTracker` per parallel env at the start of each episode.
2. At every timestep call `tracker.record(env_idx, info)` for each env.
3. At the end of an episode decide success/failure per env and call
   `buffer.commit(tracker)` for each env at the end of the episode.
4. Once `buffer.is_full()` (or whenever you like) call `buffer.get()` to
   retrieve a dict of stacked tensors ready for plotting.

Tracked metrics (all sourced from the `info` dict returned by
`coordinate_multi_robot`):
  - min_robot_dist   : (n_episodes, T) float
  - max_robot_dist   : (n_episodes, T) float
  - min_obs_dist     : (n_episodes, T) float   (inf = no obstacle that step)
  - formation_violated : (n_episodes, T) bool
  - goal_reached       : (n_episodes, T) bool
  - obstacle_replaced  : (n_episodes, T, n_envs*n_agents) bool

Any additional scalar-per-env key found in `info` is recorded automatically.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any


# ---------------------------------------------------------------------------
# Keys that are scalar-per-env  →  stored as (n_episodes, T) tensors.
# Keys that are per-agent        →  stored as (n_episodes, T, n_agents) tensors.
# Everything else is ignored silently.
# ---------------------------------------------------------------------------
_PER_ENV_KEYS = {
    "min_robot_dist",
    "max_robot_dist",
    "min_obs_dist",
    "formation_violated",
    "goal_reached",
}


# ---------------------------------------------------------------------------
# EpisodeTracker  — accumulates one episode for ONE environment
# ---------------------------------------------------------------------------
class EpisodeTracker:
    """
    Accumulates `info` dicts step-by-step for a single environment index.

    Parameters
    ----------
    env_idx : int   — which parallel env this tracker belongs to
    """

    def __init__(self, env_idx: int):
        self.env_idx   = env_idx
        self.collided  = False          # set True via mark_collision(); freezes recording
        self._steps: List[Dict[str, Any]] = []

    def mark_collision(self):
        """
        Call whenever a collision is detected for this environment.
        All subsequent calls to `record` will be silently ignored —
        the trajectory is frozen at the last pre-collision step.
        Can be called multiple times safely.
        """
        self.collided = True

    def record(self, info: dict):
        """
        Call once per timestep.  Slices out `env_idx` from every tensor so
        only this environment's data is stored.

        No-op if `mark_collision` has already been called.

        Parameters
        ----------
        info : dict returned by `coordinate_multi_robot`
                Keys may have shapes (n_envs,) or (n_envs * n_agents,).
                If `info` is empty (coordinate=False mode) the step is still
                recorded as an empty snapshot so timestep indices stay aligned.
        """
        if self.collided:
            return

        snapshot: Dict[str, torch.Tensor] = {}

        for key, val in info.items():
            if not isinstance(val, torch.Tensor):
                continue

            if key in _PER_ENV_KEYS:
                # shape (n_envs,)  →  scalar, moved to CPU
                snapshot[key] = val[self.env_idx].cpu().clone()

        self._steps.append(snapshot)

    @property
    def n_steps(self) -> int:
        return len(self._steps)

    def as_dict(self) -> Dict[str, torch.Tensor]:
        """
        Stack accumulated steps into tensors of shape (T,) or (T, n_agents).
        Returns an empty dict if nothing was recorded.
        """
        if not self._steps or not self._steps[0]:
            return {}

        result: Dict[str, torch.Tensor] = {}
        keys = self._steps[0].keys()

        for key in keys:
            tensors = [s[key] for s in self._steps if key in s]
            if not tensors:
                continue
            stacked = torch.stack(tensors, dim=0)   # (T,) or (T, n_agents)
            result[key] = stacked

        return result


# ---------------------------------------------------------------------------
# EpisodeBuffer  — stores the first N episodes regardless of outcome
# ---------------------------------------------------------------------------
class EpisodeBuffer:
    """
    Stores the first `target_n` episode trajectories unconditionally —
    success or failure makes no difference.

    Parameters
    ----------
    target_n : int
        How many episodes to collect before the buffer is "full".
        Calls to `commit` after the buffer is full are silently ignored so
        the loop can keep running without extra guards.
    """

    def __init__(self, target_n: int):
        self.target_n = target_n
        self._episodes: List[Dict[str, torch.Tensor]] = []   # one dict per episode

    # ── episode lifecycle ─────────────────────────────────────────────────────

    def commit(self, tracker: EpisodeTracker):
        """
        Store this episode's trajectory.  Ignored if the buffer is already full.

        The tracker's ``collided`` flag is stored as a scalar boolean inside
        the episode dict under the key ``"collided"`` so it travels with the
        data through ``save`` / ``load`` and is available in ``get_summary``.

        Parameters
        ----------
        tracker : EpisodeTracker  whose episode just ended (any outcome)
        """
        if self.is_full():
            return
        episode_data = tracker.as_dict()
        if episode_data:
            episode_data["collided"] = torch.tensor(tracker.collided, device="cpu")
            self._episodes.append(episode_data)

    # ── queries ───────────────────────────────────────────────────────────────

    def is_full(self) -> bool:
        """True once `target_n` episodes have been committed."""
        return len(self._episodes) >= self.target_n

    @property
    def n_episodes(self) -> int:
        return len(self._episodes)

    # ── retrieval ─────────────────────────────────────────────────────────────

    def get(self) -> Dict[str, torch.Tensor]:
        """
        Return all stored trajectories stacked into a single dict.

        Episodes with different lengths are padded with NaN (floats) or False
        (bools) so the output tensors are rectangular.

        Scalar per-episode values (e.g. ``"collided"``) are stacked directly
        into a 1-D tensor of shape (n_episodes,) and are never padded.

        Returns
        -------
        data : dict
            Trajectory keys : shape (n_episodes, T_max) or
                                    (n_episodes, T_max, n_agents)
            Scalar keys      : shape (n_episodes,)
            where T_max is the longest stored episode.
        """
        if not self._episodes:
            return {}

        # collect all keys present across episodes
        all_keys = set()
        for ep in self._episodes:
            all_keys.update(ep.keys())

        # split keys into time-series (ndim >= 1) and scalars (ndim == 0)
        scalar_keys = {
            k for k in all_keys
            if any(k in ep and ep[k].ndim == 0 for ep in self._episodes)
        }
        series_keys = all_keys - scalar_keys

        data: Dict[str, torch.Tensor] = {}

        # ── scalar keys: stack directly, no padding needed ────────────────────
        for key in sorted(scalar_keys):
            vals = [ep[key] for ep in self._episodes if key in ep]
            if vals:
                data[key] = torch.stack(vals, dim=0)   # (n_episodes,)

        # ── time-series keys: pad shorter episodes to T_max ───────────────────
        if series_keys:
            T_max = max(
                ep[k].shape[0]
                for ep in self._episodes
                for k in series_keys
                if k in ep
            )

            for key in sorted(series_keys):
                slices = []
                for ep in self._episodes:
                    if key not in ep:
                        continue
                    t = ep[key]          # (T,) or (T, n_agents)
                    pad_len = T_max - t.shape[0]

                    if pad_len > 0:
                        pad_shape = (pad_len,) + t.shape[1:]
                        pad = (torch.zeros(pad_shape, dtype=torch.bool)
                               if t.dtype == torch.bool
                               else torch.full(pad_shape, float("nan"), dtype=t.dtype))
                        t = torch.cat([t, pad], dim=0)

                    slices.append(t)

                if slices:
                    data[key] = torch.stack(slices, dim=0)   # (n_episodes, T_max, ...)

        return data

    def get_summary(self) -> Dict[str, torch.Tensor]:
        """
        Returns per-episode and aggregate scalar summaries.

        Per-episode vectors  (n_episodes,)
        -----------------------------------
        "episode_length"           : long
        "mean_min_robot_dist"      : float  — per-episode mean of min pairwise dist
        "mean_max_robot_dist"      : float  — per-episode mean of max pairwise dist
        "formation_violation_rate" : float  — fraction of steps where rule fired [0,1]
        "collided"                 : bool   — True if episode ended in collision

        Aggregate scalars  ()
        ----------------------
        "mean_episode_length"      : float
        "std_episode_length"       : float
        "mean_of_mean_min_dist"    : float  — mean  across episodes of mean_min_robot_dist
        "std_of_mean_min_dist"     : float  — std   across episodes of mean_min_robot_dist
        "mean_of_mean_max_dist"    : float
        "std_of_mean_max_dist"     : float
        "mean_violation_rate"      : float
        "std_violation_rate"       : float
        "overall_min_robot_dist"   : float  — global minimum pairwise distance seen
        "overall_max_robot_dist"   : float  — global maximum pairwise distance seen
        "overall_min_obs_dist"     : float  — global minimum obstacle distance seen
        "n_collided"               : long
        "n_clean"                  : long
        "collision_rate"           : float  [0, 1]
        "clean_rate"               : float  [0, 1]
        """
        summary: Dict[str, torch.Tensor] = {}

        lengths       = []
        mean_min_r    = []
        mean_max_r    = []
        viol_rate     = []
        collided_flags= []
        all_min_r     = []   # every per-step value across all episodes
        all_max_r     = []
        all_min_o     = []   # finite obstacle distances across all episodes

        for ep in self._episodes:
            # ── episode length (robust against scalar keys) ───────────────────
            _ref = ep.get("min_robot_dist")
            if _ref is None:
                _ref = next((v for v in ep.values() if v.ndim >= 1), None)
            lengths.append(_ref.shape[0] if _ref is not None and _ref.ndim >= 1 else 0)

            # ── per-episode means ─────────────────────────────────────────────
            if "min_robot_dist" in ep:
                vals = ep["min_robot_dist"].float()
                mean_min_r.append(vals.mean())
                all_min_r.append(vals)

            if "max_robot_dist" in ep:
                vals = ep["max_robot_dist"].float()
                mean_max_r.append(vals.mean())
                all_max_r.append(vals)

            if "formation_violated" in ep:
                viol_rate.append(ep["formation_violated"].float().mean())

            if "min_obs_dist" in ep:
                finite = ep["min_obs_dist"].float()
                finite = finite[finite != float("inf")]
                if finite.numel() > 0:
                    all_min_o.append(finite)

            collided_flags.append(ep.get("collided", torch.tensor(False, device="cpu")))

        def _stack(lst):
            return torch.stack(lst) if lst else torch.tensor([])

        def _mean_std(lst):
            if not lst:
                nan = torch.tensor(float("nan"))
                return nan, nan
            t = torch.stack(lst).float()
            return t.mean(), t.std(unbiased=True if len(lst) > 1 else False)

        # ── per-episode vectors ───────────────────────────────────────────────
        ep_lengths     = torch.tensor(lengths, dtype=torch.long)
        collided_tensor= _stack(collided_flags).bool()
        n_total    = len(self._episodes)
        n_collided = int(collided_tensor.sum().item())
        n_clean    = n_total - n_collided

        summary["episode_length"]           = ep_lengths
        summary["mean_min_robot_dist"]      = _stack(mean_min_r)
        summary["mean_max_robot_dist"]      = _stack(mean_max_r)
        summary["formation_violation_rate"] = _stack(viol_rate)
        summary["collided"]                 = collided_tensor

        # ── aggregate mean / std ──────────────────────────────────────────────
        mu_len, sd_len   = _mean_std([l.float() for l in ep_lengths])
        mu_mn,  sd_mn    = _mean_std(mean_min_r)
        mu_mx,  sd_mx    = _mean_std(mean_max_r)
        mu_vr,  sd_vr    = _mean_std(viol_rate)

        summary["mean_episode_length"]   = mu_len
        summary["std_episode_length"]    = sd_len
        summary["mean_of_mean_min_dist"] = mu_mn
        summary["std_of_mean_min_dist"]  = sd_mn
        summary["mean_of_mean_max_dist"] = mu_mx
        summary["std_of_mean_max_dist"]  = sd_mx
        summary["mean_violation_rate"]   = mu_vr
        summary["std_violation_rate"]    = sd_vr

        # ── global extremes ───────────────────────────────────────────────────
        if all_min_r:
            cat = torch.cat(all_min_r)
            summary["overall_min_robot_dist"] = cat.min()
            summary["overall_max_robot_dist"] = torch.cat(all_max_r).max() if all_max_r else torch.tensor(float("nan"))
        else:
            summary["overall_min_robot_dist"] = torch.tensor(float("nan"))
            summary["overall_max_robot_dist"] = torch.tensor(float("nan"))

        summary["overall_min_obs_dist"] = (
            torch.cat(all_min_o).min() if all_min_o else torch.tensor(float("nan"))
        )

        # ── collision counts ──────────────────────────────────────────────────
        summary["n_collided"]    = torch.tensor(n_collided, dtype=torch.long)
        summary["n_clean"]       = torch.tensor(n_clean,    dtype=torch.long)
        summary["collision_rate"]= torch.tensor(n_collided / max(n_total, 1))
        summary["clean_rate"]    = torch.tensor(n_clean    / max(n_total, 1))

        return summary

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str):
        """
        Serialise the buffer to a single `.pt` file.

        Saves every raw episode dict plus the `target_n` setting so the buffer
        can be fully reconstructed later with `EpisodeBuffer.load()`.

        Parameters
        ----------
        path : str
            File path to write, e.g. ``"runs/exp01/buffer.pt"``.
            Parent directories are created automatically.
        """
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

        payload = {
            "target_n":  self.target_n,
            "n_episodes": len(self._episodes),
            "episodes":  self._episodes,      # list of per-episode dicts
        }
        torch.save(payload, path)
        print(f"Buffer saved → {path}  ({len(self._episodes)} episodes)")

    @classmethod
    def load(cls, path: str) -> "EpisodeBuffer":
        """
        Load a buffer that was previously saved with :meth:`save`.

        Parameters
        ----------
        path : str
            Path to the `.pt` file written by :meth:`save`.

        Returns
        -------
        buffer : EpisodeBuffer
            A fully restored buffer.  ``buffer.is_full()`` will return ``True``
            if the original buffer was full when saved.

        Example
        -------
        ::

            buffer = EpisodeBuffer.load("runs/exp01/buffer.pt")
            data   = buffer.get()
            plot_episode_buffer(buffer)
        """
        payload = torch.load(path, weights_only=False)

        buffer = cls(target_n=payload["target_n"])
        buffer._episodes = payload["episodes"]

        print(f"Buffer loaded ← {path}  ({buffer.n_episodes} episodes, "
              f"target={buffer.target_n})")
        return buffer


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------
def plot_episode_buffer(
    buffer: EpisodeBuffer,
    save_path: Optional[str] = None,
):
    """
    Plot distance statistics and rule-trigger rates across all stored
    episodes in `buffer`.

    Requires matplotlib.

    Parameters
    ----------
    buffer    : EpisodeBuffer  (must have at least one committed episode)
    save_path : str or None    — if given, saves figure to this path
    """
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        raise ImportError("matplotlib is required for plotting.")

    data    = buffer.get()
    summary = buffer.get_summary()
    n       = buffer.n_episodes

    if n == 0:
        print("EpisodeBuffer is empty — nothing to plot.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"Episode buffer — {n} episodes", fontsize=13)

    def _nan_mean(t: torch.Tensor) -> np.ndarray:
        """Mean over episodes (dim 0), ignoring NaN padding."""
        arr = t.float().numpy()
        return np.nanmean(arr, axis=0)

    def _nan_std(t: torch.Tensor) -> np.ndarray:
        arr = t.float().numpy()
        return np.nanstd(arr, axis=0)

    # scalar keys like 'collided' are (n_episodes,) — skip them for T_max
    series_tensors = [v for v in data.values() if v.ndim >= 2]
    T_max = series_tensors[0].shape[1] if series_tensors else 0
    t_axis = np.arange(T_max)

    # ── 1. Min robot distance over time ──────────────────────────────────────
    ax = axes[0, 0]
    if "min_robot_dist" in data:
        mu = _nan_mean(data["min_robot_dist"])
        sd = _nan_std(data["min_robot_dist"])
        ax.plot(t_axis, mu, color="#3266ad", linewidth=1.5, label="mean")
        ax.fill_between(t_axis, mu - sd, mu + sd, alpha=0.2, color="#3266ad")
        for ep in data["min_robot_dist"].numpy():
            ax.plot(t_axis, ep, alpha=0.15, linewidth=0.8, color="#3266ad")
    ax.set_title("Min robot–robot distance")
    ax.set_xlabel("Timestep"); ax.set_ylabel("Distance (m)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 2. Max robot distance over time ──────────────────────────────────────
    ax = axes[0, 1]
    if "max_robot_dist" in data:
        mu = _nan_mean(data["max_robot_dist"])
        sd = _nan_std(data["max_robot_dist"])
        ax.plot(t_axis, mu, color="#c65c2e", linewidth=1.5, label="mean")
        ax.fill_between(t_axis, mu - sd, mu + sd, alpha=0.2, color="#c65c2e")
        for ep in data["max_robot_dist"].numpy():
            ax.plot(t_axis, ep, alpha=0.15, linewidth=0.8, color="#c65c2e")
    ax.set_title("Max robot–robot distance")
    ax.set_xlabel("Timestep"); ax.set_ylabel("Distance (m)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 3. Min obstacle distance over time ───────────────────────────────────
    ax = axes[0, 2]
    if "min_obs_dist" in data:
        obs = data["min_obs_dist"].float().clone()
        obs[obs == float("inf")] = float("nan")
        mu = np.nanmean(obs.numpy(), axis=0)
        sd = np.nanstd(obs.numpy(), axis=0)
        ax.plot(t_axis, mu, color="#1d8f5c", linewidth=1.5, label="mean")
        ax.fill_between(t_axis, mu - sd, mu + sd, alpha=0.2, color="#1d8f5c")
    ax.set_title("Min obstacle distance")
    ax.set_xlabel("Timestep"); ax.set_ylabel("Distance (m)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── 4. Formation violation rate per episode (bar) ────────────────────────
    ax = axes[1, 0]
    if "formation_violation_rate" in summary:
        rates = summary["formation_violation_rate"].numpy()
        ax.bar(range(n), rates, color="#3266ad", alpha=0.75)
        ax.axhline(rates.mean(), color="#c65c2e", linewidth=1.5,
                   linestyle="--", label=f"mean = {rates.mean():.2f}")
    ax.set_title("Formation violation rate")
    ax.set_xlabel("Episode"); ax.set_ylabel("Fraction of steps violated")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis="y")

    # ── 5. Episode length (bar) ───────────────────────────────────────────────
    ax = axes[1, 1]
    if "episode_length" in summary:
        lengths = summary["episode_length"].numpy()
        ax.bar(range(n), lengths, color="#1d8f5c", alpha=0.75)
        ax.axhline(lengths.mean(), color="#c65c2e", linewidth=1.5,
                   linestyle="--", label=f"mean = {lengths.mean():.1f}")
    ax.set_title("Episode length")
    ax.set_xlabel("Episode"); ax.set_ylabel("Timesteps")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis="y")

    # ── 6. Per-episode mean min/max robot dist (scatter) ─────────────────────
    ax = axes[1, 2]
    if "mean_min_robot_dist" in summary and "mean_max_robot_dist" in summary:
        mn = summary["mean_min_robot_dist"].numpy()
        mx = summary["mean_max_robot_dist"].numpy()
        ax.scatter(range(n), mn, label="mean min dist",
                   color="#3266ad", s=40, zorder=3)
        ax.scatter(range(n), mx, label="mean max dist",
                   color="#c65c2e", s=40, marker="^", zorder=3)
        ax.vlines(range(n), mn, mx, colors="#888", linewidth=0.8, alpha=0.5)
    ax.set_title("Per-episode distance range")
    ax.set_xlabel("Episode"); ax.set_ylabel("Distance (m)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    plt.show()


# ---------------------------------------------------------------------------
# LaTeX table export
# ---------------------------------------------------------------------------
def to_latex_table(
    buffer: "EpisodeBuffer",
    caption: str = "Experiment results",
    label:   str = "tab:results",
    digits:  int = 3,
) -> str:
    """
    Build a LaTeX ``booktabs`` table from the buffer summary.

    Each row is one metric; columns are Mean and Std (or a single Value for
    scalars that have no std counterpart).  The table is ready to paste
    directly into a LaTeX document — add ``\\usepackage{booktabs}`` to the
    preamble.

    Parameters
    ----------
    buffer  : EpisodeBuffer
    caption : str   — \\caption{} text
    label   : str   — \\label{} text
    digits  : int   — decimal places for floating-point values

    Returns
    -------
    latex : str   — complete table environment as a string

    Example
    -------
    ::

        print(to_latex_table(buffer, caption="Formation control results"))

        # or write to file:
        with open("results_table.tex", "w") as f:
            f.write(to_latex_table(buffer))
    """
    s = buffer.get_summary()

    def _f(key: str) -> str:
        """Format a scalar tensor as a fixed-point string, or — if missing."""
        if key not in s:
            return "---"
        v = s[key]
        if v.ndim > 0:
            return "---"
        val = v.item()
        if val != val:           # NaN check
            return "---"
        if isinstance(val, float):
            return f"{val:.{digits}f}"
        return str(val)

    def _pct(key: str) -> str:
        """Format a rate scalar as a percentage string."""
        if key not in s:
            return "---"
        v = s[key].item()
        if v != v:
            return "---"
        return "{}\\%".format(f"{v * 100:.1f}")

    # ── table rows: (display name, mean key, std key | None) ─────────────────
    rows = [
        ("Episode length (steps)",
         "mean_episode_length",   "std_episode_length"),
        ("Mean min robot distance (m)",
         "mean_of_mean_min_dist", "std_of_mean_min_dist"),
        ("Mean max robot distance (m)",
         "mean_of_mean_max_dist", "std_of_mean_max_dist"),
        ("Formation violation rate",
         "mean_violation_rate",   "std_violation_rate"),
    ]

    scalar_rows = [
        ("Overall min robot distance (m)", "overall_min_robot_dist"),
        ("Overall max robot distance (m)", "overall_max_robot_dist"),
        ("Overall min obstacle distance (m)", "overall_min_obs_dist"),
    ]

    n_eps      = len(buffer._episodes)
    n_collided = s["n_collided"].item() if "n_collided" in s else "---"
    n_clean    = s["n_clean"].item()    if "n_clean"    in s else "---"

    # ── assemble LaTeX ────────────────────────────────────────────────────────
    SEP  = "\n"
    BS   = "\\"       # single backslash
    DBS  = "\\\\"     # double backslash (LaTeX line ending)

    def _row(display, mean_val, std_val):
        return "        {} & ${}$ & ${}$ {}{}".format(
            display, mean_val, std_val, DBS, DBS)

    def _wide_row(display, val):
        return "        {} & {}multicolumn{{2}}{{c}}{{${}$}} {}{}".format(
            display, BS, val, DBS, DBS)

    def _plain_wide(display, val):
        return "        {} & {}multicolumn{{2}}{{c}}{{{}}} {}{}".format(
            display, BS, val, DBS, DBS)

    def _section(title):
        return "        {}multicolumn{{3}}{{l}}{{{}textit{{{}}}}} {}{}".format(
            BS, BS, title, DBS, DBS)

    lines = [
        "{}begin{{table}}[ht]".format(BS),
        "    {}centering".format(BS),
        "    {}caption{{{}}}".format(BS, caption),
        "    {}label{{{}}}".format(BS, label),
        "    {}begin{{tabular}}{{lcc}}".format(BS),
        "        {}toprule".format(BS),
        "        {}textbf{{Metric}} & {}textbf{{Mean}} & {}textbf{{Std}} {}{}".format(
            BS, BS, BS, DBS, DBS),
        "        {}midrule".format(BS),
    ]

    for display, mu_key, sd_key in rows:
        lines.append(_row(display, _f(mu_key), _f(sd_key)))

    lines.append("        {}midrule".format(BS))
    lines.append(_section("Global extremes"))
    lines.append("        {}midrule".format(BS))

    for display, key in scalar_rows:
        lines.append(_wide_row(display, _f(key)))

    lines += [
        "        {}midrule".format(BS),
        _section("Collision statistics"),
        "        {}midrule".format(BS),
        _plain_wide("Total episodes",           str(n_eps)),
        _plain_wide("Collided episodes",         str(n_collided)),
        _plain_wide("Collision-free episodes",   str(n_clean)),
        _plain_wide("Collision rate",            _pct("collision_rate")),
        _plain_wide("Collision-free rate",       _pct("clean_rate")),
        "        {}bottomrule".format(BS),
        "    {}end{{tabular}}".format(BS),
        "{}end{{table}}".format(BS),
    ]

    return SEP.join(lines)


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # ── mock config ──────────────────────────────────────────────────────────
    from dataclasses import dataclass

    @dataclass
    class MockConfig:
        n_envs:   int = 4
        n_agents: int = 3

    cfg = MockConfig()
    N_ENVS   = cfg.n_envs
    N_AGENTS = cfg.n_agents
    T        = 50    # steps per episode
    N_TARGET = 6     # collect first 6 episodes regardless of outcome

    buffer = EpisodeBuffer(target_n=N_TARGET)
    total_episodes = 0

    # ── run until buffer is full ──────────────────────────────────────────────
    while not buffer.is_full():
        total_episodes += 1

        # one tracker per env for this episode
        trackers = [EpisodeTracker(env_idx=e) for e in range(N_ENVS)]

        for t in range(T):
            # simulate info dict (normally from coordinate_multi_robot)
            mock_info = {
                "min_robot_dist":     torch.rand(N_ENVS) * 0.5 + 0.2,
                "max_robot_dist":     torch.rand(N_ENVS) * 1.5 + 0.5,
                "min_obs_dist":       torch.where(
                                          torch.rand(N_ENVS) > 0.7,
                                          torch.rand(N_ENVS) * 2.0,
                                          torch.full((N_ENVS,), float("inf"))
                                      ),
                "formation_violated": torch.rand(N_ENVS) > 0.85,
                "goal_reached":       torch.zeros(N_ENVS, dtype=torch.bool),
                "obstacle_replaced":  torch.rand(N_ENVS * N_AGENTS) > 0.9,
            }

            # simulate collisions: ~10 % chance per non-collided env per step
            collision_flags = torch.rand(N_ENVS) < 0.10   # (N_ENVS,) bool

            for e in range(N_ENVS):
                # mark collision BEFORE recording so the colliding step is excluded
                if collision_flags[e]:
                    trackers[e].mark_collision()
                    print(f"    collision in env {e} at step {t} "
                          f"— recording frozen at {trackers[e].n_steps} steps")
                trackers[e].record(mock_info)

        # commit every env unconditionally — outcome does not matter
        for e in range(N_ENVS):
            if buffer.is_full():
                break
            buffer.commit(trackers[e])
            collided_note = " [collided]" if trackers[e].collided else ""
            print(f"  episode {total_episodes} env {e}{collided_note} stored "
                  f"— {trackers[e].n_steps} steps  ({buffer.n_episodes}/{N_TARGET})")

    print(f"\nBuffer full after {total_episodes} episodes.")

    # ── inspect stacked output ────────────────────────────────────────────────
    data = buffer.get()
    print("\nStacked tensors:")
    for k, v in data.items():
        print(f"  {k:30s} {tuple(v.shape)}  dtype={v.dtype}")

    summary = buffer.get_summary()
    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k:30s} {v.tolist()}")

    plot_episode_buffer(buffer, save_path="episode_buffer_plot.png")

    # ── save / load round-trip demo ───────────────────────────────────────────
    buffer.save("episode_buffer.pt")

    restored = EpisodeBuffer.load("episode_buffer.pt")
    assert restored.n_episodes == buffer.n_episodes
    assert restored.target_n   == buffer.target_n
    print("\nRound-trip OK — restored buffer has",
          restored.n_episodes, "episodes")

    # ── latex table demo ──────────────────────────────────────────────────────
    latex = to_latex_table(buffer, caption="Formation control results", label="tab:formation")
    print("\nLaTeX table:\n")
    print(latex)
    with open("results_table.tex", "w") as f:
        f.write(latex)
    print("\nTable written to results_table.tex")