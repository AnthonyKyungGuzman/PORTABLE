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
                # shape (n_envs,)  →  scalar
                snapshot[key] = val[self.env_idx].clone()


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
            episode_data["collided"] = torch.tensor(tracker.collided)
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

        Returns
        -------
        data : dict
            Each value has shape (n_episodes, T_max)  or
                                 (n_episodes, T_max, n_agents)
            where T_max is the longest stored episode.
        """
        if not self._episodes:
            return {}

        # collect all keys present across episodes
        all_keys = set()
        for ep in self._episodes:
            all_keys.update(ep.keys())

        data: Dict[str, torch.Tensor] = {}
        T_max = max(ep[k].shape[0] for ep in self._episodes for k in ep if k in all_keys)

        for key in sorted(all_keys):
            slices = []
            for ep in self._episodes:
                if key not in ep:
                    continue
                t = ep[key]             # (T,) or (T, n_agents)
                T = t.shape[0]
                pad_len = T_max - T

                if pad_len > 0:
                    pad_shape = (pad_len,) + t.shape[1:]
                    if t.dtype == torch.bool:
                        pad = torch.zeros(pad_shape, dtype=torch.bool)
                    else:
                        pad = torch.full(pad_shape, float("nan"), dtype=t.dtype)
                    t = torch.cat([t, pad], dim=0)

                slices.append(t)

            if slices:
                data[key] = torch.stack(slices, dim=0)   # (n_episodes, T_max, ...)

        return data

    def get_summary(self) -> Dict[str, torch.Tensor]:
        """
        Convenience method: returns per-episode scalar summaries useful for
        quick bar/box plots without loading full trajectories.

        Returns
        -------
        summary : dict
            "episode_length"           : (n_episodes,) long
            "mean_min_robot_dist"      : (n_episodes,) float
            "mean_max_robot_dist"      : (n_episodes,) float
            "mean_min_obs_dist"        : (n_episodes,) float  (ignores inf steps)
            "formation_violation_rate" : (n_episodes,) float  [0, 1]
            "collided"                 : (n_episodes,) bool   — per-episode collision flag
            "n_collided"               : scalar long   — number of collided episodes
            "n_clean"                  : scalar long   — number of collision-free episodes
            "collision_rate"           : scalar float  — n_collided / n_episodes  [0, 1]
            "clean_rate"               : scalar float  — n_clean   / n_episodes  [0, 1]
        """
        summary: Dict[str, torch.Tensor] = {}

        lengths, mean_min_r, mean_max_r, mean_min_o, viol_rate, collided_flags = [], [], [], [], [], []

        for ep in self._episodes:
            T = ep.get("min_robot_dist", torch.tensor([])).shape[0]
            lengths.append(T)

            if "min_robot_dist" in ep:
                mean_min_r.append(ep["min_robot_dist"].float().mean())
            if "max_robot_dist" in ep:
                mean_max_r.append(ep["max_robot_dist"].float().mean())
            if "min_obs_dist" in ep:
                finite = ep["min_obs_dist"][ep["min_obs_dist"] != float("inf")]
                mean_min_o.append(finite.float().mean() if finite.numel() > 0
                                  else torch.tensor(float("nan")))
            if "formation_violated" in ep:
                rate = ep["formation_violated"].float().mean()
                viol_rate.append(rate)

            # collision flag stored by commit()
            collided_flags.append(ep.get("collided", torch.tensor(False)))

        def _stack(lst):
            return torch.stack(lst) if lst else torch.tensor([])

        collided_tensor = _stack(collided_flags).bool()   # (n_episodes,)
        n_total     = len(self._episodes)
        n_collided  = int(collided_tensor.sum().item())
        n_clean     = n_total - n_collided

        summary["episode_length"]           = torch.tensor(lengths, dtype=torch.long)
        summary["mean_min_robot_dist"]      = _stack(mean_min_r)
        summary["mean_max_robot_dist"]      = _stack(mean_max_r)
        summary["mean_min_obs_dist"]        = _stack(mean_min_o)
        summary["formation_violation_rate"] = _stack(viol_rate)
        # ── collision stats ───────────────────────────────────────────────────
        summary["collided"]              = collided_tensor               # (n_episodes,) bool
        summary["n_collided"]            = torch.tensor(n_collided,  dtype=torch.long)
        summary["n_clean"]               = torch.tensor(n_clean,     dtype=torch.long)
        summary["collision_rate"]        = torch.tensor(n_collided / max(n_total, 1))
        summary["clean_rate"]            = torch.tensor(n_clean     / max(n_total, 1))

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

    T_max = next(iter(data.values())).shape[1] if data else 0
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