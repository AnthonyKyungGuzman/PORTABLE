from dataclasses import dataclass, field
from typing import Optional
import torch
import numpy as np
import matplotlib.patches as patches
from matplotlib.colors import to_rgba
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from env.ClothTransportContinuousActionsTest.obstacles import CylinderObstaclesConfig, BoxObstaclesConfig, ObstaclesConfig

mpl.rcParams.update({
    # Requires a LaTeX install (TeX Live / MiKTeX). Without one, set
    # 'text.usetex': False and 'mathtext.fontset': 'cm' instead.
    'text.usetex'         : True,
    'text.latex.preamble' : r'\usepackage{amsmath}',
    'font.family'         : 'serif',   # Computer Modern = default LaTeX font

    # Match your document's font sizes (most journals: 10 pt)
    'font.size'           : 10,
    'axes.labelsize'      : 10,
    'xtick.labelsize'     : 9,
    'ytick.labelsize'     : 9,
    'legend.fontsize'     : 9,

    # Okabe–Ito palette — colorblind-safe, one line to replace the default cycle
    'axes.prop_cycle': mpl.cycler('color', [
        '#0072B2', '#D55E00', '#009E73',
        '#E69F00', '#CC79A7', '#56B4E9',
    ]),

    'lines.linewidth'  : 1.5,
    'axes.linewidth'   : 0.8,
})


class TrajectoryTracker:
    """
    Records rover and obstacle positions at each timestep so that
    trajectories can be replayed or plotted after an episode.

    Usage:
        tracker = TrajectoryTracker(num_envs, num_rovers)

        # each sim step:
        tracker.record(rover_positions, box_positions, cylinder_positions)

        # after episode:
        tracker.plot(env_idx=0)
        tracker.reset()
    """

    def __init__(
        self,
        num_envs:    int,
        num_rovers:  int,
        box_cfg    = None,
        cylinder_cfg = None,
        max_steps:   Optional[int] = None,
        save_path:   Optional[str] = None
    ):
        self.num_envs   = num_envs
        self.num_rovers = num_rovers
        self.box_cfg    = box_cfg
        self.cyl_cfg    = cylinder_cfg
        self.max_steps  = max_steps
        self.save_path  = None
        if save_path is not None:
            self.save_path = os.path.join(save_path, f"trajectories")
            os.makedirs(self.save_path, exist_ok=True)
            self.plots_folder = os.path.join(self.save_path, f"plots")
            os.makedirs(self.plots_folder, exist_ok=True)
            self.data_folder = os.path.join(self.save_path, f"data")
            os.makedirs(self.data_folder, exist_ok=True)

        self.rover_history:    list[torch.Tensor] = []
        self.box_history:      list[torch.Tensor] = []
        self.cyl_history:      list[torch.Tensor] = []
        self.goal_history:     list[torch.Tensor] = []  # [E, 3]
    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record(
        self,
        rover_positions:    torch.Tensor,
        box_positions:      Optional[torch.Tensor] = None,
        cylinder_positions: Optional[torch.Tensor] = None,
        goal_positions:     Optional[torch.Tensor] = None,  # [E, 3] or [E, G, 3]
    ):
        self.rover_history.append(rover_positions.detach().cpu())
        if box_positions is not None:
            self.box_history.append(box_positions.detach().cpu())
        if cylinder_positions is not None:
            self.cyl_history.append(cylinder_positions.detach().cpu())
        if goal_positions is not None:
            self.goal_history.append(goal_positions.detach().cpu())

    def reset(self):
        self.rover_history.clear()
        self.box_history.clear()
        self.cyl_history.clear()
        self.goal_history.clear()

    # ------------------------------------------------------------------
    # Save and load data
    # ------------------------------------------------------------------

    def save(self, filename: str = 'data', env_idx: Optional[int] = None):
        """
        Save trajectories, obstacle positions, and goals to a .npz file.

        Args:
            path:     file path (with or without .npz extension)
            env_idx:  if given, save only that env; otherwise save all envs
        """
        def _to_np(history: list) -> Optional[np.ndarray]:
            if not history:
                return None
            stacked = torch.stack(history, dim=0).numpy()  # [T, E, ...]
            if env_idx is not None:
                stacked = stacked[:, env_idx]               # [T, ...]
            return stacked

        data = {}

        rovers = _to_np(self.rover_history)
        if rovers is not None:
            data['rover_trajectories'] = rovers             # [T, (E,) R, 3]

        boxes = _to_np(self.box_history)
        if boxes is not None:
            data['box_positions'] = boxes                   # [T, (E,) N_box, 3]

        cyls = _to_np(self.cyl_history)
        if cyls is not None:
            data['cylinder_positions'] = cyls               # [T, (E,) N_cyl, 3]

        goals = _to_np(self.goal_history)
        if goals is not None:
            data['goal_positions'] = goals                  # [T, (E,) G, 3]

        # store config metadata as scalars so the file is self-contained
        if self.box_cfg is not None:
            data['box_height']  = np.float32(self.box_cfg.height)
            data['box_width']   = np.float32(self.box_cfg.width)
            data['box_length']  = np.float32(self.box_cfg.length)

        if self.cyl_cfg is not None:
            data['cyl_height']  = np.float32(self.cyl_cfg.height)
            data['cyl_radius']  = np.float32(self.cyl_cfg.radius)

        data['num_envs']   = np.int32(self.num_envs)
        data['num_rovers'] = np.int32(self.num_rovers)
        data['num_steps']  = np.int32(self.num_steps)

        filename = os.path.join(self.data_folder, f"{filename}")
        np.savez(filename, **data)
        print(f"Saved {self.num_steps} steps → '{filename}.npz'")
    
    @classmethod
    def load(cls, path: str) -> dict:
        """
        Load a saved .npz file back into a plain dict.
        Keys match what save() wrote, so you can inspect or re-plot directly.

        Example:
            data = TrajectoryTracker.load('run_01.npz')
            plt.plot(data['rover_trajectories'][:, 0, 0],   # rover 0, x
                    data['rover_trajectories'][:, 0, 1])   # rover 0, y
        """
        archive = np.load(path if path.endswith('.npz') else path + '.npz')
        return dict(archive)

    @classmethod
    def from_npz(cls, path: str) -> 'TrajectoryTracker':
        """
        Reconstruct a TrajectoryTracker from a saved .npz file and
        repopulate its history lists so all plot methods work normally.

        Example:
            tracker = TrajectoryTracker.from_npz('runs/episode_01.npz')
            tracker.plot(env_idx=0, show_formation=True)
        """
        archive = np.load(path if path.endswith('.npz') else path + '.npz')

        # ── rebuild configs from stored scalars ─────────────────────────────
        box_cfg = None
        if 'box_height' in archive:
            box_cfg         = BoxObstaclesConfig()
            box_cfg.height  = float(archive['box_height'])
            box_cfg.width   = float(archive['box_width'])
            box_cfg.length  = float(archive['box_length'])
            box_cfg.num     = int(archive['box_positions'].shape[-2]) if 'box_positions' in archive else 0

        cyl_cfg = None
        if 'cyl_height' in archive:
            cyl_cfg         = CylinderObstaclesConfig()
            cyl_cfg.height  = float(archive['cyl_height'])
            cyl_cfg.radius  = float(archive['cyl_radius'])
            cyl_cfg.num     = int(archive['cylinder_positions'].shape[-2]) if 'cylinder_positions' in archive else 0

        num_envs   = int(archive['num_envs'])
        num_rovers = int(archive['num_rovers'])
        num_steps  = int(archive['num_steps'])

        folder = os.path.dirname(path)

        tracker = cls(
            num_envs     = num_envs,
            num_rovers   = num_rovers,
            box_cfg      = box_cfg,
            cylinder_cfg = cyl_cfg,
            save_path    = folder
        )

        # ── repopulate history lists from [T, E, ...] arrays ────────────────
        def _unstack(key) -> list[torch.Tensor]:
            """Split a [T, E, ...] numpy array back into a list of [E, ...] tensors."""
            if key not in archive:
                return []
            arr = archive[key]                          # [T, E, ...]
            return [torch.from_numpy(arr[t]) for t in range(arr.shape[0])]

        tracker.rover_history = _unstack('rover_trajectories')
        tracker.box_history   = _unstack('box_positions')
        tracker.cyl_history   = _unstack('cylinder_positions')
        tracker.goal_history  = _unstack('goal_positions')

        print(
            f"Loaded '{path}' — "
            f"{num_steps} steps, {num_envs} envs, {num_rovers} rovers"
        )

        return tracker

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def num_steps(self) -> int:
        return len(self.rover_history)

    def get_rover_trajectory(self, env_idx: int = 0) -> np.ndarray:
        """Returns [T, R, 3] numpy array for the given env."""
        stacked = torch.stack(self.rover_history, dim=0)  # [T, E, R, 3] or [T, R, 3]
        if stacked.dim() == 4:
            return stacked[:, env_idx].numpy()
        return stacked.numpy()   # already [T, R, 3]

    def get_obstacle_positions(self, env_idx: int = 0):
        """Returns the last recorded box [N_box,3] and cylinder [N_cyl,3] positions."""
        def _extract(history):
            if not history:
                return None
            last = history[-1]   # [E, N, 3]  or  [N, 3]  if single env was saved

            if last.dim() == 2:
                # single env was saved — shape is already [N, 3]
                return last.numpy()
            else:
                # multi env — shape is [E, N, 3], slice the requested env
                return last[env_idx].numpy()

        return _extract(self.box_history), _extract(self.cyl_history)

    def get_goal_positions(self, env_idx: int = 0) -> Optional[np.ndarray]:
        """Returns [G, 3] goal positions for the given env (last recorded step)."""
        if not self.goal_history:
            return None
        last = self.goal_history[-1]   # [E, G, 3], [G, 3], [E, 3], or [3]

        if last.dim() == 1:
            # single env, single goal saved as [3]
            return last.unsqueeze(0).numpy()
        elif last.dim() == 2:
            # either [G, 3] (single env) or [E, 3] (multi env, single goal)
            # if first dim matches num_envs it's [E, 3], otherwise [G, 3]
            if last.shape[0] == self.num_envs and self.num_envs > 1:
                return last[env_idx].unsqueeze(0).numpy()
            return last.numpy()
        else:
            # [E, G, 3]
            return last[env_idx].numpy()
    
    @staticmethod
    def _draw_goals(ax, goals: np.ndarray, markersize: float = 12, scale: float = 1.0):
        """Draw goal markers on ax. goals: [G, 2or3]."""
        for i, g in enumerate(goals):
            ax.plot(
                g[0], g[1],
                marker='X', markersize=markersize,
                color='#2ecc71', markeredgecolor='#27ae60', markeredgewidth=1.5* scale,
                zorder=6, label='Goal' if i == 0 else None,
            )
            ax.annotate(
                f'G{i}' if len(goals) > 1 else 'Goal',
                xy=(g[0], g[1]), xytext=(-10* scale, 10* scale),
                textcoords='offset points', fontsize=12* scale, color='#27ae60',
            )


    @staticmethod
    def _draw_formation(ax, traj: np.ndarray, every_n: int = 10,
                        color: str = '#a29bfe', alpha: float = 0.3,
                        linewidth: float = 0.8,
                        show_time_labels: bool = False,
                        dt: float = 1.0,
                        scale: float = 1.0
                        ):
        from scipy.spatial import ConvexHull

        T, R, _ = traj.shape

        initial_positions = traj[0, :, :2]

        if R < 3:
            hull_rover_indices = list(range(R))
        else:
            try:
                hull = ConvexHull(initial_positions)
                hull_rover_indices = list(hull.vertices)
            except Exception:
                hull_rover_indices = list(range(R))

        closed_indices = hull_rover_indices + [hull_rover_indices[0]]

        above = False   # start from the top, alternating each step

        for t in range(0, T, every_n):
            positions = traj[t, :, :2]
            pts = positions[closed_indices]

            ax.plot(
                pts[:, 0], pts[:, 1],
                color=color, alpha=alpha, linewidth=linewidth, zorder=4,
            )

            if show_time_labels:
                centroid = positions[hull_rover_indices].mean(axis=0)
                time_sec = t * dt
                label = f't={time_sec:.1f}s' if dt != 1.0 else f't={t}'

                offset  =  14 if above else -14   # positive = above, negative = below
                va      = 'bottom' if above else 'top'

                ax.annotate(
                    label,
                    xy=(centroid[0], centroid[1]),
                    xytext=(0, offset* scale),
                    textcoords='offset points',
                    fontsize=6* scale, color='#2d3436',
                    ha='center', va=va, zorder=6,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white',
                              ec='#636e72', alpha=0.85, linewidth=0.6),
                    arrowprops=dict(
                        arrowstyle='-', color='#636e72',
                        lw=0.5, alpha=0.6,
                    ),
                )

                above = not above   # ← flip for next step

        if show_time_labels:
            last_positions = traj[T-1, :, :2]
            last_centroid  = last_positions[hull_rover_indices].mean(axis=0)
            last_time_sec  = (T - 1) * dt
            last_label     = f't={last_time_sec:.1f}s' if dt != 1.0 else f't={T-1}'

            # use the opposite side of whatever 'above' ended on
            # so it doesn't clash with the second-to-last label
            last_above  = above
            last_offset =  14 if last_above else -14
            last_va     = 'bottom' if last_above else 'top'

            ax.annotate(
                last_label,
                xy=(last_centroid[0], last_centroid[1]),
                xytext=(0, last_offset* scale),
                textcoords='offset points',
                fontsize=6* scale, color='#2d3436',
                ha='center', va=last_va, zorder=6,
                bbox=dict(boxstyle='round,pad=0.2', fc='white',
                        ec='#636e72', alpha=0.85, linewidth=0.6),
                arrowprops=dict(
                    arrowstyle='-', color='#636e72',
                    lw=0.5, alpha=0.6,
                ),
            )

        # highlight initial (dashed) and final (solid)
        for t, lw, a, ls in [
            (0,   2.0, min(alpha * 4, 1.0), '--'),
            (T-1, 2.0, min(alpha * 4, 1.0), '-' ),
        ]:
            positions = traj[t, :, :2]
            pts = positions[closed_indices]
            ax.plot(
                pts[:, 0], pts[:, 1],
                color=color, alpha=a, linewidth=lw,
                linestyle=ls, zorder=5,                   # ← on top of everything
            )

        return ax.plot([], [], color=color, alpha=min(alpha * 2, 1.0),
                       linewidth=1.2, label='Formation')[0]


    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(
        self,
        env_idx:     int  = 0,
        show:        bool = True,
        filename:    str = 'plot',
        title:       Optional[str] = None,
        show_steps:  bool = False,
        dpi:         Optional[int]= 300,
        show_formation:   bool = False,   # ← new
        formation_every_n: int = 10,      # ← new
        show_start_label:  bool = True,   # ← new
        show_time_labels:  bool = True,   # ← new
        dt:                float = 1.0,   # ← new: seconds per step, for time label
        scale:             float = 1.0,
    ):
        #LATEX PLOTTING
        single_column = 85
        double_column = 170
        mm = 1 / 25.4
        fig, ax = plt.subplots(
            figsize=(double_column * mm, 70 * mm),
            layout='constrained',          # no overlapping labels, ever
        )


        # fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_aspect('equal')
        ax.set_xlabel(r'x (m)')
        ax.set_ylabel(r'y (m)')
        # ax.set_title(title or f'Trajectory — env {env_idx}')
        ax.grid(True, linestyle='--', alpha=0.4)

        traj = self.get_rover_trajectory(env_idx)
        boxes, cyls = self.get_obstacle_positions(env_idx)
        goals = self.get_goal_positions(env_idx)

        if boxes is not None and self.box_cfg is not None:
            hw = self.box_cfg.length / 2
            hh = self.box_cfg.width  / 2
            for i, (bx, by, _) in enumerate(boxes):
                ax.add_patch(patches.Rectangle(
                    (bx - hw, by - hh), self.box_cfg.length, self.box_cfg.width,
                    linewidth=1.5* scale, edgecolor='#c0392b', facecolor=to_rgba('#e74c3c', 0.25),
                    label='Box obstacle' if i == 0 else None,
                ))

        if cyls is not None and self.cyl_cfg is not None:
            for i, (cx, cy, _) in enumerate(cyls):
                ax.add_patch(patches.Circle(
                    (cx, cy), self.cyl_cfg.radius,
                    linewidth=1.5* scale, edgecolor='#e67e22', facecolor=to_rgba('#f39c12', 0.35),
                    label='Cylinder obstacle' if i == 0 else None,
                ))

        if goals is not None:
            self._draw_goals(ax, goals, markersize=14* scale)

        cmap  = plt.get_cmap('tab10')
        T     = traj.shape[0]
        steps = np.arange(T)

        rover_cmaps = [
            ['#d63031', '#fdcb6e'],  # leader:     red   → yellow
            ['#0984e3', '#74b9ff'],  # follower 1: blue  → light blue
            ['#00b894', '#55efc4'],  # follower 2: green → mint
            ['#6c5ce7', '#a29bfe'],  # follower 3: purple → lavender
            ['#e17055', '#fab1a0'],  # follower 4: coral → peach
        ]

        

        for r in range(self.num_rovers):
            xs = traj[:, r, 0]
            ys = traj[:, r, 1]
            color = rover_cmaps[r % len(rover_cmaps)][0]   # base color for markers
            label = 'Leader' if r == 0 else f'Follower {r}'

            if show_steps:
                start_hex = rover_cmaps[r % len(rover_cmaps)][0]
                end_hex   = rover_cmaps[r % len(rover_cmaps)][1]
                start_rgb = np.array(to_rgba(start_hex)[:3])
                end_rgb   = np.array(to_rgba(end_hex)[:3])
                for t in range(T - 1):
                    alpha = t / max(T - 1, 1)
                    seg_color = tuple(start_rgb * (1 - alpha) + end_rgb * alpha)
                    ax.plot(xs[t:t+2], ys[t:t+2], color=seg_color, linewidth=2* scale, zorder=3)
                # proxy artist for the legend
                ax.plot([], [], color=start_hex, linewidth=2* scale,
                        label=label, zorder=3)
            else:
                ax.plot(xs, ys, color=color, linewidth=1.5* scale, label=label, zorder=3)

            ax.plot(xs[0],  ys[0],  'o', markersize=8* scale,  color=color, zorder=5,
                    label=label if show_steps else None)
            ax.plot(xs[-1], ys[-1], '*', markersize=12* scale, color=color, zorder=5)

        if show_formation and traj.shape[1] > 1:
            formation_handle = self._draw_formation(
                ax, traj,
                every_n   = formation_every_n,
                color     = '000000', #'#a29bfe',
                alpha     = 1, #0.25,
                linewidth = 2,
                show_time_labels = show_time_labels,  # ← new
                dt               = dt,                # ← new
                scale            = scale 
            )
        
        if show_start_label:
            # average start position across all rovers
            start_center = traj[0, :, :2].mean(axis=0)
            ax.annotate(
                'Start',
                xy=(start_center[0], start_center[1]),
                xytext=(-17*scale, 20*scale), textcoords='offset points',
                fontsize=9*scale, fontweight='bold', color='#2d3436',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#2d3436', alpha=0.7),
                zorder=7,
            )

        handles, labels = ax.get_legend_handles_labels()
        seen = {}
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h

        exclude = {'Formation','Goal','Box obstacle', 'Cylinder obstacle'}   # ← add any label strings to exclude here
        seen = {l: h for l, h in seen.items() if l not in exclude}       
        # ax.legend(seen.values(), seen.keys(), loc='upper right', fontsize=8)
        ax.legend(
            seen.values(), seen.keys(),
            loc='upper center',
            bbox_to_anchor=(0.5, 0.98),   # push further up to fit 2 rows
            ncol=max(1, len(seen) // 2),   # half the entries per row → 2 rows
            fontsize=8,
            framealpha=0.8,
        )
        # ax.legend(
        #         seen.values(), seen.keys(),
        #         loc='upper center',
        #         bbox_to_anchor=(0.5, 1.12),   # place it above the plot
        #         ncol=len(seen),                # all entries in one row
        #         fontsize=8,
        #         framealpha=0.8,
        #     )
        plt.tight_layout()
        
        filename = os.path.join(self.plots_folder, f"{filename}")
        plt.savefig(filename, dpi=dpi)
        # ax.spines[['top', 'right']].set_visible(False)
        fig.savefig(filename+'.png', dpi=dpi, bbox_inches='tight')
        fig.savefig(filename+'.pdf', bbox_inches='tight')
        if show:
            plt.show()
        return fig, ax
    
    # ------------------------------------------------------------------
    # Multi-env grid plot
    # ------------------------------------------------------------------

    def plot_all_envs(
        self,
        cols:      int  = 4,
        show:      bool = True,
        filename:  str = 'plot',
        dpi:         Optional[int]= 300,
        show_steps:  Optional[bool] = False,
        show_formation:    bool = False,   # ← new
        formation_every_n: int  = 10,      # ← new
    ):
        rows = (self.num_envs + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = np.array(axes).flatten()

        for env_idx in range(self.num_envs):
            ax = axes[env_idx]
            traj = self.get_rover_trajectory(env_idx)
            boxes, cyls = self.get_obstacle_positions(env_idx)
            goals = self.get_goal_positions(env_idx)

            ax.set_aspect('equal')
            ax.set_title(f'env {env_idx}', fontsize=8)
            ax.grid(True, linestyle='--', alpha=0.3)

            if boxes is not None and self.box_cfg is not None:
                hw, hh = self.box_cfg.length / 2, self.box_cfg.width / 2
                for bx, by, _ in boxes:
                    ax.add_patch(patches.Rectangle(
                        (bx - hw, by - hh), self.box_cfg.length, self.box_cfg.width,
                        linewidth=1, edgecolor='#c0392b', facecolor=to_rgba('#e74c3c', 0.2),
                    ))

            if cyls is not None and self.cyl_cfg is not None:
                for cx, cy, _ in cyls:
                    ax.add_patch(patches.Circle(
                        (cx, cy), self.cyl_cfg.radius,
                        linewidth=1, edgecolor='#e67e22', facecolor=to_rgba('#f39c12', 0.3),
                    ))

            if goals is not None:
                self._draw_goals(ax, goals, markersize=8)

            cmap = plt.get_cmap('tab10')
            # for r in range(self.num_rovers):
            #     color = cmap(r % 10)
            #     xs, ys = traj[:, r, 0], traj[:, r, 1]
            #     ax.plot(xs, ys, color=color, linewidth=1.2)
            rover_cmaps = ['Blues', 'Oranges', 'Greens', 'Purples',
                           'Reds',  'YlOrBr',  'PuBu',   'RdPu']
            if show_formation and traj.shape[1] > 1:
                self._draw_formation(
                    ax, traj,
                    every_n   = formation_every_n,
                    color     = '#a29bfe',
                    alpha     = 0.2,
                    linewidth = 0.6,
                )
            for r in range(self.num_rovers):
                color = cmap(r % 10)
                xs, ys = traj[:, r, 0], traj[:, r, 1]
                T = traj.shape[0]
                if show_steps:
                    step_cmap = plt.get_cmap(rover_cmaps[r % len(rover_cmaps)])
                    colors = [step_cmap(t / max(T - 1, 1)) for t in range(T)]
                    for t in range(T - 1):
                        ax.plot(xs[t:t+2], ys[t:t+2], color=colors[t], linewidth=1.5, zorder=3)
                else:
                    ax.plot(xs, ys, color=color, linewidth=1.2)
                ax.plot(xs[0],  ys[0],  'o', markersize=5, color=color)
                ax.plot(xs[-1], ys[-1], '*', markersize=8, color=color)

        for i in range(self.num_envs, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        filename = os.path.join(self.plots_folder, f"{filename}")
        plt.savefig(filename, dpi=dpi)
        if show:
            plt.show()
        return fig, axes
    





if __name__ == "__main__":

    import os
    checkpoint = '1_ckpt_8_ep'
    # formation = 'triangle_w_5_followers_formation_dim_x_3_y_2-25' #
    formation = 'original_formation'
    folder = 'trajectories'
    folder_formation = os.path.join(folder,formation)
    
     
    trajectory_tracker = TrajectoryTracker.from_npz(f'{folder_formation}/{checkpoint}.npz')


    trajectory_tracker.plot(
                            env_idx = 0,
                            filename = f"{checkpoint}",
                            show = True,
                            title = f"",
                            show_steps = False,
                            show_formation = True,
                            formation_every_n = 100,
                            show_start_label=True,
                            dt=0.1
                        )


    