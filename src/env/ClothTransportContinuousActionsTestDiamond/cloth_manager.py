
import os
import torch
import numpy as np
import genesis as gs
from types import SimpleNamespace as SN

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class ClothStrainTracker():
    """
    Measures the mechanical strain of the cloth mesh during a simulation.

    Strain is computed per-edge (both the structural "stretch" edges and the
    "bending" diagonal edges of the PBD cloth mesh) as the relative elongation
    with respect to each edge's rest length:

        strain_e = (current_length_e - rest_length_e) / rest_length_e

    A strain of 0 means the edge is exactly at its rest length, a positive
    strain means the cloth is stretched at that edge, and a negative strain
    means it is compressed/slack. All quantities are vectorized over the
    parallel Genesis environments, shape convention [E, ...].

    Usage:
        tracker = ClothStrainTracker(cloth_entity, num_envs=n_envs)

        # each sim step:
        tracker.update()

        # after episode:
        tracker.plot(env_idx=0)
        tracker.save(filename='strain')
        tracker.reset()
    """

    def __init__(self, cloth_entity, num_envs: int, save_path: str = None):
        self.cloth_entity = cloth_entity
        self.num_envs = num_envs

        # Structural (stretch) edges: [n_edges, 2] local particle indices
        self.edges = torch.as_tensor(np.asarray(cloth_entity.edges), device=gs.device, dtype=torch.long)
        self.edges_len_rest = torch.as_tensor(cloth_entity._edges_len_rest, device=gs.device, dtype=gs.tc_float)
        self.n_edges = self.edges.shape[0]

        # Bending (diagonal) edges, if the mesh exposes them (PBD2DEntity)
        inner_edges = getattr(cloth_entity, '_inner_edges', None)
        inner_edges_len_rest = getattr(cloth_entity, '_inner_edges_len_rest', None)
        if inner_edges is not None and inner_edges_len_rest is not None and len(inner_edges) > 0:
            # inner edges are stored as [v1, v2, v3, v4] where the diagonal is (v3, v4)
            self.inner_edges = torch.as_tensor(np.asarray(inner_edges)[:, 2:4], device=gs.device, dtype=torch.long)
            self.inner_edges_len_rest = torch.as_tensor(inner_edges_len_rest, device=gs.device, dtype=gs.tc_float)
        else:
            self.inner_edges = None
            self.inner_edges_len_rest = None

        self.save_path = None
        if save_path is not None:
            self.save_path = os.path.join(save_path, "strain")
            os.makedirs(self.save_path, exist_ok=True)
            self.plots_folder = os.path.join(self.save_path, "plots")
            os.makedirs(self.plots_folder, exist_ok=True)
            self.data_folder = os.path.join(self.save_path, "data")
            os.makedirs(self.data_folder, exist_ok=True)

        # History buffers, one entry per recorded step: [E, n_edges]
        self.strain_history: list = []
        self.max_strain_history: list = []   # [E]
        self.mean_strain_history: list = []  # [E]

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------

    def _edge_strain(self, particles_pos: torch.Tensor, edges: torch.Tensor, len_rest: torch.Tensor) -> torch.Tensor:
        """particles_pos: [E, n_particles, 3]. Returns strain: [E, n_edges]."""
        p1 = particles_pos[:, edges[:, 0], :]
        p2 = particles_pos[:, edges[:, 1], :]
        current_len = torch.linalg.norm(p1 - p2, dim=-1)
        return (current_len - len_rest) / len_rest

    def compute_strain(self, envs_idx=None) -> torch.Tensor:
        """
        Computes the current per-edge stretch strain for the requested envs.
        Returns: [E, n_edges] tensor.
        """
        particles_pos = self.cloth_entity.get_particles_pos(envs_idx=envs_idx)
        if particles_pos.dim() == 2:  # single env collapsed by genesis
            particles_pos = particles_pos.unsqueeze(0)
        return self._edge_strain(particles_pos, self.edges, self.edges_len_rest)

    def compute_bending_strain(self, envs_idx=None) -> torch.Tensor:
        """Same as compute_strain but for the bending (diagonal) edges."""
        if self.inner_edges is None:
            return None
        particles_pos = self.cloth_entity.get_particles_pos(envs_idx=envs_idx)
        if particles_pos.dim() == 2:
            particles_pos = particles_pos.unsqueeze(0)
        return self._edge_strain(particles_pos, self.inner_edges, self.inner_edges_len_rest)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def update(self):
        """Computes the current strain and appends it to the history buffers."""
        strain = self.compute_strain()  # [E, n_edges]
        self.strain_history.append(strain.detach().cpu())
        self.max_strain_history.append(strain.max(dim=-1).values.detach().cpu())
        self.mean_strain_history.append(strain.mean(dim=-1).detach().cpu())
        return strain

    def reset(self, envs_idx=None):
        """Clears the recorded history. envs_idx is accepted for API symmetry
        with the other trackers but the strain history is env-agnostic in
        storage (all envs are kept together), so a full reset is done."""
        self.strain_history.clear()
        self.max_strain_history.clear()
        self.mean_strain_history.clear()

    # ------------------------------------------------------------------
    # Accessors / statistics
    # ------------------------------------------------------------------

    @property
    def num_steps(self) -> int:
        return len(self.strain_history)

    def get_strain_history(self, env_idx: int = 0) -> np.ndarray:
        """Returns [T, n_edges] numpy array of strain over time for one env."""
        if not self.strain_history:
            return np.zeros((0, self.n_edges), dtype=np.float32)
        stacked = torch.stack(self.strain_history, dim=0)  # [T, E, n_edges]
        return stacked[:, env_idx].numpy()

    def get_current_stats(self, envs_idx=None) -> SN:
        """Instantaneous strain statistics for the current sim state, useful
        to expose live values (e.g. to a reward function or logger)."""
        strain = self.compute_strain(envs_idx=envs_idx)
        stats = SN()
        stats.strain = strain
        stats.max = strain.max(dim=-1).values
        stats.mean = strain.mean(dim=-1)
        stats.std = strain.std(dim=-1)
        return stats

    def get_summary(self, env_idx: int = 0) -> dict:
        """Aggregate statistics over the whole recorded episode for one env."""
        hist = self.get_strain_history(env_idx)  # [T, n_edges]
        if hist.size == 0:
            return {
                "max_strain": 0.0, "mean_strain": 0.0, "min_strain": 0.0,
                "std_strain": 0.0, "peak_step": 0, "num_steps": 0,
            }
        max_over_time = hist.max(axis=-1)  # [T]
        return {
            "max_strain": float(hist.max()),
            "mean_strain": float(hist.mean()),
            "min_strain": float(hist.min()),
            "std_strain": float(hist.std()),
            "peak_step": int(np.argmax(max_over_time)),
            "num_steps": int(hist.shape[0]),
        }

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save(self, filename: str = 'strain', env_idx: int = None):
        """
        Save strain history (and summary statistics) to a .npz file.

        Args:
            filename: base file name (no extension)
            env_idx:  if given, save only that env; otherwise save all envs
        """
        if not self.strain_history:
            return

        stacked = torch.stack(self.strain_history, dim=0).numpy()          # [T, E, n_edges]
        max_stacked = torch.stack(self.max_strain_history, dim=0).numpy()  # [T, E]
        mean_stacked = torch.stack(self.mean_strain_history, dim=0).numpy()  # [T, E]

        if env_idx is not None:
            stacked = stacked[:, env_idx]
            max_stacked = max_stacked[:, env_idx]
            mean_stacked = mean_stacked[:, env_idx]

        data = {
            'strain':          stacked,      # [T, (E,) n_edges]
            'max_strain':      max_stacked,  # [T, (E,)]
            'mean_strain':     mean_stacked,  # [T, (E,)]
            'edges_len_rest':  self.edges_len_rest.cpu().numpy(),
            'num_envs':        np.int32(self.num_envs),
            'num_edges':       np.int32(self.n_edges),
            'num_steps':       np.int32(self.num_steps),
        }

        out_path = os.path.join(self.data_folder, filename) if self.save_path else filename
        np.savez(out_path, **data)
        print(f"Saved {self.num_steps} strain steps -> '{out_path}.npz'")

    @classmethod
    def load(cls, path: str) -> dict:
        archive = np.load(path if path.endswith('.npz') else path + '.npz')
        return dict(archive)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(
        self,
        env_idx: int = 0,
        show: bool = True,
        filename: str = 'strain',
        title: str = None,
        dpi: int = 300,
        dt: float = 1.0,
    ):
        """
        Plots max/mean strain over time for a single environment, plus a
        histogram of the strain distribution over the whole episode.
        """
        hist = self.get_strain_history(env_idx)  # [T, n_edges]
        if hist.size == 0:
            return None, None

        T = hist.shape[0]
        t_axis = np.arange(T) * dt
        max_over_time = hist.max(axis=-1)
        mean_over_time = hist.mean(axis=-1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        ax1.set_title(title or f"Cloth Strain over Time - env {env_idx}")
        ax1.plot(t_axis, max_over_time, color='#c0392b', linewidth=1.5, label='Max strain')
        ax1.plot(t_axis, mean_over_time, color='#2980b9', linewidth=1.5, label='Mean strain')
        ax1.fill_between(t_axis, mean_over_time, max_over_time, color='#c0392b', alpha=0.1)
        ax1.axhline(0.0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
        ax1.set_xlabel('Time (s)' if dt != 1.0 else 'Step')
        ax1.set_ylabel('Strain (dimensionless)')
        ax1.grid(True, linestyle='--', alpha=0.4)
        ax1.legend(loc='best')

        ax2.set_title('Strain Distribution (all edges, all steps)')
        ax2.hist(hist.flatten(), bins=60, color='#2980b9', alpha=0.8)
        ax2.axvline(0.0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
        ax2.set_xlabel('Strain (dimensionless)')
        ax2.set_ylabel('Count')
        ax2.grid(True, linestyle='--', alpha=0.4)

        plt.tight_layout()

        if self.save_path:
            out_path = os.path.join(self.plots_folder, filename)
            fig.savefig(out_path + '.png', dpi=dpi, bbox_inches='tight')

        if show:
            plt.show()
        plt.close(fig)
        return fig, (ax1, ax2)

    def plot_strain_heatmap(
        self,
        env_idx: int = 0,
        step: int = -1,
        show: bool = True,
        filename: str = 'strain_heatmap',
        dpi: int = 300,
    ):
        """
        Plots the cloth particles colored by per-particle strain (averaged
        over the edges incident to each particle) for a single time step,
        giving a spatial view of where the cloth is most stressed.
        """
        if not self.strain_history:
            return None, None

        strain_t = self.strain_history[step][env_idx].numpy()  # [n_edges]
        particles_pos = self.cloth_entity.get_particles_pos(envs_idx=[env_idx])
        if particles_pos.dim() == 3:
            particles_pos = particles_pos[0]
        particles_pos = particles_pos.detach().cpu().numpy()  # [n_particles, 3]

        n_particles = particles_pos.shape[0]
        particle_strain_sum = np.zeros(n_particles, dtype=np.float32)
        particle_strain_count = np.zeros(n_particles, dtype=np.float32)
        edges_np = self.edges.cpu().numpy()
        for e_idx, (v1, v2) in enumerate(edges_np):
            particle_strain_sum[v1] += strain_t[e_idx]
            particle_strain_sum[v2] += strain_t[e_idx]
            particle_strain_count[v1] += 1
            particle_strain_count[v2] += 1
        particle_strain_count[particle_strain_count == 0] = 1
        particle_strain = particle_strain_sum / particle_strain_count

        fig, ax = plt.subplots(figsize=(6, 6))
        sc = ax.scatter(
            particles_pos[:, 0], particles_pos[:, 1],
            c=particle_strain, cmap='coolwarm', vmin=-np.abs(particle_strain).max(),
            vmax=np.abs(particle_strain).max(), s=18, zorder=2,
        )
        ax.set_aspect('equal')
        ax.set_title(f'Cloth Strain Map - env {env_idx}, step {step}')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.grid(True, linestyle='--', alpha=0.3)
        fig.colorbar(sc, ax=ax, label='Avg. particle strain')

        plt.tight_layout()

        if self.save_path:
            out_path = os.path.join(self.plots_folder, filename)
            fig.savefig(out_path + '.png', dpi=dpi, bbox_inches='tight')

        if show:
            plt.show()
        plt.close(fig)
        return fig, ax


class ClothManager():
    Z_INITIAL_VALUE = 1.2675 #distance to reach the tracers grip TODO: Get this height from the Tracer URDF file
    DIM = [0.5, 0.5] #TODO: get the dimension from .obj

    def __init__(self, scene, entities_cfg, n_envs, display=True, position=(0.0,0.0), save_path=None):
        self.info= SN()
        self.info.dim = torch.tensor(self.DIM + [self.Z_INITIAL_VALUE] , device=gs.device, dtype=gs.tc_float)
        self.info.scale = (entities_cfg.cloth.scale[0], entities_cfg.cloth.scale[1] ,1) #using same value to scale x and y
        self.info.rho = entities_cfg.cloth.rho
        self.info.scaled_dim = self.info.dim*torch.tensor(self.info.scale, device=gs.device)
        self.info.position = (position[0], position[1], self.Z_INITIAL_VALUE)
        self.info.cloth_bounds = torch.tensor([-self.info.scaled_dim[0]/2, self.info.scaled_dim[0]/2,-self.info.scaled_dim[1]/2, self.info.scaled_dim[1]/2], device=gs.device)
        self.info.cloth_bounds_generalized = [-torch.max(self.info.cloth_bounds), torch.max(self.info.cloth_bounds)] # generalizes bounds to square cloth

        self.n_envs = n_envs
        self.corner_particle_pos = None
        self.prev_corner_particle_pos = None
        self.closest_particle_idx = []
        self.strain = None

        if display:
            self.cloth_entity = scene.add_entity(   material=gs.materials.PBD.Cloth(rho=0.5),


                                                        morph=gs.morphs.Mesh(
                                                            file='meshes/cloth.obj',
                                                            scale=self.info.scale,
                                                            pos= self.info.position,
                                                            euler=(0.0, 0.0, 0.0),
                                                        ),
                                                        surface=gs.surfaces.Default(
                                                                color=(0.1725, 0.3725, 0.2039, 1.0),
                                                                vis_mode='visual',
                                                                )
                                                        )

            self.strain = ClothStrainTracker(self.cloth_entity, num_envs=n_envs, save_path=save_path)


    def get_cloth_closest_particle_to_robot_sphere(self, rover_mngr):
        self.closest_particle_idx = []
        rovers_pos = rover_mngr.get_rovers_sphere_pos()
        self.corner_particle_pos = rovers_pos
        self.prev_corner_particle_pos = rovers_pos
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.closest_particle_idx.append(self.cloth_entity.find_closest_particle(rovers_pos[agent_idx]).unsqueeze(1))

    def fix_cloth_to_rovers(self, rover_mngr): #genesis sim not working as it should
        for agent_idx in range(rover_mngr.get_rovers_num()):
            sphere_link_id = rover_mngr.rovers[agent_idx].agent.get_link('sphere_sheet_holder_link')
            self.cloth_entity.fix_particles_to_link(link_idx=rover_mngr.rovers[agent_idx].agent.get_link('sphere_sheet_holder_link').idx, #_local,
                                                     particles_idx_local=self.closest_particle_idx[agent_idx])

    def set_particles_zero_velocity(self, envs_idx=None):
        particles_idx = [particle for particle in range(self.cloth_entity.n_particles)]
        self.cloth_entity.set_particles_vel(0.0, particles_idx_local=particles_idx, envs_idx=envs_idx)


    def fix_cloth_particles(self,rover_mngr, envs_idx=None): #DEBUG
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.cloth_entity.fix_particles(particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)

    def release_cloth_particles(self,rover_mngr, envs_idx=None): #DEBUG
        for agent_idx in range(rover_mngr.get_rovers_num()):
            self.cloth_entity.release_particle(particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)

    def move_particles(self, rover_mngr, envs_idx=None):
        self.corner_particle_pos = rover_mngr.get_rovers_sphere_pos(to_tensor=True, env_idx=envs_idx)

        for agent_idx in range(rover_mngr.get_rovers_num()):
            pos = self.corner_particle_pos[:,agent_idx,:].squeeze(0).squeeze(0)
            # if envs_idx != None and len(envs_idx) == 1:
            #     pos = self.corner_particle_pos[:,agent_idx,:].unsqueeze(0)
            self.cloth_entity.set_particles_pos(pos,particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)
        self.set_particles_zero_velocity(envs_idx=envs_idx)

    def update_motion(self, rover_mngr, envs_idx=None):

        self.set_particles_zero_velocity(envs_idx=envs_idx)


        # self.set_particles_zero_velocity(envs_idx=envs_idx)
        # self.release_cloth_particles(rover_mngr=rover_mngr, envs_idx=envs_idx)
        # self.move_particles(rover_mngr=rover_mngr, envs_idx=envs_idx)
        # self.get_cloth_closest_particle_to_robot_sphere(rover_mngr=rover_mngr)
        # self.fix_cloth_particles(rover_mngr=rover_mngr,envs_idx=envs_idx)

    def reset_cloth_position(self, rover_mngr, envs_idx=None):

        # poss = rover_mngr.get_rovers_init_pos()
        # poss[:,:,2] = rover_mngr.get_rovers_sphere_pos(to_tensor=True, env_idx=envs_idx)[:,:,2]

        self.cloth_entity.set_position(self.info.position)

        # for agent_idx in range(rover_mngr.get_rovers_num()):
        #     pos = poss[:,agent_idx,:].squeeze(0).squeeze(0)
        #     # if envs_idx != None and len(envs_idx) == 1:
        #     #     pos = self.corner_particle_pos[:,agent_idx,:].unsqueeze(0)
        #     self.cloth_entity.set_particles_pos(pos,particles_idx_local=self.closest_particle_idx[agent_idx], envs_idx=envs_idx)
        self.set_particles_zero_velocity(envs_idx=envs_idx)

    def update_strain(self):
        """Records the current cloth strain, if strain tracking is enabled."""
        if self.strain is not None:
            return self.strain.update()
        return None
