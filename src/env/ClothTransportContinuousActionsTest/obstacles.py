
# from dataclasses import dataclass



# @dataclass
# class BoxObstacles:
#     # measurements in meters
#     height: float = 3  
#     width: float = 120 
#     length: float = 10
#     num: int = 2

#     def set_position():
#         self.



# @dataclass
# class CylinderObstacles:
#     # measurements in meters
#     height: float = 2
#     radius: float = 0.5
#     num: int = 10 


# @dataclass
# class Obstacles:
#     num: int = 



#     def get_position():
#         self.



from dataclasses import dataclass, field
import torch
import genesis as gs


# ---------------------------------------------------------------------------
# Box Obstacles
# ---------------------------------------------------------------------------

@dataclass
class BoxObstaclesConfig:
    """Configuration / measurements for box obstacles (meters)."""
    height: float = 3.0
    width: float = 120.0
    length: float = 10.0
    num: int = 2


class BoxObstacleManager:
    def __init__(self, config: BoxObstaclesConfig, num_envs: int, rover_mngr):
        self.cfg        = config
        self.num_envs   = num_envs
        self.rover_mngr = rover_mngr
        self.num        = config.num

        # half-extents used by the box SDF (x=length/2, y=width/2)
        self._half_extents_base = torch.tensor(
            [config.length / 2.0, config.width / 2.0],
            device=gs.device, dtype=gs.tc_float
        )

        # Positions are set externally (e.g. by the scene builder)
        # Shape: [E, N, 3]
        self.positions: torch.Tensor = None

    # ------------------------------------------------------------------
    def set_positions(self, positions: torch.Tensor):
        """positions: [E, N, 3] world-space centers of each box."""
        self.positions = positions

    # ------------------------------------------------------------------
    def get_positions(self, mode: str = '3d') -> torch.Tensor:
        """Return [E, N, 2or3] box centers."""
        if mode == '2d':
            return self.positions[..., :2]
        return self.positions

    # ------------------------------------------------------------------
    def get_half_extents(self) -> torch.Tensor:
        """Return [E, N, 2] half-extents broadcast across envs and boxes."""
        return self._half_extents_base.view(1, 1, 2).expand(
            self.num_envs, self.num, 2
        )

    # ------------------------------------------------------------------
    def get_distances(self, use_radii: bool = False, mode: str = '3d',
                      env_idx=None, use_only_feature_radii: bool = False
                      ) -> torch.Tensor:
        """[E, R, N] closest distances from each rover to each box."""
        return self._get_rover_2_square_distance(
            box_pos      = self.get_positions(mode),
            half_extents = self.get_half_extents(),
            use_radii    = use_radii,
            mode         = mode,
            env_idx      = env_idx,
            use_only_feature_radii = use_only_feature_radii,
        )

    # ------------------------------------------------------------------
    def get_angles(self, env_idx=None) -> torch.Tensor:
        """[E, R, N] relative angles from each rover heading to each box."""
        return self._get_angle_to_box(
            box_pos      = self.get_positions('2d'),
            half_extents = self.get_half_extents(),
            env_idx      = env_idx,
        )

    # ------------------------------------------------------------------
    # Internal geometry helpers (same logic as your standalone functions)
    # ------------------------------------------------------------------

    def _get_rover_2_square_distance(self, box_pos, half_extents,
                                     use_radii, mode, env_idx,
                                     use_only_feature_radii):
        rover_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode=mode)

        if box_pos.dim() == 2:
            box_pos = box_pos.unsqueeze(0)
        box_pos      = box_pos.unsqueeze(1)           # [E,1,N,D]
        half_extents = half_extents.unsqueeze(1)      # [E,1,N,D]

        if mode == '2d':
            box_pos      = box_pos[..., :2]
            half_extents = half_extents[..., :2]
            rover_pos    = rover_pos[..., :2]

        rover_pos = rover_pos.unsqueeze(2)            # [E,R,1,D]

        diff     = rover_pos - box_pos                # [E,R,N,D]
        clamped  = torch.clamp(diff, -half_extents, half_extents)
        residual = diff - clamped                     # zero inside, nonzero outside
        distances = torch.linalg.norm(residual, dim=-1)  # [E,R,N]

        if use_radii:
            rover_radii = self.rover_mngr.ROVERS_RADII
            if use_only_feature_radii:
                rover_radii = torch.zeros(
                    (self.num_envs, self.rover_mngr.num_agents, 1),
                    device=gs.device, dtype=gs.tc_float
                )
            distances = distances - rover_radii

        if env_idx is not None:
            distances = distances[env_idx]
        return distances

    def _get_angle_to_box(self, box_pos, half_extents, env_idx):
        rover_pos      = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
        rovers_heading = self.rover_mngr.get_rovers_heading()

        if box_pos.dim() == 2:
            box_pos = box_pos.unsqueeze(0)

        box_pos      = box_pos[..., :2].unsqueeze(1)       # [E,1,N,2]
        half_extents = half_extents[..., :2].unsqueeze(1)  # [E,1,N,2]
        rover_pos    = rover_pos.unsqueeze(2)              # [E,R,1,2]

        diff          = rover_pos - box_pos
        clamped       = torch.clamp(diff, -half_extents, half_extents)
        closest_point = box_pos + clamped
        delta         = closest_point - rover_pos

        global_angle   = torch.atan2(delta[..., 1], delta[..., 0])
        relative_angle = global_angle - rovers_heading
        relative_angle = (relative_angle + torch.pi) % (2 * torch.pi) - torch.pi

        if env_idx is not None:
            relative_angle = relative_angle[env_idx]
        return relative_angle


# ---------------------------------------------------------------------------
# Cylinder Obstacles
# ---------------------------------------------------------------------------

@dataclass
class CylinderObstaclesConfig:
    """Configuration / measurements for cylinder obstacles (meters)."""
    height: float = 2.0
    radius: float = 0.5
    num: int = 10


class CylinderObstacleManager:
    def __init__(self, config: CylinderObstaclesConfig, num_envs: int, rover_mngr):
        self.cfg        = config
        self.num_envs   = num_envs
        self.rover_mngr = rover_mngr
        self.num        = config.num

        self._radii = torch.tensor(
            config.radius, device=gs.device, dtype=gs.tc_float
        ).expand(num_envs, config.num)               # [E, N]

        # Shape: [E, N, 3]
        self.positions: torch.Tensor = None

    # ------------------------------------------------------------------
    def set_positions(self, positions: torch.Tensor):
        """positions: [E, N, 3] world-space centers of each cylinder."""
        self.positions = positions

    # ------------------------------------------------------------------
    def get_positions(self, mode: str = '3d') -> torch.Tensor:
        if mode == '2d':
            return self.positions[..., :2]
        return self.positions

    # ------------------------------------------------------------------
    def get_radii(self) -> torch.Tensor:
        """Return [E, N] per-cylinder radii."""
        return self._radii

    # ------------------------------------------------------------------
    def get_distances(self, use_radii: bool = False, mode: str = '3d',
                      env_idx=None, use_only_feature_radii: bool = False
                      ) -> torch.Tensor:
        """[E, R, N] closest distances from each rover to each cylinder."""
        return self._get_rover_2_feature_distance(
            feature_pos  = self.get_positions(mode),
            radii        = self._radii,
            use_radii    = use_radii,
            mode         = mode,
            env_idx      = env_idx,
            use_only_feature_radii = use_only_feature_radii,
        )

    # ------------------------------------------------------------------
    def get_angles(self, env_idx=None) -> torch.Tensor:
        """[E, R, N] relative angles from each rover heading to each cylinder."""
        return self._get_angle_to_feature(
            feature_pos = self.get_positions('2d'),
            env_idx     = env_idx,
        )

    # ------------------------------------------------------------------
    # Internal geometry helpers (mirrors your existing standalone functions)
    # ------------------------------------------------------------------

    def _get_rover_2_feature_distance(self, feature_pos, radii, use_radii,
                                      mode, env_idx, use_only_feature_radii):
        rover_pos = self.rover_mngr.get_rovers_pos(to_tensor=True, mode=mode)

        if feature_pos.dim() == 2:
            feature_pos = feature_pos.unsqueeze(1)
        if mode == '2d':
            feature_pos = feature_pos[..., :2]

        feature_pos = feature_pos.unsqueeze(1)
        rover_pos.unsqueeze_(2)

        distances = torch.linalg.norm(rover_pos - feature_pos, dim=-1)  # [E,R,N]

        if use_radii:
            rover_radii = self.rover_mngr.ROVERS_RADII
            if use_only_feature_radii:
                rover_radii = torch.zeros(
                    (self.num_envs, self.rover_mngr.num_agents, 1),
                    device=gs.device, dtype=gs.tc_float
                )
            distances = distances - (rover_radii + radii.unsqueeze(1))

        if env_idx is not None:
            distances = distances[env_idx]
        return distances

    def _get_angle_to_feature(self, feature_pos, env_idx):
        rover_pos      = self.rover_mngr.get_rovers_pos(to_tensor=True, mode='2d')
        rovers_heading = self.rover_mngr.get_rovers_heading()

        if feature_pos.dim() == 2:
            feature_pos = feature_pos.unsqueeze(1)
        feature_pos = feature_pos[..., :2]

        rover_pos.unsqueeze_(2)
        delta = feature_pos.unsqueeze(1) - rover_pos

        global_angle   = torch.atan2(delta[..., 1], delta[..., 0])
        relative_angle = global_angle - rovers_heading
        relative_angle = (relative_angle + torch.pi) % (2 * torch.pi) - torch.pi

        if env_idx is not None:
            relative_angle = relative_angle[env_idx]
        return relative_angle


# ---------------------------------------------------------------------------
# General Obstacle Manager
# ---------------------------------------------------------------------------

@dataclass
class ObstaclesConfig:
    boxes:     BoxObstaclesConfig     = field(default_factory=BoxObstaclesConfig)
    cylinders: CylinderObstaclesConfig = field(default_factory=CylinderObstaclesConfig)

    @property
    def num(self) -> int:
        return self.boxes.num + self.cylinders.num


class ObstacleManager:
    """
    Aggregates BoxObstacleManager and CylinderObstacleManager.

    get_obs() returns a flat tensor [E, R, N_total * 2] where for each
    obstacle the two features are: (distance, angle).
    """

    def __init__(self, config: ObstaclesConfig, num_envs: int, rover_mngr):
        self.cfg      = config
        self.num_envs = num_envs

        self.box_mngr = BoxObstacleManager(config.boxes, num_envs, rover_mngr)
        self.cyl_mngr = CylinderObstacleManager(config.cylinders, num_envs, rover_mngr)

    # ------------------------------------------------------------------
    def set_positions(self,
                      box_positions: torch.Tensor,
                      cylinder_positions: torch.Tensor):
        """
        box_positions:      [E, N_box, 3]
        cylinder_positions: [E, N_cyl, 3]
        """
        self.box_mngr.set_positions(box_positions)
        self.cyl_mngr.set_positions(cylinder_positions)

    # ------------------------------------------------------------------
    def get_positions(self, mode: str = '3d') -> torch.Tensor:
        """Return [E, N_total, 2or3] concatenated positions."""
        return torch.cat([
            self.box_mngr.get_positions(mode),
            self.cyl_mngr.get_positions(mode),
        ], dim=1)

    # ------------------------------------------------------------------
    def get_distances(self, use_radii: bool = False, mode: str = '3d',
                      env_idx=None, use_only_feature_radii: bool = False
                      ) -> torch.Tensor:
        """Return [E, R, N_total] distances (boxes first, then cylinders)."""
        d_box = self.box_mngr.get_distances(use_radii, mode, env_idx, use_only_feature_radii)
        d_cyl = self.cyl_mngr.get_distances(use_radii, mode, env_idx, use_only_feature_radii)
        return torch.cat([d_box, d_cyl], dim=-1)

    # ------------------------------------------------------------------
    def get_angles(self, env_idx=None) -> torch.Tensor:
        """Return [E, R, N_total] angles (boxes first, then cylinders)."""
        a_box = self.box_mngr.get_angles(env_idx)
        a_cyl = self.cyl_mngr.get_angles(env_idx)
        return torch.cat([a_box, a_cyl], dim=-1)

    # ------------------------------------------------------------------
    def get_obs(self, use_radii: bool = True, mode: str = '2d',
                env_idx=None) -> torch.Tensor:
        """
        Returns a flat observation tensor [E, R, N_total * 2].
        For each obstacle the features are stacked as [distance, angle]
        and then flattened across all obstacles.

                     N_total obstacles
                     ┌──────┬──────┬─────┐
                     │dist  │angle │ ... │
                     └──────┴──────┴─────┘
        output:  [E, R, N_total * 2]
        """
        distances = self.get_distances(use_radii=use_radii, mode=mode, env_idx=env_idx)
        angles    = self.get_angles(env_idx=env_idx)

        # Interleave: [E,R,N] + [E,R,N] → [E,R,N,2] → [E,R,N*2]
        obs = torch.stack([distances, angles], dim=-1)
        return obs.flatten(start_dim=-2)
