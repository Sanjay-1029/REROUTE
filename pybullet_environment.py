"""PyBullet simulation featuring an articulated quadruped, 4-room indoor house benchmark, and GUI telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable

import pybullet as p
import pybullet_data

from environment import Environment, MoveResult, Position


def _wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _lerp_angle_rad(start: float, target: float, alpha: float) -> float:
    diff = _wrap_angle_rad(target - start)
    return _wrap_angle_rad(start + diff * max(0.0, min(1.0, alpha)))


def _lerp_deg(start: float, target: float, alpha: float) -> float:
    diff = (target - start + 180.0) % 360.0 - 180.0
    return start + diff * max(0.0, min(1.0, alpha))


def _ensure_indoor_floor_texture() -> str | None:
    """Generate a cached procedural warm oak/tile parquet PNG for GUI floor texturing."""
    tex_path = Path(tempfile.gettempdir()) / "reroute_indoor_parquet_tile_v1.png"
    if tex_path.is_file() and tex_path.stat().st_size > 0:
        return str(tex_path)
    try:
        import cv2
        import numpy as np

        size = 256
        img = np.zeros((size, size, 3), dtype=np.uint8)
        # Warm light-oak / travertine tile base (BGR)
        img[:, :] = (176, 198, 214)
        tile = 64
        for y in range(0, size, tile):
            for x in range(0, size, tile):
                alt = ((x // tile) + (y // tile)) % 2
                shade = (168, 191, 208) if alt == 0 else (182, 204, 220)
                img[y : y + tile, x : x + tile] = shade
                # Subtle wood-grain lines
                for g in range(8, tile, 16):
                    if alt == 0:
                        img[y + g : y + g + 1, x : x + tile] = (158, 180, 197)
                    else:
                        img[y : y + tile, x + g : x + g + 1] = (162, 185, 202)
        # Grout borders
        for k in range(0, size, tile):
            img[k : k + 2, :] = (135, 152, 166)
            img[:, k : k + 2] = (135, 152, 166)
        cv2.imwrite(str(tex_path), img)
        return str(tex_path)
    except Exception:
        return None


@dataclass
class PatrollingObstacle:
    """Kinematic/velocity-stepped dynamic indoor obstacle (`baseMass > 0`)."""

    name: str
    body_id: int
    waypoints: list[Position]
    speed: float = 1.35
    base_z: float = 0.20
    waypoint_index: int = 1
    direction_step: int = 1
    current_cell: Position = (0, 0)
    registered_cell: Position | None = field(default=None)


# Sentinel defaults used to detect whether caller requested default 4-room house vs custom grid
_DEFAULT_SENTINEL = object()


class PyBulletEnvironment(Environment):
    """Connects REROUTE's environment to a 4-room indoor house or custom grid in PyBullet."""

    CELL_SIZE = 1.5
    ROBOT_RADIUS = 0.22
    ROBOT_HEIGHT = 0.35
    ROBOT_SPEED = 1.8
    SENSOR_RANGE = 2.0
    SENSOR_OFFSET_MARGIN = 0.05
    FRONT_LASER_EXACT_SPAN = 0.800
    OBSTACLE_DETECTION_DISTANCE = 1.20
    DOORWAY_CLEAR_WIDTH = 1.40
    WALL_HEIGHT = 1.20

    INDOOR_WIDTH = 12
    INDOOR_HEIGHT = 12
    INDOOR_START: Position = (1, 10)  # Living Room (Bottom-Left)
    INDOOR_GOAL: Position = (10, 2)   # Room 4 (Top-Right)

    QUADRUPED_CANDIDATES: tuple[tuple[str, float, float], ...] = (
        ("quadruped/quadruped.urdf", 0.80, 0.19),
        ("laikago/laikago_toes_zup.urdf", 0.40, 0.22),
        ("laikago/laikago.urdf", 0.40, 0.22),
    )

    CARDINAL_SENSOR_TO_GRID_DELTA: dict[str, Position] = {
        "front": (1, 0),   # +X world -> +X grid (right)
        "back": (-1, 0),   # -X world -> -X grid (left)
        "right": (0, 1),   # -Y world -> +Y grid (down)
        "left": (0, -1),   # +Y world -> -Y grid (up)
    }

    def __init__(
        self,
        width: Any = _DEFAULT_SENTINEL,
        height: Any = _DEFAULT_SENTINEL,
        agent_position: Any = _DEFAULT_SENTINEL,
        goal_position: Any = _DEFAULT_SENTINEL,
        obstacles: Any = _DEFAULT_SENTINEL,
        gui: bool = True,
        realtime: bool = True,
        scene: str | None = None,
    ):
        # Default to realistic 4-room indoor house when no explicit grid parameters are supplied
        use_indoor = (
            scene == "indoor_house"
            or (
                scene is None
                and width is _DEFAULT_SENTINEL
                and height is _DEFAULT_SENTINEL
                and agent_position is _DEFAULT_SENTINEL
                and goal_position is _DEFAULT_SENTINEL
                and obstacles is _DEFAULT_SENTINEL
            )
        )
        self.scene_mode = "indoor_house" if use_indoor else "grid"

        if use_indoor:
            eff_width = self.INDOOR_WIDTH if width is _DEFAULT_SENTINEL else int(width)
            eff_height = self.INDOOR_HEIGHT if height is _DEFAULT_SENTINEL else int(height)
            eff_start = self.INDOOR_START if agent_position is _DEFAULT_SENTINEL else tuple(agent_position)
            eff_goal = self.INDOOR_GOAL if goal_position is _DEFAULT_SENTINEL else tuple(goal_position)
            eff_obstacles = self._indoor_mapped_obstacles() if obstacles is _DEFAULT_SENTINEL else obstacles
        else:
            eff_width = 10 if width is _DEFAULT_SENTINEL else int(width)
            eff_height = 10 if height is _DEFAULT_SENTINEL else int(height)
            eff_start = (0, 0) if agent_position is _DEFAULT_SENTINEL else agent_position
            eff_goal = (9, 9) if goal_position is _DEFAULT_SENTINEL else goal_position
            eff_obstacles = None if obstacles is _DEFAULT_SENTINEL else obstacles

        super().__init__(
            width=eff_width,
            height=eff_height,
            agent_position=eff_start,
            goal_position=eff_goal,
            obstacles=eff_obstacles,
        )

        self.gui = gui
        self.realtime = realtime
        self.client = p.connect(p.GUI if gui else p.DIRECT)

        if self.client < 0:
            raise RuntimeError("Could not connect to PyBullet.")

        self._data_path = pybullet_data.getDataPath()
        p.setAdditionalSearchPath(self._data_path)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1.0 / 240.0, physicsClientId=self.client)

        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1, physicsClientId=self.client)

        self.obstacle_bodies: dict[Position, int] = {}
        self.static_scene_bodies: list[int] = []
        self.unmapped_prop_positions: dict[Position, str] = {}
        self.patrolling_obstacles: list[PatrollingObstacle] = []
        self._patroller_cells: set[Position] = set()
        self.leg_joints: list[dict[str, float | int | str]] = []
        self.robot_urdf_used: str = ""
        self.standing_z: float = 0.19
        self._heading_yaw: float = 0.0 if use_indoor else -math.pi / 2.0
        self._laser_line_id: int = -1
        self._path_debug_ids: list[int] = []
        self._room_label_ids: list[int] = []
        self._cam_target: list[float] = [0.0, 0.0, 0.18]
        self._cam_yaw_deg: float = math.degrees(self._heading_yaw) - 90.0

        # Build textured indoor floor slab (static baseMass=0 rigid body)
        self.plane_id = self._create_indoor_floor()

        # Shared reusable obstacle shapes for dynamic grid obstacles
        self._obstacle_collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.43, 0.43, 0.35],
            physicsClientId=self.client,
        )
        self._obstacle_visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.43, 0.43, 0.35],
            rgbaColor=[0.85, 0.2, 0.15, 1],
            physicsClientId=self.client,
        )

        self._create_robot()
        self._create_goal_marker()

        if self.scene_mode == "indoor_house":
            self.build_indoor_house_scene()
        else:
            self._sync_obstacles()

        if self.gui:
            rx, ry = self._world_position(self.agent_position)
            self._cam_target = [rx, ry, 0.18]
            self._cam_yaw_deg = math.degrees(self._heading_yaw) - 90.0
            self._update_follow_camera(rx, ry, self._heading_yaw, snap=True)
            self._update_laser_overlay(self._heading_yaw)

        print(f"REROUTE: PyBullet environment initialized ({self.robot_urdf_used}, mode={self.scene_mode}).")
        print(f"Robot starting position: {self.agent_position}")
        print(f"Goal position: {self.goal_position}")
        print(f"Physical obstacles: {len(self.obstacle_bodies) + len(self.static_scene_bodies)}")

    @classmethod
    def _indoor_wall_cells(cls) -> dict[Position, str]:
        """Interior partition wall cells defining Living Room, Room 2, Room 3, Room 4, and 1.4m doorways."""
        walls: dict[Position, str] = {}
        # Left wing vertical wall x=4:
        #   Room 2 (y=0..5) has 1.4m doorways at (4, 1) and (4, 4)
        #   Living Room (y=7..11) has 1.4m doorways at (4, 8) and (4, 10)
        for y in range(cls.INDOOR_HEIGHT):
            if y not in {1, 4, 8, 10}:
                walls[(4, y)] = "vertical"

        # Left wing horizontal divider y=6 (x=0..4) separating Living Room and Room 2
        for x in range(0, 5):
            walls[(x, 6)] = "horizontal"

        # Right wing vertical wall x=7:
        #   Room 4 (y=0..5) has 1.4m doorways at (7, 1) and (7, 4)
        #   Room 3 (y=7..11) has 1.4m doorway at (7, 9)
        for y in range(cls.INDOOR_HEIGHT):
            if y not in {1, 4, 9}:
                walls[(7, y)] = "vertical"

        # Right wing horizontal divider y=6 (x=7..11) separating Room 3 and Room 4
        for x in range(7, cls.INDOOR_WIDTH):
            walls[(x, 6)] = "horizontal"

        return walls

    @classmethod
    def _indoor_mapped_furniture(cls) -> dict[Position, str]:
        """Static furniture props mapped into the initial occupancy representation."""
        return {
            (1, 8): "sofa_west",
            (2, 8): "sofa_east",
            (1, 9): "coffee_table",
            (5, 5): "corridor_console",
            (1, 2): "study_desk",
            (9, 9): "dining_table_west",
            (10, 9): "dining_table_east",
        }

    @classmethod
    def _indoor_mapped_obstacles(cls) -> list[Position]:
        return sorted(set(cls._indoor_wall_cells().keys()) | set(cls._indoor_mapped_furniture().keys()))

    def room_name_at(self, position: Position) -> str:
        """Return human-readable room zone for telemetry reporting."""
        x, y = position
        if x <= 3 and y >= 7:
            return "LIVING ROOM"
        if x <= 3 and y <= 5:
            return "ROOM 2"
        if x >= 8 and y >= 7:
            return "ROOM 3"
        if x >= 8 and y <= 5:
            return "ROOM 4 (GOAL)"
        if x in {4, 7}:
            return "DOORWAY"
        return "CENTRAL CORRIDOR"

    def _managed_obstacles(self) -> set[Position]:
        """Grid obstacles managed as generic boxes (excludes custom 3D indoor house props & patrollers)."""
        if self.scene_mode == "indoor_house":
            return (
                (self._static_obstacles - set(self._indoor_mapped_obstacles()))
                | (set(self._dynamic_obstacles) - self._patroller_cells)
            )
        return super()._managed_obstacles()

    def _world_position(self, position: Position) -> tuple[float, float]:
        x, y = position
        return x * self.CELL_SIZE, -y * self.CELL_SIZE

    def _grid_from_world(self, wx: float, wy: float) -> Position:
        gx = int(round(wx / self.CELL_SIZE))
        gy = int(round(-wy / self.CELL_SIZE))
        gx = max(0, min(self.width - 1, gx))
        gy = max(0, min(self.height - 1, gy))
        return gx, gy

    def _create_indoor_floor(self) -> int:
        """Create a static baseMass=0 indoor floor surface with tiled wood/stone texture in GUI mode."""
        span_x = self.width * self.CELL_SIZE + 2.0
        span_y = self.height * self.CELL_SIZE + 2.0
        center_x = (self.width - 1) * self.CELL_SIZE / 2.0
        center_y = -(self.height - 1) * self.CELL_SIZE / 2.0
        half_thickness = 0.05

        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[span_x / 2.0, span_y / 2.0, half_thickness],
            physicsClientId=self.client,
        )
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[span_x / 2.0, span_y / 2.0, half_thickness],
            rgbaColor=[0.85, 0.79, 0.70, 1.0],
            specularColor=[0.2, 0.2, 0.2],
            physicsClientId=self.client,
        )
        floor_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[center_x, center_y, -half_thickness],
            physicsClientId=self.client,
        )
        p.changeDynamics(floor_id, -1, lateralFriction=0.8, physicsClientId=self.client)

        if self.gui:
            tex_file = _ensure_indoor_floor_texture()
            if tex_file:
                try:
                    tex_id = p.loadTexture(tex_file, physicsClientId=self.client)
                    p.changeVisualShape(
                        floor_id,
                        -1,
                        textureUniqueId=tex_id,
                        rgbaColor=[1.0, 1.0, 1.0, 1.0],
                        physicsClientId=self.client,
                    )
                except Exception:
                    pass
        return floor_id

    def build_indoor_house_scene(self) -> None:
        """Construct the 4-room house walls, 1.4m doorways, furniture props, unmapped hazards, and patrollers."""
        half_h = self.WALL_HEIGHT / 2.0
        wall_color = [0.92, 0.90, 0.86, 1.0]
        trim_color = [0.42, 0.34, 0.27, 1.0]

        # 1. Outer perimeter walls (height=1.2m) enclosing the 12x12 floorplan
        min_x = -0.80
        max_x = (self.width - 1) * self.CELL_SIZE + 0.80
        max_y = 0.80
        min_y = -(self.height - 1) * self.CELL_SIZE - 0.80
        mid_x = (min_x + max_x) / 2.0
        mid_y = (min_y + max_y) / 2.0
        half_span_x = (max_x - min_x) / 2.0
        half_span_y = (max_y - min_y) / 2.0
        wall_thick = 0.10

        perimeter_specs = [
            ([half_span_x, wall_thick, half_h], [mid_x, max_y, half_h]),   # North outer wall
            ([half_span_x, wall_thick, half_h], [mid_x, min_y, half_h]),   # South outer wall
            ([wall_thick, half_span_y, half_h], [min_x, mid_y, half_h]),   # West outer wall
            ([wall_thick, half_span_y, half_h], [max_x, mid_y, half_h]),   # East outer wall
        ]
        for half_ext, pos in perimeter_specs:
            c_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_ext, physicsClientId=self.client)
            v_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_ext, rgbaColor=wall_color, physicsClientId=self.client)
            b_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=c_id, baseVisualShapeIndex=v_id, basePosition=pos, physicsClientId=self.client)
            self.static_scene_bodies.append(b_id)

        # 2. Interior partition walls + exact 1.40m doorway frames
        wall_cells = self._indoor_wall_cells()
        doorways = {
            (4, 1): "vertical",
            (4, 4): "vertical",
            (4, 8): "vertical",
            (4, 10): "vertical",
            (7, 1): "vertical",
            (7, 4): "vertical",
            (7, 9): "vertical",
        }
        # Solid wall segment half-length: 0.75m normally; adjacent to a doorway extends 0.05m so opening = 1.50 - 2*0.05 = 1.40m exact!
        v_wall_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.43, 0.75, half_h], physicsClientId=self.client)
        v_wall_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.14, 0.75, half_h], rgbaColor=wall_color, physicsClientId=self.client)
        h_wall_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.75, 0.43, half_h], physicsClientId=self.client)
        h_wall_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.75, 0.14, half_h], rgbaColor=wall_color, physicsClientId=self.client)

        for (wx, wy), orient in wall_cells.items():
            px, py = self._world_position((wx, wy))
            if orient == "vertical":
                b_id = p.createMultiBody(0, v_wall_col, v_wall_vis, [px, py, half_h], physicsClientId=self.client)
            else:
                b_id = p.createMultiBody(0, h_wall_col, h_wall_vis, [px, py, half_h], physicsClientId=self.client)
            self.static_scene_bodies.append(b_id)

        # Doorway jambs & header lintels creating exact 1.40m clear openings (`DOORWAY_CLEAR_WIDTH = 1.40`)
        jamb_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.025, half_h], rgbaColor=trim_color, physicsClientId=self.client)
        lintel_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.16, 0.75, 0.08], rgbaColor=trim_color, physicsClientId=self.client)
        half_opening = self.DOORWAY_CLEAR_WIDTH / 2.0  # 0.70m -> 1.40m clear width!
        for (dx, dy), _ in doorways.items():
            cx, cy = self._world_position((dx, dy))
            for sign in (-1.0, 1.0):
                self.static_scene_bodies.append(
                    p.createMultiBody(0, -1, jamb_vis, [cx, cy + sign * (half_opening + 0.025), half_h], physicsClientId=self.client)
                )
            self.static_scene_bodies.append(
                p.createMultiBody(0, -1, lintel_vis, [cx, cy, self.WALL_HEIGHT - 0.08], physicsClientId=self.client)
            )

        # Subtle visual room accent rugs (`gui=True` only) + room text labels
        if self.gui:
            rugs = [
                ((1.5, 9.2), [2.1, 2.1, 0.003], [0.28, 0.42, 0.58, 0.85]),   # Living Room rug
                ((1.5, 2.5), [1.9, 1.9, 0.003], [0.35, 0.48, 0.42, 0.85]),   # Room 2 rug
                ((9.5, 9.2), [1.9, 1.9, 0.003], [0.55, 0.36, 0.32, 0.85]),   # Room 3 rug
                ((9.5, 2.5), [2.1, 2.1, 0.003], [0.22, 0.52, 0.38, 0.85]),   # Room 4 goal rug
            ]
            for (rx, ry), r_ext, r_col in rugs:
                wx = rx * self.CELL_SIZE
                wy = -ry * self.CELL_SIZE
                rv = p.createVisualShape(p.GEOM_BOX, halfExtents=r_ext, rgbaColor=r_col, physicsClientId=self.client)
                self.static_scene_bodies.append(p.createMultiBody(0, -1, rv, [wx, wy, 0.004], physicsClientId=self.client))

            room_labels = [
                ("LIVING ROOM", (1.5, 9.5), 1.45, [0.95, 0.96, 1.0]),
                ("ROOM 2", (1.5, 2.5), 1.45, [0.85, 0.95, 0.92]),
                ("ROOM 3", (9.5, 9.5), 1.45, [0.98, 0.88, 0.85]),
                ("ROOM 4", (9.5, 2.8), 1.55, [0.45, 1.0, 0.65]),
                ("ROOM 4 - GOAL", self.goal_position, 0.95, [0.15, 1.0, 0.45]),
            ]
            for text, (lx, ly), lz, rgb in room_labels:
                wx = lx * self.CELL_SIZE
                wy = -ly * self.CELL_SIZE
                tid = p.addUserDebugText(
                    text=text,
                    textPosition=[wx, wy, lz],
                    textColorRGB=rgb,
                    textSize=1.35,
                    physicsClientId=self.client,
                )
                self._room_label_ids.append(tid)

        # 3. Mapped Static Indoor Furniture Props
        self._spawn_sofa_prop((1, 8))
        self._spawn_sofa_prop((2, 8))
        self._spawn_table_prop((1, 9), half_ext=[0.43, 0.43, 0.24], color=[0.46, 0.29, 0.16, 1.0])   # Living room coffee table
        self._spawn_table_prop((5, 5), half_ext=[0.43, 0.40, 0.38], color=[0.30, 0.20, 0.14, 1.0])   # Corridor console table
        self._spawn_table_prop((1, 2), half_ext=[0.43, 0.43, 0.36], color=[0.52, 0.38, 0.24, 1.0])   # Room 2 study desk
        self._spawn_table_prop((9, 9), half_ext=[0.43, 0.43, 0.37], color=[0.48, 0.31, 0.19, 1.0])   # Room 3 dining table W
        self._spawn_table_prop((10, 9), half_ext=[0.43, 0.43, 0.37], color=[0.48, 0.31, 0.19, 1.0])  # Room 3 dining table E

        # 4. UNMAPPED Static Indoor Props (NOT in initial obstacles — discovered live via 0.800m proximity sensor!)
        #   Prop A: Living room storage ottoman blocking direct path to lower doorway at (3, 10)
        self._spawn_unmapped_prop(
            position=(3, 10),
            label="living_room_ottoman",
            half_ext=[0.43, 0.43, 0.32],
            color=[0.78, 0.44, 0.22, 1.0],
        )
        #   Prop B: Partially ajar wooden door / parcel obstruction at Room 4 lower doorway (7, 4)
        self._spawn_unmapped_prop(
            position=(7, 4),
            label="ajar_doorway_obstacle",
            half_ext=[0.43, 0.43, 0.55],
            color=[0.62, 0.36, 0.18, 1.0],
        )

        # 5. Active Moving Dynamic Obstacles (`baseMass > 0` kinematic/velocity-stepped bodies)
        self._spawn_patrolling_obstacles()
        self._sync_obstacles()

    def _spawn_sofa_prop(self, cell: Position) -> None:
        wx, wy = self._world_position(cell)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.43, 0.43, 0.34], physicsClientId=self.client)
        seat_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.43, 0.40, 0.18], rgbaColor=[0.24, 0.34, 0.52, 1.0], physicsClientId=self.client)
        back_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.43, 0.10, 0.18], rgbaColor=[0.19, 0.28, 0.44, 1.0], physicsClientId=self.client)
        body = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=seat_vis,
            basePosition=[wx, wy, 0.18],
            linkMasses=[0.0],
            linkCollisionShapeIndices=[-1],
            linkVisualShapeIndices=[back_vis],
            linkPositions=[[0.0, 0.30, 0.28]],
            linkOrientations=[[0, 0, 0, 1]],
            linkInertialFramePositions=[[0, 0, 0]],
            linkInertialFrameOrientations=[[0, 0, 0, 1]],
            linkParentIndices=[0],
            linkJointTypes=[p.JOINT_FIXED],
            linkJointAxis=[[0, 0, 1]],
            physicsClientId=self.client,
        )
        self.static_scene_bodies.append(body)

    def _spawn_table_prop(self, cell: Position, half_ext: list[float], color: list[float]) -> None:
        wx, wy = self._world_position(cell)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_ext, physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_ext, rgbaColor=color, physicsClientId=self.client)
        body = p.createMultiBody(0, col, vis, [wx, wy, half_ext[2]], physicsClientId=self.client)
        self.static_scene_bodies.append(body)

    def _spawn_unmapped_prop(self, position: Position, label: str, half_ext: list[float], color: list[float]) -> None:
        wx, wy = self._world_position(position)
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_ext, physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_ext, rgbaColor=color, physicsClientId=self.client)
        body = p.createMultiBody(0, col, vis, [wx, wy, half_ext[2]], physicsClientId=self.client)
        self.static_scene_bodies.append(body)
        self.unmapped_prop_positions[position] = label

    def _spawn_patrolling_obstacles(self) -> None:
        """Create 3 `baseMass > 0` moving indoor obstacles patrolling across the corridor and Room 4 foyer."""
        # 1. Robot Vacuum / Floor Puck patrolling perpendicular/across Living Room exit corridor: (6, 9) <-> (5, 9) <-> (6, 8)
        vac_x, vac_y = self._world_position((6, 9))
        vac_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.36, height=0.30, physicsClientId=self.client)
        vac_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.36, length=0.30, rgbaColor=[0.18, 0.20, 0.24, 1.0], physicsClientId=self.client)
        vac_id = p.createMultiBody(
            baseMass=2.0,
            baseCollisionShapeIndex=vac_col,
            baseVisualShapeIndex=vac_vis,
            basePosition=[vac_x, vac_y, 0.16],
            physicsClientId=self.client,
        )
        p.changeDynamics(vac_id, -1, lateralFriction=0.05, linearDamping=0.05, physicsClientId=self.client)

        # 2. Moving Hallway Service Cart oscillating across the main junction toward Room 4: (5, 3) <-> (6, 3)
        cart_x, cart_y = self._world_position((5, 3))
        cart_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.38, 0.32, 0.36], physicsClientId=self.client)
        cart_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.38, 0.32, 0.36], rgbaColor=[0.92, 0.56, 0.14, 1.0], physicsClientId=self.client)
        cart_id = p.createMultiBody(
            baseMass=4.5,
            baseCollisionShapeIndex=cart_col,
            baseVisualShapeIndex=cart_vis,
            basePosition=[cart_x, cart_y, 0.37],
            physicsClientId=self.client,
        )
        p.changeDynamics(cart_id, -1, lateralFriction=0.05, linearDamping=0.05, physicsClientId=self.client)

        # 3. Pedestrian Cylinder patrolling inside Room 4 entrance foyer: (8, 3) <-> (9, 3)
        ped_x, ped_y = self._world_position((8, 3))
        ped_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.30, height=0.86, physicsClientId=self.client)
        ped_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.30, length=0.86, rgbaColor=[0.16, 0.62, 0.68, 1.0], physicsClientId=self.client)
        ped_id = p.createMultiBody(
            baseMass=5.0,
            baseCollisionShapeIndex=ped_col,
            baseVisualShapeIndex=ped_vis,
            basePosition=[ped_x, ped_y, 0.44],
            physicsClientId=self.client,
        )
        p.changeDynamics(ped_id, -1, lateralFriction=0.05, linearDamping=0.05, physicsClientId=self.client)

        self.patrolling_obstacles = [
            PatrollingObstacle("robot_vacuum", vac_id, [(6, 9), (5, 9)], speed=1.40, base_z=0.16, current_cell=(6, 9)),
            PatrollingObstacle("hallway_cart", cart_id, [(5, 3), (6, 3)], speed=1.55, base_z=0.37, current_cell=(5, 3)),
            PatrollingObstacle("pedestrian_cylinder", ped_id, [(8, 3), (9, 3)], speed=1.25, base_z=0.44, current_cell=(8, 3)),
        ]
        self._sync_patroller_occupancy()

    def is_patroller_cell(self, cell: Position) -> bool:
        return cell in self._patroller_cells

    def _step_patrolling_obstacles(self) -> None:
        """Advance all `baseMass > 0` patrolling obstacles by one physics sub-step and sync local occupancy."""
        if not self.patrolling_obstacles:
            return
        rx, ry = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)[0][:2]

        for pat in self.patrolling_obstacles:
            pos, _ = p.getBasePositionAndOrientation(pat.body_id, physicsClientId=self.client)
            target_cell = pat.waypoints[pat.waypoint_index]
            tx, ty = self._world_position(target_cell)
            dx = tx - pos[0]
            dy = ty - pos[1]
            dist = math.hypot(dx, dy)

            if dist <= 0.06:
                if pat.waypoint_index + pat.direction_step >= len(pat.waypoints) or pat.waypoint_index + pat.direction_step < 0:
                    pat.direction_step *= -1
                pat.waypoint_index += pat.direction_step
                target_cell = pat.waypoints[pat.waypoint_index]
                tx, ty = self._world_position(target_cell)
                dx = tx - pos[0]
                dy = ty - pos[1]
                dist = math.hypot(dx, dy)

            # Yield safely with generous 1.25m clearance bubble if quadruped is nearby
            dist_to_robot = math.hypot(pos[0] - rx, pos[1] - ry)
            if target_cell == self.agent_position or dist_to_robot < 1.25:
                p.resetBasePositionAndOrientation(
                    pat.body_id,
                    [pos[0], pos[1], pat.base_z],
                    [0, 0, 0, 1],
                    physicsClientId=self.client,
                )
                p.resetBaseVelocity(pat.body_id, [0, 0, 0], [0, 0, 0], physicsClientId=self.client)
            elif dist > 1e-5:
                vx = pat.speed * dx / dist
                vy = pat.speed * dy / dist
                p.resetBasePositionAndOrientation(
                    pat.body_id,
                    [pos[0], pos[1], pat.base_z],
                    [0, 0, 0, 1],
                    physicsClientId=self.client,
                )
                p.resetBaseVelocity(pat.body_id, [vx, vy, 0.0], [0.0, 0.0, 0.0], physicsClientId=self.client)

            pat.current_cell = self._grid_from_world(pos[0], pos[1])

        self._sync_patroller_occupancy()

    def obstacle_info(self, position: Iterable[int]) -> dict[str, object]:
        cell = self._as_position(position)
        if cell in self._patroller_cells:
            return {
                "present": True,
                "kind": "dynamic",
                "temporary": True,
                "remaining_duration": 2,
            }
        return super().obstacle_info(cell)

    def _sync_patroller_occupancy(self) -> None:
        """Sync patrolling obstacles (including mid-transition swept cells) into `_dynamic_obstacles`."""
        if not self.patrolling_obstacles:
            return
        ax, ay = self.agent_position
        desired_cells: set[Position] = set()
        for pat in self.patrolling_obstacles:
            pos, _ = p.getBasePositionAndOrientation(pat.body_id, physicsClientId=self.client)
            candidates = {pat.current_cell}
            target_cell = pat.waypoints[pat.waypoint_index]
            tx, ty = self._world_position(target_cell)
            if math.hypot(tx - pos[0], ty - pos[1]) < 1.15:
                candidates.add(target_cell)

            for cell in candidates:
                cx, cy = cell
                if (
                    abs(cx - ax) + abs(cy - ay) <= 3
                    and cell not in {self.agent_position, self.goal_position}
                    and cell not in self._static_obstacles
                    and cell not in self._detected_obstacles
                ):
                    desired_cells.add(cell)

        if desired_cells == self._patroller_cells and desired_cells.issubset(self._dynamic_obstacles):
            return

        for old_cell in self._patroller_cells - desired_cells:
            if old_cell in self._dynamic_obstacles:
                del self._dynamic_obstacles[old_cell]
        for new_cell in desired_cells:
            if new_cell not in self._dynamic_obstacles:
                self._dynamic_obstacles[new_cell] = None

        self._patroller_cells = desired_cells
        self.obstacles_version += 1
        self.state_version += 1

    def _create_robot(self) -> None:
        """Load built-in articulated quadruped URDF (with Laikago & articulated multi-body fallbacks)."""
        x, y = self._world_position(self.agent_position)
        initial_orn = p.getQuaternionFromEuler([0.0, 0.0, self._heading_yaw])
        data_root = Path(self._data_path)

        loaded_id = None
        for rel_urdf, scale, stand_z in self.QUADRUPED_CANDIDATES:
            if (data_root / rel_urdf).is_file():
                try:
                    loaded_id = p.loadURDF(
                        rel_urdf,
                        basePosition=[x, y, stand_z],
                        baseOrientation=initial_orn,
                        globalScaling=scale,
                        useFixedBase=False,
                        physicsClientId=self.client,
                    )
                    self.robot_urdf_used = rel_urdf
                    self.standing_z = stand_z
                    break
                except Exception:
                    loaded_id = None

        if loaded_id is None:
            loaded_id = self._create_articulated_fallback_quadruped(x, y, initial_orn)
            self.robot_urdf_used = "procedural_articulated_quadruped"
            self.standing_z = 0.20

        self.robot_id = loaded_id
        p.changeDynamics(
            self.robot_id,
            -1,
            lateralFriction=0.2,
            linearDamping=0.05,
            angularDamping=0.9,
            physicsClientId=self.client,
        )

        self.leg_joints = []
        num_joints = p.getNumJoints(self.robot_id, physicsClientId=self.client)
        for joint_idx in range(num_joints):
            p.changeDynamics(self.robot_id, joint_idx, lateralFriction=0.05, physicsClientId=self.client)
            info = p.getJointInfo(self.robot_id, joint_idx, physicsClientId=self.client)
            if info[2] != p.JOINT_REVOLUTE:
                continue
            jname = info[1].decode("utf-8", errors="ignore").lower()

            is_pair_b = any(tag in jname for tag in ("front_left", "fl_", "back_right", "rr_", "rear_right"))
            phase_offset = math.pi if is_pair_b else 0.0

            if "knee" in jname or "lower" in jname:
                neutral = -math.pi / 2.0 if "quadruped" in self.robot_id_label() else -0.65
                role = "knee"
                amp = 0.28
            elif "hip_motor_2_chassis" in jname:
                neutral = 0.0
                role = "abduction"
                amp = 0.0
            else:
                neutral = math.pi / 2.0 if "quadruped" in self.robot_id_label() else 0.35
                role = "hip"
                amp = 0.32

            p.resetJointState(self.robot_id, joint_idx, neutral, physicsClientId=self.client)
            p.setJointMotorControl2(
                self.robot_id,
                joint_idx,
                p.POSITION_CONTROL,
                targetPosition=neutral,
                force=45.0,
                physicsClientId=self.client,
            )
            self.leg_joints.append({
                "index": joint_idx,
                "name": jname,
                "role": role,
                "neutral": neutral,
                "amplitude": amp,
                "phase": phase_offset,
            })

    def robot_id_label(self) -> str:
        return self.robot_urdf_used

    def _create_articulated_fallback_quadruped(self, x: float, y: float, initial_orn) -> int:
        torso_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.17, 0.10, 0.05], physicsClientId=self.client)
        torso_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.17, 0.10, 0.05],
            rgbaColor=[0.15, 0.42, 0.95, 1.0],
            physicsClientId=self.client,
        )
        leg_col = p.createCollisionShape(p.GEOM_CAPSULE, radius=0.022, height=0.11, physicsClientId=self.client)
        leg_vis = p.createVisualShape(
            p.GEOM_CAPSULE,
            radius=0.022,
            length=0.11,
            rgbaColor=[0.2, 0.22, 0.26, 1.0],
            physicsClientId=self.client,
        )
        hip_offsets = [
            [0.13, -0.09, -0.05],
            [0.13, 0.09, -0.05],
            [-0.13, -0.09, -0.05],
            [-0.13, 0.09, -0.05],
        ]
        return p.createMultiBody(
            baseMass=2.0,
            baseCollisionShapeIndex=torso_col,
            baseVisualShapeIndex=torso_vis,
            basePosition=[x, y, 0.20],
            baseOrientation=initial_orn,
            linkMasses=[0.15] * 4,
            linkCollisionShapeIndices=[leg_col] * 4,
            linkVisualShapeIndices=[leg_vis] * 4,
            linkPositions=hip_offsets,
            linkOrientations=[[0, 0, 0, 1]] * 4,
            linkInertialFramePositions=[[0, 0, -0.05]] * 4,
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * 4,
            linkParentIndices=[0, 0, 0, 0],
            linkJointTypes=[p.JOINT_REVOLUTE] * 4,
            linkJointAxis=[[0, 1, 0]] * 4,
            physicsClientId=self.client,
        )

    def _animate_gait_step(self, cycle_progress: float) -> None:
        if not self.gui or not self.leg_joints:
            return
        base_phase = 2.0 * math.pi * 2.0 * cycle_progress
        for joint in self.leg_joints:
            amp = float(joint["amplitude"])
            neutral = float(joint["neutral"])
            idx = int(joint["index"])
            if amp <= 0.0:
                continue
            phase = base_phase + float(joint["phase"])
            target_q = (neutral + amp * math.cos(phase)) if joint["role"] == "knee" else (neutral + amp * math.sin(phase))
            p.setJointMotorControl2(
                self.robot_id,
                idx,
                p.POSITION_CONTROL,
                targetPosition=target_q,
                force=45.0,
                physicsClientId=self.client,
            )

    def _reset_neutral_stance(self) -> None:
        if not self.gui or not self.leg_joints:
            return
        for joint in self.leg_joints:
            p.setJointMotorControl2(
                self.robot_id,
                int(joint["index"]),
                p.POSITION_CONTROL,
                targetPosition=float(joint["neutral"]),
                force=45.0,
                physicsClientId=self.client,
            )

    def _update_laser_overlay(self, heading_yaw: float) -> None:
        """Draw live front-sensor laser ray (`0.800 m` exact span) — green when clear, red on hit (`gui=True` only)."""
        if not self.gui:
            return
        pos, _ = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        ux = math.cos(heading_yaw)
        uy = math.sin(heading_yaw)
        sensor_offset = self.ROBOT_RADIUS + self.SENSOR_OFFSET_MARGIN
        ray_z = 0.25

        start = [
            pos[0] + ux * sensor_offset,
            pos[1] + uy * sensor_offset,
            ray_z,
        ]
        probe_end = [
            pos[0] + ux * (sensor_offset + self.FRONT_LASER_EXACT_SPAN),
            pos[1] + uy * (sensor_offset + self.FRONT_LASER_EXACT_SPAN),
            ray_z,
        ]
        hit = p.rayTest(start, probe_end, physicsClientId=self.client)[0]
        ignored_bodies = {self.plane_id, self.goal_body_id, self.robot_id}

        if hit[0] >= 0 and hit[0] not in ignored_bodies:
            hit_dist = self.FRONT_LASER_EXACT_SPAN * hit[2]
            end = [
                start[0] + ux * hit_dist,
                start[1] + uy * hit_dist,
                ray_z,
            ]
            color = [1.0, 0.15, 0.15]
            width = 3.0
        else:
            end = probe_end
            color = [0.12, 0.95, 0.35]
            width = 2.2

        kwargs = {
            "lineFromXYZ": start,
            "lineToXYZ": end,
            "lineColorRGB": color,
            "lineWidth": width,
            "physicsClientId": self.client,
        }
        if self._laser_line_id >= 0:
            kwargs["replaceItemUniqueId"] = self._laser_line_id
        self._laser_line_id = p.addUserDebugLine(**kwargs)

    def update_planned_path(self, path: Iterable[Iterable[int]] | None) -> None:
        """Render the active A* route as glowing floor waypoint lines (`gui=True` only)."""
        if not self.gui:
            return
        for item_id in self._path_debug_ids:
            p.removeUserDebugItem(item_id, physicsClientId=self.client)
        self._path_debug_ids.clear()

        if not path:
            return
        nodes = [tuple(pt) for pt in path]
        if len(nodes) < 2:
            return

        floor_z = 0.04
        for idx in range(len(nodes) - 1):
            x0, y0 = self._world_position((int(nodes[idx][0]), int(nodes[idx][1])))
            x1, y1 = self._world_position((int(nodes[idx + 1][0]), int(nodes[idx + 1][1])))
            seg_id = p.addUserDebugLine(
                lineFromXYZ=[x0, y0, floor_z],
                lineToXYZ=[x1, y1, floor_z],
                lineColorRGB=[0.05, 0.92, 1.0],
                lineWidth=4.0,
                physicsClientId=self.client,
            )
            self._path_debug_ids.append(seg_id)
            beacon_id = p.addUserDebugLine(
                lineFromXYZ=[x1, y1, floor_z],
                lineToXYZ=[x1, y1, floor_z + 0.10],
                lineColorRGB=[0.25, 1.0, 0.65],
                lineWidth=2.5,
                physicsClientId=self.client,
            )
            self._path_debug_ids.append(beacon_id)

    def _update_follow_camera(self, rx: float, ry: float, heading_yaw: float, snap: bool = False) -> None:
        """Smoothly lock a third-person follow camera behind the quadruped (`gui=True` only)."""
        if not self.gui:
            return
        desired_yaw_deg = math.degrees(heading_yaw) - 90.0
        if snap:
            self._cam_target = [rx, ry, 0.18]
            self._cam_yaw_deg = desired_yaw_deg
        else:
            blend = 0.14
            self._cam_target[0] += (rx - self._cam_target[0]) * blend
            self._cam_target[1] += (ry - self._cam_target[1]) * blend
            self._cam_yaw_deg = _lerp_deg(self._cam_yaw_deg, desired_yaw_deg, 0.10)

        p.resetDebugVisualizerCamera(
            cameraDistance=3.1 if self.scene_mode == "indoor_house" else 2.6,
            cameraYaw=self._cam_yaw_deg,
            cameraPitch=-32.0 if self.scene_mode == "indoor_house" else -28.0,
            cameraTargetPosition=self._cam_target,
            physicsClientId=self.client,
        )

    def _create_goal_marker(self):
        x, y = self._world_position(self.goal_position)

        pad_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.45,
            length=0.04,
            rgbaColor=[0.08, 0.95, 0.38, 0.90],
            physicsClientId=self.client,
        )
        pillar_vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.09,
            length=0.70,
            rgbaColor=[0.18, 1.0, 0.55, 0.72],
            physicsClientId=self.client,
        )
        self.goal_visual_shape = pad_vis
        self.goal_body_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=pad_vis,
            basePosition=[x, y, 0.025],
            linkMasses=[0.0],
            linkCollisionShapeIndices=[-1],
            linkVisualShapeIndices=[pillar_vis],
            linkPositions=[[0.0, 0.0, 0.36]],
            linkOrientations=[[0, 0, 0, 1]],
            linkInertialFramePositions=[[0, 0, 0]],
            linkInertialFrameOrientations=[[0, 0, 0, 1]],
            linkParentIndices=[0],
            linkJointTypes=[p.JOINT_FIXED],
            linkJointAxis=[[0, 0, 1]],
            physicsClientId=self.client,
        )

    def _create_obstacle(self, position: Position) -> int:
        x, y = self._world_position(position)
        return p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=self._obstacle_collision_shape,
            baseVisualShapeIndex=self._obstacle_visual_shape,
            basePosition=[x, y, 0.35],
            physicsClientId=self.client,
        )

    def _sync_obstacles(self):
        managed = self._managed_obstacles()

        for position in list(self.obstacle_bodies):
            if position not in managed:
                p.removeBody(
                    self.obstacle_bodies.pop(position),
                    physicsClientId=self.client,
                )

        for position in managed:
            if position not in self.obstacle_bodies:
                self.obstacle_bodies[position] = self._create_obstacle(position)

    def read_proximity_sensors(self) -> dict[str, float]:
        """Return eight calibrated ray-based proximity readings (`0.800 m` exact at 1-cell obstacle)."""
        position, _ = p.getBasePositionAndOrientation(
            self.robot_id,
            physicsClientId=self.client,
        )

        directions = {
            "front": (1, 0),
            "front_right": (1, -1),
            "right": (0, -1),
            "back_right": (-1, -1),
            "back": (-1, 0),
            "back_left": (-1, 1),
            "left": (0, 1),
            "front_left": (1, 1),
        }

        sensor_offset = self.ROBOT_RADIUS + self.SENSOR_OFFSET_MARGIN
        ray_span = self.SENSOR_RANGE - sensor_offset
        ignored = {self.plane_id, getattr(self, "goal_body_id", -999), self.robot_id}
        readings: dict[str, float] = {}

        for name, (dx, dy) in directions.items():
            magnitude = math.hypot(dx, dy)
            ux = dx / magnitude
            uy = dy / magnitude

            start = [
                position[0] + ux * sensor_offset,
                position[1] + uy * sensor_offset,
                0.25,
            ]
            end = [
                position[0] + ux * self.SENSOR_RANGE,
                position[1] + uy * self.SENSOR_RANGE,
                0.25,
            ]

            result = p.rayTest(
                start,
                end,
                physicsClientId=self.client,
            )[0]

            if result[0] < 0 or result[0] in ignored:
                distance = self.SENSOR_RANGE
            else:
                distance = ray_span * result[2]

            readings[name] = round(distance, 3)

        if self.gui:
            self._update_laser_overlay(self._heading_yaw)

        return readings

    def move(self, direction: str) -> MoveResult:
        """Smoothly interpolate quadruped motion while stepping patrolling obstacles and checking collisions."""
        previous = self.agent_position

        if self._transient_move_failures:
            self._transient_move_failures -= 1
            self._append_event(f"move_failed:transient_failure:{previous}")
            return MoveResult(False, "transient_failure", previous, previous)

        if direction not in self.DIRECTIONS:
            return self._record_move(False, "invalid_direction", previous)

        dx, dy = self.DIRECTIONS[direction]
        target = (previous[0] + dx, previous[1] + dy)

        if not self.in_bounds(target):
            return self._record_move(False, "outside_grid", previous)

        if self.is_obstacle(target):
            if self.gui:
                start_x, start_y = self._world_position(previous)
                blocked_x, blocked_y = self._world_position(target)
                self._heading_yaw = math.atan2(blocked_y - start_y, blocked_x - start_x)
                p.resetBasePositionAndOrientation(
                    self.robot_id,
                    [start_x, start_y, self.standing_z],
                    p.getQuaternionFromEuler([0.0, 0.0, self._heading_yaw]),
                    physicsClientId=self.client,
                )
                self._update_laser_overlay(self._heading_yaw)
                self._update_follow_camera(start_x, start_y, self._heading_yaw)
            return self._record_move(False, "obstacle", previous)

        start_x, start_y = self._world_position(previous)
        target_x, target_y = self._world_position(target)
        cur_pos, _ = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        origin_x, origin_y = cur_pos[0], cur_pos[1]

        start_yaw = self._heading_yaw
        target_yaw = math.atan2(target_y - origin_y, target_x - origin_x)

        sub_steps = 96 if self.gui else 24
        tolerance = 0.07
        collided = False

        for step_idx in range(1, sub_steps + 1):
            alpha = step_idx / sub_steps
            smooth_alpha = 0.5 * (1.0 - math.cos(math.pi * alpha)) if self.gui else alpha
            ix = origin_x + (target_x - origin_x) * smooth_alpha
            iy = origin_y + (target_y - origin_y) * smooth_alpha

            if self.gui:
                yaw = _lerp_angle_rad(start_yaw, target_yaw, min(1.0, alpha * 3.5))
                iz = self.standing_z + 0.008 * abs(math.sin(2.0 * math.pi * 2.0 * alpha))
                self._animate_gait_step(alpha)
            else:
                yaw = target_yaw
                iz = self.standing_z

            p.resetBasePositionAndOrientation(
                self.robot_id,
                [ix, iy, iz],
                p.getQuaternionFromEuler([0.0, 0.0, yaw]),
                physicsClientId=self.client,
            )

            self._step_patrolling_obstacles()
            p.stepSimulation(physicsClientId=self.client)

            contacts = p.getContactPoints(
                bodyA=self.robot_id,
                physicsClientId=self.client,
            )
            if any(pt[2] not in {self.plane_id, self.goal_body_id} for pt in contacts):
                collided = True
                break

            if self.gui:
                self._update_laser_overlay(yaw)
                self._update_follow_camera(ix, iy, yaw)

            if self.realtime:
                time.sleep(1.0 / 240.0)

        final_position, _ = p.getBasePositionAndOrientation(
            self.robot_id,
            physicsClientId=self.client,
        )
        actual_distance = math.hypot(
            target_x - final_position[0],
            target_y - final_position[1],
        )
        reached = (actual_distance <= tolerance) and not collided

        if not reached:
            self._reset_neutral_stance()
            p.resetBasePositionAndOrientation(
                self.robot_id,
                [start_x, start_y, self.standing_z],
                p.getQuaternionFromEuler([0.0, 0.0, target_yaw]),
                physicsClientId=self.client,
            )
            p.resetBaseVelocity(
                self.robot_id,
                [0, 0, 0],
                [0, 0, 0],
                physicsClientId=self.client,
            )
            self._heading_yaw = target_yaw
            if self.gui:
                self._update_laser_overlay(self._heading_yaw)
                self._update_follow_camera(start_x, start_y, self._heading_yaw)
            return self._record_move(False, "physical_movement_failed", previous)

        self._heading_yaw = target_yaw
        self._reset_neutral_stance()
        p.resetBasePositionAndOrientation(
            self.robot_id,
            [target_x, target_y, self.standing_z],
            p.getQuaternionFromEuler([0.0, 0.0, self._heading_yaw]),
            physicsClientId=self.client,
        )
        p.resetBaseVelocity(
            self.robot_id,
            [0, 0, 0],
            [0, 0, 0],
            physicsClientId=self.client,
        )
        if self.gui:
            self._update_laser_overlay(self._heading_yaw)
            self._update_follow_camera(target_x, target_y, self._heading_yaw)

        self.agent_position = target
        self.state_version += 1
        self._append_event(f"move:{direction}:{previous}->{target}")

        return MoveResult(True, "moved", previous, target)

    def add_dynamic_obstacle(self, position, duration=None) -> bool:
        added = super().add_dynamic_obstacle(position, duration)
        self._sync_obstacles()
        return added

    def remove_dynamic_obstacle(self, position) -> bool:
        removed = super().remove_dynamic_obstacle(position)
        self._sync_obstacles()
        return removed

    def move_dynamic_obstacle(self, position, destination) -> bool:
        moved = super().move_dynamic_obstacle(position, destination)
        self._sync_obstacles()
        return moved

    def advance(self):
        super().advance()
        self._sync_obstacles()
        self._step_patrolling_obstacles()
        if self.gui:
            self._update_laser_overlay(self._heading_yaw)
        p.stepSimulation(physicsClientId=self.client)

    def step(self):
        """Alias for `advance()` stepping physics and patrolling obstacles."""
        self.advance()

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(physicsClientId=self.client)
            print("REROUTE: PyBullet simulation closed.")


def build_indoor_house_scene(gui: bool = True, realtime: bool = True) -> PyBulletEnvironment:
    """Convenience factory returning a 4-room indoor house benchmark environment."""
    return PyBulletEnvironment(scene="indoor_house", gui=gui, realtime=realtime)
