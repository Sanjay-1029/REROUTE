"""Grid-world simulation used by the REROUTE agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

Position = tuple[int, int]
_MAX_EVENT_LOG = 2000


@dataclass(frozen=True)
class MoveResult:
    """The verified outcome of a requested movement."""

    moved: bool
    reason: str
    previous_position: Position
    current_position: Position


@dataclass(frozen=True)
class ScheduledObstacleEvent:
    """A deterministic obstacle change applied when the environment reaches a tick."""

    tick: int
    action: str
    position: Position
    destination: Position | None = None
    duration: int | None = None


@dataclass(frozen=True)
class CollisionState:
    """Structured record when a dynamic obstacle overlaps an occupied or reserved cell."""

    tick: int
    event_type: str
    target_position: Position
    occupied_by: str
    source_position: Position | None = None


class Environment:
    """A rectangular grid with static, runtime-scheduled, and sensor-detected obstacles."""

    DIRECTIONS: dict[str, Position] = {
        "up": (0, -1),
        "down": (0, 1),
        "left": (-1, 0),
        "right": (1, 0),
    }
    DEFAULT_OBSTACLES: tuple[Position, ...] = (
        (2, 0),
        (2, 1),
        (2, 2),
        (4, 4),
        (4, 5),
        (4, 6),
        (6, 7),
        (7, 7),
        (8, 7),
    )

    def __init__(
        self,
        width: int = 10,
        height: int = 10,
        agent_position: Iterable[int] = (0, 0),
        goal_position: Iterable[int] = (9, 9),
        obstacles: Iterable[Iterable[int]] | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("Grid width and height must be positive.")
        self.width = width
        self.height = height
        self.agent_position = self._as_position(agent_position)
        self.goal_position = self._as_position(goal_position)
        self._validate_position(self.agent_position)
        self._validate_position(self.goal_position)

        if obstacles is None:
            reserved = {self.agent_position, self.goal_position}
            initial_obstacles = [
                pos
                for pos in self.DEFAULT_OBSTACLES
                if self.in_bounds(pos) and pos not in reserved
            ]
        else:
            initial_obstacles = obstacles

        self._static_obstacles = {self._as_position(position) for position in initial_obstacles}
        for obstacle in self._static_obstacles:
            self._validate_position(obstacle)
        if self.agent_position in self._static_obstacles or self.goal_position in self._static_obstacles:
            raise ValueError("The agent and goal cannot occupy an obstacle.")

        self._dynamic_obstacles: dict[Position, int | None] = {}
        self._detected_obstacles: set[Position] = set()
        self._scheduled_events: list[ScheduledObstacleEvent] = []
        self._transient_move_failures = 0
        self.tick = 0
        self.state_version = 0
        self.obstacles_version = 0
        self.events: list[str] = []
        self.collision_state: CollisionState | None = None
        self._cached_obstacles_version = -1
        self._cached_obstacles_tuple: tuple[Position, ...] = ()

    @property
    def obstacles(self) -> list[list[int]]:
        """Current obstacles in the list format expected by legacy BFS/A* callers."""
        return [list(position) for position in self._sorted_obstacles_tuple()]

    def is_obstacle(self, position: Position) -> bool:
        """O(1) membership check across static, dynamic, and sensor-detected obstacles."""
        return (
            position in self._static_obstacles
            or position in self._dynamic_obstacles
            or position in self._detected_obstacles
        )

    def register_detected_obstacle(self, position: Iterable[int]) -> bool:
        """Insert an unmapped obstacle discovered via proximity sensors or physical contact."""
        cell = self._as_position(position)
        if not self.in_bounds(cell):
            return False
        if cell in {self.agent_position, self.goal_position}:
            return False
        if self.is_obstacle(cell):
            return False
        self._detected_obstacles.add(cell)
        self.obstacles_version += 1
        self.state_version += 1
        self._append_event(f"detected_unmapped_obstacle:{cell}")
        return True

    def move(self, direction: str) -> MoveResult:
        """Attempt one movement and return a verified outcome without printing."""
        previous_position = self.agent_position
        if self._transient_move_failures:
            self._transient_move_failures -= 1
            self._append_event(f"move_failed:transient_failure:{previous_position}")
            return MoveResult(False, "transient_failure", previous_position, previous_position)
        if direction not in self.DIRECTIONS:
            return self._record_move(False, "invalid_direction", previous_position)
        dx, dy = self.DIRECTIONS[direction]
        target = (previous_position[0] + dx, previous_position[1] + dy)
        if not self.in_bounds(target):
            return self._record_move(False, "outside_grid", previous_position)
        if self.is_obstacle(target):
            return self._record_move(False, "obstacle", previous_position)

        self.agent_position = target
        self.state_version += 1
        self._append_event(f"move:{direction}:{previous_position}->{target}")
        return MoveResult(True, "moved", previous_position, target)

    def set_transient_move_failures(self, count: int) -> None:
        """Configure a deterministic number of injected move failures for experiments."""
        if count < 0:
            raise ValueError("Failure count cannot be negative.")
        self._transient_move_failures = count
        self._append_event(f"transient_move_failures_configured:{count}")

    def add_dynamic_obstacle(self, position: Iterable[int], duration: int | None = None) -> bool:
        """Add a runtime obstacle, recording a structured CollisionState on overlap."""
        obstacle = self._as_position(position)
        self._validate_position(obstacle)
        if duration is not None and duration <= 0:
            raise ValueError("Obstacle duration must be positive or None.")
        if obstacle == self.agent_position or obstacle == self.goal_position:
            occupant = "agent" if obstacle == self.agent_position else "goal"
            self.collision_state = CollisionState(
                tick=self.tick,
                event_type="DYNAMIC_OBSTACLE_ADD_OVERLAP",
                target_position=obstacle,
                occupied_by=occupant,
            )
            self.state_version += 1
            self._append_event(f"dynamic_obstacle_overlap:{obstacle}:occupied_by={occupant}")
            return False
        self._dynamic_obstacles[obstacle] = duration
        self.obstacles_version += 1
        self.state_version += 1
        self._append_event(f"dynamic_obstacle_added:{obstacle}:duration={duration}")
        return True

    def remove_dynamic_obstacle(self, position: Iterable[int]) -> bool:
        """Remove a runtime obstacle and report whether one was present."""
        obstacle = self._as_position(position)
        if obstacle not in self._dynamic_obstacles:
            return False
        del self._dynamic_obstacles[obstacle]
        self.obstacles_version += 1
        self.state_version += 1
        self._append_event(f"dynamic_obstacle_removed:{obstacle}")
        return True

    def move_dynamic_obstacle(self, position: Iterable[int], destination: Iterable[int]) -> bool:
        """Move one dynamic obstacle; on overlap, record CollisionState instead of crashing."""
        source, target = self._as_position(position), self._as_position(destination)
        if source not in self._dynamic_obstacles:
            return False
        self._validate_position(target)
        if target in {self.agent_position, self.goal_position} or self.is_obstacle(target):
            occupant = (
                "agent"
                if target == self.agent_position
                else "goal"
                if target == self.goal_position
                else "obstacle"
            )
            self.collision_state = CollisionState(
                tick=self.tick,
                event_type="DYNAMIC_OBSTACLE_MOVE_OVERLAP",
                target_position=target,
                occupied_by=occupant,
                source_position=source,
            )
            self.state_version += 1
            self._append_event(f"dynamic_obstacle_overlap:{source}->{target}:occupied_by={occupant}")
            return False
        duration = self._dynamic_obstacles.pop(source)
        self._dynamic_obstacles[target] = duration
        self.obstacles_version += 1
        self.state_version += 1
        self._append_event(f"dynamic_obstacle_moved:{source}->{target}")
        return True

    def schedule_obstacle_event(
        self,
        tick: int,
        action: str,
        position: Iterable[int],
        destination: Iterable[int] | None = None,
        duration: int | None = None,
    ) -> None:
        """Schedule an add, remove, or move event for reproducible simulations."""
        if tick <= self.tick:
            raise ValueError("Scheduled tick must be in the future.")
        if action not in {"add", "remove", "move"}:
            raise ValueError("Scheduled action must be 'add', 'remove', or 'move'.")
        source = self._as_position(position)
        target = self._as_position(destination) if destination is not None else None
        if action == "move" and target is None:
            raise ValueError("A move event requires a destination.")
        event = ScheduledObstacleEvent(tick, action, source, target, duration)
        self._scheduled_events.append(event)
        self._scheduled_events.sort(key=lambda item: item.tick)
        self._append_event(f"obstacle_event_scheduled:{event}")

    def advance(self) -> None:
        """Advance one environment update and expire temporary obstacles safely."""
        self.tick += 1
        expired: list[Position] = []
        for position, remaining in self._dynamic_obstacles.items():
            if remaining is not None:
                self._dynamic_obstacles[position] = remaining - 1
                if remaining == 1:
                    expired.append(position)
        for position in expired:
            del self._dynamic_obstacles[position]
            self.obstacles_version += 1
            self._append_event(f"dynamic_obstacle_expired:{position}")
        due_events = [event for event in self._scheduled_events if event.tick == self.tick]
        self._scheduled_events = [event for event in self._scheduled_events if event.tick != self.tick]
        for event in due_events:
            if event.action == "add":
                self.add_dynamic_obstacle(event.position, event.duration)
            elif event.action == "remove":
                self.remove_dynamic_obstacle(event.position)
            elif event.destination is not None:
                self.move_dynamic_obstacle(event.position, event.destination)
            self._append_event(f"obstacle_event_applied:{event}")
        self.state_version += 1

    def _sorted_obstacles_tuple(self) -> tuple[Position, ...]:
        if self._cached_obstacles_version != self.obstacles_version:
            self._cached_obstacles_tuple = tuple(sorted(self._all_obstacles()))
            self._cached_obstacles_version = self.obstacles_version
        return self._cached_obstacles_tuple

    def get_state(self) -> dict[str, Any]:
        """Return a copy-safe state snapshot with O(1) cached obstacle sorting."""
        state: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "agent_position": self.agent_position,
            "goal_position": self.goal_position,
            "obstacles": self._sorted_obstacles_tuple(),
            "tick": self.tick,
            "state_version": self.state_version,
        }
        if self.collision_state is not None:
            state["collision_state"] = {
                "tick": self.collision_state.tick,
                "event_type": self.collision_state.event_type,
                "target_position": self.collision_state.target_position,
                "occupied_by": self.collision_state.occupied_by,
                "source_position": self.collision_state.source_position,
            }
        return state

    def obstacle_info(self, position: Iterable[int]) -> dict[str, object]:
        """Return non-secret obstacle metadata used for failure classification."""
        obstacle = self._as_position(position)
        if obstacle in self._dynamic_obstacles:
            remaining = self._dynamic_obstacles[obstacle]
            return {
                "present": True,
                "kind": "dynamic",
                "temporary": remaining is not None,
                "remaining_duration": remaining,
            }
        if obstacle in self._detected_obstacles:
            return {
                "present": True,
                "kind": "detected_unmapped",
                "temporary": False,
                "remaining_duration": None,
            }
        return {
            "present": obstacle in self._static_obstacles,
            "kind": "static" if obstacle in self._static_obstacles else None,
            "temporary": False,
            "remaining_duration": None,
        }

    def display(self, path: Iterable[Iterable[int]] | None = None) -> None:
        """Print the current grid, optionally overlaying a proposed route."""
        path_positions = {self._as_position(position) for position in path or ()}
        print("\nEnvironment Map:")
        print("A = Agent | G = Goal | # = Obstacle | * = Path | . = Empty")
        obstacles = self._all_obstacles()
        for y in range(self.height):
            row: list[str] = []
            for x in range(self.width):
                position = (x, y)
                if position == self.agent_position:
                    row.append(" A ")
                elif position == self.goal_position:
                    row.append(" G ")
                elif position in obstacles:
                    row.append(" # ")
                elif position in path_positions:
                    row.append(" * ")
                else:
                    row.append(" . ")
            print("".join(row))

    def in_bounds(self, position: Iterable[int]) -> bool:
        x, y = self._as_position(position)
        return 0 <= x < self.width and 0 <= y < self.height

    def _all_obstacles(self) -> set[Position]:
        return self._static_obstacles | set(self._dynamic_obstacles) | self._detected_obstacles

    def _managed_obstacles(self) -> set[Position]:
        """Obstacles managed as simulation bodies (excluding externally detected physical objects)."""
        return self._static_obstacles | set(self._dynamic_obstacles)

    def _append_event(self, entry: str) -> None:
        self.events.append(entry)
        if len(self.events) > _MAX_EVENT_LOG + 500:
            del self.events[:-_MAX_EVENT_LOG]

    def _record_move(self, moved: bool, reason: str, previous_position: Position) -> MoveResult:
        self._append_event(f"move_failed:{reason}:{previous_position}")
        return MoveResult(moved, reason, previous_position, previous_position)

    def _validate_position(self, position: Position) -> None:
        if not self.in_bounds(position):
            raise ValueError(f"Position {position} is outside the grid.")

    @staticmethod
    def _as_position(position: Iterable[int]) -> Position:
        values = tuple(position)
        if len(values) != 2 or not all(isinstance(value, int) for value in values):
            raise ValueError("Positions must contain exactly two integers.")
        return values[0], values[1]
