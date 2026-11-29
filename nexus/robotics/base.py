"""Robot interface (documentation-only for now)."""

from __future__ import annotations

from typing import Any


class Robot:
    """Reserve the robot API; concrete drivers are not implemented yet."""

    def sense(self) -> Any:
        raise NotImplementedError("Robot.sense() is not implemented")

    def act(self, command: Any) -> Any:
        raise NotImplementedError("Robot.act() is not implemented")
