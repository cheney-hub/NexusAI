"""Minimal placeholder: concrete robot drivers are not implemented yet."""
from __future__ import annotations
from typing import Any


class Robot:
    def sense(self) -> Any:
        raise NotImplementedError("Robot.sense() is not implemented")

    def act(self, command: Any) -> Any:
        raise NotImplementedError("Robot.act() is not implemented")
