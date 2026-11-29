"""Minimal placeholder: ``Agent`` is not part of the canonical v1 API."""
from __future__ import annotations
from typing import Any, Callable, Optional


class Agent:
    def __init__(self, policy: Optional[Callable[[Any], Any]] = None, name: Optional[str] = None) -> None:
        self.policy = policy
        self.name = name or type(self).__name__

    def act(self, observation: Any) -> Any:
        if self.policy is None:
            raise NotImplementedError("provide a policy or override act()")
        return self.policy(observation)

    def __repr__(self) -> str:
        return "Agent(name=%r)" % self.name
