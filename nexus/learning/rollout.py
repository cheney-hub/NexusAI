"""Parallel environment rollouts that feed ``PPOEngine.update`` unchanged."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .ppo import unpack_reset, unpack_step

EnvFactory = Callable[..., Any]


@dataclass
class RolloutBatch:
    """Flat transitions plus per-episode rewards, ready for policy updates."""

    experiences: List[Dict[str, Any]] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    episodes: int = 0
    truncated: int = 0

    def stats(self) -> Dict[str, Any]:
        tail = self.rewards[-min(10, len(self.rewards)) :]
        return {
            "episodes": self.episodes,
            "mean_reward": sum(tail) / len(tail) if tail else 0.0,
            "best_reward": max(self.rewards) if self.rewards else 0.0,
            "transitions": len(self.experiences),
            "truncated": self.truncated,
        }


def _make_env(factory: EnvFactory, seed: Optional[int]) -> Any:
    attempts = (
        (lambda: factory(seed=seed),) if seed is not None else ()
    ) + (
        lambda: factory(),
        lambda: factory(seed),
    )
    for attempt in attempts:
        try:
            return attempt()
        except TypeError:
            continue
    raise TypeError("env_factory must accept seed=, no arguments, or positional seed")


def collect_episode(
    env: Any,
    policy: Any,
    max_steps: int,
    *,
    seed: Optional[int] = None,
    act_lock: Optional[threading.Lock] = None,
) -> Tuple[List[Dict[str, Any]], float, int]:
    """Collect one episode using the modern or legacy environment API."""

    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if seed is not None:
        try:
            reset_result = env.reset(seed=seed)
        except TypeError:
            reset_result = env.reset()
    else:
        reset_result = env.reset()
    state, _ = unpack_reset(reset_result)
    experiences: List[Dict[str, Any]] = []
    total_reward = 0.0
    truncated_count = 0
    for step_index in range(max_steps):
        if act_lock is None:
            action = policy.act(state)
        else:
            with act_lock:
                action = policy.act(state)
        next_state, reward, done, _, terminated, truncated = unpack_step(env.step(action))
        if step_index == max_steps - 1 and not done:
            truncated = True
        experiences.append(
            {
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "done": terminated,
                "terminated": terminated,
                "truncated": truncated,
            }
        )
        total_reward += float(reward)
        truncated_count += int(truncated)
        state = next_state
        if done:
            break
    return experiences, total_reward, truncated_count


class RolloutWorker:
    """Collect episodes using one environment instance in one thread."""

    def __init__(
        self,
        env_factory: EnvFactory,
        policy: Any,
        *,
        worker_id: int = 0,
        seed: Optional[int] = None,
        act_lock: Optional[threading.Lock] = None,
    ) -> None:
        self.env_factory = env_factory
        self.policy = policy
        self.worker_id = worker_id
        self.seed = None if seed is None else seed + worker_id
        self.act_lock = act_lock

    def collect(self, episodes: int, max_steps: int) -> RolloutBatch:
        batch = RolloutBatch()
        env = _make_env(self.env_factory, self.seed)
        try:
            for episode_index in range(episodes):
                episode_seed = None if self.seed is None else self.seed + episode_index
                experiences, reward, truncated = collect_episode(
                    env,
                    self.policy,
                    max_steps,
                    seed=episode_seed,
                    act_lock=self.act_lock,
                )
                batch.experiences.extend(experiences)
                batch.rewards.append(reward)
                batch.truncated += truncated
                batch.episodes += 1
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        return batch


class ParallelRollout:
    """RLinf-style worker pool: one env and seed per worker, shared policy."""

    def __init__(
        self, env_factory: EnvFactory, policy: Any, *, workers: int = 2, seed: Optional[int] = None
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.workers = workers
        self.act_lock = threading.Lock()
        self.workers_pool = [
            RolloutWorker(
                env_factory,
                policy,
                worker_id=index,
                seed=seed,
                act_lock=self.act_lock,
            )
            for index in range(workers)
        ]

    def collect(self, episodes: int, max_steps: int) -> RolloutBatch:
        if episodes < 1:
            raise ValueError("episodes must be at least 1")
        counts = [episodes // self.workers] * self.workers
        for index in range(episodes % self.workers):
            counts[index] += 1
        active = [
            worker
            for worker, count in zip(self.workers_pool, counts)
            if count > 0
        ]
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            batches = list(
                pool.map(
                    lambda pair: pair[0].collect(pair[1], max_steps),
                    zip(active, [count for count in counts if count > 0]),
                )
            )
        result = RolloutBatch()
        for batch in batches:
            result.experiences.extend(batch.experiences)
            result.rewards.extend(batch.rewards)
            result.truncated += batch.truncated
            result.episodes += batch.episodes
        return result


def update_from_rollouts(engine: Any, batch: RolloutBatch) -> Dict[str, Any]:
    """Thin adapter so a PPOEngine can consume a :class:`RolloutBatch`."""

    return engine.update(batch.experiences)
