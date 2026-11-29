"""Compatibility shim: rollout helpers live in :mod:`nexus.learning.engine`."""
from .engine import ParallelRollout, RolloutBatch, collect_episode
class RolloutWorker(ParallelRollout):
    def __init__(self, env_factory, policy, *, worker_id=0, seed=None, act_lock=None):
        super().__init__(env_factory, policy, workers=1, seed=seed)
def update_from_rollouts(engine, batch): return batch.update(engine)
__all__ = "ParallelRollout RolloutBatch RolloutWorker collect_episode update_from_rollouts".split()
