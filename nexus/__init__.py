"""NexusAI: a runnable graph runtime with agent, learning, VLA and WAM adapters."""

from .agents.base import Agent
from .backends import (
    TARGET_BACKENDS,
    BackendSpec,
    adapter_slots,
    summary,
    supports,
    vla_slots,
    wam_slots,
)
from .core.errors import GraphValidationError, NexusError, NodeExecutionError
from .core.graph import Graph
from .core.node import FunctionNode, Node
from .learning.grpo import GRPO
from .learning.gym_env import GymEnvAdapter
from .learning.mlp import MLPPolicy
from .learning.ppo import PPO
from .learning.ppo_engine import PPOEngine, ValueFunction
from .learning.rollout import (
    ParallelRollout,
    RolloutBatch,
    RolloutWorker,
    update_from_rollouts,
)
from .learning.toy_env import BanditEnv
from .learning.trainer import Trainer
from .runtime.cluster import ClusterRuntime
from .runtime.local import LocalRuntime
from .vla.adapters import ActionChunk, HTTPVLAModel
from .vla.registry import FunctionVLAModel, VLAModel, VLARegistry, registry
from .wam import (
    ActionExpert,
    AsyncPrefetcher,
    ComposedWAM,
    FunctionActionExpert,
    FunctionFuturePredictor,
    FunctionWAMModel,
    FuturePredictor,
    RealtimePolicy,
    WAMAdapterSlot,
    TemporalEnsembler,
    WAMProgram,
    WAMPrediction,
    WAMRegistry,
    WorldActionModel,
)

__version__ = "0.6.0"

ThreadRuntime = ClusterRuntime

__all__ = [
    "ActionChunk",
    "ActionExpert",
    "Agent",
    "AsyncPrefetcher",
    "BackendSpec",
    "BanditEnv",
    "ClusterRuntime",
    "ComposedWAM",
    "FunctionActionExpert",
    "FunctionFuturePredictor",
    "FunctionWAMModel",
    "FunctionNode",
    "FunctionVLAModel",
    "GRPO",
    "Graph",
    "GraphValidationError",
    "GymEnvAdapter",
    "HTTPVLAModel",
    "FuturePredictor",
    "LocalRuntime",
    "MLPPolicy",
    "NexusError",
    "Node",
    "NodeExecutionError",
    "PPO",
    "PPOEngine",
    "ParallelRollout",
    "RolloutBatch",
    "RolloutWorker",
    "TARGET_BACKENDS",
    "TemporalEnsembler",
    "ThreadRuntime",
    "Trainer",
    "ValueFunction",
    "VLAModel",
    "WAMAdapterSlot",
    "VLARegistry",
    "WAMProgram",
    "WAMPrediction",
    "WAMRegistry",
    "WorldActionModel",
    "adapter_slots",
    "registry",
    "summary",
    "supports",
    "update_from_rollouts",
    "vla_slots",
    "wam_slots",
    "__version__",
]
