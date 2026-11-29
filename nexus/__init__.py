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
from .capabilities import (
    CapabilityError,
    CapabilityReport,
    CapabilitySet,
    capability,
    capability_report,
    negotiate,
)
from .checkpoint import (
    Checkpoint,
    CheckpointError,
    JsonCheckpointStore,
    load_checkpoint,
    migrate,
    register_migration,
    save_checkpoint,
)
from .core.errors import GraphValidationError, NexusError, NodeExecutionError
from .core.graph import Graph
from .core.node import FunctionNode, Node, NodeSpec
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
from .runtime.protocol import Runtime, RuntimeCapabilities, capabilities_of
from .runtime.registry import RuntimeRegistry, describe_runtime, runtimes
from .state import (
    DEFAULT_SESSION,
    InMemoryStateStore,
    PolicyState,
    SessionId,
    StateStore,
    StatefulMixin,
    normalize_session,
)
from .vla.adapters import ActionChunk, HTTPVLAModel
from .vla.registry import FunctionVLAModel, VLAModel, VLARegistry, registry
from .wam import (
    ActionExpert,
    AsyncPrefetcher,
    ChunkDecision,
    ChunkExecutionPolicy,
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

__version__ = "0.7.0"

ThreadRuntime = ClusterRuntime

__all__ = [
    "ActionChunk",
    "ActionExpert",
    "Agent",
    "AsyncPrefetcher",
    "BackendSpec",
    "BanditEnv",
    "CapabilityError",
    "CapabilityReport",
    "CapabilitySet",
    "Checkpoint",
    "CheckpointError",
    "ChunkDecision",
    "ChunkExecutionPolicy",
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
    "InMemoryStateStore",
    "JsonCheckpointStore",
    "HTTPVLAModel",
    "FuturePredictor",
    "LocalRuntime",
    "MLPPolicy",
    "NexusError",
    "Node",
    "NodeExecutionError",
    "NodeSpec",
    "PPO",
    "PPOEngine",
    "ParallelRollout",
    "PolicyState",
    "RolloutBatch",
    "RolloutWorker",
    "Runtime",
    "RuntimeCapabilities",
    "RuntimeRegistry",
    "SessionId",
    "StateStore",
    "StatefulMixin",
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
    "DEFAULT_SESSION",
    "adapter_slots",
    "capability",
    "capabilities_of",
    "capability_report",
    "describe_runtime",
    "load_checkpoint",
    "migrate",
    "negotiate",
    "normalize_session",
    "register_migration",
    "registry",
    "runtimes",
    "save_checkpoint",
    "summary",
    "supports",
    "update_from_rollouts",
    "vla_slots",
    "wam_slots",
    "__version__",
]
