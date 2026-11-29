"""NexusAI: a runnable graph runtime with agent, learning and VLA adapters."""

from .agents.base import Agent
from .backends import TARGET_BACKENDS, BackendSpec, summary, vla_slots
from .core.errors import GraphValidationError, NexusError, NodeExecutionError
from .core.graph import Graph
from .core.node import FunctionNode, Node
from .learning.ppo import PPO
from .learning.ppo_engine import PPOEngine, ValueFunction
from .learning.toy_env import BanditEnv
from .learning.trainer import Trainer
from .runtime.local import LocalRuntime
from .vla.registry import FunctionVLAModel, VLAModel, VLARegistry, registry

__version__ = "0.4.0"

__all__ = [
    "Agent",
    "BackendSpec",
    "BanditEnv",
    "FunctionNode",
    "FunctionVLAModel",
    "Graph",
    "GraphValidationError",
    "LocalRuntime",
    "NexusError",
    "Node",
    "NodeExecutionError",
    "PPO",
    "PPOEngine",
    "TARGET_BACKENDS",
    "Trainer",
    "ValueFunction",
    "VLAModel",
    "VLARegistry",
    "registry",
    "summary",
    "vla_slots",
    "__version__",
]
