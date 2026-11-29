"""NexusAI: a runnable graph runtime with agent, learning and VLA adapters."""

from .agents.base import Agent
from .backends import TARGET_BACKENDS, BackendSpec, summary, vla_slots
from .core.graph import Graph
from .core.node import FunctionNode, Node
from .learning.ppo import PPO
from .learning.trainer import Trainer
from .runtime.local import LocalRuntime
from .vla.registry import FunctionVLAModel, VLAModel, VLARegistry, registry

__version__ = "0.2.1"

__all__ = [
    "Agent",
    "BackendSpec",
    "FunctionNode",
    "FunctionVLAModel",
    "Graph",
    "LocalRuntime",
    "Node",
    "PPO",
    "TARGET_BACKENDS",
    "Trainer",
    "VLAModel",
    "VLARegistry",
    "registry",
    "summary",
    "vla_slots",
    "__version__",
]
