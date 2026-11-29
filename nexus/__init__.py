"""NexusAI: a runnable graph runtime with agent, learning and VLA adapters."""

from .agents.base import Agent
from .core.graph import Graph
from .core.node import FunctionNode, Node
from .learning.ppo import PPO
from .learning.trainer import Trainer
from .runtime.local import LocalRuntime
from .vla.registry import FunctionVLAModel, VLAModel, VLARegistry, registry

__version__ = "0.2.0"

__all__ = [
    "Agent",
    "FunctionNode",
    "FunctionVLAModel",
    "Graph",
    "LocalRuntime",
    "Node",
    "PPO",
    "Trainer",
    "VLAModel",
    "VLARegistry",
    "registry",
    "__version__",
]
