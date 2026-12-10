from __future__ import annotations
import importlib
import re
from importlib import metadata
from typing import Any, Dict, Iterable, List, Optional, Tuple
__version__ = '1.0.1'
def _version_key(value: str) -> Tuple[int, ...]:
    match = re.match(r"^(\d+(?:\.\d+)*)", str(value))
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()
try:
    _installed = metadata.version('nexusai-runtime')
except metadata.PackageNotFoundError:
    _installed = __version__
if _installed and _version_key(_installed) > _version_key(__version__):
    __version__ = _installed
del _installed, _version_key
__all__: List[str] = ['__version__', 'Bind', 'CapabilityError', 'CapabilitySet', 'Compiled', 'Config', 'Contract', 'Effect', 'Graph', 'Instr', 'Job', 'JsonCheckpointStore', 'LocalRuntime', 'Plan', 'Policy', 'QoS', 'Registry', 'Result', 'Success', 'capability', 'compile_plan', 'negotiate', 'NodeInstr', 'FunctionInstr', 'promote']
_LAZY: Dict[str, Tuple[Tuple[str, str], ...]] = {
    # Canonical v1 API
    "Registry": (("nexus.registry", "Registry"), ("nexus.registry", "SlotRegistry")),
    "SlotRegistry": (("nexus.registry", "SlotRegistry"), ("nexus.registry", "Registry")),
    "CapabilitySet": (("nexus.capabilities", "CapabilitySet"),),
    "CapabilityError": (("nexus.capabilities", "CapabilityError"),),
    "capability": (("nexus.capabilities", "capability"),),
    "negotiate": (("nexus.capabilities", "negotiate"),),
    "Graph": (("nexus.core.graph", "Graph"),),
    "Contract": (("nexus.contracts", "Contract"),),
    "Effect": (("nexus.contracts", "Effect"),),
    "QoS": (("nexus.contracts", "QoS"),),
    "JsonCheckpointStore": (("nexus.checkpoint", "JsonCheckpointStore"),),
    "Instr": (("nexus.plan", "Instr"),),
    "FunctionInstr": (("nexus.plan", "FunctionInstr"),),
    "NodeInstr": (("nexus.plan", "NodeInstr"),),
    "Bind": (("nexus.plan", "Bind"),),
    "Success": (("nexus.plan", "Success"),),
    "Config": (("nexus.plan", "Config"),),
    "Plan": (("nexus.plan", "Plan"),),
    "Job": (("nexus.plan", "Job"),),
    "Result": (("nexus.plan", "Result"),),
    "Compiled": (("nexus.plan", "Compiled"),),
    "compile_plan": (("nexus.plan", "compile_plan"),),
    "promote": (("nexus.plan", "promote"),),
    "Policy": (
        ("nexus.learning.engine", "Policy"),
        ("nexus.learning.policy", "Policy"),
        ("nexus.learning.ppo_engine", "PPOEngine"),
    ),
    "LocalRuntime": (
        ("nexus.runtime.local", "LocalRuntime"),
        ("nexus.runtime.base", "LocalRuntime"),
    ),
    # Plan compatibility aliases
    "Instruction": (("nexus.plan", "Instruction"), ("nexus.plan", "Instr")),
    "FunctionInstruction": (
        ("nexus.plan", "FunctionInstruction"),
        ("nexus.plan", "FunctionInstr"),
    ),
    "NodeInstruction": (("nexus.plan", "NodeInstruction"), ("nexus.plan", "NodeInstr")),
    "Action": (("nexus.plan", "Action"), ("nexus.plan", "Plan")),
    "Behavior": (("nexus.plan", "Behavior"), ("nexus.plan", "Plan")),
    "Task": (("nexus.plan", "Task"), ("nexus.plan", "Job")),
    "Goal": (("nexus.plan", "Goal"), ("nexus.plan", "Job")),
    "Edge": (("nexus.plan", "Edge"), ("nexus.plan", "Bind")),
    "CompiledPlan": (("nexus.plan", "CompiledPlan"), ("nexus.plan", "Compiled")),
    "TaskResult": (("nexus.plan", "TaskResult"), ("nexus.plan", "Result")),
    "GoalResult": (("nexus.plan", "GoalResult"), ("nexus.plan", "Result")),
    "GoalSuccess": (("nexus.plan", "GoalSuccess"), ("nexus.plan", "Success")),
    "JoinPolicy": (("nexus.plan", "JoinPolicy"), ("nexus.plan", "Success")),
    "ExecutionPolicy": (("nexus.plan", "ExecutionPolicy"), ("nexus.plan", "Config")),
    "RetryPolicy": (("nexus.plan", "RetryPolicy"),),
    "PlanCompiler": (("nexus.plan", "PlanCompiler"), ("nexus.plan", "compile_plan")),
    "promote_task": (("nexus.plan", "promote_task"), ("nexus.plan", "promote")),
    "promote_goal": (("nexus.plan", "promote_goal"), ("nexus.plan", "promote")),
    "model_as_instruction": (("nexus.plan", "model_as_instruction"),),
    "node_as_instruction": (("nexus.plan", "node_as_instruction"),),
    "wam_as_instruction": (("nexus.plan", "wam_as_instruction"),),
    # Contracts and core errors/nodes
    "FieldSpec": (("nexus.contracts", "FieldSpec"),),
    "Predicate": (("nexus.contracts", "Predicate"),),
    "always_success": (("nexus.contracts", "always_success"),),
    "ContractError": (("nexus.core.errors", "ContractError"),),
    "GraphValidationError": (("nexus.core.errors", "GraphValidationError"),),
    "NexusError": (("nexus.core.errors", "NexusError"),),
    "NodeExecutionError": (("nexus.core.errors", "NodeExecutionError"),),
    "PlanValidationError": (("nexus.core.errors", "PlanValidationError"),),
    "Node": (("nexus.core.node", "Node"),),
    "FunctionNode": (("nexus.core.node", "FunctionNode"),),
    "NodeSpec": (("nexus.core.node", "NodeSpec"),),
    # Capabilities / backend catalog
    "TARGET_BACKENDS": (
        ("nexus.capabilities", "TARGET_BACKENDS"),
        ("nexus.backends", "TARGET_BACKENDS"),
    ),
    "BackendSpec": (("nexus.backends", "BackendSpec"), ("nexus.capabilities", "BackendSpec")),
    "CapabilityReport": (("nexus.capabilities", "CapabilityReport"),),
    "capability_report": (("nexus.capabilities", "capability_report"),),
    "supports": (("nexus.capabilities", "supports"), ("nexus.backends", "supports")),
    "summary": (("nexus.capabilities", "summary"), ("nexus.backends", "summary")),
    "vla_slots": (("nexus.capabilities", "vla_slots"), ("nexus.backends", "vla_slots")),
    "wam_slots": (("nexus.capabilities", "wam_slots"), ("nexus.backends", "wam_slots")),
    "adapter_slots": (("nexus.capabilities", "adapter_slots"), ("nexus.backends", "adapter_slots")),
    # State / observability / checkpoints
    "DEFAULT_SESSION": (("nexus.state", "DEFAULT_SESSION"),),
    "SessionScope": (("nexus.state", "SessionScope"), ("nexus.observability", "SessionScope")),
    "ExecutionEnv": (("nexus.state", "ExecutionEnv"), ("nexus.observability", "ExecutionEnv")),
    "EffectLedger": (("nexus.state", "EffectLedger"), ("nexus.observability", "EffectLedger")),
    "EffectRecord": (("nexus.state", "EffectRecord"), ("nexus.observability", "EffectRecord")),
    "StateStore": (("nexus.state", "StateStore"),),
    "InMemoryStateStore": (("nexus.state", "InMemoryStateStore"),),
    "normalize_session": (("nexus.state", "normalize_session"),),
    "SessionId": (("nexus.state", "SessionId"),),
    "PolicyState": (("nexus.state", "PolicyState"),),
    "StatefulMixin": (("nexus.state", "StatefulMixin"),),
    "Checkpoint": (("nexus.checkpoint", "Checkpoint"),),
    "CheckpointError": (("nexus.checkpoint", "CheckpointError"),),
    "CHECKPOINT_VERSION": (("nexus.checkpoint", "CHECKPOINT_VERSION"),),
    "load_checkpoint": (("nexus.checkpoint", "load_checkpoint"), ("nexus.checkpoint", "load")),
    "save_checkpoint": (("nexus.checkpoint", "save_checkpoint"), ("nexus.checkpoint", "save")),
    "migrate": (("nexus.checkpoint", "migrate"),),
    "register_migration": (("nexus.checkpoint", "register_migration"),),
    # Runtime
    "Runtime": (
        ("nexus.runtime.protocol", "Runtime"),
        ("nexus.runtime.base", "Runtime"),
    ),
    "RuntimeCapabilities": (
        ("nexus.runtime.protocol", "RuntimeCapabilities"),
        ("nexus.runtime.base", "RuntimeCapabilities"),
    ),
    "capabilities_of": (
        ("nexus.runtime.protocol", "capabilities_of"),
        ("nexus.runtime.base", "capabilities_of"),
    ),
    "ClusterRuntime": (
        ("nexus.runtime.cluster", "ClusterRuntime"),
        ("nexus.runtime.base", "ClusterRuntime"),
    ),
    "ThreadRuntime": (
        ("nexus.runtime.cluster", "ClusterRuntime"),
        ("nexus.runtime.base", "ClusterRuntime"),
    ),
    "RuntimeRegistry": (
        ("nexus.runtime.registry", "RuntimeRegistry"),
        ("nexus.runtime.base", "RuntimeRegistry"),
    ),
    "describe_runtime": (
        ("nexus.runtime.registry", "describe_runtime"),
        ("nexus.runtime.base", "describe"),
    ),
    "runtimes": (("nexus.runtime.registry", "runtimes"),),
    # Learning
    "PPO": (("nexus.learning.ppo", "PPO"), ("nexus.learning.engine", "PPO")),
    "PPOEngine": (("nexus.learning.ppo_engine", "PPOEngine"), ("nexus.learning.engine", "Policy")),
    "GRPO": (("nexus.learning.grpo", "GRPO"), ("nexus.learning.engine", "GRPO")),
    "ValueFunction": (("nexus.learning.ppo_engine", "ValueFunction"),),
    "MLPPolicy": (("nexus.learning.mlp", "MLPPolicy"),),
    "BanditEnv": (("nexus.learning.toy_env", "BanditEnv"),),
    "GymEnvAdapter": (("nexus.learning.gym_env", "GymEnvAdapter"),),
    "ParallelRollout": (("nexus.learning.rollout", "ParallelRollout"),),
    "RolloutBatch": (("nexus.learning.rollout", "RolloutBatch"),),
    "RolloutWorker": (("nexus.learning.rollout", "RolloutWorker"),),
    "Trainer": (("nexus.learning.trainer", "Trainer"),),
    "update_from_rollouts": (("nexus.learning.rollout", "update_from_rollouts"),),
    # VLA
    "HTTPVLAModel": (
        ("nexus.vla.adapters", "HTTPVLAModel"),
        ("nexus.vla.adapters", "HTTPVLA"),
    ),
    "HTTPVLA": (("nexus.vla.adapters", "HTTPVLA"), ("nexus.vla.adapters", "HTTPVLAModel")),
    "ActionChunk": (("nexus.vla.adapters", "ActionChunk"),),
    "VLAModel": (("nexus.vla.registry", "VLAModel"),),
    "VLARegistry": (("nexus.vla.registry", "VLARegistry"),),
    "FunctionVLAModel": (("nexus.vla.registry", "FunctionVLAModel"),),
    "registry": (("nexus.vla.registry", "registry"),),
    # WAM
    "WAMProgram": (("nexus.wam", "WAMProgram"),),
    "WAMPrediction": (("nexus.wam", "WAMPrediction"),),
    "WAMRegistry": (("nexus.wam", "WAMRegistry"),),
    "WorldActionModel": (("nexus.wam", "WorldActionModel"),),
    "FunctionWAMModel": (("nexus.wam", "FunctionWAMModel"), ("nexus.wam", "FunctionWAM")),
    "FunctionWAM": (("nexus.wam", "FunctionWAM"), ("nexus.wam", "FunctionWAMModel")),
    "WAM": (("nexus.wam", "WAM"), ("nexus.wam", "ComposedWAM")),
    "ComposedWAM": (("nexus.wam", "ComposedWAM"), ("nexus.wam", "WAM")),
    "FuturePredictor": (("nexus.wam", "FuturePredictor"),),
    "ActionExpert": (("nexus.wam", "ActionExpert"),),
    "FunctionFuturePredictor": (("nexus.wam", "FunctionFuturePredictor"),),
    "FunctionActionExpert": (("nexus.wam", "FunctionActionExpert"),),
    "TemporalEnsembler": (("nexus.wam", "TemporalEnsembler"),),
    "ChunkDecision": (("nexus.wam", "ChunkDecision"),),
    "ChunkPolicy": (("nexus.wam", "ChunkPolicy"),),
    "ChunkExecutionPolicy": (("nexus.wam", "ChunkExecutionPolicy"), ("nexus.wam", "ChunkPolicy")),
    "RealtimePolicy": (("nexus.wam", "RealtimePolicy"), ("nexus.wam", "ChunkPolicy")),
    "AsyncPrefetcher": (("nexus.wam", "AsyncPrefetcher"),),
    "WAMAdapterSlot": (("nexus.wam", "WAMAdapterSlot"), ("nexus.capabilities", "WAMAdapterSlot")),
    # Placeholder packages retained for compatibility
    "Agent": (("nexus.agents.base", "Agent"),),
    "Robot": (("nexus.robotics.base", "Robot"),),
}
_SUBMODULES = {'agents', 'backends', 'capabilities', 'checkpoint', 'cli', 'contracts', 'core', 'learning', 'observability', 'plan', 'registry', 'robotics', 'runtime', 'state', 'vla', 'wam'}

def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        module = importlib.import_module('%s.%s' % (__name__, name))
        globals()[name] = module
        return module
    candidates = _LAZY.get(name)
    if not candidates:
        raise AttributeError('module %r has no attribute %r' % (__name__, name))
    errors: List[str] = []
    for module_name, attribute in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            errors.append('%s: %s' % (module_name, exc))
            continue
        value = getattr(module, attribute, None)
        if value is None:
            errors.append('%s.%s is unavailable' % (module_name, attribute))
            continue
        globals()[name] = value
        return value
    raise AttributeError('module %r has no attribute %r (%s)' % (__name__, name, '; '.join(errors)))

def __dir__() -> Iterable[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY) | _SUBMODULES)
