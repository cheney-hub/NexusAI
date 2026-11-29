"""Semantic plan layer compiled onto the existing Graph Runtime.

The five concepts are roles, not five executors:

``Instruction`` is a typed I/O leaf, ``Action`` is an ordered instruction
chain, ``Behavior`` is a serial/parallel topology, ``Task`` adds lifecycle,
session state and checkpoints, and a promoted ``Task`` becomes another
``Instruction``. ``Goal`` coordinates Tasks with a task-level DAG and success
criteria, and can itself be promoted to an ``Instruction``. Everything compiles
to a ``Graph`` and runs through the same local, cluster or injected runtime as
v0.5-v0.7.
"""

from __future__ import annotations

import collections.abc as abc
import copy
import hashlib
import json
import time
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

from .capabilities import CapabilitySet, negotiate
from .checkpoint import CheckpointStore, JsonCheckpointStore
from .contracts import Contract
from .core.errors import (
    ContractError,
    DeadlineExceeded,
    GraphValidationError,
    PlanValidationError,
    RetryableError,
)
from .core.graph import Graph
from .core.node import FunctionNode, Node, NodeSpec
from .observability import EffectLedger, ExecutionEnv, SessionScope
from .runtime.local import LocalRuntime
from .state import DEFAULT_SESSION, InMemoryStateStore, StateStore


class Instruction(Protocol):
    """A reusable I/O contract leaf; it is not a separate runtime."""

    name: str
    contract: Contract

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        ...


def _tuple(values: Iterable[Any] | None) -> Tuple[Any, ...]:
    return () if values is None else tuple(values)


def _union(*groups: Iterable[str]) -> Tuple[str, ...]:
    values = set()
    for group in groups:
        values.update(str(item) for item in group)
    return tuple(sorted(values))


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, abc.Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return str(value)


def _error_dict(exc: BaseException) -> Dict[str, Any]:
    to_dict = getattr(exc, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    return {"type": type(exc).__name__, "message": str(exc)}


def _is_success(value: Any) -> bool:
    if isinstance(value, abc.Mapping) and "ok" in value:
        return bool(value["ok"])
    return value is not None


def _projector(field_name: str):
    def project(data: Any) -> Any:
        if isinstance(data, abc.Mapping):
            if field_name not in data:
                raise ContractError(
                    f"binding field {field_name!r} is missing",
                    stage="plan",
                    details={"field": field_name},
                )
            return data[field_name]
        if hasattr(data, field_name):
            return getattr(data, field_name)
        raise ContractError(
            f"binding field {field_name!r} is unavailable",
            stage="plan",
            details={"field": field_name},
        )

    return project


class FunctionInstruction:
    """Adapt a callable into an :class:`Instruction`."""

    def __init__(
        self,
        fn: Any,
        *,
        contract: Optional[Contract] = None,
        name: Optional[str] = None,
        capabilities: Iterable[str] = (),
        pass_env: bool = False,
    ) -> None:
        if not callable(fn):
            raise TypeError("FunctionInstruction expects a callable")
        self.fn = fn
        self.pass_env = bool(pass_env)
        self.name = name or getattr(fn, "__name__", None) or "instruction"
        self.contract = contract or Contract(self.name)
        self.provided_capabilities = _tuple(capabilities)
        if not self.contract.capabilities:
            self.contract = replace(self.contract, capabilities=self.provided_capabilities)

    @property
    def capabilities(self) -> Tuple[str, ...]:
        """Legacy alias; ``provided_capabilities`` is the negotiation source."""

        return self.provided_capabilities

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        checked = self.contract.validate_input(value)
        single_value_field = (
            len(self.contract.inputs) == 1
            and self.contract.inputs[0].name == "value"
        )
        scalar_value = single_value_field and (
            not isinstance(value, abc.Mapping)
            or set(value) == {"value"}
        )
        argument = checked["value"] if scalar_value else checked
        result = self.fn(argument, env=env) if self.pass_env else self.fn(argument)
        return self.contract.validate_output(result)

    def spec(self) -> NodeSpec:
        return NodeSpec(
            name=self.name,
            kind="nexus.plan.FunctionInstruction",
            module=getattr(self.fn, "__module__", None),
            qualname=getattr(self.fn, "__qualname__", None),
            config={"contract": self.contract.identity, "pass_env": self.pass_env},
        )


class NodeInstruction:
    """Expose an existing Graph ``Node`` as an Instruction."""

    def __init__(
        self,
        node: Union[Node, Any],
        *,
        contract: Optional[Contract] = None,
        name: Optional[str] = None,
        capabilities: Optional[Iterable[str]] = None,
    ) -> None:
        if not isinstance(node, Node):
            if not callable(node):
                raise TypeError("NodeInstruction expects a Node or callable")
            node = FunctionNode(node)
        self.node = node
        self.name = name or node.name
        self.contract = contract or Contract(self.name)
        declared = capabilities if capabilities is not None else getattr(node, "capabilities", ())
        self.provided_capabilities = _tuple(declared)

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return self.provided_capabilities

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        inputs = dict(value) if isinstance(value, abc.Mapping) else {"value": value}
        inputs = self.contract.validate_input(inputs)
        result = self.node.step(inputs, env.to_ctx())
        return self.contract.validate_output(result)

    def state_dict(self) -> Dict[str, Any]:
        hook = getattr(self.node, "state_dict", None)
        return dict(hook()) if callable(hook) else {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        hook = getattr(self.node, "load_state_dict", None)
        if callable(hook):
            hook(state)

    def spec(self) -> NodeSpec:
        return self.node.spec()


class InstructionNode(Node):
    """Wrap an Instruction so it can be compiled into a Graph."""

    def __init__(
        self,
        instruction: Instruction,
        *,
        name: Optional[str] = None,
        input_key: str = "value",
        output_key: Optional[str] = None,
    ) -> None:
        super().__init__(name or instruction.name)
        self.instruction = instruction
        self.input_key = input_key
        self.output_key = output_key

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        if self.input_key in inputs:
            value = inputs[self.input_key]
        elif len(inputs) == 1:
            value = next(iter(inputs.values()))
        else:
            value = dict(inputs)
        result = self.instruction.invoke(value, env=ExecutionEnv.from_ctx(ctx))
        if self.output_key:
            return {self.output_key: result}
        return result

    def spec(self) -> NodeSpec:
        base = getattr(self.instruction, "spec", None)
        if callable(base):
            spec = base()
            return replace(spec, name=self.name)
        return NodeSpec(
            name=self.name,
            kind=f"{type(self.instruction).__module__}.{type(self.instruction).__name__}",
            config={"contract": self.instruction.contract.identity},
        )

    def state_dict(self) -> Dict[str, Any]:
        hook = getattr(self.instruction, "state_dict", None)
        return dict(hook()) if callable(hook) else {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        hook = getattr(self.instruction, "load_state_dict", None)
        if callable(hook):
            hook(state)


def _coerce_instruction(value: Any) -> Instruction:
    if isinstance(value, Node):
        return NodeInstruction(value)
    if hasattr(value, "invoke") and hasattr(value, "contract"):
        return value
    if callable(value):
        return FunctionInstruction(value)
    raise PlanValidationError(f"cannot use {type(value).__name__} as an instruction")


@dataclass(frozen=True)
class Bind:
    """One explicit edge in an Action or Behavior."""

    source: str
    target: str
    key: str = "value"
    source_field: Optional[str] = None


Edge = Bind


class JoinPolicy:
    ALL = "all"
    ANY = "any"


@dataclass(frozen=True)
class CompiledFragment:
    entry: str
    exit: str
    required: Tuple[str, ...] = ()
    provided: Tuple[str, ...] = ()


class _JoinNode(Node):
    def __init__(self, name: str, policy: str, keys: Sequence[str]) -> None:
        super().__init__(name)
        self.policy = policy
        self.keys = tuple(keys)

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        values = [inputs[key] for key in self.keys if key in inputs]
        if self.policy == JoinPolicy.ANY:
            for value in values:
                if _is_success(value):
                    return {"result": value, "ok": True}
            return {"result": values[-1] if values else None, "ok": False}
        return {"results": values, "ok": all(_is_success(value) for value in values)}


@dataclass(frozen=True)
class Action:
    """An ordered chain of instructions with optional explicit bindings."""

    name: str
    steps: Tuple[Any, ...]
    bindings: Tuple[Bind, ...] = ()
    contract: Optional[Contract] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", _tuple(self.steps))
        object.__setattr__(self, "bindings", _tuple(self.bindings))

    @classmethod
    def sequence(
        cls,
        name: str,
        steps: Iterable[Any],
        *,
        contract: Optional[Contract] = None,
    ) -> "Action":
        return cls(name=name, steps=tuple(steps), contract=contract)

    @property
    def required_capabilities(self) -> Tuple[str, ...]:
        required = list(self.contract.capabilities) if self.contract else []
        for step in self.steps:
            instruction = _coerce_instruction(step)
            required.extend(instruction.contract.capabilities)
        return _union(required)

    @property
    def provided_capabilities(self) -> Tuple[str, ...]:
        provided: List[str] = []
        for step in self.steps:
            instruction = _coerce_instruction(step)
            provided.extend(getattr(instruction, "provided_capabilities", ()))
        return _union(provided)

    def compile(
        self, graph: Graph, prefix: str = "", *, input_source: Optional[str] = "value"
    ) -> CompiledFragment:
        instructions = [_coerce_instruction(step) for step in self.steps]
        if not instructions:
            name = f"{prefix}{self.name}:passthrough"
            graph.add_node(FunctionNode(lambda value: value, name=name))
            if input_source is not None:
                graph.connect(input_source, name, key="value")
            return CompiledFragment(name, name)

        node_by_step: Dict[str, str] = {}
        nodes: List[str] = []
        for index, instruction in enumerate(instructions):
            step_name = getattr(instruction, "name", f"step-{index}")
            if step_name in node_by_step:
                raise PlanValidationError(
                    f"duplicate step name {step_name!r} in action {self.name!r}"
                )
            node_name = f"{prefix}{self.name}:{index}-{step_name}"
            graph.add_node(InstructionNode(instruction, name=node_name))
            node_by_step[step_name] = node_name
            nodes.append(node_name)

        entry, exit_node = nodes[0], nodes[-1]
        if self.bindings:
            for binding in self.bindings:
                target = node_by_step.get(binding.target)
                if target is None:
                    raise PlanValidationError(
                        f"binding target {binding.target!r} is not a step of {self.name!r}"
                    )
                if binding.source in ("value", "input"):
                    source = "value"
                else:
                    source = node_by_step.get(binding.source)
                    if source is None:
                        raise PlanValidationError(
                            f"binding source {binding.source!r} is not a step of {self.name!r}"
                        )
                if binding.source_field is not None:
                    projector = f"{prefix}{self.name}:bind-{binding.source}-{binding.source_field}"
                    if projector not in graph.nodes:
                        graph.add_node(
                            FunctionNode(_projector(binding.source_field), name=projector)
                        )
                    graph.connect(source, projector, key="data")
                    source = projector
                graph.connect(source, target, key=binding.key)
            has_entry_input = any(dst == entry for _, dst in graph.edges)
            if input_source is not None and not has_entry_input:
                graph.connect(input_source, entry, key="value")
        elif input_source is not None:
            graph.connect(input_source, entry, key="value")
            for previous, current in zip(nodes, nodes[1:]):
                graph.connect(previous, current, key="value")

        return CompiledFragment(
            entry,
            exit_node,
            self.required_capabilities,
            self.provided_capabilities,
        )


@dataclass(frozen=True)
class Behavior:
    """Serial, parallel or explicitly wired actions compiled into one Graph."""

    name: str
    nodes: Tuple[Any, ...]
    edges: Tuple[Bind, ...] = ()
    join: str = JoinPolicy.ALL
    mode: str = "custom"
    contract: Optional[Contract] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", _tuple(self.nodes))
        object.__setattr__(self, "edges", _tuple(self.edges))

    @classmethod
    def sequence(
        cls, name: str, steps: Iterable[Any], *, contract: Optional[Contract] = None
    ) -> "Behavior":
        # Each step may itself be an Action or a bare instruction. Keeping them
        # as behavior nodes avoids nesting an Action inside another Action.
        return cls(name=name, nodes=tuple(steps), mode="sequence", contract=contract)

    @classmethod
    def parallel(
        cls,
        name: str,
        actions: Iterable[Any],
        *,
        join: str = JoinPolicy.ALL,
        contract: Optional[Contract] = None,
    ) -> "Behavior":
        return cls(
            name=name,
            nodes=tuple(actions),
            join=join,
            mode="parallel",
            contract=contract,
        )

    @property
    def required_capabilities(self) -> Tuple[str, ...]:
        required = list(self.contract.capabilities) if self.contract else []
        for node in self.nodes:
            action = self._as_action(node, "step")
            required.extend(action.required_capabilities)
        return _union(required)

    @property
    def provided_capabilities(self) -> Tuple[str, ...]:
        provided: List[str] = []
        for node in self.nodes:
            action = self._as_action(node, "step")
            provided.extend(action.provided_capabilities)
        return _union(provided)

    @staticmethod
    def _as_action(value: Any, step_name: str) -> Action:
        if isinstance(value, Action):
            return value
        return Behavior._wrap_action(value, step_name)

    @staticmethod
    def _wrap_action(value: Any, step_name: str) -> Action:
        if hasattr(value, "invoke") and hasattr(value, "contract"):
            return Action.sequence(step_name, (value,))
        if callable(value) and not isinstance(value, Node):
            return Action.sequence(step_name, (value,))
        if isinstance(value, Node):
            return Action.sequence(step_name, (NodeInstruction(value),))
        raise PlanValidationError(f"cannot use {type(value).__name__} as a behavior node")

    def compile(
        self, graph: Graph, prefix: str = "", *, input_source: Optional[str] = "value"
    ) -> CompiledFragment:
        if self.mode not in ("sequence", "parallel", "custom"):
            raise PlanValidationError(f"unknown behavior mode: {self.mode!r}")
        if self.mode == "parallel" and self.join not in (JoinPolicy.ALL, JoinPolicy.ANY):
            raise PlanValidationError(f"unknown join policy: {self.join!r}")

        actions = [self._as_action(node, f"{self.name}-{index}") for index, node in enumerate(self.nodes)]
        by_name: Dict[str, Action] = {}
        for action in actions:
            if action.name in by_name:
                raise PlanValidationError(
                    f"duplicate action name {action.name!r} in behavior {self.name!r}"
                )
            by_name[action.name] = action

        required = list(self.contract.capabilities) if self.contract else []
        provided: List[str] = []
        fragments: List[Tuple[Action, CompiledFragment]] = []

        if self.mode == "sequence":
            previous_exit: Optional[str] = input_source
            for action in actions:
                source = previous_exit
                fragment = action.compile(graph, prefix, input_source=source)
                fragments.append((action, fragment))
                previous_exit = fragment.exit
            if not fragments:
                raise PlanValidationError(f"behavior {self.name!r} has no actions")
            entry = fragments[0][1].entry
            exit_node = fragments[-1][1].exit
        else:
            for action in actions:
                source = input_source if self.mode == "parallel" else None
                fragment = action.compile(graph, prefix, input_source=source)
                fragments.append((action, fragment))

            if self.mode == "custom":
                incoming = set()
                for binding in self.edges:
                    target = by_name.get(binding.target)
                    if target is None:
                        raise PlanValidationError(
                            f"edge target {binding.target!r} is not an action of {self.name!r}"
                        )
                    if binding.source in ("value", "input"):
                        source_name, source_exit = "value", "value"
                    else:
                        source = by_name.get(binding.source)
                        if source is None:
                            raise PlanValidationError(
                                f"edge source {binding.source!r} is not an action of {self.name!r}"
                            )
                        source_name = source.name
                        source_exit = next(
                            frag.exit for action, frag in fragments if action is source
                        )
                    target_fragment = next(
                        frag for action, frag in fragments if action is target
                    )
                    if binding.source_field is not None:
                        projector = f"{prefix}{self.name}:edge-{source_name}-{binding.source_field}"
                        if projector not in graph.nodes:
                            graph.add_node(
                                FunctionNode(_projector(binding.source_field), name=projector)
                            )
                        graph.connect(source_exit, projector, key="data")
                        source_exit = projector
                    graph.connect(source_exit, target_fragment.entry, key=binding.key)
                    incoming.add(target.name)

                if input_source is not None:
                    for action, fragment in fragments:
                        if action.name not in incoming:
                            graph.connect(input_source, fragment.entry, key="value")

            if not fragments:
                raise PlanValidationError(f"behavior {self.name!r} has no actions")
            entry = fragments[0][1].entry
            if len(fragments) == 1:
                exit_node = fragments[0][1].exit
            else:
                join_name = f"{prefix}{self.name}:join"
                keys = []
                for index, (_, fragment) in enumerate(fragments):
                    key = f"result_{index}"
                    keys.append(key)
                graph.add_node(_JoinNode(join_name, self.join, keys))
                for (_, fragment), key in zip(fragments, keys):
                    graph.connect(fragment.exit, join_name, key=key)
                exit_node = join_name

        for _, fragment in fragments:
            required.extend(fragment.required)
            provided.extend(fragment.provided)
        return CompiledFragment(entry, exit_node, _union(required), _union(provided))


@dataclass(frozen=True)
class RetryPolicy:
    """Retry only transient failures unless explicitly opted into retry-all."""

    max_attempts: int = 1
    backoff: float = 0.0
    retry_all: bool = False

    def __post_init__(self) -> None:
        if int(self.max_attempts) < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.backoff < 0:
            raise ValueError("backoff cannot be negative")

    def should_retry(self, exc: BaseException) -> bool:
        if self.max_attempts <= 1:
            return False
        if self.retry_all:
            return True
        return isinstance(exc, RetryableError) or bool(getattr(exc, "retryable", False))


@dataclass(frozen=True)
class ExecutionPolicy:
    """Task-level retry, deadline and checkpoint/replay behavior."""

    retry: RetryPolicy = field(default_factory=RetryPolicy)
    deadline: Optional[float] = None
    checkpoint_every: int = 1
    replay: str = "none"

    def __post_init__(self) -> None:
        if self.replay not in ("none", "from_checkpoint", "from_start"):
            raise ValueError("replay must be none, from_checkpoint or from_start")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_attempts": self.retry.max_attempts,
            "backoff": self.retry.backoff,
            "retry_all": self.retry.retry_all,
            "deadline": self.deadline,
            "checkpoint_every": self.checkpoint_every,
            "replay": self.replay,
        }


@dataclass
class TaskResult:
    """Observable outcome of one task execution."""

    name: str
    ok: bool
    value: Any
    outputs: Dict[str, Any]
    completed: List[str]
    session: str
    digest: str
    attempt: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "value": _json_safe(self.value),
            "outputs": _json_safe(self.outputs),
            "completed": list(self.completed),
            "session": self.session,
            "digest": self.digest,
            "attempt": self.attempt,
            "metadata": _json_safe(self.metadata),
        }


class _ResumeRuntime:
    """Runtime decorator that replays checkpointed node outputs."""

    def __init__(
        self,
        runtime: Any,
        outputs: Mapping[str, Any],
        completed: Iterable[str],
        progress: Dict[str, Any],
    ) -> None:
        self.runtime = runtime
        self.outputs = dict(outputs)
        self.completed = set(completed)
        self.progress = progress
        self.name = getattr(runtime, "name", "runtime")
        self.capabilities = getattr(runtime, "capabilities", None)

    def _execute(self, name: str, thunk: Any) -> Any:
        if name in self.completed and name in self.outputs:
            return copy.deepcopy(self.outputs[name])
        deadline = self.progress.get("deadline")
        if deadline is not None and time.monotonic() > deadline:
            raise DeadlineExceeded(
                f"task deadline exceeded at node {name!r}", node=name, stage="task"
            )
        value = thunk()
        if name not in self.progress["completed"]:
            self.progress["completed"].append(name)
        self.progress["outputs"][name] = _json_safe(value)
        return value

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        return self._execute(
            node.name, lambda: self.runtime.execute(node, inputs, ctx)
        )

    def execute_graph(
        self, graph: Graph, inputs: Mapping[str, Any], ctx: Optional[Dict[str, Any]], execute_node: Any
    ) -> Dict[str, Any]:
        execute_graph = getattr(self.runtime, "execute_graph", None)
        if not callable(execute_graph):
            shared = {} if ctx is None else ctx
            supplied = dict(inputs)
            outputs = dict(supplied)
            for name in graph.order():
                node_inputs = graph.node_inputs(name, outputs)
                outputs[name] = self._execute(
                    name, lambda name=name, ni=node_inputs: execute_node(name, ni, shared)
                )
            return {name: outputs[name] for name in graph.order()}

        return execute_graph(
            graph,
            inputs,
            ctx,
            lambda name, node_inputs, context: self._execute(
                name, lambda: execute_node(name, node_inputs, context)
            ),
        )


@dataclass(frozen=True)
class CompiledPlan:
    """An immutable, executable view of a Behavior or Task."""

    graph: Graph
    entry: str
    exit: str
    contract: Contract
    required_capabilities: CapabilitySet
    provided_capabilities: CapabilitySet
    digest: str
    input_names: Tuple[str, ...]
    name: str = "plan"

    @property
    def capabilities(self) -> CapabilitySet:
        """Legacy alias for required capabilities."""

        return self.required_capabilities

    def describe(self) -> Dict[str, Any]:
        description = self.graph.describe(include_specs=True, include_digest=False)
        description.update(
            {
                "plan": self.name,
                "entry": self.entry,
                "exit": self.exit,
                "digest": self.digest,
                "inputs": list(self.input_names),
                "required_capabilities": list(self.required_capabilities.to_tuple()),
                "provided_capabilities": list(self.provided_capabilities.to_tuple()),
            }
        )
        return description

    def run(
        self,
        value: Any,
        *,
        env: Optional[ExecutionEnv] = None,
        session: Any = None,
        runtime: Any = None,
        resume_outputs: Optional[Mapping[str, Any]] = None,
        resume_completed: Iterable[str] = (),
        progress: Optional[Dict[str, Any]] = None,
    ) -> TaskResult:
        if env is None:
            env = ExecutionEnv(
                session=SessionScope.root(session or DEFAULT_SESSION),
                runtime=runtime,
                state_store=InMemoryStateStore(),
                checkpoint_store=JsonCheckpointStore(),
            )
        else:
            if session is not None:
                env = replace(env, session=SessionScope.root(session))
            if runtime is not None:
                env = replace(env, runtime=runtime)
        executor = env.runtime or LocalRuntime()
        env = replace(env, runtime=executor)

        provider = SimpleNamespace(capabilities=self.provided_capabilities.to_tuple())
        negotiate(
            adapter=provider,
            runtime=executor,
            required=self.required_capabilities.to_tuple(),
            strict=True,
        )

        if isinstance(value, abc.Mapping):
            inputs = dict(value)
        else:
            if len(self.input_names) != 1:
                raise ContractError(
                    f"plan {self.name!r} expects named inputs: {', '.join(self.input_names)}",
                    stage="plan",
                )
            inputs = {self.input_names[0]: value}

        if progress is None:
            progress = {"completed": [], "outputs": {}, "deadline": env.deadline}
        else:
            progress.setdefault("completed", [])
            progress.setdefault("outputs", {})
            progress["deadline"] = env.deadline
        completed = tuple(resume_completed)
        if not progress["completed"]:
            progress["completed"] = list(completed)
        if resume_outputs:
            for key, item in resume_outputs.items():
                progress["outputs"].setdefault(key, item)

        wrapped = _ResumeRuntime(executor, progress["outputs"], completed, progress)
        ctx = env.to_ctx()
        ctx["task"] = {
            "name": self.name,
            "digest": self.digest,
            "contract": self.contract.to_dict(),
            "progress": progress,
        }
        outputs = self.graph.run(inputs, ctx=ctx, runtime=wrapped)
        return TaskResult(
            name=self.name,
            ok=_is_success(outputs.get(self.exit)),
            value=outputs.get(self.exit),
            outputs=dict(progress["outputs"]),
            completed=list(progress["completed"]),
            session=env.session.key(),
            digest=self.digest,
            attempt=env.attempt,
            metadata={"entry": self.entry, "exit": self.exit, "env": env.to_dict()},
        )


class Task:
    """A compilable, resumable behavior with lifecycle policy and state."""

    def __init__(
        self,
        name: str,
        contract: Contract,
        plan: Behavior,
        *,
        policy: Optional[ExecutionPolicy] = None,
        state: Optional[StateStore] = None,
    ) -> None:
        self.name = name
        self.contract = contract
        self.plan = plan
        self.policy = policy or ExecutionPolicy()
        self.state = state if state is not None else InMemoryStateStore()

    @property
    def required_capabilities(self) -> Tuple[str, ...]:
        return _union(self.contract.capabilities, self.plan.required_capabilities)

    @property
    def provided_capabilities(self) -> Tuple[str, ...]:
        return self.plan.provided_capabilities

    @property
    def capabilities(self) -> Tuple[str, ...]:
        """Legacy alias for required capabilities."""

        return self.required_capabilities

    def compile(self) -> CompiledPlan:
        graph = Graph(f"task:{self.name}")
        try:
            fragment = self.plan.compile(graph, input_source="value")
            input_names = tuple(
                sorted({src for src, _ in graph.edges if src not in graph.nodes})
            )
            graph.validate({name: None for name in input_names})
            description = graph.describe(include_specs=True, include_digest=True)
        except GraphValidationError as exc:
            raise PlanValidationError(
                f"cannot compile task {self.name!r}: {exc}", stage="compile"
            ) from exc

        # The digest identifies the executable contract/plan, not the retry or
        # replay policy; changing replay mode must not invalidate a checkpoint.
        payload = {
            "contract": self.contract.to_dict(),
            "graph": description["digest"],
        }
        encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()[:16]
        return CompiledPlan(
            graph=graph,
            entry=fragment.entry,
            exit=fragment.exit,
            contract=self.contract,
            required_capabilities=CapabilitySet(self.required_capabilities),
            provided_capabilities=CapabilitySet(self.provided_capabilities),
            digest=digest,
            input_names=input_names,
            name=self.name,
        )

    def run(
        self,
        value: Any,
        *,
        session: Any = None,
        runtime: Any = None,
        checkpoint: Any = None,
        checkpoint_store: Optional[CheckpointStore] = None,
        env: Optional[ExecutionEnv] = None,
        resume: Optional[bool] = None,
    ) -> TaskResult:
        compiled = self.compile()
        store = checkpoint_store or (
            env.checkpoint_store if env is not None else None
        ) or JsonCheckpointStore()

        if env is None:
            env = ExecutionEnv(
                session=SessionScope.root(session or DEFAULT_SESSION),
                runtime=runtime,
                state_store=self.state,
                checkpoint_store=store,
            )
        else:
            if session is not None:
                env = replace(env, session=SessionScope.root(session))
            if runtime is not None:
                env = replace(env, runtime=runtime)
            if env.state_store is None:
                env = replace(env, state_store=self.state)
            if env.checkpoint_store is None:
                env = replace(env, checkpoint_store=store)

        should_resume = self.policy.replay == "from_checkpoint" if resume is None else resume
        resume_data: Optional[Dict[str, Any]] = None
        if checkpoint is not None and should_resume:
            loaded = store.load(checkpoint)
            if loaded.get("plan_digest") != compiled.digest:
                raise PlanValidationError(
                    f"checkpoint plan digest mismatch for task {self.name!r}",
                    stage="resume",
                    details={"expected": compiled.digest, "found": loaded.get("plan_digest")},
                )
            if env.state_store is not None:
                env.state_store.load_state_dict(loaded.get("state", {}))
            if isinstance(loaded.get("effects"), Mapping):
                env.effects.load_state_dict(loaded["effects"])
            resume_data = loaded
            self._validate_resume_safety(resume_data)

        deadline_value = (
            self.policy.deadline
            if self.policy.deadline is not None
            else self.contract.qos.deadline
        )
        deadline = time.monotonic() + deadline_value if deadline_value is not None else env.deadline
        resume_outputs = resume_data.get("outputs", {}) if resume_data else {}
        resume_completed = resume_data.get("completed", ()) if resume_data else ()
        progress: Dict[str, Any] = {}

        last_error: Optional[BaseException] = None
        for attempt in range(1, self.policy.retry.max_attempts + 1):
            attempt_env = env.with_attempt(attempt, deadline=deadline)
            try:
                result = compiled.run(
                    value,
                    env=attempt_env,
                    resume_outputs=resume_outputs,
                    resume_completed=resume_completed,
                    progress=progress,
                )
                self._write_checkpoint(checkpoint, store, compiled, env, result, None)
                return result
            except Exception as exc:
                last_error = exc
                partial = TaskResult(
                    name=self.name,
                    ok=False,
                    value=None,
                    outputs=dict(progress.get("outputs", {})),
                    completed=list(progress.get("completed", [])),
                    session=env.session.key(),
                    digest=compiled.digest,
                    attempt=attempt,
                    metadata={"error": _error_dict(exc)},
                )
                self._write_checkpoint(checkpoint, store, compiled, env, partial, _error_dict(exc))
                if not self.policy.retry.should_retry(exc) or attempt >= self.policy.retry.max_attempts:
                    raise
                resume_outputs = partial.outputs
                resume_completed = partial.completed
                if self.policy.retry.backoff:
                    time.sleep(self.policy.retry.backoff)

        raise RuntimeError(f"task {self.name!r} exhausted retries") from last_error

    def _validate_resume_safety(self, data: Mapping[str, Any]) -> None:
        if not data.get("completed") or not self.contract.effects:
            return
        if self.contract.qos.idempotency != "none":
            return
        unsafe = [
            effect.name
            for effect in self.contract.effects
            if effect.mode != "observe"
            and not effect.idempotency_key
            and not effect.compensation
        ]
        if unsafe:
            raise PlanValidationError(
                "cannot resume task with unguarded side effects: " + ", ".join(unsafe),
                stage="resume",
                details={"effects": unsafe},
            )

    def _write_checkpoint(
        self,
        checkpoint: Any,
        store: CheckpointStore,
        compiled: CompiledPlan,
        env: ExecutionEnv,
        result: TaskResult,
        error: Optional[Dict[str, Any]],
    ) -> None:
        if checkpoint is None:
            return
        payload = {
            "format": "nexus-task-v1",
            "format_version": "1",
            "plan_digest": compiled.digest,
            "task": self.name,
            "session": env.session.key(),
            "attempt": result.attempt,
            "cursor": len(result.completed),
            "completed": list(result.completed),
            "outputs": dict(result.outputs),
            "state": env.state_store.state_dict() if env.state_store is not None else {},
            "effects": env.effects.to_dict(),
            "error": error,
        }
        save_checkpoint_path(checkpoint, payload, store)

    def as_instruction(self) -> Instruction:
        return promote_task(self, strict=True)

    def __repr__(self) -> str:
        return f"Task(name={self.name!r}, digest={self.compile().digest!r})"


def save_checkpoint_path(path: Any, payload: Mapping[str, Any], store: CheckpointStore) -> Any:
    """Write through an injected store while keeping save_checkpoint's envelope."""

    data = dict(payload)
    data.setdefault("checkpoint_version", "nexus-checkpoint-v1")
    return store.save(path, data)


# ---------------------------------------------------------------------------
# v0.8.1 P1: Goal-level scheduling
# ---------------------------------------------------------------------------


class GoalSuccess:
    """Success criteria over the task results of a :class:`Goal`.

    ``all`` requires every task to succeed, ``any`` requires at least one,
    ``quorum`` requires ``threshold`` successes and ``custom`` delegates to a
    user predicate. RACE is deliberately not offered: the thread-pool runtime
    cannot cancel an already-running node, so a "first wins" policy would be
    misleading.
    """

    ALL = "all"
    ANY = "any"
    QUORUM = "quorum"
    CUSTOM = "custom"

    def __init__(
        self,
        policy: str = ALL,
        *,
        threshold: int = 1,
        predicate: Any = None,
    ) -> None:
        if policy not in (self.ALL, self.ANY, self.QUORUM, self.CUSTOM):
            raise PlanValidationError(
                f"unknown goal success policy: {policy!r}", stage="compile"
            )
        if policy == self.QUORUM and int(threshold) < 1:
            raise ValueError("quorum threshold must be at least 1")
        if policy == self.CUSTOM and not callable(predicate):
            raise TypeError("custom goal success requires a callable predicate")
        self.policy = policy
        self.threshold = int(threshold)
        self.predicate = predicate

    @classmethod
    def all(cls) -> "GoalSuccess":
        return cls(cls.ALL)

    @classmethod
    def any(cls) -> "GoalSuccess":
        return cls(cls.ANY)

    @classmethod
    def quorum(cls, threshold: int) -> "GoalSuccess":
        return cls(cls.QUORUM, threshold=threshold)

    @classmethod
    def when(cls, predicate: Any) -> "GoalSuccess":
        return cls(cls.CUSTOM, predicate=predicate)

    def evaluate(self, results: Sequence[Any]) -> bool:
        if not results:
            return False
        ok = [bool(getattr(item, "ok", _is_success(item))) for item in results]
        if self.policy == self.ALL:
            return all(ok)
        if self.policy == self.ANY:
            return any(ok)
        if self.policy == self.QUORUM:
            return sum(ok) >= self.threshold
        return bool(self.predicate(results))

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"policy": self.policy}
        if self.policy == self.QUORUM:
            data["threshold"] = self.threshold
        return data


@dataclass
class GoalResult:
    """Observable outcome of one goal execution."""

    name: str
    ok: bool
    value: Any
    results: Dict[str, TaskResult]
    completed: List[str]
    session: str
    digest: str
    attempt: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_task_result(cls, result: TaskResult) -> "GoalResult":
        payload = result.value if isinstance(result.value, abc.Mapping) else {}
        results = {
            name: _as_task_result(item, name)
            for name, item in dict(payload.get("results", {})).items()
        }
        return cls(
            name=result.name,
            ok=bool(payload.get("ok", result.ok)),
            value=payload.get("value"),
            results=results,
            completed=list(result.completed),
            session=result.session,
            digest=result.digest,
            attempt=result.attempt,
            metadata=dict(result.metadata),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "value": _json_safe(self.value),
            "results": {name: item.to_dict() for name, item in self.results.items()},
            "completed": list(self.completed),
            "session": self.session,
            "digest": self.digest,
            "attempt": self.attempt,
            "metadata": _json_safe(self.metadata),
        }


def _task_value(data: Any = None) -> Any:
    """Unwrap a TaskResult to its business value for task-to-task edges."""

    return data.value if isinstance(data, TaskResult) else data


def _as_task_result(value: Any, name: str) -> TaskResult:
    """Rehydrate a TaskResult from a checkpointed mapping."""

    if isinstance(value, TaskResult):
        return value
    if isinstance(value, abc.Mapping):
        return TaskResult(
            name=str(value.get("name", name)),
            ok=bool(value.get("ok", False)),
            value=value.get("value"),
            outputs=dict(value.get("outputs", {})),
            completed=list(value.get("completed", ())),
            session=str(value.get("session", "")),
            digest=str(value.get("digest", "")),
            attempt=int(value.get("attempt", 1)),
            metadata=dict(value.get("metadata", {})),
        )
    return TaskResult(
        name=name,
        ok=_is_success(value),
        value=value,
        outputs={},
        completed=[],
        session="",
        digest="",
        attempt=1,
    )


class _TaskNode(Node):
    """Run one Task as a node of a Goal graph."""

    def __init__(self, task: Task) -> None:
        super().__init__(task.name)
        self.task = task
        self.compiled = task.compile()

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> TaskResult:
        env = ExecutionEnv.from_ctx(ctx).child(self.task.name)
        if "value" in inputs:
            value = inputs["value"]
        elif len(inputs) == 1:
            value = next(iter(inputs.values()))
        else:
            value = dict(inputs)
        try:
            return self.task.run(value, env=env, resume=False)
        except Exception as exc:
            # A failed task is a result, not a graph error: ANY/QUORUM goals
            # must still be able to succeed from their remaining tasks.
            return TaskResult(
                name=self.task.name,
                ok=False,
                value=None,
                outputs={},
                completed=[],
                session=env.session.key(),
                digest=self.compiled.digest,
                attempt=env.attempt,
                metadata={"error": _error_dict(exc)},
            )

    def spec(self) -> NodeSpec:
        return NodeSpec(
            name=self.name,
            kind="nexus.plan.TaskNode",
            config={"task": self.task.name, "contract": self.task.contract.identity},
        )


class _GoalJoinNode(Node):
    """Evaluate goal success from the task results feeding this node."""

    def __init__(self, name: str, success: GoalSuccess, task_names: Sequence[str]) -> None:
        super().__init__(name)
        self.success = success
        self.task_names = tuple(task_names)

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        results: Dict[str, TaskResult] = {}
        for name in self.task_names:
            if name in inputs:
                results[name] = _as_task_result(inputs[name], name)
        ok = self.success.evaluate(list(results.values()))
        winners = [name for name, item in results.items() if item.ok]
        values = [results[name].value for name in winners]
        return {
            "ok": ok,
            "value": values,
            "winner": winners[0] if winners else None,
            "results": results,
        }

    def spec(self) -> NodeSpec:
        return NodeSpec(
            name=self.name,
            kind="nexus.plan.GoalJoinNode",
            config={"success": self.success.to_dict(), "tasks": list(self.task_names)},
        )


class Goal:
    """Coordinate multiple Tasks with a task-level DAG and success policy.

    A Goal is another semantic role, not a second scheduler: it compiles to a
    single ``Graph`` whose nodes are Tasks and whose exit evaluates the success
    criteria. Child tasks receive a nested session scope so their state and
    checkpoints stay isolated.
    """

    def __init__(
        self,
        name: str,
        contract: Contract,
        tasks: Sequence[Task],
        *,
        edges: Sequence[Bind] = (),
        success: Optional[GoalSuccess] = None,
        policy: Optional[ExecutionPolicy] = None,
        state: Optional[StateStore] = None,
    ) -> None:
        if not tasks:
            raise PlanValidationError(f"goal {name!r} has no tasks", stage="compile")
        self.name = name
        self.contract = contract
        self.tasks = tuple(tasks)
        self.edges = _tuple(edges)
        self.success = success or GoalSuccess.all()
        self.policy = policy or ExecutionPolicy()
        self.state = state if state is not None else InMemoryStateStore()
        self._validate()

    @classmethod
    def sequence(
        cls,
        name: str,
        contract: Contract,
        tasks: Sequence[Task],
        *,
        success: Optional[GoalSuccess] = None,
        policy: Optional[ExecutionPolicy] = None,
        state: Optional[StateStore] = None,
    ) -> "Goal":
        edges = tuple(
            Bind(tasks[index].name, tasks[index + 1].name, key="value")
            for index in range(len(tasks) - 1)
        )
        return cls(
            name,
            contract,
            tasks,
            edges=edges,
            success=success,
            policy=policy,
            state=state,
        )

    @classmethod
    def parallel(
        cls,
        name: str,
        contract: Contract,
        tasks: Sequence[Task],
        *,
        success: Optional[GoalSuccess] = None,
        policy: Optional[ExecutionPolicy] = None,
        state: Optional[StateStore] = None,
    ) -> "Goal":
        return cls(
            name,
            contract,
            tasks,
            success=success or GoalSuccess.all(),
            policy=policy,
            state=state,
        )

    def _validate(self) -> None:
        names = [task.name for task in self.tasks]
        if len(set(names)) != len(names):
            raise PlanValidationError(
                f"duplicate task names in goal {self.name!r}", stage="compile"
            )
        known = set(names)
        for edge in self.edges:
            if edge.source not in known and edge.source not in ("value", "input"):
                raise PlanValidationError(
                    f"goal edge source {edge.source!r} is not a task of {self.name!r}",
                    stage="compile",
                )
            if edge.target not in known:
                raise PlanValidationError(
                    f"goal edge target {edge.target!r} is not a task of {self.name!r}",
                    stage="compile",
                )

    @property
    def required_capabilities(self) -> Tuple[str, ...]:
        required = list(self.contract.capabilities)
        for task in self.tasks:
            required.extend(task.required_capabilities)
        return _union(required)

    @property
    def provided_capabilities(self) -> Tuple[str, ...]:
        provided: List[str] = []
        for task in self.tasks:
            provided.extend(task.provided_capabilities)
        return _union(provided)

    @property
    def capabilities(self) -> Tuple[str, ...]:
        """Legacy alias for required capabilities."""

        return self.required_capabilities

    def compile(self) -> CompiledPlan:
        graph = Graph(f"goal:{self.name}")
        try:
            task_nodes: Dict[str, str] = {}
            for task in self.tasks:
                node = _TaskNode(task)
                graph.add_node(node)
                task_nodes[task.name] = node.name

            incoming: Dict[str, int] = {name: 0 for name in task_nodes}
            for index, edge in enumerate(self.edges):
                target = task_nodes[edge.target]
                if edge.source in ("value", "input"):
                    source = "value"
                else:
                    source = task_nodes[edge.source]
                    # A task node emits a TaskResult; downstream tasks need the
                    # business value, while the join node still sees the full
                    # result. Project explicitly on task-to-task edges.
                    projector = f"{self.name}:project-{index}"
                    graph.add_node(FunctionNode(_task_value, name=projector))
                    graph.connect(source, projector, key="data")
                    source = projector
                    incoming[edge.target] += 1
                graph.connect(source, target, key=edge.key)

            join_name = f"{self.name}:join"
            graph.add_node(_GoalJoinNode(join_name, self.success, task_nodes.keys()))
            for task in self.tasks:
                graph.connect(task_nodes[task.name], join_name, key=task.name)
            for task in self.tasks:
                if incoming[task.name] == 0:
                    graph.connect("value", task_nodes[task.name], key="value")

            input_names = tuple(
                sorted({src for src, _ in graph.edges if src not in graph.nodes})
            )
            graph.validate({name: None for name in input_names})
            description = graph.describe(include_specs=True, include_digest=True)
        except GraphValidationError as exc:
            raise PlanValidationError(
                f"cannot compile goal {self.name!r}: {exc}", stage="compile"
            ) from exc

        payload = {
            "contract": self.contract.to_dict(),
            "success": self.success.to_dict(),
            "tasks": [task.compile().digest for task in self.tasks],
            "graph": description["digest"],
        }
        encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()[:16]
        first = task_nodes[self.tasks[0].name]
        return CompiledPlan(
            graph=graph,
            entry=first,
            exit=join_name,
            contract=self.contract,
            required_capabilities=CapabilitySet(self.required_capabilities),
            provided_capabilities=CapabilitySet(self.provided_capabilities),
            digest=digest,
            input_names=input_names,
            name=self.name,
        )

    def run(
        self,
        value: Any,
        *,
        session: Any = None,
        runtime: Any = None,
        checkpoint: Any = None,
        checkpoint_store: Optional[CheckpointStore] = None,
        env: Optional[ExecutionEnv] = None,
        resume: Optional[bool] = None,
    ) -> GoalResult:
        compiled = self.compile()
        store = checkpoint_store or (
            env.checkpoint_store if env is not None else None
        ) or JsonCheckpointStore()

        root_session = session or (env.session.key() if env is not None else DEFAULT_SESSION)
        scope = SessionScope.root(root_session).child(self.name)
        if env is None:
            env = ExecutionEnv(
                session=scope,
                runtime=runtime,
                state_store=self.state,
                checkpoint_store=store,
            )
        else:
            env = replace(env, session=scope)
            if runtime is not None:
                env = replace(env, runtime=runtime)
            if env.state_store is None:
                env = replace(env, state_store=self.state)
            if env.checkpoint_store is None:
                env = replace(env, checkpoint_store=store)

        should_resume = self.policy.replay == "from_checkpoint" if resume is None else resume
        resume_data: Optional[Dict[str, Any]] = None
        if checkpoint is not None and should_resume:
            loaded = store.load(checkpoint)
            if loaded.get("plan_digest") != compiled.digest:
                raise PlanValidationError(
                    f"checkpoint plan digest mismatch for goal {self.name!r}",
                    stage="resume",
                    details={"expected": compiled.digest, "found": loaded.get("plan_digest")},
                )
            if env.state_store is not None:
                env.state_store.load_state_dict(loaded.get("state", {}))
            if isinstance(loaded.get("effects"), Mapping):
                env.effects.load_state_dict(loaded["effects"])
            resume_data = loaded

        deadline_value = (
            self.policy.deadline
            if self.policy.deadline is not None
            else self.contract.qos.deadline
        )
        deadline = time.monotonic() + deadline_value if deadline_value is not None else env.deadline
        resume_outputs = resume_data.get("outputs", {}) if resume_data else {}
        resume_completed = resume_data.get("completed", ()) if resume_data else ()
        progress: Dict[str, Any] = {}

        last_error: Optional[BaseException] = None
        for attempt in range(1, self.policy.retry.max_attempts + 1):
            attempt_env = env.with_attempt(attempt, deadline=deadline)
            attempt_env = replace(
                attempt_env,
                session=attempt_env.session.child(f"attempt-{attempt}"),
            )
            try:
                task_result = compiled.run(
                    value,
                    env=attempt_env,
                    resume_outputs=resume_outputs,
                    resume_completed=resume_completed,
                    progress=progress,
                )
                result = GoalResult.from_task_result(task_result)
                self._write_checkpoint(checkpoint, store, compiled, env, result, None)
                return result
            except Exception as exc:
                last_error = exc
                partial = TaskResult(
                    name=self.name,
                    ok=False,
                    value=None,
                    outputs=dict(progress.get("outputs", {})),
                    completed=list(progress.get("completed", [])),
                    session=env.session.key(),
                    digest=compiled.digest,
                    attempt=attempt,
                    metadata={"error": _error_dict(exc)},
                )
                goal_error = GoalResult.from_task_result(partial)
                self._write_checkpoint(
                    checkpoint, store, compiled, env, goal_error, _error_dict(exc)
                )
                if not self.policy.retry.should_retry(exc) or attempt >= self.policy.retry.max_attempts:
                    raise
                resume_outputs = partial.outputs
                resume_completed = partial.completed
                if self.policy.retry.backoff:
                    time.sleep(self.policy.retry.backoff)

        raise RuntimeError(f"goal {self.name!r} exhausted retries") from last_error

    def _write_checkpoint(
        self,
        checkpoint: Any,
        store: CheckpointStore,
        compiled: CompiledPlan,
        env: ExecutionEnv,
        result: GoalResult,
        error: Optional[Dict[str, Any]],
    ) -> None:
        if checkpoint is None:
            return
        payload = {
            "format": "nexus-goal-v1",
            "format_version": "1",
            "plan_digest": compiled.digest,
            "goal": self.name,
            "session": env.session.key(),
            "attempt": result.attempt,
            "cursor": len(result.completed),
            "completed": list(result.completed),
            "outputs": {
                name: item.to_dict() for name, item in result.results.items()
            },
            "state": env.state_store.state_dict() if env.state_store is not None else {},
            "effects": env.effects.to_dict(),
            "error": error,
        }
        save_checkpoint_path(checkpoint, payload, store)

    def as_instruction(self) -> Instruction:
        return promote_goal(self, strict=True)

    def __repr__(self) -> str:
        return f"Goal(name={self.name!r}, tasks={len(self.tasks)}, digest={self.compile().digest!r})"


class _PromotedGoalInstruction:
    def __init__(self, goal: Goal, warnings: Tuple[str, ...]) -> None:
        self.goal = goal
        self.name = goal.name
        self.contract = goal.contract
        self.provided_capabilities = goal.provided_capabilities
        self.warnings = warnings

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return self.provided_capabilities

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        result = self.goal.run(
            value,
            session=env.session.key(),
            runtime=env.runtime,
            checkpoint_store=env.checkpoint_store,
            env=env,
            resume=False,
        )
        return result.value

    def spec(self) -> NodeSpec:
        return NodeSpec(
            name=self.name,
            kind="nexus.plan.PromotedGoalInstruction",
            config={"contract": self.contract.identity, "warnings": list(self.warnings)},
        )


def promote_goal(goal: Goal, *, strict: bool = True) -> Instruction:
    """Lift a goal to an Instruction when its whole boundary is closed."""

    if not isinstance(goal, Goal):
        raise TypeError("promote_goal expects a Goal")
    reasons: List[str] = []
    if not goal.contract.inputs:
        reasons.append("missing input schema")
    if not goal.contract.outputs:
        reasons.append("missing output schema")
    if not goal.contract.version:
        reasons.append("contract is not versioned")
    if not goal.contract.terminates:
        reasons.append("contract does not guarantee termination")
    if goal.state is None:
        reasons.append("goal has no session state store")
    for task in goal.tasks:
        if not task.contract.effects:
            continue
        unsafe = [
            effect.name
            for effect in task.contract.effects
            if effect.mode != "observe"
            and task.contract.qos.idempotency == "none"
            and not effect.idempotency_key
            and not effect.compensation
        ]
        if unsafe:
            reasons.append(
                f"task {task.name!r} has unprotected side effects: " + ", ".join(unsafe)
            )
    if strict and reasons:
        raise PlanValidationError(
            f"goal {goal.name!r} cannot be promoted: " + "; ".join(reasons),
            stage="promotion",
            details={"reasons": reasons},
        )
    return _PromotedGoalInstruction(goal, tuple(reasons))


class PlanCompiler:
    """Compile semantic plans to the existing Graph Runtime."""

    @staticmethod
    def compile(plan: Any) -> CompiledPlan:
        if isinstance(plan, CompiledPlan):
            return plan
        if isinstance(plan, Task):
            return plan.compile()
        if isinstance(plan, Goal):
            return plan.compile()
        if isinstance(plan, Behavior):
            return Task(
                name=plan.name,
                contract=plan.contract or Contract(plan.name),
                plan=plan,
            ).compile()
        if isinstance(plan, Action):
            behavior = Behavior.sequence(plan.name, (plan,), contract=plan.contract)
            return Task(name=plan.name, contract=plan.contract or Contract(plan.name), plan=behavior).compile()
        instruction = _coerce_instruction(plan)
        behavior = Behavior.sequence(instruction.name, (instruction,))
        return Task(name=instruction.name, contract=instruction.contract, plan=behavior).compile()


class _PromotedTaskInstruction:
    def __init__(self, task: Task, warnings: Tuple[str, ...]) -> None:
        self.task = task
        self.name = task.name
        self.contract = task.contract
        self.provided_capabilities = task.provided_capabilities
        self.warnings = warnings

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return self.provided_capabilities

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        result = self.task.run(
            value,
            session=env.session.key(),
            runtime=env.runtime,
            checkpoint_store=env.checkpoint_store,
            env=env,
            resume=False,
        )
        return result.value

    def spec(self) -> NodeSpec:
        return NodeSpec(
            name=self.name,
            kind="nexus.plan.PromotedTaskInstruction",
            config={"contract": self.contract.identity, "warnings": list(self.warnings)},
        )


def promote_task(task: Task, *, strict: bool = True) -> Instruction:
    """Lift a task to an Instruction only when its boundary is closed."""

    if not isinstance(task, Task):
        raise TypeError("promote_task expects a Task")
    reasons: List[str] = []
    if not task.contract.inputs:
        reasons.append("missing input schema")
    if not task.contract.outputs:
        reasons.append("missing output schema")
    if not task.contract.version:
        reasons.append("contract is not versioned")
    if not task.contract.terminates:
        reasons.append("contract does not guarantee termination")
    if task.state is None:
        reasons.append("task has no session state store")
    if task.contract.effects:
        unsafe = [
            effect.name
            for effect in task.contract.effects
            if effect.mode != "observe"
            and task.contract.qos.idempotency == "none"
            and not effect.idempotency_key
            and not effect.compensation
        ]
        if unsafe:
            reasons.append("unprotected side effects: " + ", ".join(unsafe))
    if strict and reasons:
        raise PlanValidationError(
            f"task {task.name!r} cannot be promoted: " + "; ".join(reasons),
            stage="promotion",
            details={"reasons": reasons},
        )
    return _PromotedTaskInstruction(task, tuple(reasons))


def node_as_instruction(node: Union[Node, Any], *, contract: Optional[Contract] = None) -> Instruction:
    return NodeInstruction(node, contract=contract)


def model_as_instruction(
    model: Any,
    *,
    method: str = "infer",
    contract: Optional[Contract] = None,
    name: Optional[str] = None,
    **kwargs: Any,
) -> Instruction:
    """Adapt a VLA-style model with ``infer(observation)``."""

    fn = getattr(model, method)
    if not callable(fn):
        raise TypeError(f"model has no callable {method!r}")

    def call(value: Any) -> Any:
        return fn(value, **kwargs)

    declared = tuple(getattr(model, "capabilities", ()) or ())
    return FunctionInstruction(
        call,
        contract=contract,
        name=name or getattr(model, "name", method),
        capabilities=declared,
    )


def wam_as_instruction(
    model: Any,
    *,
    program: Optional[str] = None,
    contract: Optional[Contract] = None,
    name: Optional[str] = None,
    **kwargs: Any,
) -> Instruction:
    """Adapt a WAM-style model, forwarding the hierarchical session key."""

    if not callable(getattr(model, "predict", None)):
        raise TypeError("wam_as_instruction expects a model with predict()")

    def call(value: Any, *, env: ExecutionEnv) -> Any:
        options = dict(kwargs)
        options["session"] = env.session.key()
        if program is not None:
            options["program"] = program
        return model.predict(value, **options)

    declared = tuple(getattr(model, "capabilities", ()) or ())
    return FunctionInstruction(
        call,
        contract=contract,
        name=name or getattr(model, "name", "wam"),
        capabilities=declared,
        pass_env=True,
    )


__all__ = [
    "Action",
    "Behavior",
    "Bind",
    "CompiledFragment",
    "CompiledPlan",
    "Contract",
    "Edge",
    "ExecutionEnv",
    "ExecutionPolicy",
    "FunctionInstruction",
    "Goal",
    "GoalResult",
    "GoalSuccess",
    "Instruction",
    "InstructionNode",
    "JoinPolicy",
    "NodeInstruction",
    "PlanCompiler",
    "RetryPolicy",
    "SessionScope",
    "Task",
    "TaskResult",
    "model_as_instruction",
    "node_as_instruction",
    "promote_goal",
    "promote_task",
    "wam_as_instruction",
]
