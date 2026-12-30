from __future__ import annotations
import collections.abc as abc
import copy
import hashlib
import json
import re
import time
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, Union
from .capabilities import CapabilitySet, negotiate
from .checkpoint import CheckpointStore, JsonCheckpointStore
from .contracts import Contract
from .core.errors import ContractError, DeadlineExceeded, GraphValidationError, PlanValidationError, RetryableError
from .core.graph import Graph
from .core.node import FunctionNode, Node, NodeSpec
from .observability import EffectLedger, ExecutionEnv, SessionScope
from .runtime.local import LocalRuntime
from .state import DEFAULT_SESSION, InMemoryStateStore, StateStore

def _tuple(values: Optional[Iterable[Any]]) -> Tuple[Any, ...]:
    return () if values is None else tuple(values)

def _union(*groups: Iterable[str]) -> Tuple[str, ...]:
    values = set()
    for group in groups:
        values.update((str(item) for item in group))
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
    to_dict = getattr(exc, 'to_dict', None)
    if callable(to_dict):
        return dict(to_dict())
    return {'type': type(exc).__name__, 'message': str(exc)}

def _normalize_node_name(name: str) -> str:
    return re.sub('^(.+)-(\\d+):\\d+-(.+)$', '\\1:\\2-\\3', name)

def _graph_digest(description: Mapping[str, Any]) -> str:
    specs: Dict[str, Any] = {}
    for name, spec in dict(description.get('specs', {})).items():
        item = dict(spec)
        item['name'] = _normalize_node_name(str(item.get('name', name)))
        specs[_normalize_node_name(name)] = item
    payload = {'name': description.get('name'), 'nodes': sorted((_normalize_node_name(str(name)) for name in description.get('nodes', ()))), 'edges': sorted({(_normalize_node_name(str(edge['from'])), _normalize_node_name(str(edge['to'])), str(edge['key'])) for edge in description.get('edges', ())}), 'specs': specs}
    encoded = json.dumps(payload, sort_keys=True, default=str).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()[:16]

def _is_success(value: Any) -> bool:
    if isinstance(value, abc.Mapping) and 'ok' in value:
        return bool(value['ok'])
    return value is not None

def _resumable(value: Any) -> bool:
    """Only successful values may be replayed from a checkpoint."""
    if isinstance(value, Result):
        return value.ok
    if isinstance(value, abc.Mapping) and 'ok' in value:
        return bool(value['ok'])
    return True

def _unwrap(value: Any) -> Any:
    return value.value if isinstance(value, Result) else value

def _field(data: Any, name: str) -> Any:
    if isinstance(data, abc.Mapping):
        if name not in data:
            raise ContractError('binding field %r is missing' % name, stage='plan', details={'field': name})
        return data[name]
    if hasattr(data, name):
        return getattr(data, name)
    raise ContractError('binding field %r is unavailable' % name, stage='plan', details={'field': name})

def _node_value(inputs: Mapping[str, Any]) -> Any:
    """Recover the argument for a node from its named graph inputs.

    A lone ``value`` key is the canonical root input. Any other lone key is a
    named contract input and must stay a mapping so explicit ``Bind`` edges can
    route non-``value`` fields.
    """
    if 'value' in inputs:
        return inputs['value']
    if len(inputs) == 1:
        key, item = next(iter(inputs.items()))
        return {key: item}
    return dict(inputs)

class Instr(Protocol):
    name: str
    contract: Contract

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        ...

class FunctionInstr:

    def __init__(self, fn: Any, *, contract: Optional[Contract]=None, name: Optional[str]=None, capabilities: Iterable[str]=(), pass_env: bool=False) -> None:
        if not callable(fn):
            raise TypeError('FunctionInstr expects a callable')
        self.fn = fn
        self.pass_env = bool(pass_env)
        self.name = name or getattr(fn, '__name__', None) or 'instr'
        self.contract = contract or Contract(self.name)
        self.provided_capabilities = _tuple(capabilities)
        if not self.contract.capabilities:
            self.contract = replace(self.contract, capabilities=self.provided_capabilities)

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return self.provided_capabilities

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        checked = self.contract.validate_input(value)
        names = tuple((item.name for item in self.contract.inputs))
        scalar = names == ('value',) and (not isinstance(value, abc.Mapping) or set(value) == {'value'})
        argument = checked['value'] if scalar else checked
        result = self.fn(argument, env=env) if self.pass_env else self.fn(argument)
        return self.contract.validate_output(result)

    def spec(self) -> NodeSpec:
        return NodeSpec(name=self.name, kind='nexus.plan.FunctionInstr', module=getattr(self.fn, '__module__', None), qualname=getattr(self.fn, '__qualname__', None), config={'contract': self.contract.identity, 'pass_env': self.pass_env})

class NodeInstr:

    def __init__(self, node: Union[Node, Any], *, contract: Optional[Contract]=None, name: Optional[str]=None, capabilities: Optional[Iterable[str]]=None) -> None:
        if not isinstance(node, Node):
            if not callable(node):
                raise TypeError('NodeInstr expects a Node or callable')
            node = FunctionNode(node)
        self.node = node
        self.name = name or node.name
        self.contract = contract or Contract(self.name)
        declared = capabilities if capabilities is not None else getattr(node, 'capabilities', ())
        self.provided_capabilities = _tuple(declared)

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return self.provided_capabilities

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        inputs = dict(value) if isinstance(value, abc.Mapping) else {'value': value}
        result = self.node.step(self.contract.validate_input(inputs), env.to_ctx())
        return self.contract.validate_output(result)

    def spec(self) -> NodeSpec:
        return self.node.spec()

class InstructionNode(Node):

    def __init__(self, instruction: Instr, *, name: str) -> None:
        super().__init__(name)
        self.instruction = instruction

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        return self.instruction.invoke(_node_value(inputs), env=ExecutionEnv.from_ctx(ctx))

    def spec(self) -> NodeSpec:
        hook = getattr(self.instruction, 'spec', None)
        if callable(hook):
            return replace(hook(), name=self.name)
        return NodeSpec(name=self.name, kind='%s.%s' % (type(self.instruction).__module__, type(self.instruction).__name__), config={'contract': self.instruction.contract.identity})


class SafeInstructionNode(InstructionNode):
    """Instruction node that turns a raised error into a failed result.

    Parallel plans need this so the join policy (any/quorum/custom) can see
    the failure instead of the graph aborting before the join runs.
    """

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        try:
            return super().step(inputs, ctx)
        except Exception as exc:
            return {'ok': False, 'value': None, 'error': _error_dict(exc)}

    def spec(self) -> NodeSpec:
        return NodeSpec(name=self.name, kind='nexus.plan.SafeInstructionNode',
                        config={'contract': self.instruction.contract.identity})

def _coerce_instr(value: Any) -> Instr:
    if isinstance(value, Node):
        return NodeInstr(value)
    if hasattr(value, 'invoke') and hasattr(value, 'contract'):
        return value
    if callable(value):
        return FunctionInstr(value)
    raise PlanValidationError('cannot use %s as an instruction' % type(value).__name__)

class ProjectNode(Node):

    def __init__(self, name: str, source_field: Optional[str], unwrap: bool=False) -> None:
        super().__init__(name)
        self.source_field = source_field
        self.unwrap = unwrap

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        if 'data' in inputs:
            data = inputs['data']
        elif len(inputs) == 1:
            data = next(iter(inputs.values()))
        else:
            data = dict(inputs)
        if self.unwrap:
            data = _unwrap(data)
        return _field(data, self.source_field) if self.source_field else data

    def spec(self) -> NodeSpec:
        return NodeSpec(name=self.name, kind='nexus.plan.ProjectNode', config={'field': self.source_field, 'unwrap': self.unwrap})

@dataclass(frozen=True)
class Bind:
    source: str
    target: str
    key: str = 'value'
    source_field: Optional[str] = None

class Success:
    ALL = 'all'
    ANY = 'any'
    QUORUM = 'quorum'
    CUSTOM = 'custom'

    def __init__(self, policy: str=ALL, *, threshold: int=1, predicate: Any=None) -> None:
        if policy not in (self.ALL, self.ANY, self.QUORUM, self.CUSTOM):
            raise PlanValidationError('unknown success policy: %r' % policy, stage='compile')
        if policy == self.QUORUM and int(threshold) < 1:
            raise ValueError('quorum threshold must be at least 1')
        if policy == self.CUSTOM and (not callable(predicate)):
            raise TypeError('custom success requires a callable predicate')
        self.policy = policy
        self.threshold = int(threshold)
        self.predicate = predicate

    @classmethod
    def all(cls) -> 'Success':
        return cls(cls.ALL)

    @classmethod
    def any(cls) -> 'Success':
        return cls(cls.ANY)

    @classmethod
    def quorum(cls, threshold: int) -> 'Success':
        return cls(cls.QUORUM, threshold=threshold)

    @classmethod
    def when(cls, predicate: Any) -> 'Success':
        return cls(cls.CUSTOM, predicate=predicate)

    def evaluate(self, results: Sequence[Any]) -> bool:
        if not results:
            return False
        ok = [bool(getattr(item, 'ok', _is_success(item))) for item in results]
        if self.policy == self.ALL:
            return all(ok)
        if self.policy == self.ANY:
            return any(ok)
        if self.policy == self.QUORUM:
            return sum(ok) >= self.threshold
        return bool(self.predicate(results))

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {'policy': self.policy}
        if self.policy == self.QUORUM:
            data['threshold'] = self.threshold
        return data

@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 1
    backoff: float = 0.0
    retry_all: bool = False

    def __post_init__(self) -> None:
        if int(self.max_attempts) < 1:
            raise ValueError('max_attempts must be at least 1')
        if self.backoff < 0:
            raise ValueError('backoff cannot be negative')

    def should_retry(self, exc: BaseException) -> bool:
        if self.max_attempts <= 1:
            return False
        if self.retry_all:
            return True
        return isinstance(exc, RetryableError) or bool(getattr(exc, 'retryable', False))

@dataclass(frozen=True)
class Config:
    max_attempts: int = 1
    backoff: float = 0.0
    retry_all: bool = False
    deadline: Optional[float] = None
    checkpoint_every: int = 1
    replay: str = 'none'
    retry: Optional[RetryPolicy] = None

    def __post_init__(self) -> None:
        if self.retry is not None:
            object.__setattr__(self, 'max_attempts', self.retry.max_attempts)
            object.__setattr__(self, 'backoff', self.retry.backoff)
            object.__setattr__(self, 'retry_all', self.retry.retry_all)
            object.__setattr__(self, 'retry', None)
        if int(self.max_attempts) < 1:
            raise ValueError('max_attempts must be at least 1')
        if self.backoff < 0:
            raise ValueError('backoff cannot be negative')
        if self.deadline is not None and self.deadline < 0:
            raise ValueError('deadline cannot be negative')
        if int(self.checkpoint_every) < 1:
            raise ValueError('checkpoint_every must be at least 1')
        if self.replay not in ('none', 'from_checkpoint', 'from_start'):
            raise ValueError('replay must be none, from_checkpoint or from_start')

    def should_retry(self, exc: BaseException) -> bool:
        if self.max_attempts <= 1:
            return False
        if self.retry_all:
            return True
        return isinstance(exc, RetryableError) or bool(getattr(exc, 'retryable', False))

    def to_dict(self) -> Dict[str, Any]:
        return {'max_attempts': self.max_attempts, 'backoff': self.backoff, 'retry_all': self.retry_all, 'deadline': self.deadline, 'checkpoint_every': self.checkpoint_every, 'replay': self.replay}

@dataclass
class Result:
    name: str
    ok: bool
    value: Any
    outputs: Dict[str, Any] = field(default_factory=dict)
    completed: List[str] = field(default_factory=list)
    session: str = ''
    digest: str = ''
    attempt: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)
    results: Dict[str, 'Result'] = field(default_factory=dict)

    @classmethod
    def from_result(cls, result: 'Result') -> 'Result':
        payload = result.value if isinstance(result.value, abc.Mapping) else {}
        is_join = 'ok' in payload and 'results' in payload and ('value' in payload)
        nested = payload.get('results', result.results)
        return cls(name=result.name, ok=bool(payload.get('ok', result.ok)), value=payload['value'] if is_join else result.value, outputs=dict(result.outputs), completed=list(result.completed), session=result.session, digest=result.digest, attempt=result.attempt, metadata=dict(result.metadata), results={name: cls.from_result(item) for name, item in dict(nested or {}).items()})

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {'name': self.name, 'ok': self.ok, 'value': _json_safe(self.value), 'outputs': _json_safe(self.outputs), 'completed': list(self.completed), 'session': self.session, 'digest': self.digest, 'attempt': self.attempt, 'metadata': _json_safe(self.metadata)}
        if self.results:
            data['results'] = {name: item.to_dict() for name, item in self.results.items()}
        return data

    @staticmethod
    def from_mapping(value: Any, name: str) -> 'Result':
        if isinstance(value, Result):
            return value
        if isinstance(value, abc.Mapping):
            return Result(name=str(value.get('name', name)), ok=bool(value.get('ok', False)), value=value.get('value'), outputs=dict(value.get('outputs', {})), completed=list(value.get('completed', ())), session=str(value.get('session', '')), digest=str(value.get('digest', '')), attempt=int(value.get('attempt', 1)), metadata=dict(value.get('metadata', {})))
        return Result(name=name, ok=_is_success(value), value=value)

class _ResumeRuntime:

    def __init__(self, runtime: Any, outputs: Mapping[str, Any], completed: Iterable[str], progress: Dict[str, Any]) -> None:
        self.runtime = runtime
        self.outputs = dict(outputs)
        self.completed = set(completed)
        self.progress = progress
        self.capabilities = getattr(runtime, 'capabilities', None)

    def _execute(self, name: str, thunk: Any) -> Any:
        if name in self.completed and name in self.outputs:
            cached = self.outputs[name]
            # Older checkpoints could mark a failed node completed; never replay
            # a cached failure on resume.
            if _resumable(cached):
                return copy.deepcopy(cached)
        deadline = self.progress.get('deadline')
        if deadline is not None and time.monotonic() > deadline:
            raise DeadlineExceeded('deadline exceeded at node %r' % name, node=name, stage='job')
        value = thunk()
        if _resumable(value) and name not in self.progress['completed']:
            self.progress['completed'].append(name)
        self.progress['outputs'][name] = value
        return value

    def execute(self, node: Node, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Any:
        return self._execute(node.name, lambda: self.runtime.execute(node, inputs, ctx))

    def execute_graph(self, graph: Graph, inputs: Mapping[str, Any], ctx: Optional[Dict[str, Any]], execute_node: Any) -> Dict[str, Any]:
        external = getattr(self.runtime, 'execute_graph', None)
        shared = {} if ctx is None else ctx
        if callable(external):
            return external(graph, inputs, shared, lambda name, node_inputs, context: self._execute(name, lambda: graph._execute_node(self.runtime, name, node_inputs, context)))
        outputs = dict(inputs)
        for name in graph.order():
            node_inputs = graph.node_inputs(name, outputs)
            outputs[name] = self._execute(name, lambda name=name, ni=node_inputs: graph._execute_node(self.runtime, name, ni, shared))
        return {name: outputs[name] for name in graph.order()}

class JoinNode(Node):

    def __init__(self, name: str, *, style: str, success: Any, keys: Sequence[str]) -> None:
        super().__init__(name)
        self.style = style
        self.success = success
        self.keys = tuple(keys)

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        if self.style == 'job':
            results = {key: Result.from_mapping(inputs[key], key) for key in self.keys if key in inputs}
            ok = self.success.evaluate(list(results.values()))
            winners = [name for name, item in results.items() if item.ok]
            return {'ok': ok, 'value': [results[name].value for name in winners], 'winner': winners[0] if winners else None, 'results': results}
        values = [inputs[key] for key in self.keys if key in inputs]
        policy = getattr(self.success, 'policy', self.success)
        if policy == Success.ANY:
            for value in values:
                if _is_success(value):
                    return {'result': value, 'ok': True, 'results': values}
            return {'result': values[-1] if values else None, 'ok': False, 'results': values}
        if isinstance(self.success, Success):
            ok = self.success.evaluate(values)
        else:
            ok = all(_is_success(value) for value in values)
        return {'results': values, 'ok': ok}

    def spec(self) -> NodeSpec:
        success = self.success.to_dict() if hasattr(self.success, 'to_dict') else self.success
        return NodeSpec(name=self.name, kind='nexus.plan.JoinNode', config={'style': self.style, 'success': success, 'keys': list(self.keys)})

class JobNode(Node):

    def __init__(self, job: 'Job') -> None:
        super().__init__(job.name)
        self.job = job
        self.digest = job.compile().digest

    def step(self, inputs: Dict[str, Any], ctx: Dict[str, Any]) -> Result:
        env = ExecutionEnv.from_ctx(ctx).child(self.job.name)
        value = _node_value(inputs)
        try:
            return self.job.run(value, env=env, resume=False)
        except Exception as exc:
            return Result(name=self.job.name, ok=False, value=None, session=env.session.key(), digest=self.digest, attempt=env.attempt, metadata={'error': _error_dict(exc)})

    def spec(self) -> NodeSpec:
        return NodeSpec(name=self.name, kind='nexus.plan.JobNode', config={'job': self.job.name, 'contract': self.job.contract.identity})

@dataclass(frozen=True)
class CompiledFragment:
    entry: str
    exit: str
    required: Tuple[str, ...] = ()
    provided: Tuple[str, ...] = ()

@dataclass(frozen=True)
class Plan:
    name: str
    steps: Tuple[Any, ...] = ()
    edges: Tuple[Bind, ...] = ()
    join: Any = None
    contract: Optional[Contract] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'steps', _tuple(self.steps))
        object.__setattr__(self, 'edges', _tuple(self.edges))

    @classmethod
    def sequence(cls, name: str, steps: Iterable[Any], *, contract: Optional[Contract]=None) -> 'Plan':
        items = tuple(steps)
        edges = tuple((Bind(_step_name(items[i], 'step-%d' % i), _step_name(items[i + 1], 'step-%d' % (i + 1))) for i in range(len(items) - 1)))
        return cls(name, items, edges=edges, join=None, contract=contract)

    @classmethod
    def parallel(cls, name: str, steps: Iterable[Any], *, join: Any=None, contract: Optional[Contract]=None) -> 'Plan':
        return cls(name, tuple(steps), edges=(), join=join if join is not None else Success.all(), contract=contract)

    @property
    def required_capabilities(self) -> Tuple[str, ...]:
        required = list(self.contract.capabilities) if self.contract else []
        for step in self.steps:
            required.extend(_step_capabilities(step, provided=False))
        return _union(required)

    @property
    def provided_capabilities(self) -> Tuple[str, ...]:
        provided: List[str] = []
        for step in self.steps:
            provided.extend(_step_capabilities(step, provided=True))
        return _union(provided)

    def compile(self, graph: Graph, prefix: str='', *, input_source: Optional[str]='value', wrap_bare: bool=True) -> CompiledFragment:
        names = [_step_name(step, 'step-%d' % i) for i, step in enumerate(self.steps)]
        if len(set(names)) != len(names):
            raise PlanValidationError('duplicate step name in plan %r' % self.name, stage='compile')
        by_name = dict(zip(names, self.steps))
        incoming = {name: 0 for name in names}
        for edge in self.edges:
            if edge.target not in by_name:
                raise PlanValidationError('edge target %r is not a step of %r' % (edge.target, self.name), stage='compile')
            if edge.source not in ('value', 'input') and edge.source not in by_name:
                raise PlanValidationError('edge source %r is not a step of %r' % (edge.source, self.name), stage='compile')
            incoming[edge.target] += 1
        fragments: Dict[str, CompiledFragment] = {}
        for index, (name, step) in enumerate(zip(names, self.steps)):
            if isinstance(step, Plan):
                nested_input = input_source if incoming[name] == 0 else None
                fragments[name] = step.compile(graph, '', input_source=nested_input, wrap_bare=False)
            else:
                instr = _coerce_instr(step)
                if wrap_bare:
                    node_name = '%s%s-%d:0-%s' % (prefix, self.name, index, instr.name)
                else:
                    node_name = '%s%s:%d-%s' % (prefix, self.name, index, instr.name)
                node_type = SafeInstructionNode if self.join is not None else InstructionNode
                graph.add_node(node_type(instr, name=node_name))
                fragments[name] = CompiledFragment(node_name, node_name)
        if not fragments:
            node_name = '%s%s:passthrough' % (prefix, self.name)
            graph.add_node(FunctionNode(lambda value: value, name=node_name))
            if input_source is not None:
                graph.connect(input_source, node_name, key='value')
            return CompiledFragment(node_name, node_name)
        for name in names:
            if incoming[name] == 0 and input_source is not None and (not isinstance(by_name[name], Plan)):
                graph.connect(input_source, fragments[name].entry, key='value')
        projector_index = 0
        for edge in self.edges:
            source = 'value' if edge.source in ('value', 'input') else fragments[edge.source].exit
            if edge.source_field is not None:
                projector = '%s%s:bind-%d' % (prefix, self.name, projector_index)
                projector_index += 1
                graph.add_node(ProjectNode(projector, edge.source_field))
                graph.connect(source, projector, key='data')
                source = projector
            graph.connect(source, fragments[edge.target].entry, key=edge.key)
        if self.join is None:
            first, last = (fragments[names[0]], fragments[names[-1]])
            return CompiledFragment(first.entry, last.exit)
        join_name = '%s%s:join' % (prefix, self.name)
        keys = ['result_%d' % i for i in range(len(names))]
        graph.add_node(JoinNode(join_name, style='plan', success=self.join, keys=keys))
        for name, key in zip(names, keys):
            graph.connect(fragments[name].exit, join_name, key=key)
        return CompiledFragment(fragments[names[0]].entry, join_name)

def _step_name(step: Any, default: str) -> str:
    return getattr(step, 'name', None) or default

def _as_plan(value: Any) -> Plan:
    if isinstance(value, Plan):
        return value
    instr = _coerce_instr(value)
    return Plan(instr.name, (instr,), contract=instr.contract)

def _step_capabilities(value: Any, *, provided: bool) -> Tuple[str, ...]:
    if isinstance(value, Plan):
        return value.provided_capabilities if provided else value.required_capabilities
    instr = _coerce_instr(value)
    if provided:
        declared = getattr(instr, 'provided_capabilities', ())
        if declared:
            return _union(declared)
        return _union(instr.contract.capabilities)
    return _union(instr.contract.capabilities)

@dataclass(frozen=True)
class Compiled:
    graph: Graph
    entry: str
    exit: str
    contract: Contract
    required_capabilities: CapabilitySet
    provided_capabilities: CapabilitySet
    digest: str
    input_names: Tuple[str, ...]
    name: str = 'plan'

    @property
    def capabilities(self) -> CapabilitySet:
        return self.required_capabilities

    def describe(self) -> Dict[str, Any]:
        description = self.graph.describe(include_specs=True, include_digest=False)
        description.update({'plan': self.name, 'entry': self.entry, 'exit': self.exit, 'digest': self.digest, 'inputs': list(self.input_names), 'required_capabilities': list(self.required_capabilities.to_tuple()), 'provided_capabilities': list(self.provided_capabilities.to_tuple())})
        return description

    def run(self, value: Any, *, env: Optional[ExecutionEnv]=None, resume_outputs: Optional[Mapping[str, Any]]=None, resume_completed: Iterable[str]=(), progress: Optional[Dict[str, Any]]=None) -> Result:
        if env is None:
            env = ExecutionEnv(session=SessionScope.root(DEFAULT_SESSION), runtime=LocalRuntime(), state_store=InMemoryStateStore(), checkpoint_store=JsonCheckpointStore())
        executor = env.runtime or LocalRuntime()
        env = replace(env, runtime=executor)
        provider = SimpleNamespace(capabilities=self.provided_capabilities.to_tuple())
        negotiate(adapter=provider, runtime=executor, required=self.required_capabilities.to_tuple(), strict=True)
        if isinstance(value, abc.Mapping):
            inputs = dict(value)
            # A job with one named contract input still routes the root through
            # the graph's canonical ``value`` input. Wrap a bare mapping so a
            # child job bound with ``key='x'`` receives ``{'x': ...}`` intact.
            if self.input_names == ('value',) and 'value' not in inputs:
                inputs = {'value': inputs}
        else:
            if len(self.input_names) != 1:
                raise ContractError('plan %r expects named inputs: %s' % (self.name, ', '.join(self.input_names)), stage='plan')
            inputs = {self.input_names[0]: value}
        progress = {} if progress is None else progress
        progress.setdefault('completed', list(resume_completed))
        progress.setdefault('outputs', dict(resume_outputs or {}))
        progress['deadline'] = env.deadline
        wrapped = _ResumeRuntime(executor, progress['outputs'], resume_completed, progress)
        ctx = env.to_ctx()
        ctx['task'] = {'name': self.name, 'digest': self.digest, 'contract': self.contract.to_dict(), 'progress': progress}
        outputs = self.graph.run(inputs, ctx=ctx, runtime=wrapped)
        return Result(name=self.name, ok=_is_success(outputs.get(self.exit)), value=outputs.get(self.exit), outputs=dict(progress['outputs']), completed=list(progress['completed']), session=env.session.key(), digest=self.digest, attempt=env.attempt, metadata={'entry': self.entry, 'exit': self.exit, 'env': env.to_dict()})

class Job:

    def __init__(self, name: str, contract: Contract, plan: Any=None, *, config: Optional[Config]=None, policy: Optional[Config]=None, state: Optional[StateStore]=None, children: Iterable['Job']=(), edges: Iterable[Bind]=(), success: Optional[Success]=None) -> None:
        if isinstance(plan, Job):
            children = (plan,)
            plan = None
        elif isinstance(plan, (list, tuple)) and all((isinstance(item, Job) for item in plan)):
            children = tuple(plan)
            plan = None
        self.name = name
        self.contract = contract
        self.children = tuple(children)
        self.plan = plan if plan is not None else Plan.sequence(name, (), contract=contract)
        self.edges = _tuple(edges)
        self.success = success or (Success.all() if self.children else None)
        self.config = config or policy or Config()
        self.state = state if state is not None else InMemoryStateStore()
        if not self.children:
            _as_plan(self.plan)
        else:
            self._validate_children()

    @classmethod
    def sequence(cls, name: str, contract: Contract, tasks: Iterable['Job'], *, success: Optional[Success]=None, config: Optional[Config]=None, policy: Optional[Config]=None, state: Optional[StateStore]=None) -> 'Job':
        items = tuple(tasks)
        edges = tuple((Bind(items[i].name, items[i + 1].name) for i in range(len(items) - 1)))
        return cls(name, contract, children=items, edges=edges, success=success, config=config, policy=policy, state=state)

    @classmethod
    def parallel(cls, name: str, contract: Contract, tasks: Iterable['Job'], *, success: Optional[Success]=None, config: Optional[Config]=None, policy: Optional[Config]=None, state: Optional[StateStore]=None) -> 'Job':
        return cls(name, contract, children=tuple(tasks), success=success or Success.all(), config=config, policy=policy, state=state)

    def _validate_children(self) -> None:
        if not self.children:
            raise PlanValidationError('job %r has no children' % self.name, stage='compile')
        names = [child.name for child in self.children]
        if len(set(names)) != len(names):
            raise PlanValidationError('duplicate child names in job %r' % self.name, stage='compile')
        known = set(names)
        for edge in self.edges:
            if edge.source not in known and edge.source not in ('value', 'input'):
                raise PlanValidationError('edge source %r is not a child of %r' % (edge.source, self.name), stage='compile')
            if edge.target not in known:
                raise PlanValidationError('edge target %r is not a child of %r' % (edge.target, self.name), stage='compile')

    @property
    def required_capabilities(self) -> Tuple[str, ...]:
        required = list(self.contract.capabilities)
        if self.children:
            for child in self.children:
                required.extend(child.required_capabilities)
        else:
            required.extend(_as_plan(self.plan).required_capabilities)
        return _union(required)

    @property
    def provided_capabilities(self) -> Tuple[str, ...]:
        if self.children:
            return _union(*(child.provided_capabilities for child in self.children))
        return _as_plan(self.plan).provided_capabilities

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return self.required_capabilities

    @property
    def policy(self) -> Config:
        return self.config

    def compile(self) -> Compiled:
        graph = Graph('job:%s' % self.name)
        try:
            if self.children:
                fragment = self._compile_children(graph)
                extra = {'success': self.success.to_dict() if self.success else None, 'children': [child.compile().digest for child in self.children]}
            else:
                fragment = _as_plan(self.plan).compile(graph, input_source='value')
                extra = {}
            input_names = tuple(sorted({src for src, _ in graph.edges if src not in graph.nodes}))
            graph.validate({name: None for name in input_names})
            description = graph.describe(include_specs=True, include_digest=False)
        except GraphValidationError as exc:
            raise PlanValidationError('cannot compile job %r: %s' % (self.name, exc), stage='compile') from exc
        payload = {'contract': self.contract.to_dict(), 'graph': _graph_digest(description)}
        payload.update(extra)
        encoded = json.dumps(payload, sort_keys=True, default=str).encode('utf-8')
        digest = hashlib.sha256(encoded).hexdigest()[:16]
        return Compiled(graph=graph, entry=fragment.entry, exit=fragment.exit, contract=self.contract, required_capabilities=CapabilitySet(self.required_capabilities), provided_capabilities=CapabilitySet(self.provided_capabilities), digest=digest, input_names=input_names, name=self.name)

    def _compile_children(self, graph: Graph) -> CompiledFragment:
        nodes = {child.name: graph.add_node(JobNode(child)).name for child in self.children}
        incoming = {child.name: 0 for child in self.children}
        projector_index = 0
        for edge in self.edges:
            target = nodes[edge.target]
            incoming[edge.target] += 1
            if edge.source in ('value', 'input'):
                source = 'value'
            else:
                source = nodes[edge.source]
                projector = '%s:project-%d' % (self.name, projector_index)
                projector_index += 1
                graph.add_node(ProjectNode(projector, edge.source_field, unwrap=True))
                graph.connect(source, projector, key='data')
                source = projector
            graph.connect(source, target, key=edge.key)
        join_name = '%s:join' % self.name
        keys = [child.name for child in self.children]
        graph.add_node(JoinNode(join_name, style='job', success=self.success, keys=keys))
        for child in self.children:
            graph.connect(nodes[child.name], join_name, key=child.name)
        for child in self.children:
            if incoming[child.name] == 0:
                graph.connect('value', nodes[child.name], key='value')
        return CompiledFragment(nodes[self.children[0].name], join_name)

    def run(self, value: Any, *, session: Any=None, runtime: Any=None, checkpoint: Any=None, checkpoint_store: Optional[CheckpointStore]=None, env: Optional[ExecutionEnv]=None, resume: Optional[bool]=None) -> Result:
        compiled = self.compile()
        store = checkpoint_store or (env.checkpoint_store if env is not None else None) or JsonCheckpointStore()
        if env is None:
            scope = SessionScope.root(session or DEFAULT_SESSION)
            if self.children:
                scope = scope.child(self.name)
            env = ExecutionEnv(session=scope, runtime=runtime, state_store=self.state, checkpoint_store=store)
        else:
            if session is not None:
                scope = SessionScope.root(session)
                if self.children:
                    scope = scope.child(self.name)
                env = replace(env, session=scope)
            if runtime is not None:
                env = replace(env, runtime=runtime)
            if env.state_store is None:
                env = replace(env, state_store=self.state)
            if env.checkpoint_store is None:
                env = replace(env, checkpoint_store=store)
        should_resume = self.config.replay == 'from_checkpoint' if resume is None else resume
        resume_data: Optional[Mapping[str, Any]] = None
        if checkpoint is not None and should_resume:
            loaded = store.load(checkpoint)
            if loaded.get('plan_digest') != compiled.digest:
                raise PlanValidationError('checkpoint digest mismatch for job %r' % self.name, stage='resume', details={'expected': compiled.digest, 'found': loaded.get('plan_digest')})
            if env.state_store is not None:
                env.state_store.load_state_dict(loaded.get('state', {}))
            if isinstance(loaded.get('effects'), Mapping):
                env.effects.load_state_dict(loaded['effects'])
            resume_data = loaded
            self._validate_resume_safety(resume_data)
        deadline_value = self.config.deadline if self.config.deadline is not None else self.contract.qos.deadline
        deadline = time.monotonic() + deadline_value if deadline_value is not None else env.deadline
        resume_outputs = resume_data.get('outputs', {}) if resume_data else {}
        resume_completed = resume_data.get('completed', ()) if resume_data else ()
        progress: Dict[str, Any] = {}
        last_error: Optional[BaseException] = None
        for attempt in range(1, self.config.max_attempts + 1):
            attempt_env = env.with_attempt(attempt, deadline=deadline)
            if self.children:
                attempt_env = replace(attempt_env, session=attempt_env.session.child('attempt-%d' % attempt))
            try:
                raw = compiled.run(value, env=attempt_env, resume_outputs=resume_outputs, resume_completed=resume_completed, progress=progress)
                result = Result.from_result(raw) if self.children else raw
                self._write_checkpoint(checkpoint, store, compiled, env, result, None)
                return result
            except Exception as exc:
                last_error = exc
                partial = Result(name=self.name, ok=False, value=None, outputs=dict(progress.get('outputs', {})), completed=list(progress.get('completed', [])), session=env.session.key(), digest=compiled.digest, attempt=attempt, metadata={'error': _error_dict(exc)})
                self._write_checkpoint(checkpoint, store, compiled, env, partial, _error_dict(exc))
                if not self.config.should_retry(exc) or attempt >= self.config.max_attempts:
                    raise
                resume_outputs = partial.outputs
                resume_completed = partial.completed
                if self.config.backoff:
                    time.sleep(self.config.backoff)
        raise RuntimeError('job %r exhausted retries' % self.name) from last_error

    def _validate_resume_safety(self, data: Mapping[str, Any]) -> None:
        if not data.get('completed'):
            return
        contracts = [child.contract for child in self.children] if self.children else [self.contract]
        for contract in contracts:
            if not contract.effects or contract.qos.idempotency != 'none':
                continue
            unsafe = [effect.name for effect in contract.effects if effect.mode != 'observe' and (not effect.idempotency_key) and (not effect.compensation)]
            if unsafe:
                raise PlanValidationError('cannot resume job with unguarded side effects: ' + ', '.join(unsafe), stage='resume', details={'effects': unsafe})

    def _write_checkpoint(self, checkpoint: Any, store: CheckpointStore, compiled: Compiled, env: ExecutionEnv, result: Result, error: Optional[Dict[str, Any]]) -> None:
        if checkpoint is None:
            return
        if self.children and result.results:
            outputs = {name: item.to_dict() for name, item in result.results.items()}
        else:
            # Keep live results type-faithful; only the persisted checkpoint is flattened.
            outputs = _json_safe(result.outputs)
        payload = {'format': 'nexus-goal-v1' if self.children else 'nexus-task-v1', 'format_version': '1', 'plan_digest': compiled.digest, 'job': self.name, 'session': env.session.key(), 'attempt': result.attempt, 'cursor': len(result.completed), 'completed': list(result.completed), 'outputs': outputs, 'state': env.state_store.state_dict() if env.state_store is not None else {}, 'effects': env.effects.to_dict(), 'error': error}
        payload['goal' if self.children else 'task'] = self.name
        store.save(checkpoint, payload)

    def as_instruction(self) -> Instr:
        return promote(self, strict=True)

    def __repr__(self) -> str:
        # ``repr`` must never raise: a half-built or invalid job is exactly
        # when a debugger/log line prints it. Compilation errors are surfaced
        # by ``compile()``/``run()`` instead.
        try:
            digest = self.compile().digest
        except Exception:
            digest = None
        return 'Job(name=%r, digest=%r)' % (self.name, digest)

class PromotedInstr:

    def __init__(self, target: Job, warnings: Tuple[str, ...]) -> None:
        self.target = target
        self.name = target.name
        self.contract = target.contract
        self.provided_capabilities = target.provided_capabilities
        self.warnings = warnings

    @property
    def capabilities(self) -> Tuple[str, ...]:
        return self.provided_capabilities

    def invoke(self, value: Any, *, env: ExecutionEnv) -> Any:
        return self.target.run(value, env=env, runtime=env.runtime, checkpoint_store=env.checkpoint_store, resume=False).value

    def spec(self) -> NodeSpec:
        return NodeSpec(name=self.name, kind='nexus.plan.PromotedInstr', config={'contract': self.contract.identity, 'warnings': list(self.warnings)})

def promote(target: Job, *, strict: bool=True) -> Instr:
    if not isinstance(target, Job):
        raise TypeError('promote expects a Job')
    reasons: List[str] = []
    if not target.contract.inputs:
        reasons.append('missing input schema')
    if not target.contract.outputs:
        reasons.append('missing output schema')
    if not target.contract.version:
        reasons.append('contract is not versioned')
    if not target.contract.terminates:
        reasons.append('contract does not guarantee termination')
    if target.state is None:
        reasons.append('job has no session state store')
    contracts = [child.contract for child in target.children] if target.children else [target.contract]
    for contract in contracts:
        if not contract.effects or contract.qos.idempotency != 'none':
            continue
        unsafe = [effect.name for effect in contract.effects if effect.mode != 'observe' and (not effect.idempotency_key) and (not effect.compensation)]
        if unsafe:
            reasons.append('unprotected side effects: ' + ', '.join(unsafe))
    if strict and reasons:
        raise PlanValidationError('job %r cannot be promoted: %s' % (target.name, '; '.join(reasons)), stage='promotion', details={'reasons': reasons})
    return PromotedInstr(target, tuple(reasons))

def compile_plan(obj: Any) -> Compiled:
    if isinstance(obj, Compiled):
        return obj
    if isinstance(obj, Job):
        return obj.compile()
    if isinstance(obj, Plan):
        return Job(obj.name, obj.contract or Contract(obj.name), plan=obj).compile()
    instr = _coerce_instr(obj)
    plan = Plan.sequence(instr.name, (instr,), contract=instr.contract)
    return Job(instr.name, instr.contract, plan=plan).compile()

class PlanCompiler:

    @staticmethod
    def compile(plan: Any) -> Compiled:
        return compile_plan(plan)

def node_as_instruction(node: Union[Node, Any], *, contract: Optional[Contract]=None) -> Instr:
    return NodeInstr(node, contract=contract)

def model_as_instruction(model: Any, *, method: str='infer', contract: Optional[Contract]=None, name: Optional[str]=None, **kwargs: Any) -> Instr:
    fn = getattr(model, method)
    if not callable(fn):
        raise TypeError('model has no callable %r' % method)

    def call(value: Any) -> Any:
        return fn(value, **kwargs)
    return FunctionInstr(call, contract=contract, name=name or getattr(model, 'name', method), capabilities=tuple(getattr(model, 'capabilities', ()) or ()))

def wam_as_instruction(model: Any, *, program: Optional[str]=None, contract: Optional[Contract]=None, name: Optional[str]=None, **kwargs: Any) -> Instr:
    if not callable(getattr(model, 'predict', None)):
        raise TypeError('wam_as_instruction expects a model with predict()')

    def call(value: Any, *, env: ExecutionEnv) -> Any:
        options = dict(kwargs)
        options['session'] = env.session.key()
        if program is not None:
            options['program'] = program
        return model.predict(value, **options)
    return FunctionInstr(call, contract=contract, name=name or getattr(model, 'name', 'wam'), capabilities=tuple(getattr(model, 'capabilities', ()) or ()), pass_env=True)
Instruction = Instr
FunctionInstruction = FunctionInstr
NodeInstruction = NodeInstr
Action = Plan
Behavior = Plan
Task = Job
Goal = Job
Edge = Bind
CompiledPlan = Compiled
TaskResult = Result
GoalResult = Result
GoalSuccess = Success
JoinPolicy = Success
ExecutionPolicy = Config
promote_task = promote
promote_goal = promote
__all__ = ['Action', 'Behavior', 'Bind', 'Compiled', 'CompiledFragment', 'CompiledPlan', 'Config', 'Contract', 'Edge', 'ExecutionEnv', 'ExecutionPolicy', 'FunctionInstr', 'FunctionInstruction', 'Goal', 'GoalResult', 'GoalSuccess', 'Instr', 'Instruction', 'InstructionNode', 'JoinNode', 'JoinPolicy', 'Job', 'NodeInstr', 'NodeInstruction', 'Plan', 'PlanCompiler', 'ProjectNode', 'PromotedInstr', 'Result', 'RetryPolicy', 'SessionScope', 'Success', 'Task', 'TaskResult', 'compile_plan', 'model_as_instruction', 'node_as_instruction', 'promote', 'promote_goal', 'promote_task', 'wam_as_instruction']
