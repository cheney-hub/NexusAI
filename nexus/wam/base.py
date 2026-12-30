"""Canonical, weight-free World-Action Model primitives."""
from __future__ import annotations

import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..capabilities import wam_slots
from ..registry import SlotRegistry
from ..state import DEFAULT_SESSION, InMemoryStateStore, SessionId, StateStore, normalize_session

_EXTRA: set = set()


class WAMProgram:
    JOINT = "joint"
    VIDEO_THEN_ACTION = "video_then_action"
    ACTION_THEN_VIDEO = "action_then_video"
    DECOUPLED = "decoupled"
    IDM = "idm"
    FDM = "fdm"
    FAST = "fast"
    ALL = (JOINT, VIDEO_THEN_ACTION, ACTION_THEN_VIDEO, DECOUPLED, IDM, FDM, FAST)

    @classmethod
    def register(cls, name: str) -> str:
        key = str(name)
        if not key:
            raise ValueError("WAM program name must not be empty")
        _EXTRA.add(key)
        setattr(cls, key.upper(), key)
        if key not in cls.ALL:
            cls.ALL += (key,)
        wam = globals().get("WAM")
        if wam is not None:
            wam.PROGRAM_DISPATCH[key] = "_external"
        return key

    @classmethod
    def is_valid(cls, program: str) -> bool:
        return program in cls.ALL or program in _EXTRA


_BUILTIN_PROGRAMS = frozenset(WAMProgram.ALL)

@dataclass
class WAMPrediction:
    actions: List[Any] = field(default_factory=list)
    future: Any = None
    latents: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_actions(self) -> bool:
        return bool(self.actions)

    @property
    def has_future(self) -> bool:
        return self.future is not None

    def to_dict(self) -> Dict[str, Any]:
        return {"actions": self.actions, "future": self.future,
                "latents": self.latents, "metadata": dict(self.metadata)}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def actions_as_list(value: Any) -> List[Any]:
    """A flat numeric vector is one action; a list of vectors is a chunk."""
    if value is None:
        return []
    if isinstance(value, WAMPrediction):
        return list(value.actions)
    if isinstance(value, Mapping):
        return actions_as_list(value.get("actions", value.get("action")))
    if isinstance(value, (str, bytes)):
        return [value]
    if not isinstance(value, Sequence):
        return [value]
    items = list(value)
    if not items:
        return []
    if all(_is_number(item) for item in items):
        return [items]
    result: List[Any] = []
    for item in items:
        found = actions_as_list(item)
        result.extend([found[0]] if len(found) == 1 and not _is_number(item) else found)
    return result


def _accepts(fn: Callable[..., Any], keyword: str) -> bool:
    """Whether ``fn`` can receive ``keyword`` as a keyword argument.

    A ``**kwargs`` wrapper alone is not enough: ``lambda obs, **kw`` has a
    differently named positional parameter and rejects ``observation=``.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if keyword in params:
        return params[keyword].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    has_var_keyword = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not has_var_keyword:
        return False
    # ``observation=`` is the one keyword that wrapper callers substitute for
    # a positional argument; a differently named positional parameter rejects
    # it. Other keywords can safely travel through ``**kwargs``.
    if keyword == "observation":
        return not any(
            p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                       inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for p in params.values())
    return True


def _filter_kwargs(fn: Callable[..., Any], kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    """Drop keywords the wrapped callable cannot accept (no ``**kwargs``)."""
    return {name: value for name, value in kwargs.items() if _accepts(fn, name)}


def prediction_from(value: Any) -> WAMPrediction:
    if isinstance(value, WAMPrediction):
        return value
    if isinstance(value, Mapping):
        known = {"action", "actions", "future", "video", "latents", "metadata"}
        meta = dict(value.get("metadata") or {})
        meta.update({k: v for k, v in value.items() if k not in known})
        return WAMPrediction(
            actions=actions_as_list(value.get("actions", value.get("action"))),
            future=value.get("future", value.get("video")),
            latents=value.get("latents"), metadata=meta,
        )
    return WAMPrediction(actions=actions_as_list(value))


class FuturePredictor:
    name = "future"

    def predict_future(self, observation: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.predict_future() is not implemented")


class ActionExpert:
    name = "action"

    def predict_actions(self, observation: Any, *, future: Any = None,
                        latents: Any = None, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.predict_actions() is not implemented")


class FunctionFuturePredictor(FuturePredictor):
    def __init__(self, fn: Callable[..., Any], name: str = "function-future") -> None:
        self.fn, self.name = fn, name

    def predict_future(self, observation: Any, **kwargs: Any) -> Any:
        call = _filter_kwargs(self.fn, kwargs)
        return (self.fn(observation=observation, **call) if _accepts(self.fn, "observation")
                else self.fn(observation, **call))


class FunctionActionExpert(ActionExpert):
    def __init__(self, fn: Callable[..., Any], name: str = "function-action") -> None:
        self.fn, self.name = fn, name

    def predict_actions(self, observation: Any, *, future: Any = None,
                        latents: Any = None, **kwargs: Any) -> Any:
        call = _filter_kwargs(self.fn, kwargs)
        if future is not None and _accepts(self.fn, "future"):
            call["future"] = future
        if latents is not None and _accepts(self.fn, "latents"):
            call["latents"] = latents
        return (self.fn(observation=observation, **call) if _accepts(self.fn, "observation")
                else self.fn(observation, **call))


class WorldActionModel:
    capabilities: Tuple[str, ...] = ()
    programs: Tuple[str, ...] = WAMProgram.ALL

    def predict(self, observation: Any, *, program: str = WAMProgram.JOINT,
                **kwargs: Any) -> WAMPrediction:
        raise NotImplementedError(f"{type(self).__name__}.predict() is not implemented")

    def infer(self, observation: Any, **kwargs: Any) -> Any:
        actions = self.predict(observation, **kwargs).actions
        return actions[0] if len(actions) == 1 else actions

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={getattr(self, 'name', type(self).__name__)!r})"


class FunctionWAM(WorldActionModel):
    name = "function-wam"

    def __init__(self, fn: Callable[..., Any], name: str = "function-wam", *,
                 capabilities: Tuple[str, ...] = (),
                 programs: Tuple[str, ...] = WAMProgram.ALL) -> None:
        self.fn, self.name = fn, name
        self.capabilities, self.programs = tuple(capabilities), tuple(programs)

    def predict(self, observation: Any, *, program: str = WAMProgram.JOINT,
                **kwargs: Any) -> WAMPrediction:
        result = (self.fn(observation, program=program, **kwargs)
                  if _accepts(self.fn, "program") else self.fn(observation, **kwargs))
        prediction = prediction_from(result)
        prediction.metadata.setdefault("program", program)
        return prediction


class WAM(WorldActionModel):
    """Compose future/action branches; ``PROGRAM_DISPATCH`` is the single table."""

    PROGRAM_DISPATCH: Dict[str, str] = {
        WAMProgram.JOINT: "_joint",
        WAMProgram.VIDEO_THEN_ACTION: "_joint",
        WAMProgram.ACTION_THEN_VIDEO: "_atv",
        WAMProgram.DECOUPLED: "_decoupled",
        WAMProgram.IDM: "_idm",
        WAMProgram.FDM: "_fdm",
        WAMProgram.FAST: "_fast",
    }

    def __init__(self, future: Optional[FuturePredictor] = None,
                 action: Optional[ActionExpert] = None, *, fast_mode: bool = False,
                 progressive_steps: Sequence[int] = (),
                 programs: Optional[Sequence[str]] = None,
                 store: Optional[StateStore] = None) -> None:
        if future is None and action is None:
            raise ValueError("WAM needs a future predictor or an action expert")
        self.future, self.action = future, action
        self.fast_mode = bool(fast_mode)
        self.progressive_steps = tuple(int(s) for s in progressive_steps)
        if any(s < 1 for s in self.progressive_steps):
            raise ValueError("progressive_steps must be positive")
        self.programs = tuple(programs) if programs is not None else WAMProgram.ALL
        declared = tuple(c for c, ok in (
            ("world-action-model", True), ("future-prediction", future is not None),
            ("action-expert", action is not None), ("latent-fast-mode", action is not None),
            ("progressive-denoising", bool(self.progressive_steps))) if ok)
        self.capabilities = declared + tuple(f"wam.{c}" for c in declared)
        self.store: StateStore = store or InMemoryStateStore()
        self._last_session: SessionId = DEFAULT_SESSION

    def reset(self, session: Optional[SessionId] = None) -> None:
        self.store.clear(session)

    def _session(self, session: Optional[SessionId]) -> SessionId:
        self._last_session = normalize_session(session)
        return self._last_session

    def _future(self, o: Any, kw: Dict[str, Any]) -> Tuple[Any, Any]:
        value: Any = None
        for steps in self.progressive_steps or (None,):
            call = dict(kw)
            if steps is not None and _accepts(self.future.predict_future, "denoise_steps"):
                call.setdefault("denoise_steps", steps)
            if value is not None and _accepts(self.future.predict_future, "previous"):
                call["previous"] = value
            value = self.future.predict_future(o, **call)
        return value, value.get("latents") if isinstance(value, Mapping) else None

    def _actions(self, o: Any, kw: Dict[str, Any], future: Any = None,
                 latents: Any = None) -> Any:
        method, call = self.action.predict_actions, dict(kw)
        if _accepts(method, "future"):
            call["future"] = future
        if _accepts(method, "latents"):
            call["latents"] = latents
        return method(o, **call)

    def _joint(self, o: Any, kw: Dict[str, Any], future: Any, latents: Any) -> Tuple[Any, Any, Any]:
        if self.future is not None:
            future, latents = self._future(o, kw)
        actions = self._actions(o, kw, future, latents) if self.action is not None else None
        return actions, future, latents

    def _external(self, o: Any, kw: Dict[str, Any], future: Any, latents: Any) -> Tuple[Any, Any, Any]:
        return self._joint(o, kw, future, latents)

    def _atv(self, o: Any, kw: Dict[str, Any], future: Any, latents: Any) -> Tuple[Any, Any, Any]:
        if self.action is None:
            raise ValueError("action_then_video program requires an action expert")
        actions = self._actions(o, kw)
        if self.future is not None:
            call = dict(kw)
            if _accepts(self.future.predict_future, "actions"):
                call["actions"] = actions
            future, latents = self._future(o, call)
        return actions, future, latents

    def _decoupled(self, o: Any, kw: Dict[str, Any], future: Any, latents: Any) -> Tuple[Any, Any, Any]:
        # A dedicated pool only pays off when both branches actually run; on
        # single-expert models it adds thread startup latency to every tick.
        if self.future is None:
            return self._actions(o, kw), future, latents
        if self.action is None:
            future, latents = self._future(o, kw)
            return None, future, latents
        actions: Any = None
        with ThreadPoolExecutor(max_workers=2) as pool:
            ft = pool.submit(self._future, o, dict(kw))
            at = pool.submit(self._actions, o, dict(kw))
            future, latents = ft.result()
            actions = at.result()
        return actions, future, latents

    def _idm(self, o: Any, kw: Dict[str, Any], future: Any, latents: Any) -> Tuple[Any, Any, Any]:
        if self.action is None:
            raise ValueError("idm program requires an action expert")
        return self._actions(o, kw, future, latents), future, latents

    def _fdm(self, o: Any, kw: Dict[str, Any], future: Any, latents: Any) -> Tuple[Any, Any, Any]:
        if self.future is None:
            raise ValueError("fdm program requires a future predictor")
        future, latents = self._future(o, kw)
        return None, future, latents

    def _fast(self, o: Any, kw: Dict[str, Any], future: Any, latents: Any) -> Tuple[Any, Any, Any]:
        if self.action is None:
            raise ValueError("fast program requires an action expert")
        if latents is None:
            latents = self.store.get(self._last_session, "latents")
        return self._actions(o, kw, None, latents), future, latents

    def predict(self, observation: Any, *, program: str = WAMProgram.JOINT,
                **kwargs: Any) -> WAMPrediction:
        session = self._session(kwargs.pop("session", None))
        if not WAMProgram.is_valid(program):
            raise ValueError(f"unknown WAM program {program!r}")
        if program not in self.programs:
            raise ValueError(f"WAM program {program!r} is not enabled for {type(self).__name__!r}")
        if self.fast_mode and program == WAMProgram.JOINT:
            program = WAMProgram.FAST
        handler = self.PROGRAM_DISPATCH.get(program)
        if handler is None:
            raise ValueError(f"unsupported WAM program {program!r}")
        future, latents = kwargs.pop("future", None), kwargs.pop("latents", None)
        meta: Dict[str, Any] = {"program": program, "fast_mode": program == WAMProgram.FAST,
                                "session": session}
        if self.progressive_steps:
            meta["progressive_steps"] = list(self.progressive_steps)
        if program not in _BUILTIN_PROGRAMS:
            meta["external_program"] = True
        if program == WAMProgram.FAST and latents is None and self.store.get(session, "latents") is None:
            meta["latent_fallback"] = True
        actions, future, latents = getattr(self, handler)(observation, kwargs, future, latents)
        if latents is not None:
            self.store.set(session, "latents", latents)
        return WAMPrediction(actions=actions_as_list(actions), future=future,
                             latents=latents, metadata=meta)


class Slot(WorldActionModel):
    name = "wam-slot"

    def __init__(self, name: str) -> None:
        self.name = name

    def predict(self, observation: Any, *, program: str = WAMProgram.JOINT,
                **kwargs: Any) -> WAMPrediction:
        raise NotImplementedError(
            f"WAM backend {self.name!r} is an adapter slot only; "
            "register a factory via WAMRegistry.register() to provide prediction")


Factory = Callable[..., WorldActionModel]
BUILTIN_SLOTS = wam_slots()


class WAMRegistry:
    """Thin facade over the shared generic ``SlotRegistry``."""

    def __init__(self, *, load_plugins: bool = False) -> None:
        self._registry: SlotRegistry[WorldActionModel] = SlotRegistry(
            slots=BUILTIN_SLOTS, slot_factory=Slot, label="WAM backend",
            entry_point_group="nexus.wam", expected_type=WorldActionModel,
            load_plugins=load_plugins)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._registry, name)

registry = WAMRegistry()
ComposedWAM, FunctionWAMModel, WAMAdapterSlot = WAM, FunctionWAM, Slot

__all__ = ("ActionExpert BUILTIN_SLOTS ComposedWAM Factory FunctionActionExpert "
           "FunctionFuturePredictor FunctionWAM FunctionWAMModel FuturePredictor Slot WAM "
           "WAMAdapterSlot WAMProgram WAMPrediction WAMRegistry WorldActionModel "
           "actions_as_list prediction_from registry").split()
