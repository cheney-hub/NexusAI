"""Composable World-Action Model interfaces.

This module turns the current WAM research themes into small, explicit
interfaces: future/latent prediction, action experts, and interaction programs
(``joint``, ``video_then_action``, ``action_then_video``, ``decoupled``,
``idm``, ``fdm`` and ``fast``). It deliberately contains **no model weights**:
real video diffusion backbones and action experts are supplied by registered
adapters or external services.
"""

from __future__ import annotations

import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..backends import wam_slots
from ..capabilities import CapabilityReport, negotiate
from ..plugins import register_all
from ..state import (
    DEFAULT_SESSION,
    InMemoryStateStore,
    SessionId,
    StateStore,
    StatefulMixin,
    normalize_session,
)

_EXTRA_PROGRAMS: set = set()


class WAMProgram:
    """Names of the supported world-action interaction programs."""

    JOINT = "joint"
    VIDEO_THEN_ACTION = "video_then_action"
    ACTION_THEN_VIDEO = "action_then_video"
    DECOUPLED = "decoupled"
    IDM = "idm"
    FDM = "fdm"
    FAST = "fast"

    ALL = (
        JOINT,
        VIDEO_THEN_ACTION,
        ACTION_THEN_VIDEO,
        DECOUPLED,
        IDM,
        FDM,
        FAST,
    )

    @classmethod
    def register(cls, name: str) -> str:
        """Register an external interaction program without replacing ``ALL``."""

        key = str(name)
        if not key:
            raise ValueError("WAM program name must not be empty")
        _EXTRA_PROGRAMS.add(key)
        setattr(cls, key.upper(), key)
        cls.ALL = tuple(list(cls.ALL) + [key]) if key not in cls.ALL else cls.ALL
        return key

    @classmethod
    def is_valid(cls, program: str) -> bool:
        return program in cls.ALL or program in _EXTRA_PROGRAMS


@dataclass
class WAMPrediction:
    """A structured WAM output: actions, imagined future and latent state."""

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
        return {
            "actions": self.actions,
            "future": self.future,
            "latents": self.latents,
            "metadata": dict(self.metadata),
        }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def actions_as_list(value: Any) -> List[Any]:
    """Normalise policy output into a list of action chunks.

    A flat numeric vector such as ``[0.1, 0.2]`` is one action; a list of
    vectors is a chunk. This matches the difference between OpenVLA's
    ``action`` and openpi's ``actions`` response fields.
    """

    if value is None:
        return []
    if isinstance(value, WAMPrediction):
        return list(value.actions)
    if isinstance(value, Mapping):
        return actions_as_list(value.get("actions", value.get("action")))
    if isinstance(value, (str, bytes)):
        return [value]
    if isinstance(value, Sequence):
        items = list(value)
        if not items:
            return []
        if all(_is_number(item) for item in items):
            return [items]
        actions: List[Any] = []
        for item in items:
            normalized = actions_as_list(item)
            if len(normalized) == 1 and not _is_number(item):
                actions.append(normalized[0])
            else:
                actions.extend(normalized)
        return actions
    return [value]


def _accepts(fn: Callable[..., Any], keyword: str) -> bool:
    """Best-effort keyword detection for user-supplied callables."""

    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return False
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return True
    return keyword in parameters


def prediction_from(value: Any) -> WAMPrediction:
    """Coerce a callable result into :class:`WAMPrediction`."""

    if isinstance(value, WAMPrediction):
        return value
    if isinstance(value, Mapping):
        known = {"action", "actions", "future", "video", "latents", "metadata"}
        metadata = dict(value.get("metadata") or {})
        metadata.update({key: item for key, item in value.items() if key not in known})
        return WAMPrediction(
            actions=actions_as_list(value.get("actions", value.get("action"))),
            future=value.get("future", value.get("video")),
            latents=value.get("latents"),
            metadata=metadata,
        )
    return WAMPrediction(actions=actions_as_list(value))


class FuturePredictor:
    """Interface for a WAM future/video or latent dynamics branch."""

    name = "future"

    def predict_future(self, observation: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.predict_future() is not implemented"
        )

    def predict_latents(self, observation: Any, **kwargs: Any) -> Any:
        """Return compact latent future tokens; ``None`` by default."""

        return None


class ActionExpert:
    """Interface for a WAM action branch conditioned on future/latents."""

    name = "action"

    def predict_actions(
        self,
        observation: Any,
        *,
        future: Any = None,
        latents: Any = None,
        **kwargs: Any,
    ) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__}.predict_actions() is not implemented"
        )

    def fast_actions(self, observation: Any, *, latents: Any = None, **kwargs: Any) -> Any:
        """Latent/fast inference path; falls back to ``predict_actions``."""

        return self.predict_actions(observation, latents=latents, **kwargs)


class FunctionFuturePredictor(FuturePredictor):
    """Adapt a callable into a future predictor."""

    def __init__(self, fn: Callable[..., Any], name: str = "function-future") -> None:
        self.fn = fn
        self.name = name

    def predict_future(self, observation: Any, **kwargs: Any) -> Any:
        if _accepts(self.fn, "observation"):
            return self.fn(observation=observation, **kwargs)
        return self.fn(observation, **kwargs)


class FunctionActionExpert(ActionExpert):
    """Adapt a callable into an action expert."""

    def __init__(self, fn: Callable[..., Any], name: str = "function-action") -> None:
        self.fn = fn
        self.name = name

    def predict_actions(
        self,
        observation: Any,
        *,
        future: Any = None,
        latents: Any = None,
        **kwargs: Any,
    ) -> Any:
        if _accepts(self.fn, "observation"):
            return self.fn(
                observation=observation, future=future, latents=latents, **kwargs
            )
        return self.fn(observation, future=future, latents=latents, **kwargs)


class WorldActionModel(StatefulMixin):
    """Base class for composable WAM adapters."""

    name = "model"
    capabilities: Tuple[str, ...] = ()
    programs: Tuple[str, ...] = WAMProgram.ALL

    def predict(
        self, observation: Any, *, program: str = WAMProgram.JOINT, **kwargs: Any
    ) -> WAMPrediction:
        raise NotImplementedError(
            f"{type(self).__name__}.predict() is not implemented"
        )

    def infer(self, observation: Any, **kwargs: Any) -> Any:
        """VLA-compatible convenience view of the predicted action chunk."""

        actions = self.predict(observation, **kwargs).actions
        if len(actions) == 1:
            return actions[0]
        return actions

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class FunctionWAMModel(WorldActionModel):
    """Adapt a plain callable into a WAM model."""

    def __init__(
        self,
        fn: Callable[..., Any],
        name: str = "function-wam",
        *,
        capabilities: Tuple[str, ...] = (),
        programs: Tuple[str, ...] = WAMProgram.ALL,
    ) -> None:
        self.fn = fn
        self.name = name
        self.capabilities = tuple(capabilities)
        self.programs = tuple(programs)

    def predict(
        self, observation: Any, *, program: str = WAMProgram.JOINT, **kwargs: Any
    ) -> WAMPrediction:
        if _accepts(self.fn, "program"):
            result = self.fn(observation, program=program, **kwargs)
        else:
            result = self.fn(observation, **kwargs)
        prediction = prediction_from(result)
        prediction.metadata.setdefault("program", program)
        return prediction


class ComposedWAM(WorldActionModel):
    """Compose optional future and action branches into one WAM adapter.

    ``progressive_steps`` implements coarse-to-refine future prediction, as in
    hierarchical WAM work: each entry is passed as ``denoise_steps`` and the
    previous output is forwarded when the predictor accepts ``previous``.
    The latents from the final pass are cached so ``program="fast"`` can skip
    future generation on later calls.
    """

    def __init__(
        self,
        future: Optional[FuturePredictor] = None,
        action: Optional[ActionExpert] = None,
        *,
        name: str = "composed-wam",
        fast_mode: bool = False,
        progressive_steps: Sequence[int] = (),
        programs: Optional[Sequence[str]] = None,
        store: Optional[StateStore] = None,
        latent_fallback: bool = True,
    ) -> None:
        if future is None and action is None:
            raise ValueError("ComposedWAM needs a future predictor or an action expert")
        self.future = future
        self.action = action
        self.fast_mode = bool(fast_mode)
        self.progressive_steps = tuple(int(step) for step in progressive_steps)
        if any(step < 1 for step in self.progressive_steps):
            raise ValueError("progressive_steps must be positive")
        self.programs = tuple(programs) if programs is not None else WAMProgram.ALL
        declared = [
            capability
            for capability, present in (
                ("world-action-model", True),
                ("future-prediction", future is not None),
                ("action-expert", action is not None),
                ("latent-fast-mode", action is not None),
                ("progressive-denoising", bool(self.progressive_steps)),
            )
            if present
        ]
        # Keep v0.6 strings and add namespaced aliases for negotiation.
        self.capabilities = tuple(declared + [f"wam.{name}" for name in declared])
        self.store: StateStore = store if store is not None else InMemoryStateStore()
        self.latent_fallback = bool(latent_fallback)
        self._last_session: SessionId = DEFAULT_SESSION

    def _session(self, session: Optional[SessionId]) -> SessionId:
        key = normalize_session(session)
        self._last_session = key
        return key

    def reset(self, session: Optional[SessionId] = None) -> None:
        """Clear cached latents for one session, or all sessions when omitted."""

        self.store.clear(session)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "format": "nexus-composed-wam-v1",
            "latents": self.store.state_dict(),
            "last_session": self._last_session,
            "programs": list(self.programs),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("format") != "nexus-composed-wam-v1":
            raise ValueError("unsupported ComposedWAM checkpoint")
        self.store.load_state_dict(state["latents"])
        self._last_session = normalize_session(state.get("last_session"))
        if "programs" in state:
            self.programs = tuple(state["programs"])

    def _predict_future(
        self, observation: Any, kwargs: Dict[str, Any]
    ) -> Tuple[Any, Any]:
        assert self.future is not None
        future_value: Any = None
        latents = kwargs.get("latents")
        for steps in self.progressive_steps or (None,):
            call = dict(kwargs)
            if steps is not None:
                call.setdefault("denoise_steps", steps)
            if future_value is not None and _accepts(self.future.predict_future, "previous"):
                call["previous"] = future_value
            future_value = self.future.predict_future(observation, **call)
        if latents is None:
            latents = self.future.predict_latents(observation, future=future_value)
        if latents is None and isinstance(future_value, Mapping):
            latents = future_value.get("latents")
        return future_value, latents

    def _predict_actions(
        self,
        observation: Any,
        kwargs: Dict[str, Any],
        *,
        future: Any = None,
        latents: Any = None,
        fast: bool = False,
    ) -> Any:
        assert self.action is not None
        if fast and hasattr(type(self.action), "fast_actions"):
            method = self.action.fast_actions
        else:
            method = self.action.predict_actions
        call = dict(kwargs)
        if future is not None or _accepts(method, "future"):
            call["future"] = future
        if latents is not None or _accepts(method, "latents"):
            call["latents"] = latents
        return method(observation, **call)

    def predict(
        self, observation: Any, *, program: str = WAMProgram.JOINT, **kwargs: Any
    ) -> WAMPrediction:
        session = self._session(kwargs.pop("session", None))
        if not WAMProgram.is_valid(program):
            raise ValueError(f"unknown WAM program {program!r}")
        if program not in self.programs:
            raise ValueError(f"WAM program {program!r} is not enabled for {self.name!r}")
        if self.fast_mode and program == WAMProgram.JOINT:
            program = WAMProgram.FAST

        future_value = kwargs.pop("future", None)
        latents = kwargs.pop("latents", None)
        actions_value: Any = None
        metadata: Dict[str, Any] = {
            "program": program,
            "fast_mode": program == WAMProgram.FAST,
            "session": session,
        }
        if self.progressive_steps:
            metadata["progressive_steps"] = list(self.progressive_steps)

        if program == WAMProgram.FAST:
            if self.action is None:
                raise ValueError("fast program requires an action expert")
            cached = self.store.get(session, "latents")
            if latents is None and cached is None and not self.latent_fallback:
                raise ValueError(f"no cached latents for session {session!r}")
            if latents is None and cached is None:
                metadata["latent_fallback"] = True
            latents = latents if latents is not None else cached
            actions_value = self._predict_actions(
                observation, kwargs, latents=latents, fast=True
            )
        elif program == WAMProgram.IDM:
            if self.action is None:
                raise ValueError("idm program requires an action expert")
            actions_value = self._predict_actions(
                observation, kwargs, future=future_value, latents=latents
            )
        elif program == WAMProgram.FDM:
            if self.future is None:
                raise ValueError("fdm program requires a future predictor")
            future_value, latents = self._predict_future(observation, kwargs)
        elif program == WAMProgram.ACTION_THEN_VIDEO:
            if self.action is None:
                raise ValueError("action_then_video program requires an action expert")
            actions_value = self._predict_actions(observation, kwargs)
            if self.future is not None:
                call = dict(kwargs)
                if _accepts(self.future.predict_future, "actions"):
                    call["actions"] = actions_value
                future_value, latents = self._predict_future(observation, call)
        elif program == WAMProgram.DECOUPLED:
            with ThreadPoolExecutor(max_workers=2) as pool:
                future_task = (
                    pool.submit(self._predict_future, observation, dict(kwargs))
                    if self.future is not None
                    else None
                )
                action_task = (
                    pool.submit(self._predict_actions, observation, dict(kwargs))
                    if self.action is not None
                    else None
                )
                if future_task is not None:
                    future_value, latents = future_task.result()
                if action_task is not None:
                    actions_value = action_task.result()
        else:  # joint and video_then_action: future conditions the action expert
            if self.future is not None:
                future_value, latents = self._predict_future(observation, kwargs)
            if self.action is not None:
                actions_value = self._predict_actions(
                    observation, kwargs, future=future_value, latents=latents
                )

        if latents is not None:
            self.store.set(session, "latents", latents)
        return WAMPrediction(
            actions=actions_as_list(actions_value),
            future=future_value,
            latents=latents,
            metadata=metadata,
        )


class WAMAdapterSlot(WorldActionModel):
    """Reserved WAM slot; replace it by registering a real factory."""

    def __init__(self, name: str) -> None:
        self.name = name

    def predict(
        self, observation: Any, *, program: str = WAMProgram.JOINT, **kwargs: Any
    ) -> WAMPrediction:
        raise NotImplementedError(
            f"WAM backend {self.name!r} is an adapter slot only; "
            "register a factory via WAMRegistry.register() to provide prediction"
        )


Factory = Callable[..., WorldActionModel]
BUILTIN_SLOTS = wam_slots()


class WAMRegistry:
    """Name -> factory registry for WAM adapters, with plugin discovery."""

    def __init__(self, *, load_plugins: bool = False) -> None:
        self._factories: Dict[str, Factory] = {}
        self._slots = set(BUILTIN_SLOTS)
        for name in BUILTIN_SLOTS:
            self._factories[name] = self._slot_factory(name)
        self.plugin_errors: List[str] = []
        self.last_negotiation: Optional[CapabilityReport] = None
        if load_plugins:
            self.discover_plugins()

    @staticmethod
    def _slot_factory(name: str) -> Factory:
        def factory(**kwargs: Any) -> WorldActionModel:
            return WAMAdapterSlot(name)

        return factory

    def register(self, name: str, factory: Optional[Factory] = None) -> Any:
        """Register ``factory`` under ``name``; usable as a decorator."""

        if not name or not isinstance(name, str):
            raise ValueError("WAM adapter name must be a non-empty string")

        def decorate(implementation: Factory) -> Factory:
            if not callable(implementation):
                raise TypeError("WAM factory must be callable")
            self._factories[name] = implementation
            self._slots.discard(name)
            return implementation

        return decorate(factory) if factory is not None else decorate

    def discover_plugins(self) -> Tuple[List[str], List[str]]:
        """Register entry points from the ``nexus.wam`` group."""

        registered, errors = register_all(self.register, "nexus.wam")
        self.plugin_errors.extend(errors)
        return registered, errors

    def load(
        self,
        name: str,
        *,
        require_capabilities: Iterable[str] = (),
        strict: bool = True,
        **kwargs: Any,
    ) -> WorldActionModel:
        if name not in self._factories:
            available = ", ".join(self.list())
            raise KeyError(f"unknown WAM backend {name!r}; available: {available}")
        model = self._factories[name](**kwargs)
        if not isinstance(model, WorldActionModel):
            raise TypeError(f"factory for {name!r} must return a WorldActionModel")
        self.last_negotiation = negotiate(
            adapter=model,
            backend_name=name,
            required=require_capabilities,
            strict=strict,
        )
        return model

    def list(self) -> List[str]:
        return sorted(self._factories)

    def is_slot(self, name: str) -> bool:
        return name in self._slots


registry = WAMRegistry()
