"""Name-based registry for autonomy policies and perception modules.

Third-party code (for example an alternative path planner developed later) can
register factories here without modifying the core package::

    from pi_drone.autonomy import plugins

    @plugins.register_policy("my_planner")
    def build(mission, config):
        return MyPlanner(mission)
"""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from pi_drone.autonomy.interfaces import AutonomyPolicy, PerceptionModule

PolicyFactory = Callable[..., AutonomyPolicy]
PerceptionFactory = Callable[..., PerceptionModule]
F = TypeVar("F", bound=Callable[..., Any])

_POLICIES: dict[str, PolicyFactory] = {}
_PERCEPTION: dict[str, PerceptionFactory] = {}


class PluginError(KeyError):
    pass


def register_policy(name: str, *, replace: bool = False) -> Callable[[F], F]:
    def decorator(factory: F) -> F:
        if name in _POLICIES and not replace:
            raise PluginError(f"policy {name!r} already registered")
        _POLICIES[name] = factory
        return factory

    return decorator


def register_perception(name: str, *, replace: bool = False) -> Callable[[F], F]:
    def decorator(factory: F) -> F:
        if name in _PERCEPTION and not replace:
            raise PluginError(f"perception {name!r} already registered")
        _PERCEPTION[name] = factory
        return factory

    return decorator


def create_policy(name: str, *args: Any, **kwargs: Any) -> AutonomyPolicy:
    try:
        factory = _POLICIES[name]
    except KeyError as exc:
        raise PluginError(f"unknown policy {name!r}; available: {sorted(_POLICIES)}") from exc
    policy = factory(*args, **kwargs)
    if not isinstance(policy, AutonomyPolicy):
        raise PluginError(f"factory for {name!r} did not return an AutonomyPolicy")
    return policy


def create_perception(name: str, *args: Any, **kwargs: Any) -> PerceptionModule:
    try:
        factory = _PERCEPTION[name]
    except KeyError as exc:
        raise PluginError(f"unknown perception {name!r}; available: {sorted(_PERCEPTION)}") from exc
    module = factory(*args, **kwargs)
    if not isinstance(module, PerceptionModule):
        raise PluginError(f"factory for {name!r} did not return a PerceptionModule")
    return module


def available_policies() -> list[str]:
    return sorted(_POLICIES)


def available_perception() -> list[str]:
    return sorted(_PERCEPTION)


def unregister(name: str) -> None:
    _POLICIES.pop(name, None)
    _PERCEPTION.pop(name, None)


def _register_builtins() -> None:
    from pi_drone.autonomy.executive import HoverPolicy, MissionExecutive
    from pi_drone.autonomy.perception import GeofencePerception, NullPerception, TerrainPerception

    _POLICIES.setdefault("executive", lambda mission, **kw: MissionExecutive(mission, **kw))
    _POLICIES.setdefault("hover", lambda mission=None, altitude=5.0, duration=10.0: HoverPolicy(altitude, duration))
    _PERCEPTION.setdefault("null", lambda **kw: NullPerception())
    _PERCEPTION.setdefault("terrain", lambda **kw: TerrainPerception(**kw))
    _PERCEPTION.setdefault("geofence", lambda **kw: GeofencePerception(**kw))


_register_builtins()
