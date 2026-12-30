"""@reward / @penalty decorators and the reward config built from them."""

import copy
import functools
import inspect
import math
from collections.abc import Callable
from types import ModuleType
from typing import Any, NamedTuple

_MARK = "_isaac_tasks_term"


class _Term(NamedTuple):
    kind: str
    weight: float
    func: Callable
    params: dict[str, Any]


def _decorator(kind: str, weight: float, params: dict[str, Any]) -> Callable[[Callable], Callable]:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise TypeError(f"@{kind}: weight must be a number, e.g. @{kind}(weight=1.0). Got: {weight!r}")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(
            f"@{kind}(weight={weight}): weight must be finite and >= 0. "
            "The decorator sets the sign: @reward adds, @penalty subtracts."
        )

    def wrap(func: Callable) -> Callable:
        if not inspect.isfunction(func):
            raise TypeError(f"@{kind} works only on functions, got: {func!r}")

        # A copy, so that shared functions from isaaclab.envs.mdp are not marked.
        @functools.wraps(func)
        def term(*args, **kwargs):
            return func(*args, **kwargs)

        setattr(term, _MARK, _Term(kind, float(weight), func, params))
        return term

    return wrap


def reward(weight: float, **params: Any) -> Callable[[Callable], Callable]:
    """Mark a function as a reward: sum += weight * f(env) * dt."""
    return _decorator("reward", weight, params)


def penalty(weight: float, **params: Any) -> Callable[[Callable], Callable]:
    """Mark a function as a penalty: sum -= weight * f(env) * dt. Positive weight, f(env) >= 0."""
    return _decorator("penalty", weight, params)


def _collect(module: ModuleType, kind: str) -> dict[str, _Term]:
    terms = {}
    for name, value in vars(module).items():
        if name.startswith("_") or not inspect.isfunction(value):
            continue
        term = getattr(value, _MARK, None)
        if term is None:
            if value.__module__ == module.__name__:
                raise ValueError(
                    f"{module.__name__}.{name}: missing decorator @{kind}(weight=...). "
                    f"If it is a helper function, name it _{name}."
                )
        elif term.kind != kind:
            raise ValueError(f"{module.__name__}.{name}: use @{kind} in this file, not @{term.kind}.")
        else:
            terms[f"{kind}_{name}"] = term
    return terms


def build_rewards(rewards: ModuleType, penalties: ModuleType) -> Any:
    """Create RewardsCfg from the functions of both modules; penalties get a negative weight."""
    from isaaclab.managers import RewardTermCfg
    from isaaclab.utils import configclass

    terms = _collect(rewards, "reward") | _collect(penalties, "penalty")
    if not terms:
        raise ValueError(f"No rewards or penalties in {rewards.__name__} and {penalties.__name__}.")
    fields = {
        name: RewardTermCfg(
            func=term.func,
            weight=-term.weight if term.kind == "penalty" else term.weight,
            params=copy.deepcopy(term.params),
        )
        for name, term in terms.items()
    }
    annotations = dict.fromkeys(fields, RewardTermCfg)
    return configclass(type("RewardsCfg", (), {"__annotations__": annotations, "__module__": __name__, **fields}))()
