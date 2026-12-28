"""BOILERPLATE: dekoratory @reward / @penalty i skladanie z nich konfiguracji nagrod."""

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
        raise TypeError(f"@{kind}: podaj wage jako liczbe, np. @{kind}(weight=1.0). Otrzymano: {weight!r}")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(
            f"@{kind}(weight={weight}): waga musi byc skonczona i >= 0. "
            "Znak nadaje dekorator: @reward dodaje, @penalty odejmuje."
        )

    def wrap(func: Callable) -> Callable:
        if not inspect.isfunction(func):
            raise TypeError(f"@{kind} dziala tylko na funkcjach, otrzymano: {func!r}")

        # Kopia, zeby nie oznaczac wspoldzielonych funkcji z isaaclab.envs.mdp.
        @functools.wraps(func)
        def term(*args, **kwargs):
            return func(*args, **kwargs)

        setattr(term, _MARK, _Term(kind, float(weight), func, params))
        return term

    return wrap


def reward(weight: float, **params: Any) -> Callable[[Callable], Callable]:
    """Oznacza funkcje jako nagrode: suma += weight * f(env) * dt."""
    return _decorator("reward", weight, params)


def penalty(weight: float, **params: Any) -> Callable[[Callable], Callable]:
    """Oznacza funkcje jako kare: suma -= weight * f(env) * dt. Waga dodatnia, f(env) >= 0."""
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
                    f"{module.__name__}.{name}: brak dekoratora @{kind}(weight=...). "
                    f"Jesli to funkcja pomocnicza, nazwij ja _{name}."
                )
        elif term.kind != kind:
            raise ValueError(f"{module.__name__}.{name}: w tym pliku uzywaj @{kind}, a nie @{term.kind}.")
        else:
            terms[f"{kind}_{name}"] = term
    return terms


def build_rewards(rewards: ModuleType, penalties: ModuleType) -> Any:
    """Tworzy RewardsCfg z funkcji obu modulow; kary dostaja ujemna wage."""
    from isaaclab.managers import RewardTermCfg
    from isaaclab.utils import configclass

    terms = _collect(rewards, "reward") | _collect(penalties, "penalty")
    if not terms:
        raise ValueError(f"Brak nagrod i kar w {rewards.__name__} oraz {penalties.__name__}.")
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
