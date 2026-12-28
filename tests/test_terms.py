"""Sprawdza boilerplate: skladanie nagrod i kar oraz komunikaty bledow."""

from types import ModuleType

import pytest

from isaac_tasks.core import penalty, reward
from isaac_tasks.core.terms import build_rewards
from isaac_tasks.tasks.cartpole.env import EnvCfg
from isaac_tasks.tasks.cartpole.ppo import PPOCfg


def _term(env):
    return env


def _module(name, **attributes):
    module = ModuleType(name)
    vars(module).update(attributes)
    return module


def test_cartpole_signs_and_names():
    weights = {name: term.weight for name, term in vars(EnvCfg().rewards).items()}
    assert weights == {
        "reward_alive": 1.0,
        "penalty_pole_angle": -1.0,
        "penalty_failure": -2.0,
        "penalty_cart_speed": -0.01,
        "penalty_pole_speed": -0.005,
    }
    assert PPOCfg().experiment_name == "cartpole"


def test_params_and_same_name_in_both_files():
    built = build_rewards(_module("r", x=reward(1.0, a=3)(_term)), _module("p", x=penalty(2.0)(_term)))
    assert built.reward_x.params == {"a": 3}
    assert (built.reward_x.weight, built.penalty_x.weight) == (1.0, -2.0)


@pytest.mark.parametrize("decorator", [reward, penalty])
@pytest.mark.parametrize("weight", [-1.0, float("nan")])
def test_bad_weight(decorator, weight):
    with pytest.raises(ValueError, match="waga musi byc"):
        decorator(weight)


def test_missing_weight():
    with pytest.raises(TypeError, match="podaj wage"):
        reward(_term)


def test_term_in_wrong_file():
    with pytest.raises(ValueError, match="uzywaj @penalty"):
        build_rewards(_module("r"), _module("p", x=reward(1.0)(_term)))


def test_missing_decorator():
    def forgotten(env):
        return env

    forgotten.__module__ = "r"
    with pytest.raises(ValueError, match="brak dekoratora"):
        build_rewards(_module("r", forgotten=forgotten), _module("p"))
