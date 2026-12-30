"""Tests of the glue code: building rewards and penalties, and error messages."""

from types import ModuleType

import pytest

from isaac_tasks.core import penalty, reward
from isaac_tasks.core.terms import build_rewards


def _term(env):
    return env


def _module(name, **attributes):
    module = ModuleType(name)
    vars(module).update(attributes)
    return module





def test_params_and_same_name_in_both_files():
    built = build_rewards(_module("r", x=reward(1.0, a=3)(_term)), _module("p", x=penalty(2.0)(_term)))
    assert built.reward_x.params == {"a": 3}
    assert (built.reward_x.weight, built.penalty_x.weight) == (1.0, -2.0)


@pytest.mark.parametrize("decorator", [reward, penalty])
@pytest.mark.parametrize("weight", [-1.0, float("nan")])
def test_bad_weight(decorator, weight):
    with pytest.raises(ValueError, match="weight must be finite"):
        decorator(weight)


def test_missing_weight():
    with pytest.raises(TypeError, match="weight must be a number"):
        reward(_term)


def test_term_in_wrong_file():
    with pytest.raises(ValueError, match="use @penalty"):
        build_rewards(_module("r"), _module("p", x=reward(1.0)(_term)))


def test_missing_decorator():
    def forgotten(env):
        return env

    forgotten.__module__ = "r"
    with pytest.raises(ValueError, match="missing decorator"):
        build_rewards(_module("r", forgotten=forgotten), _module("p"))
