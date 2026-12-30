"""Checks the registration of every task in isaac_tasks.tasks."""

import gymnasium as gym

from isaaclab_tasks.utils import load_cfg_from_registry

import isaac_tasks.tasks  # noqa: F401

PREFIX = "isaac_tasks.tasks."


def test_project_tasks_have_loadable_configs():
    """The environment and agent configs of each task must import and build."""
    for spec in list(gym.registry.values()):
        if not str(spec.kwargs.get("env_cfg_entry_point", "")).startswith(PREFIX):
            continue
        assert load_cfg_from_registry(spec.id, "env_cfg_entry_point") is not None
        agent = spec.kwargs.get("default_agent")
        assert agent, f"{spec.id}: missing 'default_agent' in gym.register"
        assert load_cfg_from_registry(spec.id, f"{agent}_cfg_entry_point") is not None
