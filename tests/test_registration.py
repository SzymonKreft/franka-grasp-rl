"""Sprawdza rejestracje wszystkich zadan z isaac_tasks.tasks (nie wymaga edycji po dodaniu zadania)."""

import gymnasium as gym

from isaaclab_tasks.utils import load_cfg_from_registry

import isaac_tasks.tasks  # noqa: F401

PREFIX = "isaac_tasks.tasks."


def test_project_tasks_have_loadable_configs():
    """Konfiguracja srodowiska i agenta kazdego zadania musi sie zaimportowac i utworzyc."""
    for spec in list(gym.registry.values()):
        if not str(spec.kwargs.get("env_cfg_entry_point", "")).startswith(PREFIX):
            continue
        assert load_cfg_from_registry(spec.id, "env_cfg_entry_point") is not None
        agent = spec.kwargs.get("default_agent")
        assert agent, f"{spec.id}: brak 'default_agent' w gym.register"
        assert load_cfg_from_registry(spec.id, f"{agent}_cfg_entry_point") is not None
