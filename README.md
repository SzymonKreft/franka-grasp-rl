# isaac_tasks

Własne środowiska RL (manager-based) dla Isaac Lab 3.0, silnik Newton, bez Isaac Sim.
Projekt powstał z oficjalnego generatora (`isaaclab --new`, wariant *blank*).
Budowa kodu, także dla innych sesji i LLM: [AGENTS.md](AGENTS.md).

## Co jest czyje

| Miejsce | Czyje | Co tam robisz |
|---|---|---|
| `src/isaac_tasks/tasks/<zadanie>/rewards.py` | **Twoje** | funkcje nagród z wagami |
| `src/isaac_tasks/tasks/<zadanie>/penalties.py` | **Twoje** | funkcje kar z wagami |
| `src/isaac_tasks/tasks/<zadanie>/env.py` | **Twoje** | środowisko: scena, akcje, obserwacje, resety, zakończenia, czasy, fizyka |
| `src/isaac_tasks/tasks/<zadanie>/ppo.py` | **Twoje** | sieć i hiperparametry PPO |
| `src/isaac_tasks/tasks/<zadanie>/__init__.py` | **Twoje** | jedna linia z ID zadania |
| `src/isaac_tasks/core/` | boilerplate | skleja powyższe pliki w środowisko Isaac Lab |
| `src/isaac_tasks/assets/` | **Twoje** | konfiguracje robotów, pliki USD w `assets/data/` |
| `tests/` | **Twoje** | testy; `test_registration.py` sam obejmuje nowe zadania, `test_terms.py` pilnuje boilerplate'u i wag z zadania `cartpole` |
| `pyproject.toml`, sekcja `TWOJE` | **Twoje** | zależności projektu |
| `pyproject.toml`, sekcja `BOILERPLATE` | boilerplate | ścieżki do Isaac Lab, indeksy, wymuszone wersje |
| `src/isaac_tasks/tasks/__init__.py` | boilerplate | sam wykrywa i rejestruje podfoldery z zadaniami |
| `scripts/`, `.vscode/`, `.pre-commit-config.yaml`, `env.ps1` | boilerplate | narzędzia |
| `uv.lock`, `requirements.txt` | generowane | nie edytuj ręcznie |
| `C:\Users\szymo\isaaclab` | framework NVIDII | nie edytuj; współdzielony z `drone-rl` |
| `C:\Users\szymo\.venvs\isaac_tasks` | środowisko Pythona | do odtworzenia przez `uv sync` |

## Praca na co dzień

Na początku w każdym nowym oknie PowerShell (terminal w VS Code ma to ustawione sam):

```powershell
. .\env.ps1
```

Bez tego kroku `uv` założy drugi venv wewnątrz OneDrive.

```powershell
uv sync                                        # odtworzenie środowiska z uv.lock
uv run isaaclab list_envs --show_presets       # Twoje zadania
uv run isaaclab random_agent --task <ID> --num_envs 16 --viz newton_gl
uv run isaaclab train --rl_library rsl_rl --task <ID> --num_envs 4096
uv run isaaclab play  --rl_library rsl_rl --task <ID> --num_envs 64 --checkpoint latest --viz newton_gl
uv run pytest                                  # testy
uv run ruff check --fix; uv run ruff format    # styl kodu
```

## Zależności

```powershell
uv add <pakiet>          # potrzebny w kodzie
uv add --dev <pakiet>    # tylko narzędzie
.\scripts\export_requirements.ps1    # odświeża requirements.txt
```

Źródłem prawdy są `pyproject.toml` i `uv.lock`. `requirements.txt` to eksport dla narzędzi, które
nie znają `uv`; odśwież go po zmianie zależności. Ma ścieżki względne do `isaaclab`, więc instaluj
z tego folderu: `uv pip install --no-deps -r requirements.txt --index-strategy unsafe-best-match`.

## Nagrody i kary

Funkcja i jej waga są w jednym miejscu. Nic więcej nie trzeba dopisywać:

```python
# rewards.py
@reward(weight=1.0)
def alive(env):
    return (~env.termination_manager.terminated).float()


# penalties.py: waga dodatnia, minus dodaje dekorator
@penalty(weight=0.5)
def action_size(env):
    return env.action_manager.action.square().sum(dim=1)


# gotowa funkcja Isaac Lab w jednej linii
cart_speed = penalty(weight=0.01, asset_cfg=CART)(mdp.joint_vel_l1)
```

- Funkcja zwraca tensor o kształcie `(num_envs,)`. Kara ma zwracać wartości >= 0.
- W logach nagrody to `Episode_Reward/reward_<nazwa>`, a kary `Episode_Reward/penalty_<nazwa>`.
- Ujemna waga, brak dekoratora albo `@reward` w `penalties.py` kończą się błędem z wyjaśnieniem.
  Funkcje pomocnicze nazywaj od podkreślenia: `_pomocnicza`.
- Wagę można zmienić na jeden trening z linii komend. Tam kara ma już znak minus:
  `env.rewards.penalty_cart_speed.weight=-0.05`.
- Gotowe funkcje: `C:\Users\szymo\isaaclab\source\isaaclab\isaaclab\envs\mdp\`.
  Dekoratory przyjmują tylko funkcje, nie klasy (np. `mdp.survival_success_rate`).

## Nowe zadanie

1. Skopiuj folder `src/isaac_tasks/tasks/cartpole` pod nową nazwą, np. `tasks/dron`.
2. W `tasks/dron/__init__.py` zmień ID: `register_task("Dron", __name__)`.
3. Zmień `env.py`, `rewards.py`, `penalties.py`, a w razie potrzeby `ppo.py`.
4. Sprawdź: `uv run pytest`, a potem `uv run isaaclab random_agent --task Dron --num_envs 16 --viz newton_gl`.

Zadanie wykrywa się samo, a logi trafiają do `logs/rsl_rl/<nazwa folderu>`.
