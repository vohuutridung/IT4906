"""Compose a dataset/task profile with the settings of one search method."""

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
DEFAULT_TARGET_MODELS = {"openai": "Qwen3.5-9B", "local": "google/medgemma-1.5-4b-it"}


def load_config(path: str | Path | None = None, *, task: str | None = None, method: str = "de") -> dict:
    if path is None and task is None and method in ("ape", "hill_climbing"):
        task = "med_findings_gen"
    if task is None:
        return yaml.safe_load(Path(path or CONFIG_DIR / "de.yaml").read_text(encoding="utf-8"))
    if path is not None:
        raise ValueError("Choose either --task or --config.")
    if Path(task).name != task or not (CONFIG_DIR / "tasks" / f"{task}.yaml").is_file():
        raise ValueError(f"Unknown task {task!r}. See configs/tasks/.")
    profile = yaml.safe_load((CONFIG_DIR / "tasks" / f"{task}.yaml").read_text(encoding="utf-8"))
    algorithm = yaml.safe_load((CONFIG_DIR / "methods" / f"{method}.yaml").read_text(encoding="utf-8"))
    return {"task": task, **profile, **algorithm}


def add_config_arguments(parser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task", help="Task profile name under configs/tasks/")
    group.add_argument("--config", type=Path, help="Standalone experiment YAML (legacy format)")
