from __future__ import annotations

import typing as t
from pathlib import Path

from core.config.root import Config
from utils import merge_dicts
from utils.errors import ConfigError
from utils.yaml import load as yaml_load

C = t.TypeVar("C", bound=Config)


def resolve_config_file(path: str | Path = "") -> Path:
    """Resolves a config file path (or project directory) to a single existing config file."""
    absolute_path = Path(t.cast(t.Union[str, Path], path)).absolute()

    if not path or str(path) == "" or absolute_path.is_dir():
        candidates = [absolute_path / "config.yml", absolute_path / "config.yaml"]
        existing: t.List[Path] = []
        seen_resolved: t.Set[Path] = set()
        for p in candidates:
            if not p.exists():
                continue
            resolved = p.resolve()
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            existing.append(p)
        if not existing:
            raise ConfigError("Project config could not be found.")
        if len(existing) > 1:
            raise ConfigError(f"Multiple configuration files found in folder '{absolute_path.resolve()}'.")
        if not existing[0].is_file():
            raise ConfigError(f"Path '{existing[0]}' must be a file.")
        return existing[0]

    if not absolute_path.exists():
        raise ConfigError("Project config could not be found.")
    if not absolute_path.is_file():
        raise ConfigError(f"Path '{absolute_path}' must be a file.")
    return absolute_path


def load_config(
    path: str | Path = "",
    config_name: str = "config",
    config_type: t.Type[C] = Config,
) -> C:
    absolute_path = Path(t.cast(t.Union[str, Path], path)).absolute()

    if not path or str(path) == "" or absolute_path.is_dir():
        config = load_config_from_paths(
            config_type,
            project_paths=[absolute_path / "config.yml", absolute_path / "config.yaml"],
            config_name=config_name,
        )
    else:
        config = load_config_from_paths(
            config_type,
            project_paths=[absolute_path],
            config_name=config_name,
        )

    return config


def load_configs(
    config: t.Optional[t.Union[str, C]],
    config_type: t.Type[C],
    paths: t.Union[str | Path, t.Iterable[str | Path]],
    root_path: t.Optional[Path] = None,
) -> t.Dict[Path, C]:
    root_path = root_path or Path.home()
    config = config or "config"

    path_list = [paths] if isinstance(paths, (str, Path)) else list(paths)
    absolute_paths = [Path(path).absolute() for path in path_list]

    if not isinstance(config, str):
        if type(config) != config_type:
            config = convert_config_type(config, config_type)
        return {path: config for path in absolute_paths}

    personal_paths = [
        root_path / "config.yml",
        root_path / "config.yaml",
    ]

    return {
        path: load_config_from_paths(
            config_type,
            project_paths=[path / "config.yml", path / "config.yaml"],
            personal_paths=personal_paths,
            config_name=config,
        )
        for path in absolute_paths
    }


def load_config_from_paths(
    config_type: t.Type[C],
    project_paths: t.Optional[t.List[Path]] = None,
    personal_paths: t.Optional[t.List[Path]] = None,
    config_name: str = "config",
) -> C:
    project_paths = project_paths or []
    personal_paths = personal_paths or []
    seen_files: t.Set[Path] = set()
    visited_folders: t.Set[Path] = set()
    non_python_configs = []

    if not project_paths or not any(path.exists() for path in project_paths):
        raise ConfigError(
            "Project config could not be found."
        )

    for path in [*project_paths, *personal_paths]:
        if not path.exists():
            continue

        if not path.is_file():
            raise ConfigError(f"Path '{path}' must be a file.")

        resolved_path = path.resolve()
        if resolved_path in seen_files:
            continue
        seen_files.add(resolved_path)

        parent_path = path.parent.resolve()
        if parent_path in visited_folders:
            raise ConfigError(f"Multiple configuration files found in folder '{parent_path}'.")
        visited_folders.add(parent_path)

        extension = path.suffix.lstrip(".").lower()
        if extension in ("yml", "yaml"):
            if config_name != "config":
                raise ConfigError(
                    "YAML configs do not support multiple configs."
                )
            loaded = load_config_from_yaml(path)
            if not isinstance(loaded, dict):
                raise ConfigError(
                    f"Config file '{path}' must contain a YAML mapping, got {type(loaded).__name__}."
                )
            non_python_configs.append(loaded)
        else:
            raise ConfigError(
                f"Unsupported config file extension '{extension}' in config file '{path}'."
            )

    if not non_python_configs:
        raise ConfigError(
            "Config could not be found."
        )

    non_python_config_dict = merge_dicts(*non_python_configs)

    non_python_config = config_type.model_validate(non_python_config_dict)

    return non_python_config


def load_config_from_yaml(path: Path) -> t.Dict[str, t.Any]:
    return yaml_load(path)


def convert_config_type(
    config_obj: Config,
    config_type: t.Type[C],
) -> C:
    return config_type.model_validate(config_obj.model_dump(exclude_none=True, by_alias=True))
