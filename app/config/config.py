# src/docsearch/config/config.py
import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Settings:
    data_dir: Path

    @property
    def sops_dir(self) -> Path:
        return self.data_dir / "sops"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "sop_index.sqlite"


def load_settings(*, env_file: Path | None = None) -> Settings:
    raw_config = os.environ.get("DOCSEARCH_CONFIG", "").strip()
    if not raw_config:
        raise ValueError("Set DOCSEARCH_CONFIG to the path of .config.yaml.")

    base = env_file.expanduser().resolve().parent if env_file else Path.cwd()
    config_path = (base / Path(raw_config).expanduser()).resolve()

    try:
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not load config at {config_path}: {exc}") from exc

    raw_data_dir = config.get("data_dir") if isinstance(config, dict) else None
    if not isinstance(raw_data_dir, str) or not raw_data_dir.strip():
        raise ValueError(f"{config_path}: set data_dir to a nonempty path.")

    data_dir = (config_path.parent / Path(raw_data_dir.strip()).expanduser()).resolve()
    settings = Settings(data_dir=data_dir)
    if not settings.sops_dir.is_dir():
        raise ValueError(f"SOP directory not found: {settings.sops_dir}")

    return settings