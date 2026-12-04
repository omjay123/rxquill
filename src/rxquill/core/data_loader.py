import csv
import json
from pathlib import Path
from typing import Any

import yaml


class DataPackLoader:
    """Loads the versioned HealthVision data pack from the project data folder."""

    def __init__(self, project_root: Path | str | None = None):
        self.project_root = Path(project_root or Path.cwd()).resolve()
        self.data_root = self.project_root / "data" / "healthvision_v1_2"

        if not self.data_root.is_dir():
            raise FileNotFoundError(
                f"HealthVision data pack not found: {self.data_root}"
            )

    def _find(self, relative_path: str) -> Path:
        path = self.data_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Required data file not found: {path}")
        return path

    def load_yaml(self, relative_path: str) -> dict[str, Any]:
        path = self._find(relative_path)
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected a YAML mapping in {path}")
        return data

    def load_csv(self, relative_path: str) -> list[dict[str, str]]:
        path = self._find(relative_path)
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def load_json(self, relative_path: str) -> dict[str, Any]:
        path = self._find(relative_path)
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError(f"Expected a JSON object in {path}")
        return data

    def load_jsonl(self, relative_path: str) -> list[dict[str, Any]]:
        path = self._find(relative_path)
        records = []
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}:{line_number}"
                    ) from exc
        return records

    def load_markdown(self, relative_path: str) -> str:
        return self._find(relative_path).read_text(encoding="utf-8")

    def list_files(self, relative_directory: str, suffix: str = "") -> list[Path]:
        directory = self.data_root / relative_directory
        if not directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")
        return sorted(
            path for path in directory.rglob("*")
            if path.is_file() and (not suffix or path.suffix == suffix)
        )

    def load_application_config(self) -> dict[str, dict[str, Any]]:
        config_dir = "knowledge_base/config/09_Config"
        return {
            "markets": self.load_yaml(f"{config_dir}/market_config.yaml"),
            "rules": self.load_yaml(f"{config_dir}/rule_engine_config.yaml"),
            "brand": self.load_yaml(f"{config_dir}/synthetic_brand_config.yaml"),
        }

    def load_scene_specs(self) -> list[dict[str, Any]]:
        return self.load_jsonl(
            "generation_specs/04_Image_Generation_Data/scene_specs.jsonl"
        )
