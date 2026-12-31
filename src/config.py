"""Typed project settings, loaded from config/settings.yaml via pydantic-settings."""

from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


class VarianceConfig(BaseModel):
    """Inputs for the variance demonstrations."""

    n: int = 10_000
    offset_small: float = 0.0
    offset_large: float = 1_000_000_000.0
    spread: float = 1.0


class SummationConfig(BaseModel):
    """Inputs for the summation demonstrations."""

    n: int = 1_000_000
    value: float = 0.1


class LogspaceConfig(BaseModel):
    """Inputs for the log-space and softmax demonstrations."""

    logit_scale: float = 1_000.0
    n_classes: int = 10


class ToleranceConfig(BaseModel):
    """Default tolerances for comparing computed floats."""

    rtol: float = 1e-9
    atol: float = 1e-12


class OutputConfig(BaseModel):
    """Where figures and data files are written."""

    figure_dir: str = "outputs/figures"
    data_dir: str = "outputs/data"
    dpi: int = 150


class Settings(BaseSettings):
    """Top-level project settings. Values come from config/settings.yaml."""

    model_config = SettingsConfigDict(env_prefix="NP101_", extra="ignore")

    seed: int = 12_345
    variance: VarianceConfig = VarianceConfig()
    summation: SummationConfig = SummationConfig()
    logspace: LogspaceConfig = LogspaceConfig()
    tolerance: ToleranceConfig = ToleranceConfig()
    output: OutputConfig = OutputConfig()


def load_settings() -> Settings:
    """Return project settings, overlaying config/settings.yaml onto the defaults."""
    data: dict[str, object] = {}
    if _CONFIG_PATH.exists():
        loaded = yaml.safe_load(_CONFIG_PATH.read_text())
        if isinstance(loaded, dict):
            data = loaded
    return Settings.model_validate(data)
