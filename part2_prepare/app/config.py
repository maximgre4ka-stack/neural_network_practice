"""Настройки: аргументы командной строки, окружение, значения по умолчанию."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(Exception):
    """Недопустимое значение настройки."""


@dataclass(frozen=True)
class Settings:
    """Общие настройки проекта."""

    data_dir: Path
    output_dir: Path
    log_dir: Path
    log_level: str
    image_size: int


def load_env_file(path: Path = PROJECT_ROOT / ".env") -> bool:
    """Загрузить переменные из файла .env, если он есть.

    :param path: путь к файлу.
    :return: был ли файл загружен.
    """
    if not path.is_file():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError as error:
        raise ConfigError(
            "Найден .env, но не установлен python-dotenv."
        ) from error
    return load_dotenv(path)


def _directory(variable: str, default: Path) -> Path:
    path = Path(os.getenv(variable) or default).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings() -> Settings:
    """Собрать настройки из окружения и значений по умолчанию.

    Аргументы командной строки применяются поверх результата.

    :return: настройки проекта.
    """
    load_env_file()
    size_text = os.getenv("IMAGE_SIZE") or "64"
    if not size_text.isdigit() or int(size_text) < 1:
        raise ConfigError("IMAGE_SIZE должен быть целым числом от 1.")
    return Settings(
        data_dir=_directory("DATA_DIR", PROJECT_ROOT / "data" / "input"),
        output_dir=_directory(
            "OUTPUT_DIR", PROJECT_ROOT / "data" / "output"
        ),
        log_dir=_directory("LOG_DIR", PROJECT_ROOT / "logs"),
        log_level=(os.getenv("LOG_LEVEL") or "INFO").upper(),
        image_size=int(size_text),
    )
