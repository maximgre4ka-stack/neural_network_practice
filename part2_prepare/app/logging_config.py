"""Настройка журналирования в консоль и файл."""

from __future__ import annotations

import logging
from pathlib import Path

from .config import ConfigError

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s"


def configure_logging(level: str, log_dir: Path, file_name: str) -> None:
    """Направить журнал в консоль и в файл.

    :param level: уровень журналирования.
    :param log_dir: каталог журналов.
    :param file_name: имя файла журнала.
    """
    if level not in LEVELS:
        raise ConfigError(
            f"LOG_LEVEL должен быть одним из: {', '.join(LEVELS)}."
        )
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(
            log_dir / file_name, encoding="utf-8"
        )
    except OSError as error:
        raise ConfigError(
            f"Каталог журналов недоступен: {error}"
        ) from error
    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(), file_handler],
        force=True,
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)
