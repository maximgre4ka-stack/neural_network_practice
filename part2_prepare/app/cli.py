"""Командная строка: prepare и doctor."""

from __future__ import annotations

import argparse
import importlib.metadata
import logging
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .config import ConfigError, Settings, load_settings
from .logging_config import LEVELS, configure_logging

LOGGER = logging.getLogger(__name__)
MINIMUM_PYTHON = (3, 9)
REQUIRED_PACKAGES = ("numpy", "Pillow", "python-dotenv")
OPTIONAL_PACKAGES = ("matplotlib", "torch", "tensorflow")
COMMAND_TIMEOUT = 15
BYTES_IN_MEGABYTE = 1024 ** 2


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    """Создать разбор аргументов.

    :param settings: настройки, из которых берутся значения по умолчанию.
    :return: готовый разборщик.
    """
    parser = argparse.ArgumentParser(description="Подготовка данных")
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=LEVELS,
        default=settings.log_level,
        help="уровень журналирования",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="собрать файлы в .npy")
    prepare.add_argument(
        "--path",
        type=Path,
        default=settings.data_dir,
        help="каталог с данными",
    )
    prepare.add_argument(
        "--ext", default="png,jpg", help="расширения через запятую"
    )
    prepare.add_argument(
        "--output",
        type=Path,
        default=settings.output_dir / "dataset.npy",
        help="файл результата",
    )
    prepare.add_argument(
        "--size",
        type=int,
        default=settings.image_size,
        help="сторона изображения в пикселях",
    )
    commands.add_parser("doctor", help="проверить окружение")
    return parser


def run_prepare(options: argparse.Namespace) -> int:
    """Выполнить команду prepare и вывести статистику.

    :param options: разобранные аргументы.
    :return: код завершения.
    """
    from .scanner import PrepareError, parse_extensions, prepare_dataset

    try:
        stats = prepare_dataset(
            options.path,
            parse_extensions(options.ext),
            options.output,
            options.size,
        )
    except (PrepareError, OSError) as error:
        LOGGER.error("%s", error)
        return 1
    print(f"Найдено файлов:     {stats.found}")
    print(f"Обработано:         {stats.processed}")
    print(f"Пропущено:          {stats.skipped}")
    print(f"Размер исходных:    {_megabytes(stats.source_bytes)}")
    print(f"Форма массива:      {stats.shape}")
    print(f"Размер массива:     {_megabytes(stats.array_bytes)}")
    print(f"Время обработки:    {stats.seconds:.3f} с")
    print(f"Результат:          {options.output}")
    return 0


def _megabytes(size: int) -> str:
    return f"{size / BYTES_IN_MEGABYTE:.2f} МБ"


def _run_command(command: list[str]) -> str | None:
    """Вернуть вывод внешней команды или None, если она не сработала."""
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        LOGGER.warning("Команда %s не выполнена: %s", command[0], error)
        return None
    return completed.stdout.strip()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_doctor(settings: Settings) -> int:
    """Проверить окружение.

    :param settings: настройки проекта.
    :return: 0, если обязательные требования выполнены, иначе 1.
    """
    healthy = sys.version_info >= MINIMUM_PYTHON
    _report("Python", platform.python_version(), healthy)
    for name in REQUIRED_PACKAGES:
        version = _package_version(name)
        healthy = healthy and version is not None
        _report(name, version or "не установлен", version is not None)
    for name in OPTIONAL_PACKAGES:
        version = _package_version(name)
        _report(name, version or "не установлен (необязательно)", None)
    pip_version = _run_command([sys.executable, "-m", "pip", "--version"])
    _report("pip", (pip_version or "недоступен").split(" from ")[0], None)
    gpu_names = _run_command(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    )
    _report("CUDA", gpu_names or "nvidia-smi не найдена, расчёт на CPU", None)
    _report("Рабочий каталог", str(Path.cwd()), None)
    data_exists = settings.data_dir.is_dir()
    _report("Каталог данных", str(settings.data_dir), data_exists)
    healthy = healthy and data_exists
    print("Итог:", "окружение готово" if healthy else "есть проблемы")
    return 0 if healthy else 1


def _report(title: str, value: str, passed: bool | None) -> None:
    marks = {True: "[ OK ]", False: "[FAIL]", None: "[INFO]"}
    print(f"{marks[passed]} {title}: {value}")


def main() -> int:
    """Запустить выбранную команду.

    :return: код завершения процесса.
    """
    try:
        settings = load_settings()
        options = build_parser(settings).parse_args()
        configure_logging(options.log_level, settings.log_dir, "prepare.log")
    except ConfigError as error:
        print(f"Ошибка настройки: {error}", file=sys.stderr)
        return 2
    if options.command == "doctor":
        return run_doctor(settings)
    return run_prepare(options)


if __name__ == "__main__":
    sys.exit(main())
