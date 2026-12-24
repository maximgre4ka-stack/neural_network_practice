"""Сравнение последовательной, многопоточной и многопроцессорной версий."""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np

from part2_prepare.app.config import ConfigError, Settings, load_settings
from part2_prepare.app.logging_config import LEVELS, configure_logging
from part2_prepare.app.scanner import PrepareError

from .producer_consumer import (
    AugmentationPipeline,
    PipelineError,
    PipelineOptions,
    run_sequential,
)

LOGGER = logging.getLogger(__name__)


def positive_integer(text: str) -> int:
    """Преобразовать аргумент в целое число от 1.

    :param text: значение аргумента.
    :return: число.
    """
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("нужно целое число от 1")
    return value


def share(text: str) -> float:
    """Преобразовать аргумент в долю от 0 до 1.

    :param text: значение аргумента.
    :return: число.
    """
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("нужно число от 0 до 1")
    return value


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    """Создать разбор аргументов.

    :param settings: настройки со значениями по умолчанию.
    :return: готовый разборщик.
    """
    parser = argparse.ArgumentParser(description="Аугментация изображений")
    parser.add_argument("--path", type=Path, default=settings.data_dir)
    parser.add_argument(
        "--output", type=Path, default=settings.output_dir / "augmented.npy"
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=settings.output_dir / "performance_report.json",
    )
    parser.add_argument("--size", type=positive_integer, default=128)
    parser.add_argument("--variants", type=positive_integer, default=12)
    parser.add_argument(
        "--impulse",
        type=share,
        default=0.3,
        help="доля пикселей с импульсным шумом (цикл на чистом Python)",
    )
    parser.add_argument("--readers", type=positive_integer, default=3)
    parser.add_argument(
        "--workers", type=positive_integer, default=os.cpu_count() or 1
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=LEVELS,
        default=settings.log_level,
    )
    return parser


def compare(options: PipelineOptions) -> tuple[dict, np.ndarray]:
    """Измерить время трёх версий и сверить их результаты.

    :param options: параметры обработки.
    :return: отчёт и массив из многопроцессорной версии.
    """
    versions = {
        "sequential": lambda: run_sequential(options),
        "threads": AugmentationPipeline(options, False).run,
        "processes": AugmentationPipeline(options, True).run,
    }
    seconds = {}
    reference = None
    same_results = True
    images = np.empty(0)
    for name, launch in versions.items():
        LOGGER.info("Запуск версии: %s", name)
        started = time.perf_counter()
        images = launch()
        seconds[name] = round(time.perf_counter() - started, 3)
        LOGGER.info("Версия %s: %.3f с", name, seconds[name])
        if reference is None:
            reference = images
        same_results = same_results and np.array_equal(reference, images)
    report = {
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "readers": options.readers,
        "workers": options.workers,
        "image_size": options.size,
        "impulse_share": options.impulse_share,
        "source_images": images.shape[0] // (options.variants + 1),
        "result_images": images.shape[0],
        "seconds": seconds,
        "speedup": {
            name: round(seconds["sequential"] / seconds[name], 2)
            for name in ("threads", "processes")
        },
        "same_results": same_results,
    }
    return report, images


def main() -> int:
    """Запустить сравнение и сохранить отчёт.

    :return: код завершения процесса.
    """
    try:
        settings = load_settings()
        arguments = build_parser(settings).parse_args()
        configure_logging(
            arguments.log_level, settings.log_dir, "parallel.log"
        )
    except ConfigError as error:
        print(f"Ошибка настройки: {error}", file=sys.stderr)
        return 2
    options = PipelineOptions(
        directory=arguments.path,
        size=arguments.size,
        variants=arguments.variants,
        impulse_share=arguments.impulse,
        seed=arguments.seed,
        readers=arguments.readers,
        workers=arguments.workers,
    )
    try:
        report, images = compare(options)
        for path in (arguments.output, arguments.report):
            path.parent.mkdir(parents=True, exist_ok=True)
        np.save(arguments.output, images)
        text = json.dumps(report, ensure_ascii=False, indent=2)
        arguments.report.write_text(text + "\n", encoding="utf-8")
    except (PipelineError, PrepareError, OSError) as error:
        LOGGER.error("%s", error)
        return 1
    print(text)
    print(
        "Осталось потоков:", threading.active_count() - 1,
        "процессов:", len(multiprocessing.active_children()),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
