"""Ввод значений с клавиатуры, чтение примеров и построение графика."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .exceptions import (
    DatasetError,
    InvalidParameterError,
    PracticeError,
)


def ask(prompt: str, default=None, convert=str):
    """Спросить значение и преобразовать его к нужному типу.

    :param prompt: текст вопроса.
    :param default: значение, если пользователь нажал Enter.
    :param convert: функция преобразования строки.
    :return: преобразованное значение.
    """
    suffix = "" if default is None else f" [{default}]"
    answer = input(f"{prompt}{suffix}: ").strip()
    if not answer:
        if default is None:
            raise InvalidParameterError("Значение не введено.")
        answer = str(default)
    try:
        return convert(answer)
    except ValueError as error:
        raise InvalidParameterError(
            f"Недопустимое значение «{answer}»."
        ) from error


def parse_numbers(text: str) -> list[float]:
    """Разобрать числа, разделённые пробелами или точкой с запятой.

    :param text: строка вида ``0.5 1.2``.
    :return: список чисел.
    """
    return [float(part) for part in text.replace(";", " ").split()]


def parse_layer_sizes(text: str) -> list[int]:
    """Разобрать размеры слоёв.

    :param text: строка вида ``2 8 1``.
    :return: список целых чисел.
    """
    return [int(part) for part in text.replace("-", " -").split()]


def read_examples(path: Path) -> np.ndarray:
    """Прочитать примеры без ответов из CSV с заголовками.

    :param path: путь к файлу.
    :return: матрица признаков.
    """
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = [row for row in csv.reader(file) if row][1:]
        examples = np.array([[float(cell) for cell in row] for row in rows])
    except (OSError, ValueError) as error:
        raise DatasetError(f"Не удалось прочитать {path}: {error}") from error
    if examples.size == 0:
        raise DatasetError(f"В файле {path} нет примеров.")
    return examples


def save_history_plot(history: list[float], path: Path) -> None:
    """Сохранить график ошибки в PNG.

    :param history: ошибки по эпохам.
    :param path: путь к изображению.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot
    except ImportError as error:
        raise PracticeError(
            "Для графика установите matplotlib."
        ) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = pyplot.subplots(figsize=(7, 4))
    axes.plot(range(1, len(history) + 1), history, color="#1f4e9e")
    axes.set_title("Ошибка сети во время обучения")
    axes.set_xlabel("Эпоха")
    axes.set_ylabel("Кросс-энтропия")
    axes.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    pyplot.close(figure)
