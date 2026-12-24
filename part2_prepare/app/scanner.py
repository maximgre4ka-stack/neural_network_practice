"""Поиск файлов и преобразование их в единый массив NumPy."""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

LOGGER = logging.getLogger(__name__)
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp"})
CSV_EXTENSIONS = frozenset({".csv"})
MAX_PIXEL_VALUE = 255.0


class PrepareError(Exception):
    """Данные нельзя подготовить."""


@dataclass(frozen=True)
class PrepareStats:
    """Статистика подготовки данных."""

    found: int
    processed: int
    skipped: int
    source_bytes: int
    shape: tuple[int, ...]
    array_bytes: int
    seconds: float


def parse_extensions(text: str) -> frozenset[str]:
    """Разобрать список расширений.

    :param text: строка вида ``png,jpg``.
    :return: расширения с точкой в нижнем регистре.
    """
    names = text.replace(",", " ").split()
    extensions = frozenset(f".{name.lower().lstrip('.')}" for name in names)
    unsupported = extensions - IMAGE_EXTENSIONS - CSV_EXTENSIONS
    if not extensions or unsupported:
        raise PrepareError(
            "Поддерживаются расширения: png, jpg, jpeg, bmp, csv."
        )
    if extensions & CSV_EXTENSIONS and extensions & IMAGE_EXTENSIONS:
        raise PrepareError(
            "Изображения и CSV нельзя объединить в один массив."
        )
    return extensions


def find_files(directory: Path, extensions: Iterable[str]) -> Iterator[Path]:
    """Рекурсивно найти файлы с нужными расширениями.

    :param directory: каталог для обхода.
    :param extensions: расширения с точкой.
    :return: пути в алфавитном порядке.
    """
    if not directory.is_dir():
        raise PrepareError(f"Каталог не найден: {directory}")
    allowed = frozenset(extensions)
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in allowed:
            yield path


def read_image(path: Path, size: int) -> np.ndarray:
    """Прочитать изображение как RGB и привести его к размеру сети.

    :param path: путь к файлу.
    :param size: сторона квадрата в пикселях.
    :return: массив (size, size, 3) со значениями от 0 до 1.
    """
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((size, size))
        return np.asarray(resized, dtype=np.float32) / MAX_PIXEL_VALUE


def read_table(path: Path) -> tuple[list[str], np.ndarray]:
    """Прочитать числовую таблицу CSV.

    :param path: путь к файлу.
    :return: заголовки и матрица значений.
    """
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.reader(file) if row]
    if len(rows) < 2:
        raise ValueError("нет строк с данными")
    values = np.array(
        [[float(cell) for cell in row] for row in rows[1:]],
        dtype=np.float32,
    )
    if values.shape[1] != len(rows[0]):
        raise ValueError("число столбцов не совпадает с заголовком")
    return rows[0], values


def _combine_images(
    paths: list[Path], size: int
) -> tuple[np.ndarray, int]:
    arrays = []
    for path in paths:
        try:
            arrays.append(read_image(path, size))
            LOGGER.debug("Прочитан %s", path)
        except (OSError, ValueError) as error:
            LOGGER.warning("Пропущен %s: %s", path.name, error)
    if not arrays:
        raise PrepareError("Не удалось прочитать ни одного файла.")
    return np.stack(arrays), len(arrays)


def _combine_tables(paths: list[Path]) -> tuple[np.ndarray, int]:
    tables = []
    expected_header: list[str] | None = None
    for path in paths:
        try:
            header, values = read_table(path)
            if expected_header is not None and header != expected_header:
                raise ValueError("другой набор столбцов")
        except (OSError, ValueError) as error:
            LOGGER.warning("Пропущен %s: %s", path.name, error)
            continue
        expected_header = header
        tables.append(values)
        LOGGER.debug("Прочитан %s", path)
    if not tables:
        raise PrepareError("Не удалось прочитать ни одного файла.")
    combined = np.concatenate(tables)
    minimum = combined.min(axis=0)
    value_range = combined.max(axis=0) - minimum
    value_range[value_range == 0] = 1.0
    return (combined - minimum) / value_range, len(tables)


def prepare_dataset(
    directory: Path, extensions: frozenset[str], output: Path, size: int
) -> PrepareStats:
    """Собрать файлы каталога в один нормализованный массив .npy.

    :param directory: каталог с исходными файлами.
    :param extensions: расширения с точкой.
    :param output: путь к результату.
    :param size: сторона изображения в пикселях.
    :return: статистика обработки.
    """
    if output.suffix.lower() != ".npy":
        raise PrepareError("Файл результата должен иметь расширение .npy.")
    if size < 1:
        raise PrepareError("Размер изображения должен быть больше нуля.")
    started = time.perf_counter()
    paths = list(find_files(directory, extensions))
    if not paths:
        raise PrepareError("Подходящие файлы не найдены.")
    LOGGER.info("Найдено файлов: %d", len(paths))
    if extensions <= IMAGE_EXTENSIONS:
        combined, processed = _combine_images(paths, size)
    else:
        combined, processed = _combine_tables(paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, combined)
    return PrepareStats(
        found=len(paths),
        processed=processed,
        skipped=len(paths) - processed,
        source_bytes=sum(path.stat().st_size for path in paths),
        shape=combined.shape,
        array_bytes=combined.nbytes,
        seconds=time.perf_counter() - started,
    )
