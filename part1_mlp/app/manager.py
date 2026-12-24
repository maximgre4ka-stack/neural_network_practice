"""Загрузка, нормализация и разбиение набора данных."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .exceptions import (
    DatasetError,
    InvalidParameterError,
    MismatchedDataError,
)

METHODS = ("standard", "minmax")


class DatasetManager:
    """Хранит набор данных и готовит его к обучению.

    Параметры нормализации считаются только по обучающей части,
    чтобы сведения о тестовых примерах не попадали в обучение.
    """

    def __init__(self, method: str = "standard") -> None:
        """Создать менеджер данных.

        :param method: способ нормализации: ``standard`` или ``minmax``.
        """
        if method not in METHODS:
            raise InvalidParameterError(
                f"Нормализация должна быть одной из: {', '.join(METHODS)}."
            )
        self.method = method
        self.feature_names: list[str] = []
        self.target_name = ""
        self.features = np.empty((0, 0))
        self.targets = np.empty(0)
        self.scaler: dict | None = None

    def load_csv(self, path: Path) -> None:
        """Загрузить CSV: первая строка заголовки, последний столбец ответ.

        :param path: путь к файлу.
        """
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = [row for row in csv.reader(file) if row]
        except (OSError, UnicodeDecodeError) as error:
            raise DatasetError(
                f"Не удалось прочитать {path}: {error}"
            ) from error
        if len(rows) < 3 or len(rows[0]) < 2:
            raise DatasetError(
                "В CSV нужны заголовки, минимум две строки данных "
                "и минимум два столбца."
            )
        header, body = rows[0], rows[1:]
        values = []
        for line_number, row in enumerate(body, start=2):
            if len(row) != len(header):
                raise DatasetError(
                    f"Строка {line_number}: ожидалось столбцов "
                    f"{len(header)}, найдено {len(row)}."
                )
            try:
                values.append([float(cell) for cell in row])
            except ValueError as error:
                raise DatasetError(
                    f"Строка {line_number}: {error}"
                ) from error
        matrix = np.array(values)
        if not np.isfinite(matrix).all():
            raise DatasetError("В данных есть пустые или бесконечные числа.")
        if not np.isin(matrix[:, -1], (0, 1)).all():
            raise DatasetError(
                "Последний столбец должен содержать только 0 и 1."
            )
        self.feature_names = header[:-1]
        self.target_name = header[-1]
        self.features = matrix[:, :-1]
        self.targets = matrix[:, -1]
        self.scaler = None

    def split(
        self, test_share: float, seed: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Разбить данные и нормализовать признаки.

        :param test_share: доля тестовой части от 0 до 1.
        :param seed: начальное значение генератора случайных чисел.
        :return: признаки train, признаки test, ответы train, ответы test.
        """
        if not 0 < test_share < 1:
            raise InvalidParameterError(
                "Доля тестовой части должна быть между 0 и 1."
            )
        rows_count = len(self.targets)
        test_count = max(1, round(rows_count * test_share))
        if rows_count - test_count < 1:
            raise DatasetError("Слишком мало строк для разбиения.")
        order = np.random.default_rng(seed).permutation(rows_count)
        test_rows, train_rows = order[:test_count], order[test_count:]
        self.scaler = self._fit_scaler(self.features[train_rows])
        return (
            self.normalize(self.features[train_rows], self.scaler),
            self.normalize(self.features[test_rows], self.scaler),
            self.targets[train_rows],
            self.targets[test_rows],
        )

    def _fit_scaler(self, features: np.ndarray) -> dict:
        if self.method == "standard":
            shift = features.mean(axis=0)
            scale = features.std(axis=0)
        else:
            shift = features.min(axis=0)
            scale = features.max(axis=0) - shift
        scale = np.where(scale == 0, 1.0, scale)
        return {"shift": shift.tolist(), "scale": scale.tolist()}

    @staticmethod
    def normalize(features: np.ndarray, scaler: dict) -> np.ndarray:
        """Применить нормализацию: (x - shift) / scale.

        :param features: исходные признаки.
        :param scaler: параметры ``shift`` и ``scale``.
        :return: нормализованные признаки.
        """
        matrix = np.atleast_2d(np.asarray(features, dtype=float))
        shift = np.array(scaler["shift"])
        if matrix.shape[1] != len(shift):
            raise MismatchedDataError(
                f"Ожидалось признаков: {len(shift)}, "
                f"получено: {matrix.shape[1]}."
            )
        return (matrix - shift) / np.array(scaler["scale"])
