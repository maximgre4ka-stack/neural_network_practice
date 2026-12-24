"""Полносвязная нейронная сеть и функции активации."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .exceptions import (
    InvalidLayerSizeError,
    InvalidParameterError,
    MismatchedDataError,
    UnknownActivationError,
    WeightsFileError,
)

PROBABILITY_MARGIN = 1e-12


class Activation(ABC):
    """Интерфейс функции активации."""

    name = ""

    @abstractmethod
    def value(self, weighted_sum: np.ndarray) -> np.ndarray:
        """Вернуть значение функции для взвешенной суммы."""

    @abstractmethod
    def derivative(self, weighted_sum: np.ndarray) -> np.ndarray:
        """Вернуть производную функции для взвешенной суммы."""

    @abstractmethod
    def weight_scale(self, inputs_count: int) -> float:
        """Вернуть разброс начальных весов для слоя."""


class Sigmoid(Activation):
    """Сигмоида: 1 / (1 + exp(-z))."""

    name = "sigmoid"

    def value(self, weighted_sum: np.ndarray) -> np.ndarray:
        """Вернуть значение сигмоиды."""
        return 1.0 / (1.0 + np.exp(-np.clip(weighted_sum, -500, 500)))

    def derivative(self, weighted_sum: np.ndarray) -> np.ndarray:
        """Вернуть производную сигмоиды."""
        activated = self.value(weighted_sum)
        return activated * (1.0 - activated)

    def weight_scale(self, inputs_count: int) -> float:
        """Вернуть разброс весов 1 / sqrt(n)."""
        return float(np.sqrt(1.0 / inputs_count))


class ReLU(Activation):
    """ReLU: max(0, z)."""

    name = "relu"

    def value(self, weighted_sum: np.ndarray) -> np.ndarray:
        """Вернуть значение ReLU."""
        return np.maximum(0.0, weighted_sum)

    def derivative(self, weighted_sum: np.ndarray) -> np.ndarray:
        """Вернуть производную ReLU."""
        return (weighted_sum > 0).astype(float)

    def weight_scale(self, inputs_count: int) -> float:
        """Вернуть разброс весов sqrt(2 / n)."""
        return float(np.sqrt(2.0 / inputs_count))


ACTIVATIONS = {cls.name: cls for cls in (Sigmoid, ReLU)}


def create_activation(name: str) -> Activation:
    """Создать функцию активации по имени.

    :param name: имя функции, например ``relu``.
    :return: объект функции активации.
    """
    try:
        return ACTIVATIONS[name.strip().lower()]()
    except KeyError as error:
        available = ", ".join(sorted(ACTIVATIONS))
        raise UnknownActivationError(
            f"Неизвестная активация «{name}». Доступны: {available}."
        ) from error


class NeuralNetwork:
    """Полносвязная сеть для бинарной классификации.

    Скрытые слои используют выбранную активацию, выходной слой всегда
    сигмоидальный. Функция потерь: бинарная кросс-энтропия.
    """

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "sigmoid",
        seed: int | None = None,
    ) -> None:
        """Создать сеть со случайными весами.

        :param layer_sizes: размеры слоёв: вход, скрытые, выход.
        :param activation: активация скрытых слоёв.
        :param seed: начальное значение генератора случайных чисел.
        """
        self._check_layer_sizes(layer_sizes)
        self.layer_sizes = list(layer_sizes)
        self.activation = create_activation(activation)
        self.output_activation = Sigmoid()
        self.history: list[float] = []
        self._random = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self._initialize_weights()

    @staticmethod
    def _check_layer_sizes(layer_sizes: list[int]) -> None:
        if len(layer_sizes) < 3:
            raise InvalidLayerSizeError(
                "Нужны минимум три слоя: входной, скрытый и выходной."
            )
        if any(
            not isinstance(size, int) or size < 1 for size in layer_sizes
        ):
            raise InvalidLayerSizeError(
                "Размер каждого слоя должен быть целым числом от 1."
            )

    def _initialize_weights(self) -> None:
        last_index = len(self.layer_sizes) - 2
        pairs = zip(self.layer_sizes[:-1], self.layer_sizes[1:])
        for index, (inputs_count, outputs_count) in enumerate(pairs):
            function = (
                self.output_activation
                if index == last_index
                else self.activation
            )
            scale = function.weight_scale(inputs_count)
            shape = (inputs_count, outputs_count)
            self.weights.append(self._random.normal(0.0, scale, shape))
            self.biases.append(np.zeros((1, outputs_count)))

    def _check_features(self, features: np.ndarray) -> np.ndarray:
        matrix = np.atleast_2d(np.asarray(features, dtype=float))
        expected = self.layer_sizes[0]
        if matrix.ndim != 2 or matrix.shape[1] != expected:
            raise MismatchedDataError(
                f"Сеть ожидает признаков: {expected}, "
                f"получено: {matrix.shape[-1]}."
            )
        return matrix

    def _check_targets(
        self, targets: np.ndarray, rows_count: int
    ) -> np.ndarray:
        matrix = np.asarray(targets, dtype=float)
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)
        expected = (rows_count, self.layer_sizes[-1])
        if matrix.shape != expected:
            raise MismatchedDataError(
                f"Ожидалась форма ответов {expected}, "
                f"получена {matrix.shape}."
            )
        return matrix

    def forward(
        self, features: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Выполнить прямой проход.

        :param features: матрица признаков (примеры x признаки).
        :return: взвешенные суммы и выходы всех слоёв (включая вход).
        """
        weighted_sums = []
        layer_outputs = [self._check_features(features)]
        last_index = len(self.weights) - 1
        for index, (weight, bias) in enumerate(
            zip(self.weights, self.biases)
        ):
            weighted_sum = layer_outputs[-1] @ weight + bias
            function = (
                self.output_activation
                if index == last_index
                else self.activation
            )
            weighted_sums.append(weighted_sum)
            layer_outputs.append(function.value(weighted_sum))
        return weighted_sums, layer_outputs

    def backward(
        self,
        weighted_sums: list[np.ndarray],
        layer_outputs: list[np.ndarray],
        targets: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Вычислить градиенты методом обратного распространения.

        :param weighted_sums: взвешенные суммы из прямого прохода.
        :param layer_outputs: выходы слоёв из прямого прохода.
        :param targets: правильные ответы (примеры x выходы).
        :return: градиенты весов и градиенты смещений.
        """
        rows_count = targets.shape[0]
        layers_count = len(self.weights)
        weight_gradients = [np.empty(0)] * layers_count
        bias_gradients = [np.empty(0)] * layers_count
        # Для сигмоиды с кросс-энтропией ошибка выхода равна (a - y).
        delta = layer_outputs[-1] - targets
        for index in range(layers_count - 1, -1, -1):
            weight_gradients[index] = (
                layer_outputs[index].T @ delta / rows_count
            )
            bias_gradients[index] = delta.mean(axis=0, keepdims=True)
            if index > 0:
                slope = self.activation.derivative(
                    weighted_sums[index - 1]
                )
                delta = (delta @ self.weights[index].T) * slope
        return weight_gradients, bias_gradients

    def loss(self, features: np.ndarray, targets: np.ndarray) -> float:
        """Вернуть среднюю кросс-энтропию.

        :param features: матрица признаков.
        :param targets: правильные ответы.
        :return: значение функции потерь.
        """
        predicted = self.predict(features)
        expected = self._check_targets(targets, predicted.shape[0])
        predicted = np.clip(
            predicted, PROBABILITY_MARGIN, 1.0 - PROBABILITY_MARGIN
        )
        losses = expected * np.log(predicted)
        losses += (1.0 - expected) * np.log(1.0 - predicted)
        return float(-losses.sum(axis=1).mean())

    def train(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        learning_rate: float,
        epochs: int,
        batch_size: int,
        on_epoch=None,
    ) -> list[float]:
        """Обучить сеть мини-пакетным градиентным спуском.

        :param features: матрица признаков.
        :param targets: правильные ответы.
        :param learning_rate: скорость обучения.
        :param epochs: число эпох.
        :param batch_size: размер батча.
        :param on_epoch: функция ``(номер эпохи, ошибка)`` для вывода.
        :return: ошибки по эпохам этого запуска.
        """
        if learning_rate <= 0 or epochs < 1 or batch_size < 1:
            raise InvalidParameterError(
                "Скорость обучения, число эпох и размер батча "
                "должны быть больше нуля."
            )
        matrix = self._check_features(features)
        expected = self._check_targets(targets, matrix.shape[0])
        run_history = []
        for epoch in range(1, epochs + 1):
            order = self._random.permutation(matrix.shape[0])
            for start in range(0, len(order), batch_size):
                rows = order[start:start + batch_size]
                self._update(matrix[rows], expected[rows], learning_rate)
            epoch_loss = self.loss(matrix, expected)
            run_history.append(epoch_loss)
            if on_epoch is not None:
                on_epoch(epoch, epoch_loss)
        self.history.extend(run_history)
        return run_history

    def _update(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        learning_rate: float,
    ) -> None:
        weighted_sums, layer_outputs = self.forward(features)
        weight_gradients, bias_gradients = self.backward(
            weighted_sums, layer_outputs, targets
        )
        for index, gradient in enumerate(weight_gradients):
            self.weights[index] -= learning_rate * gradient
            self.biases[index] -= learning_rate * bias_gradients[index]

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Вернуть вероятности класса 1.

        :param features: матрица признаков или один пример.
        :return: матрица вероятностей (примеры x выходы).
        """
        return self.forward(features)[1][-1]

    def accuracy(self, features: np.ndarray, targets: np.ndarray) -> float:
        """Вернуть долю верных ответов при пороге 0,5.

        :param features: матрица признаков.
        :param targets: правильные ответы.
        :return: доля от 0 до 1.
        """
        predicted = self.predict(features)
        expected = self._check_targets(targets, predicted.shape[0])
        return float(np.mean((predicted >= 0.5) == (expected >= 0.5)))

    def save(self, path: Path, scaler: dict | None = None) -> None:
        """Сохранить веса и параметры нормализации в JSON.

        :param path: путь к файлу.
        :param scaler: параметры нормализации признаков.
        """
        content = {
            "layer_sizes": self.layer_sizes,
            "activation": self.activation.name,
            "weights": [weight.tolist() for weight in self.weights],
            "biases": [bias.tolist() for bias in self.biases],
            "history": self.history,
            "scaler": scaler,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(content), encoding="utf-8")
        except OSError as error:
            raise WeightsFileError(
                f"Не удалось записать {path}: {error}"
            ) from error

    @classmethod
    def load(cls, path: Path) -> tuple[NeuralNetwork, dict | None]:
        """Загрузить сеть из JSON.

        :param path: путь к файлу весов.
        :return: сеть и параметры нормализации.
        """
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
            network = cls(content["layer_sizes"], content["activation"])
            weights = [np.array(item, float) for item in content["weights"]]
            biases = [np.array(item, float) for item in content["biases"]]
            history = [float(item) for item in content["history"]]
            scaler = content["scaler"]
        except OSError as error:
            raise WeightsFileError(
                f"Не удалось прочитать {path}: {error}"
            ) from error
        except (ValueError, KeyError, TypeError) as error:
            raise WeightsFileError(
                f"Файл весов {path} повреждён: {error}"
            ) from error
        current = [item.shape for item in network.weights + network.biases]
        loaded = [item.shape for item in weights + biases]
        if current != loaded:
            raise WeightsFileError(
                "Размеры весов в файле не совпадают с размерами слоёв."
            )
        network.weights = weights
        network.biases = biases
        network.history = history
        return network, scaler
