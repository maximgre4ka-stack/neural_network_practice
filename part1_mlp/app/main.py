"""Консольное меню для работы с нейронной сетью."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .exceptions import InvalidParameterError, NotReadyError, PracticeError
from .manager import DatasetManager
from .models import NeuralNetwork
from .utils import (
    ask,
    parse_layer_sizes,
    parse_numbers,
    read_examples,
    save_history_plot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRESS_LINES = 10
MENU = """
1. Создать сеть
2. Загрузить данные из CSV
3. Обучить сеть
4. Сделать предсказание
5. Сохранить или загрузить веса
6. Построить график ошибки
7. Выход"""


class ConsoleApp:
    """Связывает меню, набор данных и нейронную сеть."""

    def __init__(
        self, data_dir: Path, output_dir: Path, seed: int | None
    ) -> None:
        """Создать приложение.

        :param data_dir: каталог с исходными данными.
        :param output_dir: каталог для результатов.
        :param seed: начальное значение генератора случайных чисел.
        """
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.seed = seed
        self.network: NeuralNetwork | None = None
        self.scaler: dict | None = None
        self.parts: tuple[np.ndarray, ...] | None = None
        self.actions = {
            "1": self.create_network,
            "2": self.load_data,
            "3": self.train_network,
            "4": self.predict,
            "5": self.manage_weights,
            "6": self.plot_history,
        }

    def run(self) -> None:
        """Показывать меню, пока пользователь не выберет выход."""
        while True:
            print(MENU)
            try:
                choice = input("Выберите пункт: ").strip()
                if choice == "7":
                    break
                action = self.actions.get(choice)
                if action is None:
                    raise InvalidParameterError("Введите число от 1 до 7.")
                action()
            except PracticeError as error:
                print(f"Ошибка: {error}")
            except (EOFError, KeyboardInterrupt):
                print()
                break
        print("Работа завершена.")

    def _require_network(self) -> NeuralNetwork:
        if self.network is None:
            raise NotReadyError("Сначала создайте или загрузите сеть.")
        return self.network

    def create_network(self) -> None:
        """Создать сеть по введённым размерам и активации."""
        sizes = ask(
            "Размеры слоёв через пробел", "2 8 1", parse_layer_sizes
        )
        activation = ask("Активация (sigmoid, relu)", "sigmoid")
        self.network = NeuralNetwork(sizes, activation, self.seed)
        parameters = sum(
            item.size for item in self.network.weights + self.network.biases
        )
        print(
            f"Сеть создана: слои {sizes}, "
            f"активация {self.network.activation.name}, "
            f"параметров {parameters}."
        )

    def load_data(self) -> None:
        """Загрузить CSV, разбить и нормализовать данные."""
        path = ask("Путь к CSV", self.data_dir / "circle.csv", Path)
        method = ask("Нормализация (standard, minmax)", "standard")
        share = ask("Доля тестовой части", 0.2, float)
        dataset = DatasetManager(method)
        dataset.load_csv(path.expanduser())
        self.parts = dataset.split(share, self.seed)
        self.scaler = dataset.scaler
        print(
            f"Загружено строк: {len(dataset.targets)}. "
            f"Признаки: {', '.join(dataset.feature_names)}. "
            f"Ответ: {dataset.target_name}."
        )
        print(
            f"Обучающая часть: {len(self.parts[2])}, "
            f"тестовая часть: {len(self.parts[3])}."
        )

    def train_network(self) -> None:
        """Обучить сеть и показать точность на обеих частях."""
        network = self._require_network()
        if self.parts is None:
            raise NotReadyError("Сначала загрузите данные.")
        train_x, test_x, train_y, test_y = self.parts
        rate = ask("Скорость обучения", 0.5, float)
        epochs = ask("Число эпох", 300, int)
        batch_size = ask("Размер батча", 16, int)
        step = max(1, epochs // PROGRESS_LINES)

        def show_progress(epoch: int, loss: float) -> None:
            if epoch == 1 or epoch % step == 0:
                print(f"Эпоха {epoch:>5}: ошибка {loss:.4f}")

        network.train(
            train_x, train_y, rate, epochs, batch_size, show_progress
        )
        print(
            f"Точность: train {network.accuracy(train_x, train_y):.1%}, "
            f"test {network.accuracy(test_x, test_y):.1%}."
        )

    def predict(self) -> None:
        """Предсказать класс для введённых примеров или файла."""
        network = self._require_network()
        if self.scaler is None:
            raise NotReadyError(
                "Нет параметров нормализации: загрузите данные или веса."
            )
        source = ask("Источник (1 - вручную, 2 - файл)", "1")
        if source == "1":
            numbers = ask("Признаки через пробел", None, parse_numbers)
            examples = np.array([numbers])
        elif source == "2":
            default = self.data_dir / "predict.csv"
            examples = read_examples(ask("Путь к CSV", default, Path))
        else:
            raise InvalidParameterError("Введите 1 или 2.")
        normalized = DatasetManager.normalize(examples, self.scaler)
        for example, output in zip(examples, network.predict(normalized)):
            classes = (output >= 0.5).astype(int).tolist()
            print(
                f"{example.tolist()} -> вероятность "
                f"{np.round(output, 4).tolist()}, класс {classes}"
            )

    def manage_weights(self) -> None:
        """Сохранить веса в файл или загрузить их."""
        action = ask("Действие (1 - сохранить, 2 - загрузить)", "1")
        if action not in ("1", "2"):
            raise InvalidParameterError("Введите 1 или 2.")
        if action == "1":
            network = self._require_network()
        path = ask("Файл весов", self.output_dir / "weights.json", Path)
        if action == "1":
            network.save(path, self.scaler)
            print(f"Веса сохранены: {path}")
            return
        self.network, self.scaler = NeuralNetwork.load(path)
        # Данные были нормализованы прежними параметрами.
        self.parts = None
        print(
            f"Веса загружены: слои {self.network.layer_sizes}. "
            "Для дообучения заново загрузите данные."
        )

    def plot_history(self) -> None:
        """Построить график ошибки."""
        network = self._require_network()
        if not network.history:
            raise NotReadyError("Сначала обучите сеть.")
        path = self.output_dir / "loss.png"
        save_history_plot(network.history, path)
        print(f"График сохранён: {path}")


def main() -> None:
    """Прочитать настройки и запустить меню."""
    parser = argparse.ArgumentParser(description="Нейронная сеть")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=os.getenv("DATA_DIR", PROJECT_ROOT / "data" / "input"),
        help="каталог с исходными данными",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=os.getenv("OUTPUT_DIR", PROJECT_ROOT / "data" / "output"),
        help="каталог для результатов",
    )
    parser.add_argument(
        "--seed", type=int, help="зерно генератора случайных чисел"
    )
    options = parser.parse_args()
    ConsoleApp(options.data_dir, options.output_dir, options.seed).run()


if __name__ == "__main__":
    main()
