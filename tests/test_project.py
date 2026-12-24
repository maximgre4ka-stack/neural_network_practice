"""Проверки всех трёх частей."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from part1_mlp.app.exceptions import (
    DatasetError,
    InvalidLayerSizeError,
    MismatchedDataError,
    WeightsFileError,
)
from part1_mlp.app.manager import DatasetManager
from part1_mlp.app.models import NeuralNetwork
from part2_prepare.app.scanner import (
    PrepareError,
    parse_extensions,
    prepare_dataset,
)
from part3_parallel.app.producer_consumer import (
    AugmentationPipeline,
    PipelineError,
    PipelineOptions,
    run_sequential,
)

STEP = 1e-6


class NetworkTest(unittest.TestCase):
    """Проверки нейронной сети и набора данных."""

    def setUp(self) -> None:
        """Создать временный каталог."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_gradients_match_numerical(self) -> None:
        """Градиенты совпадают с численной производной."""
        random = np.random.default_rng(1)
        features = random.normal(size=(6, 3))
        targets = random.integers(0, 2, (6, 2)).astype(float)
        for activation in ("sigmoid", "relu"):
            network = NeuralNetwork([3, 5, 4, 2], activation, seed=2)
            sums, outputs = network.forward(features)
            gradients = network.backward(sums, outputs, targets)
            parameters = (network.weights, network.biases)
            for arrays, analytical in zip(parameters, gradients):
                for array, gradient in zip(arrays, analytical):
                    for position in np.ndindex(array.shape):
                        original = array[position]
                        array[position] = original + STEP
                        upper = network.loss(features, targets)
                        array[position] = original - STEP
                        lower = network.loss(features, targets)
                        array[position] = original
                        numerical = (upper - lower) / (2 * STEP)
                        self.assertAlmostEqual(
                            gradient[position], numerical, places=6
                        )

    def test_learns_xor(self) -> None:
        """Сеть решает задачу XOR."""
        features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        targets = np.array([0, 1, 1, 0])
        network = NeuralNetwork([2, 8, 1], "sigmoid", seed=0)
        history = network.train(features, targets, 1.0, 3000, 4)
        self.assertLess(history[-1], history[0])
        self.assertEqual(network.accuracy(features, targets), 1.0)

    def test_save_and_load(self) -> None:
        """Загруженная сеть даёт те же ответы."""
        network = NeuralNetwork([2, 4, 1], "relu", seed=3)
        path = self.directory / "weights.json"
        network.save(path, {"shift": [0, 0], "scale": [1, 1]})
        loaded, scaler = NeuralNetwork.load(path)
        example = np.array([[0.3, -0.7]])
        np.testing.assert_allclose(
            network.predict(example), loaded.predict(example)
        )
        self.assertEqual(scaler, {"shift": [0, 0], "scale": [1, 1]})

    def test_errors(self) -> None:
        """Некорректные данные вызывают собственные исключения."""
        with self.assertRaises(InvalidLayerSizeError):
            NeuralNetwork([2, 1])
        with self.assertRaises(MismatchedDataError):
            NeuralNetwork([2, 3, 1]).predict(np.ones((1, 5)))
        with self.assertRaises(WeightsFileError):
            NeuralNetwork.load(self.directory / "missing.json")
        broken = self.directory / "broken.csv"
        broken.write_text("x,y\n1,0\nтекст,1\n", encoding="utf-8")
        with self.assertRaises(DatasetError):
            DatasetManager().load_csv(broken)


class ImagesTest(unittest.TestCase):
    """Проверки подготовки и аугментации изображений."""

    def setUp(self) -> None:
        """Создать несколько изображений и повреждённый файл."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        nested = self.directory / "source" / "nested"
        nested.mkdir(parents=True)
        for number in range(6):
            image = Image.new("RGB", (20, 30), (number * 40, 90, 200))
            image.save(nested / f"{number}.png")
        (nested / "broken.png").write_text("нет", encoding="utf-8")

    def test_prepare(self) -> None:
        """Массив нормализован, повреждённый файл пропущен."""
        output = self.directory / "result.npy"
        with self.assertLogs(level="WARNING"):
            stats = prepare_dataset(
                self.directory / "source",
                parse_extensions("PNG"),
                output,
                16,
            )
        images = np.load(output)
        self.assertEqual(images.shape, (6, 16, 16, 3))
        self.assertEqual((stats.processed, stats.skipped), (6, 1))
        self.assertTrue(images.min() >= 0 and images.max() <= 1)

    def test_mixed_extensions(self) -> None:
        """Изображения нельзя смешивать с таблицами."""
        with self.assertRaises(PrepareError):
            parse_extensions("png,csv")

    def test_all_versions_equal(self) -> None:
        """Все версии создают одинаковый набор."""
        options = self._options(self.directory / "source")
        with self.assertLogs(level="WARNING"):
            expected = run_sequential(options)
            for use_processes in (False, True):
                pipeline = AugmentationPipeline(options, use_processes)
                np.testing.assert_array_equal(expected, pipeline.run())
                self.assertEqual(pipeline.files_read.value, 6)
        self.assertEqual(expected.shape, (18, 16, 16, 3))

    def test_missing_directory_does_not_hang(self) -> None:
        """Ошибка обхода завершает конвейер, а не подвешивает его."""
        options = self._options(self.directory / "missing")
        with self.assertLogs(level="ERROR"):
            with self.assertRaises(PipelineError):
                AugmentationPipeline(options, True).run()

    @staticmethod
    def _options(directory: Path) -> PipelineOptions:
        return PipelineOptions(
            directory,
            size=16,
            variants=2,
            impulse_share=0.2,
            seed=5,
            readers=2,
            workers=2,
        )


if __name__ == "__main__":
    unittest.main()
