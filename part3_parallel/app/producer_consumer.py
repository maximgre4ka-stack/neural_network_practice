"""Конвейер: поток-производитель, потоки-читатели и пул аугментации."""

from __future__ import annotations

import logging
import multiprocessing
import queue
import threading
from dataclasses import dataclass
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

from part2_prepare.app.scanner import (
    IMAGE_EXTENSIONS,
    find_files,
    read_image,
)

from .augment import MAX_PIXEL_VALUE, augment_image

LOGGER = logging.getLogger(__name__)
WAIT_SECONDS = 0.2
END = None


class PipelineError(Exception):
    """Конвейер завершился с ошибкой."""


@dataclass(frozen=True)
class PipelineOptions:
    """Параметры обработки."""

    directory: Path
    size: int
    variants: int
    impulse_share: float
    seed: int
    readers: int
    workers: int


def read_pixels(path: Path, size: int) -> np.ndarray:
    """Прочитать изображение в компактном формате uint8.

    Такой массив в четыре раза меньше float32, поэтому быстрее
    передаётся между процессами. Делить на 255 нужно перед обучением.

    :param path: путь к файлу.
    :param size: сторона квадрата в пикселях.
    :return: массив (size, size, 3).
    """
    scaled = read_image(path, size) * MAX_PIXEL_VALUE
    return np.rint(scaled).astype(np.uint8)


class SafeCounter:
    """Счётчик, защищённый блокировкой."""

    def __init__(self) -> None:
        """Создать счётчик с нулевым значением."""
        self._value = 0
        self._lock = threading.Lock()

    def increase(self) -> int:
        """Увеличить счётчик на единицу.

        :return: новое значение.
        """
        with self._lock:
            self._value += 1
            return self._value

    @property
    def value(self) -> int:
        """Текущее значение."""
        with self._lock:
            return self._value


class AugmentationPipeline:
    """Читает изображения потоками и аугментирует их в пуле."""

    def __init__(self, options: PipelineOptions, use_processes: bool) -> None:
        """Подготовить очереди и средства синхронизации.

        :param options: параметры обработки.
        :param use_processes: True для пула процессов, False для потоков.
        """
        self.options = options
        self.use_processes = use_processes
        self.files_read = SafeCounter()
        capacity = options.workers * 4
        self._paths: queue.Queue = queue.Queue(maxsize=capacity)
        self._images: queue.Queue = queue.Queue(maxsize=capacity)
        self._free_slots = threading.BoundedSemaphore(capacity)
        self._stop = threading.Event()
        self._result_lock = threading.Lock()
        self._results: dict[int, np.ndarray] = {}
        self._errors: list[BaseException] = []

    def _put(self, target: queue.Queue, item) -> None:
        """Положить элемент, не зависая после аварийной остановки."""
        while not self._stop.is_set():
            try:
                target.put(item, timeout=WAIT_SECONDS)
                return
            except queue.Full:
                continue

    def _get(self, source: queue.Queue):
        """Взять элемент; после аварийной остановки вернуть END."""
        while not self._stop.is_set():
            try:
                return source.get(timeout=WAIT_SECONDS)
            except queue.Empty:
                continue
        return END

    def _fail(self, error: BaseException) -> None:
        with self._result_lock:
            self._errors.append(error)
        self._stop.set()

    def _produce(self) -> None:
        count = 0
        try:
            paths = find_files(self.options.directory, IMAGE_EXTENSIONS)
            for index, path in enumerate(paths):
                self._put(self._paths, (index, path))
                count += 1
        except Exception as error:
            LOGGER.error("Ошибка обхода каталога: %s", error)
            self._fail(error)
        finally:
            for _ in range(self.options.readers):
                self._put(self._paths, END)
        LOGGER.info("В очередь передано путей: %d", count)

    def _read(self) -> None:
        own_count = 0
        try:
            while (item := self._get(self._paths)) is not END:
                index, path = item
                try:
                    image = read_pixels(path, self.options.size)
                except (OSError, ValueError) as error:
                    LOGGER.warning("Пропущен %s: %s", path.name, error)
                    continue
                self._put(self._images, (index, image))
                own_count += 1
                total = self.files_read.increase()
                LOGGER.debug("Прочитан %s, всего %d", path.name, total)
        except Exception as error:
            LOGGER.error("Ошибка чтения: %s", error)
            self._fail(error)
        finally:
            self._put(self._images, END)
        LOGGER.info("Поток прочитал файлов: %d", own_count)

    def _on_result(self, result: tuple[int, np.ndarray]) -> None:
        index, images = result
        with self._result_lock:
            self._results[index] = images
        self._free_slots.release()

    def _on_error(self, error: BaseException) -> None:
        LOGGER.error("Ошибка аугментации: %s", error)
        self._fail(error)
        self._free_slots.release()

    def _create_pool(self):
        if self.use_processes:
            context = multiprocessing.get_context("spawn")
            return context.Pool(self.options.workers)
        return ThreadPool(self.options.workers)

    def _dispatch(self, pool) -> None:
        """Передавать изображения в пул, пока работают читатели."""
        active_readers = self.options.readers
        while active_readers and not self._stop.is_set():
            item = self._get(self._images)
            if item is END:
                active_readers -= 1
                continue
            self._free_slots.acquire()
            index, image = item
            pool.apply_async(
                augment_image,
                (
                    index,
                    image,
                    self.options.variants,
                    self.options.impulse_share,
                    self.options.seed,
                ),
                callback=self._on_result,
                error_callback=self._on_error,
            )

    def run(self) -> np.ndarray:
        """Выполнить обработку и дождаться завершения всех работников.

        :return: массив исходных и новых изображений.
        """
        threads = [threading.Thread(target=self._produce, name="producer")]
        threads.extend(
            threading.Thread(target=self._read, name=f"reader-{number}")
            for number in range(1, self.options.readers + 1)
        )
        pool = self._create_pool()
        try:
            for thread in threads:
                thread.start()
            self._dispatch(pool)
            pool.close()
        except BaseException:
            self._stop.set()
            pool.terminate()
            raise
        finally:
            pool.join()
            for thread in threads:
                if thread.ident is not None:
                    thread.join()
        LOGGER.info("Все потоки и работники пула завершены")
        if self._errors:
            raise PipelineError(str(self._errors[0])) from self._errors[0]
        return _join_results(self._results)


def _join_results(results: dict[int, np.ndarray]) -> np.ndarray:
    if not results:
        raise PipelineError("Не найдено ни одного изображения.")
    return np.concatenate([results[index] for index in sorted(results)])


def run_sequential(options: PipelineOptions) -> np.ndarray:
    """Выполнить ту же работу в одном потоке.

    :param options: параметры обработки.
    :return: массив исходных и новых изображений.
    """
    results = {}
    paths = find_files(options.directory, IMAGE_EXTENSIONS)
    for index, path in enumerate(paths):
        try:
            image = read_pixels(path, options.size)
        except (OSError, ValueError) as error:
            LOGGER.warning("Пропущен %s: %s", path.name, error)
            continue
        results[index] = augment_image(
            index,
            image,
            options.variants,
            options.impulse_share,
            options.seed,
        )[1]
    return _join_results(results)
