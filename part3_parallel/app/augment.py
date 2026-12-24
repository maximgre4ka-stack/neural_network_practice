"""Случайные преобразования изображений."""

from __future__ import annotations

from random import Random

import numpy as np
from PIL import Image

MAX_ANGLE = 25.0
NOISE_LEVEL = 12.0
FLIP_PROBABILITY = 0.5
MAX_PIXEL_VALUE = 255


def add_impulse_noise(
    image: np.ndarray, share: float, random: Random
) -> np.ndarray:
    """Заменить часть пикселей чёрными и белыми точками.

    Цикл намеренно написан на чистом Python: такой код удерживает GIL,
    и на нём видна разница между потоками и процессами.

    :param image: массив (высота, ширина, 3) с типом uint8.
    :param share: доля изменяемых пикселей от 0 до 1.
    :param random: генератор случайных чисел.
    :return: новый массив той же формы.
    """
    height, width, channels = image.shape
    pixels = bytearray(image.tobytes())
    pixels_count = height * width
    colors = (bytes(channels), bytes([MAX_PIXEL_VALUE] * channels))
    for _ in range(int(pixels_count * share)):
        start = int(random.random() * pixels_count) * channels
        pixels[start:start + channels] = colors[random.random() < 0.5]
    return np.frombuffer(bytes(pixels), dtype=np.uint8).reshape(image.shape)


def augment_once(
    image: np.ndarray,
    impulse_share: float,
    array_random: np.random.Generator,
    random: Random,
) -> np.ndarray:
    """Создать один изменённый вариант изображения.

    :param image: массив (высота, ширина, 3) с типом uint8.
    :param impulse_share: доля пикселей с импульсным шумом.
    :param array_random: генератор для операций над массивами.
    :param random: генератор для импульсного шума.
    :return: массив той же формы и типа.
    """
    angle = random.uniform(-MAX_ANGLE, MAX_ANGLE)
    rotated = Image.fromarray(image).rotate(
        angle, resample=Image.Resampling.BICUBIC
    )
    changed = np.asarray(rotated, dtype=np.float32)
    if random.random() < FLIP_PROBABILITY:
        changed = changed[:, ::-1]
    noise = array_random.normal(0.0, NOISE_LEVEL, changed.shape)
    noisy = np.clip(changed + noise, 0, MAX_PIXEL_VALUE).astype(np.uint8)
    return add_impulse_noise(noisy, impulse_share, random)


def augment_image(
    index: int,
    image: np.ndarray,
    variants: int,
    impulse_share: float,
    seed: int,
) -> tuple[int, np.ndarray]:
    """Вернуть исходное изображение вместе с новыми вариантами.

    Генераторы зависят от номера файла, поэтому результат не зависит
    от того, какой процесс и в каком порядке обработал изображение.

    :param index: номер файла.
    :param image: исходное изображение.
    :param variants: число новых вариантов.
    :param impulse_share: доля пикселей с импульсным шумом.
    :param seed: общее зерно случайности.
    :return: номер файла и массив (variants + 1, высота, ширина, 3).
    """
    array_random = np.random.default_rng([seed, index])
    random = Random(f"{seed}-{index}")
    results = [image]
    results.extend(
        augment_once(image, impulse_share, array_random, random)
        for _ in range(variants)
    )
    return index, np.stack(results)
