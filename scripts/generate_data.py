"""Создание учебных данных: таблицы, примеры и изображения."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CIRCLE_RADIUS = 6.0
COORDINATE_LIMIT = 10.0
SHAPES = ("circle", "square", "triangle")


def write_csv(path: Path, header: list[str], rows: list) -> None:
    """Записать таблицу в CSV.

    :param path: путь к файлу.
    :param header: заголовки.
    :param rows: строки таблицы.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def create_tables(directory: Path, random: np.random.Generator) -> None:
    """Создать точки плоскости: класс 1 внутри круга, класс 0 снаружи.

    :param directory: каталог данных.
    :param random: генератор случайных чисел.
    """
    points = random.uniform(-COORDINATE_LIMIT, COORDINATE_LIMIT, (500, 2))
    rows = [
        [f"{x:.3f}", f"{y:.3f}", int(np.hypot(x, y) < CIRCLE_RADIUS)]
        for x, y in points
    ]
    header = ["x", "y", "inside"]
    write_csv(directory / "circle.csv", header, rows)
    write_csv(
        directory / "predict.csv", header[:2], [[0, 0], [3, -4], [9, 9]]
    )
    for part in range(3):
        start = part * 100
        write_csv(
            directory / "tables" / f"part_{part + 1}.csv",
            header,
            rows[start:start + 100],
        )


def create_image(
    path: Path, shape: str, side: int, random: np.random.Generator
) -> None:
    """Нарисовать одну фигуру.

    :param path: путь к изображению.
    :param shape: название фигуры.
    :param side: сторона изображения.
    :param random: генератор случайных чисел.
    """
    background = tuple(random.integers(170, 256, 3).tolist())
    color = tuple(random.integers(0, 130, 3).tolist())
    image = Image.new("RGB", (side, side), background)
    draw = ImageDraw.Draw(image)
    half = random.uniform(0.15, 0.3) * side
    center_x, center_y = random.uniform(0.35, 0.65, 2) * side
    box = (
        center_x - half, center_y - half, center_x + half, center_y + half
    )
    if shape == "circle":
        draw.ellipse(box, fill=color)
    elif shape == "square":
        draw.rectangle(box, fill=color)
    else:
        top = (center_x, box[1])
        draw.polygon([top, (box[0], box[3]), box[2:]], fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main() -> None:
    """Создать все учебные данные."""
    parser = argparse.ArgumentParser(description="Учебные данные")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data" / "input"
    )
    parser.add_argument("--images", type=int, default=120)
    parser.add_argument("--side", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    options = parser.parse_args()
    random = np.random.default_rng(options.seed)
    create_tables(options.output, random)
    for number in range(options.images):
        shape = SHAPES[number % len(SHAPES)]
        suffix = "jpg" if number % 4 == 0 else "png"
        name = f"{shape}_{number:03d}.{suffix}"
        path = options.output / "images" / shape / name
        create_image(path, shape, options.side, random)
    broken = options.output / "images" / "broken.png"
    broken.write_text("это не изображение", encoding="utf-8")
    print(f"Данные созданы: {options.output}")


if __name__ == "__main__":
    main()
