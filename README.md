# Практическая работа «Основы нейронных сетей»

Проект состоит из трёх частей:

1. `part1_mlp` — нейронная сеть на NumPy с консольным меню.
2. `part2_prepare` — утилита подготовки данных и проверки окружения.
3. `part3_parallel` — многопоточное чтение и многопроцессорная аугментация.

## Установка

Нужен Python 3.9 или новее. Все команды выполняются из корня проекта.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_data.py
```

## Запуск

```bash
python -m part1_mlp.app.main
python -m part2_prepare.app.cli doctor
python -m part2_prepare.app.cli prepare --path data/input/images --ext png,jpg --output data/output/images.npy
python -m part3_parallel.app.performance --path data/input/images
```

## Настройки

Значения берутся в таком порядке: аргументы командной строки, переменные
окружения, файл `.env`, значения по умолчанию. Пример находится в `.env.example`.

## Проверка

```bash
python -m unittest
flake8 .
```
