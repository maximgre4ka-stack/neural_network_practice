# Часть 2. Подготовка данных

```bash
python -m part2_prepare.app.cli prepare --path data/input/images --ext png,jpg --output data/output/images.npy --size 64
python -m part2_prepare.app.cli prepare --path data/input/tables --ext csv --output data/output/tables.npy
python -m part2_prepare.app.cli doctor
```

Изображения приводятся к одному размеру и делятся на 255. Таблицы с одинаковыми
столбцами объединяются и нормализуются по минимуму и максимуму. Повреждённые
файлы пропускаются с предупреждением.
