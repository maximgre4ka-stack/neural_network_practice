# Часть 3. Параллельная аугментация

```bash
python -m part3_parallel.app.performance --path data/input/images --workers 2
```

Программа сравнивает последовательную, многопоточную и многопроцессорную версии,
проверяет, что их результаты совпадают, и сохраняет `performance_report.json`.
Параметры: `--size`, `--variants`, `--impulse`, `--readers`, `--workers`, `--seed`.

`--impulse` задаёт долю пикселей с импульсным шумом. Этот шум добавляется циклом
на чистом Python, который удерживает GIL. При `--impulse 0` остаются только
операции NumPy и Pillow, которые почти всё время работают без GIL.
