"""Собственные исключения части 1."""


class PracticeError(Exception):
    """Базовый класс ошибок, которые показываются пользователю."""


class InvalidLayerSizeError(PracticeError):
    """Размеры слоёв заданы неверно."""


class UnknownActivationError(PracticeError):
    """Запрошена неизвестная функция активации."""


class MismatchedDataError(PracticeError):
    """Размерность данных не совпадает с размерностью сети."""


class DatasetError(PracticeError):
    """Файл с данными не найден или содержит некорректные значения."""


class WeightsFileError(PracticeError):
    """Файл весов не найден или повреждён."""


class InvalidParameterError(PracticeError):
    """Недопустимое значение параметра обучения или ввода."""


class NotReadyError(PracticeError):
    """Действие требует сеть или данные, которых ещё нет."""
