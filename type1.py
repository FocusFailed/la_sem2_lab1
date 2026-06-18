# types.py
from typing import List, Tuple

# Основные типы данных
DenseMatrix = List[List[float]]  # Плотная матрица: [[row1], [row2], ...] как в NumPy
Shape = Tuple[int, int]  # Размерность: (rows, cols)
Vector = List[float]  # Вектор: [1.0, 2.0, 3.0]

# Для COO
COOData = List[float]  # Ненулевые значения
COORows = List[int]  # Индексы строк
COOCols = List[int]  # Индексы столбцов

COOArgs = Tuple[COOData, COORows, COOCols, Shape]
