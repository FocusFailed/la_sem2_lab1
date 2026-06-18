
from typing import List
from base import *
from type1 import *
from Dense import *

#### Easy level

def gauss_solver(A: 'Matrix', b: 'Matrix') -> List['Matrix']:
    """
    Вход:
        A: матрица коэффициентов (n×n). Используется класс Matrix из предыдущей
        лабораторной работы
        b: вектор правых частей (n×1)
    Выход:
        list[Matrix]: список базисных векторов решения системы
    Raises:
        ValueError: если система несовместна
    """

    A: 'Dense' = A
    b: 'Dense' = b
    ans = []

    ext: 'Dense' = A.stack(b)
    start = 0
    for c in range(ext.shape[1] - 1):
        if start == ext.shape[0]:
            break

        max_elem = ext.data[start][c]
        max_r = start
        for r in range(start, ext.shape[0]):
            cur_elem = ext.data[r][c]

            if abs(cur_elem) > abs(max_elem):
                max_elem = cur_elem
                max_r = r

        ext = ext.change(start, max_r, 'row')
        if abs(ext.data[start][c]) < 1e-5:
            continue

        for r in range(start + 1, ext.shape[0]):
            k = ext.data[r][c] / ext.data[start][c]

            for i in range(ext.shape[1]):
                ext.data[r][i] -=  k * ext.data[start][i]
        
        start += 1
        

    for r in range(ext.shape[0] - 1, -1, -1):
        s = 0
        k = 1
        k_r = 1
        first_c = 0
        for c in range(ext.shape[1] - 1):
            if abs(ext.data[r][c]) > 1e-5:
                k = 1 / ext.data[r][c]
                first_c = c
                break
            s +=1

        if s == ext.shape[1] - 1:
            continue

        for c in range(ext.shape[1]):
            ext.data[r][c] *= k

        for i in range(r - 1, -1, -1):
            k_r = ext.data[i][first_c]
            for j in range(first_c, ext.shape[1]):
                ext.data[i][j] -= k_r * ext.data[r][j]
            
    for r in range(ext.shape[0]):
        s = 0
        for c in range(A.shape[1]):
            if abs(ext.data[r][c]) < 1e-5:
                s += 1
        
        if s == A.shape[1] and abs(ext.data[r][-1]) > 1e-5:
            raise ValueError("Cистема несовместна")


    is_zero_b = all(abs(x) < 1e-7 for row in b.data for x in row)
    
    if not is_zero_b:
        basis = []
        free = []
        for r in range(ext.shape[0]):
            for c in range(ext.shape[1] - 1):
                if abs(ext.data[r][c] - 1) < 1e-5:
                    basis.append(c)
                    break

        for i in range(ext.shape[1] - 1):
            if i not in basis:
                free.append(i)

        x0 = [0.0] * (ext.shape[1] - 1)
        for i in range(len(basis)):
            basis_col = basis[i]
            x0[basis_col] = ext.data[i][-1]
        
        x0 = Dense([x0]).transpose()
        ans.append(x0)

        for i in range(len(free)):
            free_col = free[i]
            x_i = [0.0] * (ext.shape[1] - 1)
            x_i[free_col] = 1.0
            for r in range(len(basis)):
                x_i[basis[r]] = -ext.data[r][free_col] + 0.0

            x_i = Dense([x_i]).transpose()
            ans.append(x_i)

    else:
        basis = []
        free = []
        for r in range(ext.shape[0]):
            for c in range(ext.shape[1] - 1):
                if abs(ext.data[r][c]) > 1e-5:
                    basis.append(c)
                    break

        for i in range(ext.shape[1] - 1):
            if i not in basis:
                free.append(i)

        if free == []:
            return [Dense([[0.0] for _ in range(ext.shape[1] - 1)])]
        
        for i in range(len(free)):
            free_col = free[i]
            x_i = [0.0] * (ext.shape[1] - 1)
            x_i[free_col] = 1.0
            for r in range(len(basis) - 1, -1, -1):
                basis_col = basis[r]
                sum_val = 0
                for c in range(basis_col + 1, ext.shape[1] - 1):
                    sum_val += ext.data[r][c] * x_i[c]
                
                x_i[basis_col] = -sum_val / ext.data[r][basis_col]

            x_i = Dense([x_i]).transpose()
            ans.append(x_i)

    return ans



def ShowAns(list: List['Dense']):
    for matrix in list:
        for r in matrix.data:
            rounded_row = [round(val, 9) for val in r]
            print(rounded_row)
        print("\n")




def center_data(X: 'Matrix') -> 'Matrix':
    """
    Вход: матрица данных X (n×m)
    Выход: центрированная матрица X_centered (n×m)
    """
    
    X: 'Dense' = X
    new_data = [[X.data[r][c] for c in range(X.shape[1])] for r in range(X.shape[0])]
    for c in range(X.shape[1]):
        mean = 0
        for r in range(X.shape[0]):
            mean += new_data[r][c]
        
        mean /= X.shape[0]
        for r in range(X.shape[0]):
            new_data[r][c] -= mean
    
    return Dense(new_data)




def covariance_matrix(X_centered: 'Matrix') -> 'Matrix':
    """
    Вход: центрированная матрица X_centered (n×m)
    Выход: матрица ковариаций C (m×m)
    """

    X_c: 'Dense' = X_centered
    k = 1 / (X_c.shape[0] - 1)
    return (X_c.transpose() @ X_c) * k


#### Normal level

def find_eigenvalues(C: 'Matrix', tol: float = 1e-6) -> List[float]:
    """
    Вход:
        C: матрица ковариаций (m×m)
        tol: допустимая погрешность
    Выход: список вещественных собственных значений
    """

    ans = []
    C: 'Dense' = C
    def f(lam):
        data = [[C.data[r][c] for c in range(C.shape[1])] for r in range(C.shape[0])]
        for i in range(C.shape[0]):
            data[i][i] -= lam
        return Dense(data).det()
    
    trace = 0
    for i in range(C.shape[0]):
        trace += C.data[i][i]

    step = trace / (C.shape[1] * 1000)
    for i in range(C.shape[1] * 1000):
        start = i * step
        end = (i + 1) * step

        val_s = f(start)
        val_e = f(end)
        if val_e * val_s <= 0:
            while abs(end - start) > tol:
                center = (start + end) / 2
                val_c = f(center)

                if abs(val_c) < tol:
                    start = center
                    break

                if val_s * val_c < 0:
                    end = center
                    val_e = val_c

                elif val_c * val_e < 0:
                    start = center
                    val_s = val_c

            ans.append((start + end) / 2)


    return sorted(list(set(ans)), reverse=True)
    


def find_eigenvectors(C: 'Matrix', eigenvalues: List[float]) -> List['Matrix']:
    """
    Вход:
        C: матрица ковариаций (m×m)
        eigenvalues: список собственных значений
    Выход: список собственных векторов (каждый вектор - объект Matrix)
    """

    ans = []
    C: 'Dense' = C
    zero_v = Dense([[0.0] for _ in range(C.shape[0])])
    for lam in eigenvalues:
        work_data = [[C.data[r][c] for c in range(C.shape[1])] for r in range(C.shape[0])]
        for i in range(C.shape[0]):
            work_data[i][i] -= lam
        
        work_m = Dense(work_data)
        sv_i = gauss_solver(work_m, zero_v)

        for vec in sv_i:
            is_zero_vector = all(abs(row[0]) < 1e-4 for row in vec.data)
            if not is_zero_vector:
                ans.append(vec)
                break

    return ans




def explained_variance_ratio(eigenvalues: List[float], k: int) -> float:
    """
    Вход:
    eigenvalues: список собственных значений
    k: число компонент
    Выход: доля объяснённой дисперсии
    """
    
    sorted_eig = sorted(list(eigenvalues), reverse=True)
    numerator = 0
    for i in range(k):
        numerator += sorted_eig[i]
    
    denominator = 0
    for i in range(len(sorted_eig)):
        denominator += sorted_eig[i]

    return numerator / denominator


#### Hard level

def pca(X: 'Matrix', k: int) -> Tuple['Matrix', float]:
    """
    Вход:
        X: матрица данных (n×m)
        k: число главных компонент
    Выход:
        X_proj: проекция данных (n×k)
        : доля объяснённой дисперсии
    """
    
    X_cent = center_data(X)
    Cov = covariance_matrix(X_cent)
    eig_vals = find_eigenvalues(Cov)
    eig_vecs: List[Dense] = find_eigenvectors(Cov, eig_vals)

    first_vec: Dense = eig_vecs[0].e_normalize()
    V_mat: Dense = Dense([[first_vec.data[r][c] for c in range(first_vec.shape[1])] for r in range(first_vec.shape[0])])

    for i in range(1, k):
        cur_vec = eig_vecs[i].e_normalize()
        V_mat = V_mat.stack(cur_vec)

    X_proj = X_cent @ V_mat
    frac = explained_variance_ratio(eig_vals, k)

    return X_proj, frac




from matplotlib.figure import Figure
import matplotlib.pyplot as plt

def plot_pca_projection(X_proj: 'Matrix') -> Figure:
    """
    Вход: проекция данных X_proj (n×2)
    Выход: объект Figure из Matplotlib
    """

    X_proj: Dense = X_proj
    fig = Figure()
    ax = fig.add_subplot(111)

    x_coords = []
    y_coords = []
    for i in range(X_proj.shape[0]):
        x_coords.append(X_proj.data[i][0])
        y_coords.append(X_proj.data[i][1])

    ax.scatter(x_coords, y_coords)
    ax.set_title("PCA Projection (k=2)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.5)
    
    return fig




def reconstruction_error(X_orig: 'Matrix', X_recon: 'Matrix') -> float:
    """
    Вход:
        X_orig: исходные данные (n×m)
        X_recon: восстановленные данные (n×m)
    Выход: среднеквадратическая ошибка MSE
    """
    
    X_orig: Dense = X_orig
    X_recon: Dense = X_recon

    mse = 0
    for i in range(X_orig.shape[0]):
        for j in range(X_orig.shape[1]):
            mse += (X_orig.data[i][j] - X_recon.data[i][j]) ** 2

    return mse * (1 / (X_orig.shape[0] * X_orig.shape[1]))




#### Expert level

def auto_select_k(eigenvalues: List[float], threshold: float = 0.95) -> int:
    """
    Вход:
        eigenvalues: список собственных значений
        threshold: порог объяснённой дисперсии
    Выход: оптимальное число главных компонент k
    """
    
    denom = sum(eigenvalues)
    m = len(eigenvalues)
    for k in range(m):
        numer = 0
        for i in range(k + 1):
            numer += eigenvalues[i]

        new_val = numer / denom
        if new_val >= threshold:
            return k + 1
                

def auto_k_pca(X: 'Matrix') -> Tuple['Matrix', float]:
    """
    Вход:
        X: матрица данных (n×m)
    Выход:
        X_proj: проекция данных (n×k)
        : доля объяснённой дисперсии
    """
    X_cent = center_data(X)
    Cov = covariance_matrix(X_cent)
    eig_vals = find_eigenvalues(Cov)
    eig_vecs: List[Dense] = find_eigenvectors(Cov, eig_vals)
    if not eig_vecs:
            m = Cov.shape[1]
            eig_vecs = [Dense([[1.0 if r == idx else 0.0] for r in range(m)]) for idx in range(m)]
    k = auto_select_k(eig_vals)

    first_vec: Dense = eig_vecs[0].e_normalize()
    V_mat: Dense = Dense([[first_vec.data[r][c] for c in range(first_vec.shape[1])] for r in range(first_vec.shape[0])])

    for i in range(1, k):
        cur_vec = eig_vecs[i].e_normalize()
        V_mat = V_mat.stack(cur_vec)

    X_proj = X_cent @ V_mat
    frac = explained_variance_ratio(eig_vals, k)

    return X_proj, frac




from math import isnan, nan
def handle_missing_values(X: 'Matrix') -> 'Matrix':
    """
    Вход: матрица данных X (n×m) с возможными NaN
    Выход: матрица данных X_filled (n×m) без NaN
    """
    
    X: Dense = X

    col_means = []
    for j in range(X.shape[1]):
        num_vals = 0
        sum = 0
        for i in range(X.shape[0]):
            if isnan(X.data[i][j]):
                sum += 0
            else:
                num_vals += 1
                sum += X.data[i][j]
        col_means.append(sum / num_vals)
                

    new_data = [[X.data[r][c] for c in range(X.shape[1])] for r in range(X.shape[0])]
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            if isnan(X.data[i][j]):
                new_data[i][j] = col_means[j]

    return Dense(new_data)


import random as rd
def add_noise_and_compare(X: 'Matrix', noise_level: float = 0.1):
    """
    Вход:
        X: матрица данных (n×m)
        noise_level: уровень шума (доля от стандартного отклонения)
    Выход: результаты PCA до и после добавления шума.
    В этом задании можете проявить творческие способности, поэтому выходные данные не
    типизированы.,→
    """
    
    X: Dense = X
    R_mat = Dense([[rd.normalvariate(0, 1) for i in range(X.shape[1])] for j in range(X.shape[0])])


    col_means = []
    for j in range(X.shape[1]):
        sum = 0
        for i in range(X.shape[0]):
            sum += X.data[i][j]
        col_means.append(sum / X.shape[0])
                
    col_sigmas = []
    for j in range(X.shape[1]):
        sum = 0
        for i in range(X.shape[0]):
            sum += (X.data[i][j] - col_means[j]) ** 2
        col_sigmas.append((sum / (X.shape[0] - 1)) ** 0.5)
    
    noise_data = []
    for i in range(X.shape[0]):
        row = []
        for j in range(X.shape[1]):
            noise_val = X.data[i][j] + R_mat.data[i][j] * col_sigmas[j] * noise_level
            row.append(noise_val)
        noise_data.append(row)
    
    X_noise = Dense(noise_data)

    clear_pca: Tuple[Dense, float] = auto_k_pca(X)
    noise_pca: Tuple[Dense, float] = auto_k_pca(X_noise)

    diff_v = clear_pca[0] + noise_pca[0].__mul__(-1)
    return clear_pca, noise_pca, diff_v



# Таблица сравнения для 3 разных запусков на матрице
# $$
# \begin{pmatrix}
# 10.0 & 0.5\\
# 11.0 & 0.6\\
# 12.0 & 0.4\\
# 13.0 & 0.5\\
# \end{pmatrix}
# $$
#
# | Номер эксперимента | Чистые данные | Зашумленные данные | Разница результатов |
# | :---: | :--- | :--- | :--- |
# | **Эксперимент 1** | `[-0.030114]`<br>`[ 0.089982]`<br>`[-0.089982]`<br>`[ 0.030114]` | `[-0.026365]`<br>`[ 0.086104]`<br>`[-0.093976]`<br>`[ 0.034237]` | `[-0.003750]`<br>`[ 0.003878]`<br>`[ 0.003994]`<br>`[-0.004123]` |
# | **Эксперимент 2** | `[-0.030114]`<br>`[ 0.089982]`<br>`[-0.089982]`<br>`[ 0.030114]` | `[-0.028646]`<br>`[ 0.081407]`<br>`[-0.087970]`<br>`[ 0.035208]` | `[-0.001468]`<br>`[ 0.008575]`<br>`[-0.002012]`<br>`[-0.005094]` |
# | **Эксперимент 3** | `[-0.030114]`<br>`[ 0.089982]`<br>`[-0.089982]`<br>`[ 0.030114]` | `[-1.413387]`<br>`[-0.501580]`<br>`[ 0.397051]`<br>`[ 1.517916]` | `[ 1.383272]`<br>`[ 0.591562]`<br>`[-0.487033]`<br>`[-1.487801]` |
#
#
#
#
# 1. Алгоритм максимизирует дисперсию. Признак с большими значениями доминирует над признаком с малыми значениями. Вследствии этого PCA фактически видит только одномерный сдвиг по первому признаку. Без нормализации, закономерности второго признака полностью игнорируются.
# 2. При малом шуме координаты проекции изменяются незначительно. Вследствии этого структура и взаимное расположение точек на графике сохраняются. Алгоритм PCA математически устойчив к слабому шуму.
# 3. В чистых данных точки проецировались под углом, который сильно сжимал их координаты. Сильный шум изменил геометрию облака точек, в результате чего главная компонента развернулась вдоль направления их максимальной геометрической вытянутости, резко увеличив разброс финальных координат. Вследствии этого значения проекции резко выросли


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def load_dataset(dataset_name):
    with open(dataset_name, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    if not lines or len(lines) < 2:
        return [], []

    first_data_line = lines[1].split(',')
    
    mask = []
    for i, val in enumerate(first_data_line[:-1]): 
        val_clean = val.strip()
        try:
            float(val_clean)
            mask.append(i)
        except ValueError:
            continue

    dt = []
    target_data = []
    for line in lines[1:]:
        parts = line.split(',')
        
        target_data.append(float(parts[-1].strip())) 
        
        row = []
        for idx in mask:                
            val = parts[idx].strip()
            if val == '':
                row.append(nan)
            else:
                row.append(float(val))
        dt.append(row)
    
    return dt, target_data


def apply_pca_to_dataset(dataset_name: str, k: int) -> Tuple['Matrix', float]:
    """
    Вход:
        dataset_name: название датасета
        k: число главных компонент
    Выход: кортеж (проекция данных, качество модели)
    """
    dt, target_data = load_dataset(dataset_name)
    
    X_m = Dense(dt)
    X_filled = handle_missing_values(X_m)
    

    X_train, X_test, y_train, y_test = train_test_split(X_filled.data, target_data, test_size=0.2, random_state=42)
    
    model_baseline = LinearRegression()
    model_baseline.fit(X_train, y_train)
    preds_before = model_baseline.predict(X_test)
    quality_before = r2_score(y_test, preds_before)
    
    try:
        X_proj, _ = pca(X_filled, k)
    except Exception:    
        raise ValueError("Невозможно провести PCA")

    X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(X_proj.data, target_data, test_size=0.2, random_state=42)
    
    model_pca = LinearRegression()
    model_pca.fit(X_train_pca, y_train_pca)
    preds_after = model_pca.predict(X_test_pca)
    quality_after = r2_score(y_test_pca, preds_after)

    return X_proj, quality_before, quality_after
