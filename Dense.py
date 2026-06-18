from type1 import *
from base import *


class Dense(Matrix):

    def __init__(self, data):
        self.data = data
        rows = len(data)
        cols = len(data[0])
        self.shape = [rows, cols]


    def _add_impl(self, other: 'Dense'):
        new_data = [[self.data[r][c] for c in range(self.shape[1])] for r in range(self.shape[0])]
        for r in range(self.shape[0]):
            for c in range(self.shape[1]):
                new_data[r][c] += other.data[r][c]

        return Dense(new_data)
    

    def _mul_impl(self, scalar):
        new_data = [[self.data[r][c] for c in range(self.shape[1])] for r in range(self.shape[0])]
        for r in range(self.shape[0]):
            for c in range(self.shape[1]):
                new_data[r][c] *= scalar

        return Dense(new_data)


    def _matmul_impl(self, other: 'Dense'):
        new_data = [[0] * other.shape[1] for _ in range(self.shape[0])]
        for m in range(self.shape[0]):
            for k in range(other.shape[1]):
                x = 0
                for n in range(self.shape[1]):
                    x += self.data[m][n] * other.data[n][k]
                new_data[m][k] = x

        return Dense(new_data)


    def transpose(self):
        new_data = [[0] * self.shape[0] for _ in range(self.shape[1])]

        for r in range(self.shape[0]):
            for c in range(self.shape[1]):
                new_data[c][r] = self.data[r][c]

        return Dense(new_data)


    def to_dense(self):
        return self


    def stack(self, other: 'Dense'):
        if self.shape[0] != other.shape[0]:
            raise ValueError("Несовместимые размерности для склейки")
        
        new_data = [[self.data[r][c] for c in range(self.shape[1])] for r in range(self.shape[0])]

        for r in range(self.shape[0]):
            for c in range(other.shape[1]):
                new_data[r].append(other.data[r][c])

        return Dense(new_data)
    

    def change(self, i, j, how):
        if how == 'row':
            new_data = [[self.data[r][c] for c in range(self.shape[1])] for r in range(self.shape[0])]
            new_data[i], new_data[j] = new_data[j], new_data[i]
            return Dense(new_data)

        if how == 'col':
            t_matrix = self.transpose()
            new_data = [[t_matrix.data[r][c] for c in range(t_matrix.shape[1])] for r in range(t_matrix.shape[0])]
            new_data[i], new_data[j] = new_data[j], new_data[i]
            return Dense(new_data).transpose()
        
        raise ValueError("Некорректный параметр \'how\'")


    def det(self):
        if self.shape[0] != self.shape[1]:
            raise ValueError("Матрица не квадратная")
        
        new_data = [[self.data[r][c] for c in range(self.shape[1])] for r in range(self.shape[0])]
        new_m = Dense(new_data)
        ch_f = 1
        ans = 1
        start = 0
        for c in range(new_m.shape[1]):
            if start == new_m.shape[0]:
                break

            max_elem = new_m.data[start][c]
            max_r = start
            for r in range(start, new_m.shape[0]):
                cur_elem = new_m.data[r][c]

                if abs(cur_elem) > abs(max_elem):
                    max_elem = cur_elem
                    max_r = r

            new_m = new_m.change(start, max_r, 'row')
            if start != max_r:
                ch_f *= -1
            if abs(new_m.data[start][c]) < 1e-9:
                continue

            for r in range(start + 1, new_m.shape[0]):
                k = new_m.data[r][c] / new_m.data[start][c]

                for i in range(new_m.shape[1]):
                    new_m.data[r][i] -=  k * new_m.data[start][i]
            
            start += 1

        for i in range(new_m.shape[0]):
            ans *= new_m.data[i][i]

        return ans * ch_f
        
    def e_norm(self):
        sum = 0
        for r in range(self.shape[0]):
            for c in range(self.shape[1]):
                sum += self.data[r][c] ** 2
        
        sum = sum ** 0.5
        return sum

    def e_normalize(self):
        sum = self.e_norm()
        new_data = [[self.data[r][c] for c in range(self.shape[1])] for r in range(self.shape[0])]
        return Dense(new_data)._mul_impl(1 / sum)

