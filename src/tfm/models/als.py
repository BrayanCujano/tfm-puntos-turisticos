"""ALS para feedback implícito (Hu, Koren y Volinsky, 2008) en NumPy puro.

Sin dependencias nativas (funciona igual en Windows, Linux y macOS).
Minimiza  sum_ui c_ui (p_ui - x_u·y_i)^2 + reg (sum||x_u||^2 + sum||y_i||^2)
con p_ui = 1 si hubo interacción y c_ui = 1 + alpha·r_ui.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class ImplicitALS:
    """Implementa ALS para interacciones implícitas y permite inferir usuarios nuevos."""
    def __init__(self, factors: int = 64, alpha: float = 40.0, regularization: float = 0.1,
                 iterations: int = 15, seed: int = 42):
        """Inicializa los hiperparámetros y reserva los factores latentes del modelo."""
        self.factors = int(factors)
        self.alpha = float(alpha)
        self.regularization = float(regularization)
        self.iterations = int(iterations)
        self.seed = int(seed)
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self._yty: np.ndarray | None = None

    # ------------------------------------------------------------------ entrenamiento
    def fit(self, R: sp.spmatrix) -> "ImplicitALS":
        """Ajusta alternativamente los factores de usuarios y POIs a partir de la matriz dispersa."""
        R = sp.csr_matrix(R, dtype=np.float64)
        R.data[:] = 1.0
        Rt = R.T.tocsr()
        rng = np.random.default_rng(self.seed)
        n_users, n_items = R.shape
        self.user_factors = rng.normal(0.0, 0.1, (n_users, self.factors))
        self.item_factors = rng.normal(0.0, 0.1, (n_items, self.factors))
        for _ in range(self.iterations):
            self.user_factors = self._solve(R, self.item_factors)
            self.item_factors = self._solve(Rt, self.user_factors)
        # paso final de usuarios: deja user_factors consistentes con los item_factors definitivos
        self.user_factors = self._solve(R, self.item_factors)
        self._yty = None
        return self

    def _solve(self, M: sp.csr_matrix, other: np.ndarray) -> np.ndarray:
        """Resuelve los factores de cada fila manteniendo fijos los factores opuestos."""
        f = other.shape[1]
        # La matriz base incorpora la confianza de todas las interacciones ausentes.
        base = other.T @ other + self.regularization * np.eye(f)
        out = np.zeros((M.shape[0], f))
        indptr, indices = M.indptr, M.indices
        for row in range(M.shape[0]):
            s, e = indptr[row], indptr[row + 1]
            if s == e:  # sin interacciones: factor cero (nunca se recomienda por CF)
                continue
            sub = other[indices[s:e]]
            # Las interacciones observadas añaden confianza y el objetivo implícito es 1.
            A = base + self.alpha * (sub.T @ sub)
            b = (1.0 + self.alpha) * sub.sum(axis=0)
            out[row] = np.linalg.solve(A, b)
        return out

    # ------------------------------------------------------------------ inferencia
    def fold_in(self, item_idx) -> np.ndarray:
        """Factor de un usuario nuevo a partir de los POIs que le gustaron (sin reentrenar)."""
        item_idx = np.asarray(list(item_idx), dtype=int)
        if item_idx.size == 0:
            return np.zeros(self.factors)
        if self._yty is None:
            Y = self.item_factors
            self._yty = Y.T @ Y + self.regularization * np.eye(self.factors)
        sub = self.item_factors[item_idx]
        A = self._yty + self.alpha * (sub.T @ sub)
        b = (1.0 + self.alpha) * sub.sum(axis=0)
        return np.linalg.solve(A, b)

    def scores(self, user_idx) -> np.ndarray:
        """Devuelve las puntuaciones de los usuarios indicados frente a todos los POIs."""
        return self.user_factors[user_idx] @ self.item_factors.T

    # ------------------------------------------------------------------ persistencia
    def load_factors(self, user_factors: np.ndarray, item_factors: np.ndarray) -> "ImplicitALS":
        """Carga factores ya entrenados y actualiza la dimensión latente del modelo."""
        self.user_factors = np.asarray(user_factors, dtype=np.float64)
        self.item_factors = np.asarray(item_factors, dtype=np.float64)
        self.factors = self.item_factors.shape[1]
        self._yty = None
        return self
