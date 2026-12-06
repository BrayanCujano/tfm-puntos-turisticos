"""Puntuaciones de los modelos: popularidad, contenido e híbrido."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def popularity(R: sp.csr_matrix) -> np.ndarray:
    """Nº de interacciones por POI."""
    return np.asarray(R.sum(axis=0)).ravel().astype(float)


def content_scores(R: sp.csr_matrix, E: np.ndarray) -> np.ndarray:
    """Perfil de cada usuario = media de los vectores de contenido de sus POIs; puntuación = coseno.

    E debe tener filas normalizadas (norma 1). Usuarios sin historial reciben puntuación 0.
    """
    P = np.asarray(R @ E)
    norm = np.linalg.norm(P, axis=1, keepdims=True)
    P = np.divide(P, norm, out=np.zeros_like(P), where=norm > 0)
    return P @ E.T


def minmax_rows(S: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Normaliza cada fila a [0, 1] usando solo las columnas válidas. Las no válidas quedan en 0."""
    lo = np.where(valid, S, np.inf).min(axis=1, keepdims=True)
    hi = np.where(valid, S, -np.inf).max(axis=1, keepdims=True)
    lo = np.where(np.isfinite(lo), lo, 0.0)
    hi = np.where(np.isfinite(hi), hi, 1.0)
    rango = np.where(hi > lo, hi - lo, 1.0)
    return np.where(valid, (S - lo) / rango, 0.0)


def hybrid(cf: np.ndarray, content: np.ndarray, alpha: float, valid: np.ndarray) -> np.ndarray:
    """alpha · CF + (1 - alpha) · contenido, ambos normalizados por usuario."""
    return alpha * minmax_rows(cf, valid) + (1.0 - alpha) * minmax_rows(content, valid)
