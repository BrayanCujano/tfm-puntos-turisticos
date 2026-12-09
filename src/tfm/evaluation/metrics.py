"""Métricas de ranking para recomendación (protocolo leave-one-out con ranking completo, sin muestreo)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def rank_targets(scores: np.ndarray, seen: sp.csr_matrix, target: np.ndarray,
                 universe: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Posición (0 = mejor) del POI objetivo de cada usuario entre los POIs candidatos no vistos.

    Los empates se rompen al azar con un ruido ínfimo. Devuelve (rank, S) donde S es la matriz
    de puntuaciones con los excluidos en -inf (se reutiliza para cobertura y novedad).
    """
    n = scores.shape[0]
    # El ruido reproducible evita que los empates dependan del orden de los POIs.
    S = scores.astype(np.float64) + rng.uniform(0.0, 1e-9, scores.shape)
    # Se excluyen lo no evaluable y lo ya visto, pero se conserva el objetivo.
    excluir = ~universe[None, :] | (seen.toarray() > 0)
    excluir[np.arange(n), target] = False
    S[excluir] = -np.inf
    t = S[np.arange(n), target]
    rank = (S > t[:, None]).sum(axis=1)
    return rank, S


def _hr_ndcg(rank: np.ndarray, ks: list[int]) -> dict:
    """Calcula HR y NDCG para los rangos dados, además del MRR global."""
    out = {}
    for k in ks:
        hit = rank < k
        out[f"HR@{k}"] = float(hit.mean())
        out[f"NDCG@{k}"] = float((hit / np.log2(rank + 2)).mean())
    out["MRR"] = float((1.0 / (rank + 1)).mean())
    return out


def evaluate_scores(scores: np.ndarray, seen: sp.csr_matrix, target: np.ndarray, universe: np.ndarray,
                    ks: list[int], main_k: int, item_share: np.ndarray, head_items: np.ndarray,
                    seed: int = 0) -> dict:
    """Métricas globales, por segmento (cabeza / cola larga del POI objetivo), cobertura y novedad."""
    rng = np.random.default_rng(seed)
    rank, S = rank_targets(scores, seen, target, universe, rng)
    res = _hr_ndcg(rank, ks)

    en_cabeza = head_items[target]
    for nombre, m in (("cabeza", en_cabeza), ("cola", ~en_cabeza)):
        if m.any():
            sub = _hr_ndcg(rank[m], [main_k])
            res[f"HR@{main_k}_{nombre}"] = sub[f"HR@{main_k}"]
            res[f"NDCG@{main_k}_{nombre}"] = sub[f"NDCG@{main_k}"]
            res[f"n_{nombre}"] = int(m.sum())

    top = np.argpartition(-S, main_k, axis=1)[:, :main_k]
    res[f"cobertura@{main_k}"] = float(len(np.unique(top)) / max(1, int(universe.sum())))
    p = np.clip(item_share[top], 1e-9, None)
    res[f"novedad@{main_k}"] = float((-np.log2(p)).mean())
    res["n_usuarios"] = int(len(target))
    return res
