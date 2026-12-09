"""Paso 7 del flujo: SUGERENCIAS PERSONALIZADAS (lógica de recomendación para la API).

Carga los artefactos de models/ y ofrece dos modos:
  - usuario existente del conjunto de datos (perfil de ejemplo): ALS + contenido
  - usuario nuevo: a partir de POIs que le gustaron (fold-in de ALS) y/o categorías preferidas
Ambos admiten filtros por categoría y por cercanía a un punto.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from tfm.models.als import ImplicitALS


def _norm(s: str) -> str:
    """Normaliza texto para las búsquedas sin distinguir mayúsculas ni acentos."""
    s = unicodedata.normalize("NFD", str(s).lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def haversine_km(lat0: float, lon0: float, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Calcula la distancia esférica en kilómetros entre un punto y varias coordenadas."""
    p1, p2 = np.radians(lat0), np.radians(lat)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def _mm(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normaliza puntuaciones dentro de la máscara y deja a cero los elementos excluidos."""
    out = np.zeros_like(v, dtype=float)
    if not mask.any():
        return out
    lo, hi = v[mask].min(), v[mask].max()
    if hi > lo:
        out[mask] = (v[mask] - lo) / (hi - lo)
    return out


def _f(x) -> float | None:
    """Convierte un valor finito a float y representa valores ausentes o no finitos como None."""
    return None if x is None or not np.isfinite(x) else float(x)


class Recommender:
    """Carga los artefactos del modelo y ofrece búsqueda y recomendaciones de POIs."""
    def __init__(self, models_dir: str | Path):
        """Carga catálogo, factores, matriz de interacciones y metadatos del modelo."""
        d = Path(models_dir)
        necesarios = ["catalog.parquet", "content_embeddings.npy", "als_item_factors.npy",
                      "als_user_factors.npy", "train_matrix.npz", "users.parquet", "model_card.json"]
        faltan = [n for n in necesarios if not (d / n).exists()]
        if faltan:
            raise FileNotFoundError(f"Faltan artefactos en {d}: {faltan}. Ejecuta: python -m tfm train")
        self.cat = pd.read_parquet(d / "catalog.parquet")
        self.E = np.load(d / "content_embeddings.npy").astype(np.float64)
        self.card = json.loads((d / "model_card.json").read_text(encoding="utf-8"))
        a = self.card["als"]
        self.als = ImplicitALS(a["factors"], a["alpha"], a["regularization"], a["iterations"]).load_factors(
            np.load(d / "als_user_factors.npy"), np.load(d / "als_item_factors.npy"))
        self.R = sp.load_npz(d / "train_matrix.npz").tocsr()
        users = pd.read_parquet(d / "users.parquet")["user"].tolist()
        self.user2idx = {u: i for i, u in enumerate(users)}
        demo = d / "demo_users.json"
        self.demo_users = json.loads(demo.read_text(encoding="utf-8")) if demo.exists() else []

        self.alpha = float(self.card["alpha_hibrido"])
        self.prior = float(self.card.get("popularity_prior", 0.15))
        self.poi2idx = {p: i for i, p in enumerate(self.cat["poi"])}
        self.nombre = self.cat["nombre"].to_numpy()
        self.macro = self.cat["macro"].to_numpy()
        self.in_core = self.cat["in_core"].to_numpy().astype(bool)
        self.pop = self.cat["pop"].to_numpy(dtype=float)
        self.lat = self.cat["lat"].to_numpy(dtype=float)
        self.lon = self.cat["lon"].to_numpy(dtype=float)
        self._nombre_norm = [_norm(n) for n in self.nombre]

    # ------------------------------------------------------------------ catálogo
    def categorias(self) -> list[dict]:
        """Lista las categorías del catálogo que pertenecen al núcleo de interacciones."""
        s = pd.Series(self.macro[self.in_core]).value_counts()
        return [{"categoria": str(k), "n_pois": int(v)} for k, v in s.items()]

    def buscar(self, q: str = "", categoria: str | None = None, limit: int = 15) -> list[dict]:
        """Filtra el catálogo por nombre o categoría y ordena por popularidad."""
        m = self.in_core.copy()
        if categoria:
            m &= self.macro == categoria
        if q.strip():
            qn = _norm(q.strip())
            m &= np.array([qn in n for n in self._nombre_norm])
        ids = np.where(m)[0]
        ids = ids[np.argsort(-self.pop[ids], kind="stable")][:limit]
        return [{"poi": str(self.cat["poi"].iloc[i]), "nombre": str(self.nombre[i]),
                 "categoria": str(self.macro[i]), "n_resenas": int(self.pop[i])} for i in ids]

    def perfil_usuario(self, user_id: str) -> dict:
        """Resume las interacciones y categorías principales de un usuario existente."""
        u = self.user2idx[user_id]
        items = self.R[u].indices
        top = pd.Series(self.macro[items]).value_counts()
        return {"user": user_id, "n_interacciones": int(len(items)),
                "categorias_top": [str(c) for c in top.index[:3]]}

    # ------------------------------------------------------------------ recomendación
    def _razon(self, j: int, ref: np.ndarray, usa_cf: bool, categorias) -> str:
        """Genera una explicación breve basada en similitud, colaboración o popularidad."""
        if ref.size:
            sims = self.E[ref] @ self.E[j]
            r = int(np.argmax(sims))
            if sims[r] >= 0.25:
                return f"Parecido a «{self.nombre[ref[r]]}»"
        if usa_cf:
            return "Gusta a viajeros con gustos como los tuyos"
        if categorias:
            return f"Muy valorado en {self.macro[j]}"
        return "Muy popular entre los viajeros"

    def recommend(self, *, user_id: str | None = None, liked: list[str] | None = None,
                  categorias: list[str] | None = None, lat: float | None = None, lon: float | None = None,
                  radio_km: float | None = None, k: int = 10, incluir_cola_larga: bool = False) -> dict:
        """Combina señales de afinidad y filtros para devolver los POIs mejor puntuados."""
        n = len(self.cat)
        seen = np.zeros(n, dtype=bool)
        ref = np.array([], dtype=int)
        x = None
        if user_id is not None:
            u = self.user2idx[user_id]  # KeyError si no existe
            ref = self.R[u].indices
            x = self.als.user_factors[u]
        elif liked:
            ref = np.unique([self.poi2idx[p] for p in liked if p in self.poi2idx]).astype(int)
            if ref.size:
                x = self.als.fold_in(ref)
        seen[ref] = True

        # El catálogo completo se habilita solo cuando se solicita incluir la cola larga.
        cand = np.ones(n, bool) if incluir_cola_larga else self.in_core.copy()
        cand &= ~seen
        if categorias:
            cand &= np.isin(self.macro, categorias)
        dist = None
        if lat is not None and lon is not None:
            dist = haversine_km(lat, lon, self.lat, self.lon)
            if radio_km:
                cand &= np.nan_to_num(dist, nan=np.inf) <= radio_km
        if not cand.any():
            return {"items": [], "usa_colaborativo": False, "candidatos": 0}

        usa_cf = x is not None and float(np.linalg.norm(x)) > 0
        cf = self.als.item_factors @ x if usa_cf else None

        prof = None
        if ref.size:
            prof = self.E[ref].mean(axis=0)
        elif categorias:
            base = np.where(self.in_core & np.isin(self.macro, categorias))[0]
            if base.size:
                prof = self.E[base[np.argsort(-self.pop[base])[:20]]].mean(axis=0)
        content = None
        if prof is not None and np.linalg.norm(prof) > 0:
            content = self.E @ (prof / np.linalg.norm(prof))

        # La popularidad se usa como respaldo cuando no hay historial para inferir afinidad.
        logpop = _mm(np.log1p(self.pop), cand)
        if usa_cf and content is not None:
            score = self.alpha * _mm(cf, cand) + (1 - self.alpha) * _mm(content, cand)
        elif usa_cf:
            score = _mm(cf, cand)
        elif content is not None:  # arranque en frío: contenido + prior de popularidad
            score = (1 - self.prior) * _mm(content, cand) + self.prior * logpop
        else:
            score = logpop

        ids = np.where(cand)[0]
        top = ids[np.argsort(-score[ids], kind="stable")][: int(k)]
        items = []
        for j in top:
            items.append({
                "poi": str(self.cat["poi"].iloc[j]), "nombre": str(self.nombre[j]),
                "categoria": str(self.macro[j]), "etiquetas": [str(t) for t in self.cat["tags"].iloc[j]],
                "direccion": str(self.cat["direccion"].iloc[j]),
                "lat": _f(self.lat[j]), "lon": _f(self.lon[j]),
                "afinidad": round(float(score[j]), 3),
                "distancia_km": None if dist is None else (None if not np.isfinite(dist[j]) else round(float(dist[j]), 2)),
                "n_resenas": int(self.pop[j]),
                "razon": self._razon(int(j), ref, usa_cf, categorias),
            })
        return {"items": items, "usa_colaborativo": bool(usa_cf), "candidatos": int(cand.sum())}
