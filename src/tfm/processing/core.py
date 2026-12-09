"""Paso 3 del flujo: PROCESAMIENTO (filtro k-core, split temporal y matrices dispersas)."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from tfm.config import Paths, get_paths, load_params

log = logging.getLogger(__name__)


def kcore(df: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    """Elimina iterativamente usuarios y POIs con pocas interacciones hasta que ambos cumplan el mínimo."""
    while True:
        n0 = len(df)
        # Cada filtro puede dejar usuarios o POIs por debajo del umbral opuesto.
        df = df[df.groupby("user")["poi"].transform("size") >= min_user]
        df = df[df.groupby("poi")["user"].transform("size") >= min_item]
        if len(df) == n0:
            return df.reset_index(drop=True)


def temporal_leave_last_out(df: pd.DataFrame) -> pd.DataFrame:
    """Por usuario: la última interacción va a 'test', la penúltima a 'val' y el resto a 'train'.

    Dentro de un mismo día el orden es el del archivo (la fecha tiene resolución de día).
    """
    df = df.sort_values(["user", "fecha"], kind="mergesort").reset_index(drop=True)
    desde_el_final = df.groupby("user").cumcount(ascending=False)
    df["split"] = np.where(desde_el_final == 0, "test", np.where(desde_el_final == 1, "val", "train"))
    return df


@dataclass
class Index:
    """Mantiene los identificadores de usuarios y POIs y sus índices de matriz."""
    users: np.ndarray
    items: np.ndarray
    user2idx: dict
    item2idx: dict

    @property
    def n_users(self) -> int:
        """Número de usuarios representados en el índice."""
        return len(self.users)

    @property
    def n_items(self) -> int:
        """Número de POIs representados en el índice."""
        return len(self.items)


def build_index(catalog: pd.DataFrame, interactions: pd.DataFrame) -> Index:
    """Construye mapas de índices estables para usuarios y POIs."""
    users = np.array(sorted(interactions["user"].unique()))
    items = catalog["poi"].to_numpy()
    return Index(users, items, {u: i for i, u in enumerate(users)}, {p: i for i, p in enumerate(items)})


def to_csr(df: pd.DataFrame, idx: Index) -> sp.csr_matrix:
    """Convierte interacciones en una matriz dispersa binaria usuario-POI."""
    rows = df["user"].map(idx.user2idx).to_numpy()
    cols = df["poi"].map(idx.item2idx).to_numpy()
    m = sp.csr_matrix((np.ones(len(df)), (rows, cols)), shape=(idx.n_users, idx.n_items))
    m.data[:] = 1.0  # binaria
    return m


def run(paths: Paths | None = None, params: dict | None = None) -> dict:
    """Filtra interacciones, asigna particiones temporales y guarda catálogo y estadísticas."""
    paths = (paths or get_paths()).ensure()
    params = params or load_params()
    d = params["data"]
    rev = pd.read_parquet(paths.interim / "resenas.parquet", columns=["user", "poi", "rating", "fecha"])
    pois = pd.read_parquet(paths.interim / "pois.parquet")

    pos = rev[rev["rating"] >= d["positive_min_rating"]].reset_index(drop=True)
    core = kcore(pos, d["min_user_interactions"], d["min_item_interactions"])
    if core.empty:
        raise ValueError("El filtro k-core dejó el conjunto vacío; baja min_user/min_item_interactions.")
    split = temporal_leave_last_out(core[["user", "poi", "rating", "fecha"]])

    cat = pois.copy()
    cat["n_pos_total"] = cat["poi"].map(pos.groupby("poi").size()).fillna(0).astype(int)
    cat["n_core"] = cat["poi"].map(core.groupby("poi").size()).fillna(0).astype(int)
    cat["in_core"] = cat["n_core"] > 0

    split.to_parquet(paths.processed / "interacciones_split.parquet", index=False)
    cat.to_parquet(paths.processed / "catalogo.parquet", index=False)

    n_u, n_i = split["user"].nunique(), split["poi"].nunique()
    stats = {
        "positivas_antes_kcore": int(len(pos)),
        "umbral_positivo": d["positive_min_rating"],
        "kcore": [d["min_user_interactions"], d["min_item_interactions"]],
        "interacciones_core": int(len(split)),
        "usuarios_core": int(n_u),
        "pois_core": int(n_i),
        "pois_catalogo": int(len(cat)),
        "dispersion": float(1 - len(split) / (n_u * n_i)),
        "interacciones_train": int((split["split"] == "train").sum()),
        "interacciones_val": int((split["split"] == "val").sum()),
        "interacciones_test": int((split["split"] == "test").sum()),
        "fecha_test_min": str(split.loc[split["split"] == "test", "fecha"].min().date()),
        "fecha_test_max": str(split.loc[split["split"] == "test", "fecha"].max().date()),
    }
    (paths.processed / "estadisticas_proceso.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Procesamiento listo: %s", stats)
    return stats
