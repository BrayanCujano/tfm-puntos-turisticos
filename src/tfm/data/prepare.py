"""Paso 2 del flujo: PREPARACIÓN DE DATOS.

Entrada : data/raw/df_Madrid.pickle   (TripAdvisor, Madrid)
Salida  : data/interim/resenas.parquet, pois.parquet, calidad_datos.json

Qué hace: valida columnas, interpreta fechas en español, anonimiza usuarios (SHA-256 con sal),
elimina datos personales (nombre, ubicación, fotos), deduplica pares usuario-POI y limpia coordenadas.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os

import numpy as np
import pandas as pd

from tfm.config import Paths, get_paths, load_params
from tfm.data.categories import macro_categoria
from tfm.data.dates import parse_fecha_es

log = logging.getLogger(__name__)

COLUMNAS = ["idPOI", "namePOI", "tagsPOI", "locationPOI", "coordenatesPOI",
            "userId", "reviewTitle", "text", "dateReview", "rating"]


def _como_lista(x) -> list[str]:
    """Convierte etiquetas ausentes, únicas o iterables en una lista de texto."""
    if x is None or isinstance(x, float):
        return []
    if isinstance(x, str):
        return [x]
    return [str(t) for t in x]


def _coord(c, i: int) -> float:
    """Extrae una coordenada numérica; devuelve NaN si el valor no es utilizable."""
    try:
        return float(c[i])
    except (TypeError, IndexError, ValueError):
        return np.nan


def run(paths: Paths | None = None, params: dict | None = None) -> dict:
    """Valida, anonimiza y depura reseñas, y guarda el conjunto preparado y su resumen de calidad."""
    paths = (paths or get_paths()).ensure()
    params = params or load_params()
    d = params["data"]
    archivo = paths.raw / d["raw_file"]
    if not archivo.exists():
        raise FileNotFoundError(
            f"No encuentro {archivo}. Copia tus archivos con: python -m tfm init-data --source <carpeta>")

    log.info("Leyendo %s (puede tardar)…", archivo.name)
    df = pd.read_pickle(archivo)
    faltan = [c for c in COLUMNAS if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en {archivo.name}: {faltan}")
    calidad: dict = {"resenas_originales": int(len(df))}

    # --- fechas
    mapa_fechas = {s: parse_fecha_es(s) for s in df["dateReview"].dropna().unique()}
    fecha = df["dateReview"].map(mapa_fechas)

    # --- anonimización: el userId original no sale de este paso
    sal = os.environ.get("TFM_USER_SALT", "tfm-turismo-madrid")
    mapa_usuarios = {u: hashlib.sha256((sal + str(u)).encode()).hexdigest()[:16]
                     for u in df["userId"].dropna().unique()}

    texto = (df["reviewTitle"].fillna("").astype(str) + ". " + df["text"].fillna("").astype(str))
    rev = pd.DataFrame({
        "user": df["userId"].map(mapa_usuarios),
        "poi": df["idPOI"].astype(str),
        "rating": pd.to_numeric(df["rating"], errors="coerce"),
        "fecha": fecha,
        "texto": texto.str.strip().str.slice(0, int(d["max_text_chars"])),
    })
    antes = len(rev)
    rev = rev.dropna(subset=["user", "poi", "rating", "fecha"])
    rev = rev[(rev["rating"] >= 1) & (rev["rating"] <= 5)]
    calidad["descartadas_sin_fecha_o_valoracion"] = int(antes - len(rev))

    rev = rev.sort_values("fecha", kind="mergesort")
    antes = len(rev)
    rev = rev.drop_duplicates(["user", "poi"], keep="last").reset_index(drop=True)
    calidad["pares_usuario_poi_duplicados_eliminados"] = int(antes - len(rev))
    calidad["interacciones_unicas"] = int(len(rev))
    calidad["usuarios"] = int(rev["user"].nunique())
    calidad["rango_fechas"] = [str(rev["fecha"].min().date()), str(rev["fecha"].max().date())]

    # --- catálogo de POIs
    p = df.drop_duplicates("idPOI")
    pois = pd.DataFrame({
        "poi": p["idPOI"].astype(str).values,
        "nombre": p["namePOI"].astype(str).values,
        "tags": [_como_lista(t) for t in p["tagsPOI"]],
        "direccion": p["locationPOI"].fillna("").astype(str).str.strip().values,
        "lat": [_coord(c, 0) for c in p["coordenatesPOI"]],
        "lon": [_coord(c, 1) for c in p["coordenatesPOI"]],
    })
    bb = d["bbox"]
    sin = ~(pois["lat"].between(bb["lat_min"], bb["lat_max"]) & pois["lon"].between(bb["lon_min"], bb["lon_max"]))
    calidad["pois_sin_coordenadas_validas"] = int(sin.sum())
    pois.loc[sin, ["lat", "lon"]] = np.nan
    pois["macro"] = [macro_categoria(t) for t in pois["tags"]]
    pois = pois[pois["poi"].isin(rev["poi"].unique())].sort_values("poi").reset_index(drop=True)
    calidad["pois"] = int(len(pois))
    rev = rev[rev["poi"].isin(pois["poi"])].reset_index(drop=True)

    rev.to_parquet(paths.interim / "resenas.parquet", index=False)
    pois.to_parquet(paths.interim / "pois.parquet", index=False)
    (paths.interim / "calidad_datos.json").write_text(
        json.dumps(calidad, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Preparación lista: %s", calidad)
    return calidad
