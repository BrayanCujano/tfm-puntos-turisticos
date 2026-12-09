"""Representación de contenido de cada POI: categorías de TripAdvisor + texto de sus reseñas.

Texto (TF-IDF) y etiquetas se combinan y se reducen con SVD (LSA); la salida son vectores de norma 1.
Para evitar fuga de información en la evaluación, el texto se construye EXCLUYENDO las reseñas
de los pares (usuario, POI) que se usan para validar o probar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from tfm.features.stopwords_es import STOPWORDS


def build_documents(reviews: pd.DataFrame, catalog: pd.DataFrame,
                    exclude: pd.DataFrame | None = None, max_per_poi: int = 200) -> list[str]:
    """Un documento por POI (en el orden del catálogo): nombre + reseñas más recientes permitidas."""
    r = reviews[["user", "poi", "fecha", "texto"]]
    if exclude is not None and len(exclude):
        malos = set((exclude["user"] + "|" + exclude["poi"]).tolist())
        r = r[~(r["user"] + "|" + r["poi"]).isin(malos)]
    r = r.sort_values("fecha", kind="mergesort").groupby("poi").tail(max_per_poi)
    docs = r.groupby("poi")["texto"].agg(" ".join).to_dict()
    return [f"{n} {n} {docs.get(p, '')}" for p, n in zip(catalog["poi"], catalog["nombre"])]


def fit_embeddings(catalog: pd.DataFrame, docs: list[str], c: dict, seed: int = 42) -> np.ndarray:
    """Ajusta TF-IDF y LSA sobre documentos y devuelve un vector normalizado por POI."""
    tf = TfidfVectorizer(strip_accents="unicode", lowercase=True, stop_words=STOPWORDS,
                         max_features=c["max_features"], min_df=c["min_df"], max_df=c["max_df"],
                         sublinear_tf=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b", dtype=np.float32)
    T = tf.fit_transform(docs)
    # Se concatenan texto y etiquetas antes de reducir ambas señales a un espacio común.
    tags = [list(t) for t in catalog["tags"]]
    G = normalize(CountVectorizer(analyzer=lambda x: x, binary=True).fit_transform(tags).astype(np.float32))
    X = normalize(sp.hstack([c["weight_text"] * T, c["weight_tags"] * G]).tocsr())
    # Limita las dimensiones al rango que permite el tamaño de la matriz.
    n_comp = max(2, min(int(c["svd_dims"]), min(X.shape) - 1))
    E = TruncatedSVD(n_components=n_comp, random_state=seed).fit_transform(X)
    return normalize(E).astype(np.float64)
