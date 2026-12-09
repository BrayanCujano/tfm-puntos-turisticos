"""Paso 4 del flujo: ANÁLISIS DE PATRONES Y RELACIONES.

Genera figuras (PNG) y tablas (CSV) en reports/ listas para el documento del TFM.
"""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tfm.config import Paths, get_paths, load_params  # noqa: E402

log = logging.getLogger(__name__)
AZUL, GRIS = "#2b6cb0", "#a0aec0"
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def _guardar(fig, paths: Paths, nombre: str) -> None:
    """Ajusta el diseño, guarda una figura en informes y libera sus recursos."""
    fig.tight_layout()
    fig.savefig(paths.figures / nombre, dpi=150)
    plt.close(fig)


def run(paths: Paths | None = None, params: dict | None = None) -> list[str]:
    """Genera gráficos y tablas descriptivas a partir de las reseñas y el catálogo."""
    paths = (paths or get_paths()).ensure()
    params = params or load_params()
    rev = pd.read_parquet(paths.interim / "resenas.parquet", columns=["user", "poi", "rating", "fecha"])
    cat = pd.read_parquet(paths.processed / "catalogo.parquet")
    macro = cat.set_index("poi")["macro"]
    rev["macro"] = rev["poi"].map(macro)
    hechas = []

    # 1) Reseñas por año
    por_anio = rev.groupby(rev["fecha"].dt.year).size()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(por_anio.index.astype(str), por_anio.values, color=AZUL)
    ax.set_title("Reseñas por año"); ax.set_ylabel("Reseñas"); ax.tick_params(axis="x", rotation=60)
    _guardar(fig, paths, "01_resenas_por_anio.png"); hechas.append("01_resenas_por_anio.png")

    # 2) Distribución de valoraciones
    dist = rev["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.bar(dist.index.astype(int).astype(str), dist.values / dist.sum() * 100, color=AZUL)
    ax.set_title("Distribución de valoraciones"); ax.set_xlabel("Estrellas"); ax.set_ylabel("% de reseñas")
    _guardar(fig, paths, "02_distribucion_valoraciones.png"); hechas.append("02_distribucion_valoraciones.png")

    # 3) Cola larga: reseñas por POI y por usuario
    por_poi = rev.groupby("poi").size().sort_values(ascending=False).to_numpy()
    por_user = rev.groupby("user").size()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    axs[0].loglog(np.arange(1, len(por_poi) + 1), por_poi, color=AZUL)
    axs[0].set_title("Reseñas por POI (ranking)"); axs[0].set_xlabel("Ranking del POI"); axs[0].set_ylabel("Reseñas")
    cuenta = por_user.value_counts().sort_index()
    axs[1].loglog(cuenta.index, cuenta.values, "o", color=AZUL, ms=4)
    axs[1].set_title("Usuarios según nº de reseñas"); axs[1].set_xlabel("Reseñas por usuario"); axs[1].set_ylabel("Usuarios")
    _guardar(fig, paths, "03_cola_larga.png"); hechas.append("03_cola_larga.png")

    # 4) Categorías: nº de POIs, reseñas y valoración media
    resumen = (rev.groupby("macro").agg(resenas=("rating", "size"), valoracion_media=("rating", "mean"))
               .join(cat.groupby("macro").size().rename("pois")).sort_values("resenas", ascending=True))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    axs[0].barh(resumen.index, resumen["resenas"], color=AZUL); axs[0].set_title("Reseñas por categoría")
    axs[1].barh(resumen.index, resumen["valoracion_media"], color=GRIS); axs[1].set_title("Valoración media")
    axs[1].set_xlim(1, 5)
    _guardar(fig, paths, "04_categorias.png"); hechas.append("04_categorias.png")
    resumen.round(3).to_csv(paths.tables / "resumen_categorias.csv", encoding="utf-8-sig")

    # 5) Estacionalidad
    por_mes = rev.groupby(rev["fecha"].dt.month).size().reindex(range(1, 13), fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(MESES, por_mes.values, color=AZUL)
    ax.set_title("Reseñas por mes del año (estacionalidad)"); ax.set_ylabel("Reseñas")
    _guardar(fig, paths, "05_estacionalidad.png"); hechas.append("05_estacionalidad.png")

    # 6) Mapa de dispersión de los POIs
    g = cat.dropna(subset=["lat", "lon"])
    fig, ax = plt.subplots(figsize=(6.5, 6))
    colores = plt.get_cmap("tab10")
    for i, (m, sub) in enumerate(g.groupby("macro")):
        ax.scatter(sub["lon"], sub["lat"], s=6 + np.log1p(sub["n_pos_total"]) * 10, alpha=0.6,
                   color=colores(i % 10), label=m)
    ax.set_title("POIs de Madrid (tamaño = popularidad)"); ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
    ax.legend(fontsize=7, loc="best"); ax.set_aspect(1 / np.cos(np.radians(40.4)))
    _guardar(fig, paths, "06_mapa_pois.png"); hechas.append("06_mapa_pois.png")

    # 7) Relaciones: P(reseña categoría B | reseñó categoría A)
    ub = pd.crosstab(rev["user"], rev["macro"]).clip(upper=1)
    ub = ub.loc[:, ub.sum() > 0]
    co = ub.T.dot(ub)
    prob = co.div(np.diag(co), axis=0)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(prob.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(prob))); ax.set_xticklabels(prob.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(prob))); ax.set_yticklabels(prob.index, fontsize=8)
    for i in range(len(prob)):
        for j in range(len(prob)):
            ax.text(j, i, f"{prob.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if prob.values[i, j] > 0.6 else "black")
    ax.set_title("P(reseñar B | reseñó A) entre categorías"); fig.colorbar(im, shrink=0.8)
    _guardar(fig, paths, "07_relacion_categorias.png"); hechas.append("07_relacion_categorias.png")
    prob.round(3).to_csv(paths.tables / "relacion_categorias.csv", encoding="utf-8-sig")

    # Tablas
    top = (cat.sort_values("n_pos_total", ascending=False)
           .head(25)[["poi", "nombre", "macro", "n_pos_total"]])
    top.to_csv(paths.tables / "top25_pois.csv", index=False, encoding="utf-8-sig")
    pd.Series({
        "reseñas_unicas": len(rev), "usuarios": rev["user"].nunique(), "pois": rev["poi"].nunique(),
        "mediana_resenas_por_poi": float(np.median(por_poi)), "mediana_resenas_por_usuario": float(por_user.median()),
        "pct_usuarios_con_una_resena": float((por_user == 1).mean() * 100),
        "pct_valoraciones_4_o_5": float((rev["rating"] >= 4).mean() * 100),
    }).to_csv(paths.tables / "resumen_datos.csv", header=["valor"], encoding="utf-8-sig")
    log.info("Análisis listo: %d figuras en %s", len(hechas), paths.figures)
    return hechas
