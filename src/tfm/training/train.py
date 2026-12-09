"""Paso 5 del flujo: MODELO DE RECOMENDACIÓN (IA).

1) Ajuste de hiperparámetros en VALIDACIÓN (modelo entrenado solo con 'train').
2) Evaluación en TEST (modelo entrenado con train+val) frente a las líneas base.
3) Ajuste final con todos los datos y guardado de artefactos en models/ para la API.
"""
from __future__ import annotations

import itertools
import json
import logging
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

from tfm.config import Paths, get_paths, load_params  # noqa: E402
from tfm.evaluation.metrics import evaluate_scores  # noqa: E402
from tfm.features.content import build_documents, fit_embeddings  # noqa: E402
from tfm.models.als import ImplicitALS  # noqa: E402
from tfm.models.scoring import content_scores, hybrid, popularity  # noqa: E402
from tfm.processing.core import Index, build_index, to_csr  # noqa: E402

log = logging.getLogger(__name__)


def _targets(df: pd.DataFrame, idx: Index) -> np.ndarray:
    """Alinea los POIs objetivo con el orden de usuarios del índice."""
    t = np.full(idx.n_users, -1, dtype=int)
    t[df["user"].map(idx.user2idx).to_numpy()] = df["poi"].map(idx.item2idx).to_numpy()
    if (t < 0).any():
        raise ValueError("Hay usuarios sin objetivo de evaluación (¿k-core demasiado bajo?).")
    return t


def _head_mask(pop: np.ndarray, universe: np.ndarray, frac: float) -> np.ndarray:
    """Marca como cabeza popular la fracción superior de POIs del universo evaluado."""
    items = np.where(universe)[0]
    n_head = max(1, int(round(frac * len(items))))
    orden = items[np.argsort(-pop[items], kind="stable")]
    head = np.zeros(len(pop), dtype=bool)
    head[orden[:n_head]] = True
    return head


def _contenido(rev, cat, excluir, p, seed) -> np.ndarray:
    """Construye documentos sin las interacciones excluidas y ajusta sus embeddings."""
    docs = build_documents(rev, cat, excluir, p["content"]["max_reviews_per_poi"])
    return fit_embeddings(cat, docs, p["content"], seed)


def _graficar(tabla: pd.DataFrame, K: int, ruta) -> None:
    """Guarda una comparación visual de métricas entre los modelos evaluados."""
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    tabla[[f"HR@{K}", f"NDCG@{K}"]].plot.bar(ax=axs[0], color=["#2b6cb0", "#90cdf4"], rot=20)
    axs[0].set_title(f"Acierto y ranking (K={K})")
    tabla[[f"NDCG@{K}_cabeza", f"NDCG@{K}_cola"]].plot.bar(ax=axs[1], color=["#2b6cb0", "#ed8936"], rot=20)
    axs[1].set_title(f"NDCG@{K}: POIs populares vs cola larga")
    axs[1].legend(["cabeza", "cola larga"])
    tabla[f"cobertura@{K}"].plot.bar(ax=axs[2], color="#718096", rot=20)
    axs[2].set_title(f"Cobertura del catálogo (K={K})")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def run(paths: Paths | None = None, params: dict | None = None) -> dict:
    """Ajusta hiperparámetros, evalúa modelos y guarda los artefactos para el servicio."""
    paths = (paths or get_paths()).ensure()
    p = params or load_params()
    seed = int(p["seed"])
    ks, K = list(p["evaluation"]["ks"]), int(p["evaluation"]["main_k"])
    frac = float(p["evaluation"]["head_fraction"])

    inter = pd.read_parquet(paths.processed / "interacciones_split.parquet")
    cat = pd.read_parquet(paths.processed / "catalogo.parquet")
    rev = pd.read_parquet(paths.interim / "resenas.parquet")
    idx = build_index(cat, inter)
    universe = cat["in_core"].to_numpy()
    tr, va, te = (inter[inter["split"] == s] for s in ("train", "val", "test"))
    R_tr = to_csr(tr, idx)
    R_trva = to_csr(pd.concat([tr, va]), idx)
    R_all = to_csr(inter, idx)
    t_val, t_test = _targets(va, idx), _targets(te, idx)
    log.info("Usuarios %d | POIs %d (en core: %d) | train %d, val %d, test %d",
             idx.n_users, idx.n_items, int(universe.sum()), len(tr), len(va), len(te))

    # ---------------------------------------------------------------- 1) validación
    # Excluir validación y test evita que sus reseñas influyan en los embeddings de ajuste.
    E_tune = _contenido(rev, cat, pd.concat([va, te])[["user", "poi"]], p, seed)
    seen_tr = R_tr.toarray() > 0
    valid_val = universe[None, :] & ~seen_tr
    pop_tr = popularity(R_tr)
    share_tr = pop_tr / max(pop_tr.sum(), 1.0)
    head_tr = _head_mask(pop_tr, universe, frac)
    ct_val = content_scores(R_tr, E_tune)

    g = p["als"]["grid"]
    filas, mejor = [], None
    for f, a, r in itertools.product(g["factors"], g["alpha"], g["regularization"]):
        als = ImplicitALS(f, a, r, p["als"]["iterations"], seed).fit(R_tr)
        m = evaluate_scores(als.scores(slice(None)), R_tr, t_val, universe, ks, K, share_tr, head_tr, seed)
        filas.append({"factors": f, "alpha": a, "regularization": r, f"NDCG@{K}": m[f"NDCG@{K}"],
                      f"HR@{K}": m[f"HR@{K}"]})
        log.info("ALS f=%s alpha=%s reg=%s -> NDCG@%d=%.4f", f, a, r, K, m[f"NDCG@{K}"])
        if mejor is None or m[f"NDCG@{K}"] > mejor[0]:
            mejor = (m[f"NDCG@{K}"], dict(factors=f, alpha=a, regularization=r), als)
    pd.DataFrame(filas).to_csv(paths.tables / "tuning_als.csv", index=False)
    best_als = mejor[1]
    for nombre, valores in (("factors", g["factors"]), ("alpha", g["alpha"]), ("regularization", g["regularization"])):
        if len(valores) > 2 and best_als[nombre] in (min(valores), max(valores)):  # con 2 valores todo es borde
            log.warning("El mejor '%s' (%s) está en el borde de la rejilla %s: conviene ampliarla en "
                        "config/params.yaml y repetir.", nombre, best_als[nombre], valores)
    cf_val = mejor[2].scores(slice(None))

    filas_h = []
    for a in p["hybrid"]["alphas"]:
        m = evaluate_scores(hybrid(cf_val, ct_val, a, valid_val), R_tr, t_val, universe, ks, K,
                            share_tr, head_tr, seed)
        filas_h.append({"alpha_cf": a, f"NDCG@{K}": m[f"NDCG@{K}"], f"HR@{K}": m[f"HR@{K}"]})
    tabla_h = pd.DataFrame(filas_h)
    tabla_h.to_csv(paths.tables / "tuning_hibrido.csv", index=False)
    alpha_h = float(tabla_h.loc[tabla_h[f"NDCG@{K}"].idxmax(), "alpha_cf"])
    log.info("Mejor ALS: %s | mejor alpha del híbrido: %.1f", best_als, alpha_h)

    # ---------------------------------------------------------------- 2) test
    # Para la evaluación final solo se excluyen las reseñas objetivo del conjunto de test.
    E_eval = _contenido(rev, cat, te[["user", "poi"]], p, seed)
    pop_tv = popularity(R_trva)
    share_tv = pop_tv / max(pop_tv.sum(), 1.0)
    head_tv = _head_mask(pop_tv, universe, frac)
    als_eval = ImplicitALS(iterations=p["als"]["iterations"], seed=seed, **best_als).fit(R_trva)
    cf = als_eval.scores(slice(None))
    ct = content_scores(R_trva, E_eval)
    valid_test = universe[None, :] & ~(R_trva.toarray() > 0)
    candidatos = {
        "Popularidad": np.broadcast_to(pop_tv, (idx.n_users, idx.n_items)),
        "Contenido": ct,
        "ALS": cf,
        "Híbrido": hybrid(cf, ct, alpha_h, valid_test),
    }
    resultados = {n: evaluate_scores(s, R_trva, t_test, universe, ks, K, share_tv, head_tv, seed)
                  for n, s in candidatos.items()}
    tabla = pd.DataFrame(resultados).T
    tabla.round(4).to_csv(paths.tables / "comparacion_modelos.csv", encoding="utf-8-sig")
    _graficar(tabla, K, paths.figures / "08_comparacion_modelos.png")
    (paths.reports / "metricas_test.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Resultados en test:\n%s", tabla[[f"HR@{K}", f"NDCG@{K}", f"cobertura@{K}"]].round(4))

    # ---------------------------------------------------------------- 3) ajuste final y artefactos
    # Tras evaluar, se aprovechan todas las interacciones para entrenar el modelo de servicio.
    E_final = _contenido(rev, cat, None, p, seed)
    als_final = ImplicitALS(iterations=p["als"]["iterations"], seed=seed, **best_als).fit(R_all)

    cat_out = cat.copy()
    cat_out["pop"] = popularity(R_all).astype(int)
    cat_out.to_parquet(paths.models / "catalog.parquet", index=False)
    np.save(paths.models / "content_embeddings.npy", E_final.astype(np.float32))
    np.save(paths.models / "als_item_factors.npy", als_final.item_factors.astype(np.float32))
    np.save(paths.models / "als_user_factors.npy", als_final.user_factors.astype(np.float32))
    sp.save_npz(paths.models / "train_matrix.npz", R_all)
    pd.DataFrame({"user": idx.users}).to_parquet(paths.models / "users.parquet", index=False)

    rng = np.random.default_rng(seed)
    n_int = np.asarray(R_all.sum(axis=1)).ravel()
    macros = cat["macro"].to_numpy()
    n_demo = int(p["serving"]["n_demo_users"])
    candidatos_u = np.where((n_int >= 8) & (n_int <= 80))[0]
    if len(candidatos_u) < n_demo:
        candidatos_u = np.argsort(-n_int)[: max(n_demo * 3, 10)]
    orden = [int(u) for u in rng.permutation(candidatos_u)]
    elegidos = [u for u in orden if len(set(macros[R_all[u].indices])) >= 2][:n_demo]
    if len(elegidos) < n_demo:
        resto = [u for u in orden if u not in set(elegidos)]
        elegidos += resto[: n_demo - len(elegidos)]
    demo = []
    for u in elegidos:
        top = pd.Series(macros[R_all[u].indices]).value_counts()
        demo.append({"user": str(idx.users[u]), "n_interacciones": int(n_int[u]),
                     "categorias_top": [str(c) for c in top.index[:3]]})
    (paths.models / "demo_users.json").write_text(json.dumps(demo, indent=2, ensure_ascii=False), encoding="utf-8")

    import sklearn
    stats_file = paths.processed / "estadisticas_proceso.json"
    card = {
        "creado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "als": {**best_als, "iterations": p["als"]["iterations"]},
        "alpha_hibrido": alpha_h,
        "contenido": p["content"],
        "popularity_prior": p["serving"]["popularity_prior"],
        "metricas_test": resultados,
        "datos": json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.exists() else {},
        "versiones": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    (paths.models / "model_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Artefactos guardados en %s", paths.models)
    return card
