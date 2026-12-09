"""Paso 6 del flujo: PROTOTIPO WEB (API REST + interfaz estática en un solo proceso)."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi import Path as ApiPath
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tfm.config import WEB_STATIC, get_paths, load_params
from tfm.serving.recommender import Recommender

USER_RX = r"^[0-9a-f]{16}$"


class PerfilRequest(BaseModel):
    """Define y valida los datos de entrada para recomendaciones de perfil."""
    liked_poi_ids: list[str] = Field(default_factory=list, max_length=50)
    categorias: list[str] = Field(default_factory=list, max_length=12)
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    radio_km: float | None = Field(default=None, gt=0, le=50)
    k: int = Field(default=10, ge=1, le=50)
    incluir_cola_larga: bool = False


def create_app(models_dir: str | Path | None = None) -> FastAPI:
    """Construye la aplicación FastAPI y conecta sus rutas con el recomendador."""
    rec = Recommender(models_dir or get_paths().models)
    params = load_params()
    K = int(params["evaluation"]["main_k"])
    k_def = int(params["serving"]["default_k"])
    app = FastAPI(title="Sugerencias turísticas de Madrid", version="0.1.0")

    @app.get("/api/health")
    def health():
        """Informa del estado del servicio y del tamaño de sus datos cargados."""
        return {"status": "ok", "pois": len(rec.cat), "usuarios": len(rec.user2idx)}

    @app.get("/api/categorias")
    def categorias():
        """Devuelve las categorías disponibles en el catálogo."""
        return rec.categorias()

    @app.get("/api/pois")
    def pois(q: str = Query("", max_length=80), categoria: str | None = None,
             limit: int = Query(15, ge=1, le=50)):
        """Busca POIs por texto y categoría con un límite de resultados."""
        return rec.buscar(q, categoria, limit)

    @app.get("/api/usuarios-demo")
    def usuarios_demo():
        """Devuelve los perfiles de usuario de demostración disponibles."""
        return rec.demo_users

    @app.get("/api/modelo")
    def modelo():
        """Resume la configuración y las métricas principales del modelo."""
        metricas = rec.card.get("metricas_test", {})
        return {
            "k": K,
            "alpha_hibrido": rec.card["alpha_hibrido"],
            "als": rec.card["als"],
            "datos": rec.card.get("datos", {}),
            "metricas": {n: {f"HR@{K}": v.get(f"HR@{K}"), f"NDCG@{K}": v.get(f"NDCG@{K}"),
                             f"cobertura@{K}": v.get(f"cobertura@{K}")} for n, v in metricas.items()},
        }

    @app.get("/api/usuarios/{user_id}/recomendaciones")
    def recomendaciones_usuario(
        user_id: str = ApiPath(pattern=USER_RX),
        k: int = Query(k_def, ge=1, le=50),
        categorias: list[str] = Query(default_factory=list, max_length=12),
        lat: float | None = Query(None, ge=-90, le=90),
        lon: float | None = Query(None, ge=-180, le=180),
        radio_km: float | None = Query(None, gt=0, le=50),
        incluir_cola_larga: bool = False,
    ):
        """Recomienda POIs a un usuario existente aplicando los filtros solicitados."""
        if user_id not in rec.user2idx:
            raise HTTPException(status_code=404, detail="Usuario no encontrado")
        out = rec.recommend(user_id=user_id, categorias=categorias, lat=lat, lon=lon,
                            radio_km=radio_km, k=k, incluir_cola_larga=incluir_cola_larga)
        out["perfil"] = rec.perfil_usuario(user_id)
        return out

    @app.post("/api/recomendaciones")
    def recomendaciones_perfil(req: PerfilRequest):
        """Recomienda POIs a partir de gustos y filtros enviados en la petición."""
        desconocidos = [p for p in req.liked_poi_ids if p not in rec.poi2idx]
        if desconocidos:
            raise HTTPException(status_code=422, detail=f"POIs desconocidos: {desconocidos[:5]}")
        return rec.recommend(liked=req.liked_poi_ids, categorias=req.categorias, lat=req.lat,
                             lon=req.lon, radio_km=req.radio_km, k=req.k,
                             incluir_cola_larga=req.incluir_cola_larga)

    # La interfaz web se sirve desde el mismo proceso (debe montarse al final).
    app.mount("/", StaticFiles(directory=str(WEB_STATIC), html=True), name="web")
    return app
