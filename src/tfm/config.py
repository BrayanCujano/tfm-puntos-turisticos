"""Rutas y parámetros del proyecto.

Las rutas se calculan en cada llamada (no al importar) para que las pruebas y las
ejecuciones de demostración puedan aislarse con la variable TFM_WORKDIR.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WEB_STATIC = Path(__file__).resolve().parent / "web" / "static"


@dataclass(frozen=True)
class Paths:
    """Agrupa las rutas de trabajo, datos, modelos e informes del proyecto."""
    work: Path
    data: Path
    raw: Path
    external: Path
    legacy: Path
    interim: Path
    processed: Path
    models: Path
    reports: Path
    figures: Path
    tables: Path
    docs: Path

    def ensure(self) -> "Paths":
        """Crea las carpetas necesarias y devuelve esta misma configuración de rutas."""
        for p in (self.raw, self.external, self.legacy, self.interim, self.processed,
                  self.models, self.figures, self.tables, self.docs):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> Paths:
    """Si TFM_WORKDIR está definida, data/, models/ y reports/ viven dentro de esa carpeta."""
    work = Path(os.environ.get("TFM_WORKDIR", ROOT)).resolve()
    data = work / "data"
    reports = work / "reports"
    return Paths(
        work=work, data=data, raw=data / "raw", external=data / "external",
        legacy=data / "external" / "legacy", interim=data / "interim",
        processed=data / "processed", models=work / "models", reports=reports,
        figures=reports / "figures", tables=reports / "tables", docs=work / "docs",
    )


def _deep_update(base: dict, new: dict) -> dict:
    """Aplica cambios recursivos sobre un diccionario y devuelve el diccionario actualizado."""
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_params(path: str | Path | None = None) -> dict:
    """Lee config/params.yaml (o TFM_PARAMS) y lo devuelve como diccionario."""
    path = Path(path or os.environ.get("TFM_PARAMS") or ROOT / "config" / "params.yaml")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def override(params: dict, **changes) -> dict:
    """Copia de params con cambios anidados, p. ej. override(p, data={'raw_file': 'x'})."""
    return _deep_update(copy.deepcopy(params), changes)
