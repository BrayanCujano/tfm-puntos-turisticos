"""Copia los archivos originales al proyecto (sin moverlos ni modificarlos) y registra un manifiesto.

Así no se pierde ningún archivo: todo lo que descargaste queda dentro de data/ con su huella SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

from tfm.config import Paths, get_paths

log = logging.getLogger(__name__)

# extensión -> carpeta de destino (atributo de Paths)
DESTINOS = {
    ".pickle": "raw", ".pkl": "raw",
    ".json": "external", ".geojson": "external",
    ".docx": "docs", ".pdf": "docs",
    ".parquet": "legacy", ".csv": "legacy",
}


def sha256(path: Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bloque):
            h.update(chunk)
    return h.hexdigest()


def run(sources: list[str | Path], paths: Paths | None = None) -> dict:
    paths = (paths or get_paths()).ensure()
    manifest_file = paths.data / "MANIFEST.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    copiados, omitidos, ignorados = [], [], []

    for src in sources:
        src = Path(src).expanduser()
        if not src.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de origen: {src}")
        for f in sorted(src.iterdir()):
            if not f.is_file():
                continue
            destino = DESTINOS.get(f.suffix.lower())
            if destino is None:
                ignorados.append(f.name)
                continue
            carpeta = getattr(paths, destino)
            carpeta.mkdir(parents=True, exist_ok=True)
            dst = carpeta / f.name
            digest = sha256(f)
            if dst.exists() and sha256(dst) == digest:
                omitidos.append(f.name)
            else:
                shutil.copy2(f, dst)
                copiados.append(f.name)
            manifest[str(dst.relative_to(paths.work))] = {
                "sha256": digest,
                "bytes": f.stat().st_size,
                "origen": str(f),
                "registrado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            log.info("%s -> %s", f.name, dst.relative_to(paths.work))

    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    resumen = {"copiados": copiados, "ya_existian": omitidos, "ignorados": ignorados,
               "manifiesto": str(manifest_file)}
    return resumen
