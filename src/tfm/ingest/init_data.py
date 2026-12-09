"""
Copia los archivos originales al proyecto (sin moverlos ni modificarlos) y registra un manifiesto.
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

# Asociar cada extensión admitida con la carpeta de destino correspondiente.
# La clave es un atributo de la clase Paths (raw, external, docs o legacy).
DESTINOS = {
    ".pickle": "raw", ".pkl": "raw",
    ".json": "external", ".geojson": "external",
    ".docx": "docs", ".pdf": "docs",
    ".parquet": "legacy", ".csv": "legacy",
}

# Función para calcular la huella SHA-256 de un archivo.
def sha256(path: Path, bloque: int = 1 << 20) -> str:
    """Calcula la huella SHA-256 de un archivo leyendo por bloques."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        # El bucle permite procesar archivos grandes sin cargar todo el contenido en memoria.
        while chunk := f.read(bloque):
            h.update(chunk)
    return h.hexdigest()


def run(sources: list[str | Path], paths: Paths | None = None) -> dict:
    """Copia los datos admitidos y actualiza el manifiesto de archivos del proyecto."""
    # Si no se proporcionan rutas, se usan las rutas configuradas del proyecto.
    paths = (paths or get_paths()).ensure()
    manifest_file = paths.data / "MANIFEST.json"

    # Conservar entradas anteriores permite que el manifiesto acumule todos los archivos procesados.
    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    copiados, omitidos, ignorados = [], [], []

    for src in sources:
        src = Path(src).expanduser()
        if not src.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de origen: {src}")

        # Iterar por nombre evita que el orden del sistema de archivos afecte al procesamiento.
        for f in sorted(src.iterdir()):
            if not f.is_file():
                continue

            # Solo se procesan las extensiones registradas en DESTINOS.
            destino = DESTINOS.get(f.suffix.lower())
            if destino is None:
                ignorados.append(f.name)
                continue

            # getattr obtiene la ruta concreta de Paths indicada por la extensión.
            carpeta = getattr(paths, destino)
            carpeta.mkdir(parents=True, exist_ok=True)
            dst = carpeta / f.name
            digest = sha256(f)

            # Comparar la huella evita copiar un archivo si ya existe con el mismo contenido.
            if dst.exists() and sha256(dst) == digest:
                omitidos.append(f.name)
            else:
                shutil.copy2(f, dst)
                copiados.append(f.name)

            # Guardar rutas relativas y metadatos facilita localizar y verificar cada archivo.
            manifest[str(dst.relative_to(paths.work))] = {
                "sha256": digest,
                "bytes": f.stat().st_size,
                "origen": str(f),
                "registrado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            log.info("%s -> %s", f.name, dst.relative_to(paths.work))

    # Se escribe una sola vez después de recorrer todas las carpetas de origen.
    manifest_file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    resumen = {"copiados": copiados, "ya_existian": omitidos, "ignorados": ignorados,
               "manifiesto": str(manifest_file)}
    return resumen
