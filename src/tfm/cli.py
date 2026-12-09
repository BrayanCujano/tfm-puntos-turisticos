"""Línea de comandos del proyecto:  python -m tfm <comando>"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys


def _construir() -> argparse.ArgumentParser:
    """Crea el analizador de argumentos y registra los comandos disponibles."""
    p = argparse.ArgumentParser(prog="tfm", description="Recomendador turístico de Madrid (TripAdvisor) - end to end")
    p.add_argument("--workdir", help="carpeta donde viven data/, models/ y reports/ (por defecto, la raíz del proyecto)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init-data", help="copia tus archivos originales al proyecto y registra un manifiesto SHA-256")
    s.add_argument("--source", action="append", required=True, help="carpeta con archivos (puede repetirse)")

    sub.add_parser("prepare", help="2. Preparación de datos: limpieza y anonimización")
    sub.add_parser("process", help="3. Procesamiento: k-core y split temporal")
    sub.add_parser("analyze", help="4. Análisis de patrones: figuras y tablas")
    sub.add_parser("train", help="5. Modelo: ajuste, evaluación y artefactos")
    sub.add_parser("run-all", help="ejecuta prepare, process, analyze y train")

    d = sub.add_parser("demo-data", help="genera datos SINTÉTICOS con el esquema de df_Madrid (solo para pruebas)")
    d.add_argument("--users", type=int, default=2500)
    d.add_argument("--pois", type=int, default=250)
    d.add_argument("--force", action="store_true", help="sobrescribe el archivo de entrada si existe")

    sv = sub.add_parser("serve", help="6-7. Prototipo web: API + interfaz")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    return p


def main(argv: list[str] | None = None) -> int:
    """Ejecuta el comando solicitado y devuelve su código de salida."""
    args = _construir().parse_args(argv)
    if args.workdir:
        os.environ["TFM_WORKDIR"] = args.workdir
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    from tfm.config import get_paths, load_params
    paths = get_paths().ensure()
    params = load_params()

    if args.cmd == "init-data":
        from tfm.ingest.init_data import run
        print(json.dumps(run(args.source, paths), indent=2, ensure_ascii=False))
    elif args.cmd == "demo-data":
        from tfm.ingest.demo_data import make_demo_raw
        destino = paths.raw / params["data"]["raw_file"]
        if destino.exists() and not args.force:
            print(f"Ya existe {destino}. Usa --force para sobrescribirlo (o --workdir para aislar la demo).")
            return 1
        make_demo_raw(args.users, args.pois).to_pickle(destino)
        print(f"Datos sintéticos escritos en {destino}")
    elif args.cmd in ("prepare", "run-all"):
        from tfm.data import prepare
        prepare.run(paths, params)
    if args.cmd in ("process", "run-all"):
        from tfm.processing import core
        core.run(paths, params)
    if args.cmd in ("analyze", "run-all"):
        from tfm.analysis import eda
        eda.run(paths, params)
    if args.cmd in ("train", "run-all"):
        from tfm.training import train
        train.run(paths, params)
    if args.cmd == "serve":
        if not (paths.models / "catalog.parquet").exists():
            print("Aún no hay modelo entrenado. Ejecuta primero: python -m tfm run-all")
            return 1
        import uvicorn
        print(f"Abre http://{args.host}:{args.port}  (Ctrl+C para salir)")
        uvicorn.run("tfm.serving.api:create_app", factory=True, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
