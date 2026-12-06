# Sugerencias personalizadas de puntos de interés turístico de Madrid

Monolito *end to end* (Python) para el TFM **"Modelo para sugerencias personalizadas de puntos de interés turístico
mediante técnicas de Big Data e inteligencia artificial"**. Usa **solo datos de TripAdvisor (Madrid)**: parte de las
reseñas públicas, las prepara, entrena y evalúa los modelos y sirve un prototipo web con mapa.

## Del diagrama del flujo al código

| # | Etapa del flujo | Módulo | Comando | Resultado |
|---|---|---|---|---|
| 1 | Fuentes públicas | `tfm.ingest.init_data` | `python -m tfm init-data --source <carpeta>` | `data/raw/`, `data/MANIFEST.json` |
| 2 | Preparación de datos | `tfm.data.prepare` | `python -m tfm prepare` | `data/interim/*.parquet` |
| 3 | Procesamiento Big Data | `tfm.processing.core` | `python -m tfm process` | `data/processed/*.parquet` |
| 4 | Análisis de patrones y relaciones | `tfm.analysis.eda` | `python -m tfm analyze` | `reports/figures/`, `reports/tables/` |
| 5 | Modelo de recomendación (IA) | `tfm.features`, `tfm.models`, `tfm.evaluation`, `tfm.training` | `python -m tfm train` | `models/`, `reports/metricas_test.json` |
| 6 | Prototipo web | `tfm.serving.api` + `src/tfm/web/static` | `python -m tfm serve` | http://127.0.0.1:8000 |
| 7 | Sugerencias personalizadas | `tfm.serving.recommender` | endpoints `/api/...` | lista y mapa de POIs |

`python -m tfm run-all` ejecuta las etapas 2 a 5 seguidas.

## Instalación (Windows con conda)

```bat
conda create -n tfm-turismo python=3.11 -y
conda activate tfm-turismo
cd tfm-turismo-madrid
pip install -e ".[dev]"
```

Requiere Python 3.10 o superior. No necesita compiladores ni Java: el ALS está implementado en NumPy.

## Uso con tus datos

```bat
:: 1) Copia (no mueve) tus archivos al proyecto y registra su huella SHA-256.
::    Puedes repetir --source para otras carpetas (por ejemplo la carpeta "curado").
python -m tfm init-data --source "C:\Users\HP\Documents\UNIR\2Q\TFM\Proyecto\dataset"

:: 2) Pipeline completo (preparación, procesamiento, análisis, entrenamiento y evaluación)
python -m tfm run-all

:: 3) Prototipo web
python -m tfm serve
```

> **Seguridad:** los `.pickle` pueden ejecutar código al cargarse. Descarga `madrid.zip` solo de Zenodo
> (https://zenodo.org/records/5749846) y comprueba su MD5 (`78a7458a4e0b0c862e3d0e006923b20a` según la página del registro).

### Qué se hace con cada archivo

| Archivo | ¿Lo usa el pipeline? | Dónde queda |
|---|---|---|
| `df_Madrid.pickle` | **Sí** (única entrada) | `data/raw/` |
| `df_Users_Madrid.pickle` | No: casi todo lo que aporta dentro del catálogo ya está en `df_Madrid` | `data/raw/` |
| `df_Madrid_gallery*.pickle` | No (reservado para mostrar fotos en una versión futura) | `data/raw/` |
| `urlPOIsDone.pickle`, `Url_Reviews_From_Users.pickle` | No (esta última parece de Cataluña) | `data/raw/` |
| JSON de Overpass Turbo (OSM) | **No** (decisión del proyecto: solo TripAdvisor) | `data/external/` |
| Salidas previas (`curado/*.parquet`, `.csv`) | No | `data/external/legacy/` |
| `Tercera entrega TFM.docx` | No | `docs/` |

Todo se conserva: nada se borra ni se sobrescribe. El script anterior de cruce con OSM está en `scripts/legacy/`.

## Probar sin datos reales

```bat
python -m tfm --workdir demo_run demo-data
python -m tfm --workdir demo_run run-all
python -m tfm --workdir demo_run serve
pytest
```

`demo-data` genera datos **sintéticos** con el esquema de `df_Madrid` y gustos plantados a propósito; sirve para
comprobar que todo funciona y para las pruebas automáticas. Sus métricas no tienen valor científico.

## Estructura

```
tfm-turismo-madrid/
├─ config/params.yaml        # todos los parámetros (umbrales, rejilla de ALS, pesos…)
├─ data/
│  ├─ raw/                   # archivos originales de TripAdvisor (solo lectura)
│  ├─ interim/               # datos limpios y anonimizados
│  ├─ processed/             # k-core, split temporal y catálogo
│  └─ MANIFEST.json          # SHA-256 de todo lo copiado
├─ models/                   # artefactos que carga la API
├─ reports/                  # figuras, tablas y métricas para el documento
├─ docs/                     # ARQUITECTURA.md y el informe (docs/informe/)
├─ notebooks/                # exploración
├─ src/tfm/
   ├─ ingest/  data/  processing/  analysis/     # etapas 1 a 4
   ├─ features/  models/  evaluation/  training/ # etapa 5
   ├─ serving/  web/static/                      # etapas 6 y 7 (Leaflet incluido, funciona sin CDN)
   ├─ config.py  cli.py

```

## Decisiones metodológicas

- **Interacción positiva:** reseña con 4 o más estrellas (el 87 % de las reseñas). Las de 1 a 3 no se usan como negativos.
- **Filtro k-core 5/5** sobre las interacciones positivas, con un solo registro por par usuario–POI.
- **Split temporal por usuario:** última interacción a *test*, penúltima a *validación*, resto a *entrenamiento*.
- **Modelos:** popularidad (línea base), contenido (categorías + texto de reseñas → TF-IDF + SVD), ALS implícito y
  **híbrido** `α·ALS + (1-α)·contenido` con α elegido en validación. Hiperparámetros de ALS por búsqueda en rejilla.
- **Sin fuga de información:** el texto de contenido se construye sin las reseñas de los pares de validación y prueba.
- **Métricas:** HR@K, NDCG@K, MRR, cobertura y novedad, con ranking completo (sin muestreo de negativos), y desglose
  entre POIs populares y de cola larga.
- **Usuario nuevo en la web:** los POIs que marca se convierten en un perfil ALS (*fold-in*) y de contenido; si solo elige
  categorías se usa el centro de los POIs más populares de ellas más un prior de popularidad.

## Privacidad y licencias

- Se descartan nombre de usuario, ubicación, fotos y enlaces. El `userId` se reemplaza por un hash SHA-256 con sal.
  Define tu propia sal antes de ejecutar (`set TFM_USER_SALT=lo-que-quieras` en Windows) y no la publiques; el proyecto
  no lee archivos `.env`, solo variables de entorno (ver `.env.example`).
- El texto de las reseñas queda solo en `data/interim/` (excluido de git) y se usa agregado por POI.
- Leaflet (BSD-2-Clause) está incluido en `src/tfm/web/static/vendor/`. Las teselas del mapa provienen de OpenStreetMap
  y requieren internet; si no hay conexión los marcadores se ven igual sobre fondo gris.
