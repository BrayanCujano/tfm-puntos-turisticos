# Arquitectura

Un único proceso Python con dos modos de uso: **pipeline por lotes** (CLI) y **servicio web** (FastAPI). Ambos comparten
el código de `src/tfm/` y se comunican solo a través de archivos en `data/` y `models/`.

![alt text](image.png)

## Contratos de datos

| Archivo | Columnas |
|---|---|
| `data/raw/df_Madrid.pickle` | `idPOI, namePOI, tagsPOI, locationPOI, coordenatesPOI, userId, reviewTitle, text, dateReview, rating` (además de otras que se descartan) |
| `interim/resenas.parquet` | `user` (hash), `poi`, `rating`, `fecha`, `texto` — una fila por par usuario–POI (la más reciente) |
| `interim/pois.parquet` | `poi, nombre, tags (lista), direccion, lat, lon, macro` |
| `interim/calidad_datos.json` | conteos de limpieza para el documento |
| `processed/interacciones_split.parquet` | `user, poi, rating, fecha, split ∈ {train, val, test}` (solo positivas, k-core) |
| `processed/catalogo.parquet` | `pois.parquet` + `n_pos_total, n_core, in_core` |
| `processed/estadisticas_proceso.json` | tamaños del conjunto y del split |
| `models/catalog.parquet` | catálogo + `pop` (interacciones positivas totales) |
| `models/content_embeddings.npy` | POIs × d, filas de norma 1 |
| `models/als_{user,item}_factors.npy` | factores ALS (usuarios y POIs sin interacciones tienen vector cero) |
| `models/train_matrix.npz` | matriz usuario × POI (binaria, dispersa) con todos los datos |
| `models/users.parquet` | `user` en el orden de las filas de la matriz |
| `models/model_card.json` | hiperparámetros, α del híbrido, métricas de test, estadísticas de datos, versiones |
| `models/demo_users.json` | perfiles de ejemplo para la web |

El orden de los POIs en el catálogo (`poi` ascendente) define el índice de columnas en todas las matrices.

## Entrenamiento (`tfm.training.train`)

1. **Validación** (modelo con *train*): se evalúa cada combinación de la rejilla de ALS con NDCG@10 sobre *val* y se
   elige α del híbrido en `[0, 1]`. Si el mejor valor cae en el borde de la rejilla se emite un aviso.
2. **Test** (modelo con *train + val*): se comparan Popularidad, Contenido, ALS e Híbrido sobre *test*.
3. **Final** (todos los datos): se reentrena y se guardan los artefactos que usa la API.

El universo de candidatos en la evaluación son los POIs que sobreviven al k-core; los POIs ya vistos del usuario se excluyen.
La "cabeza" son el 20 % de POIs con más interacciones de entrenamiento y el resto es la "cola larga".

## API

| Método y ruta | Uso |
|---|---|
| `GET /api/health` | estado y tamaños |
| `GET /api/categorias` | macrocategorías y número de POIs |
| `GET /api/pois?q=&categoria=&limit=` | búsqueda por nombre (sin acentos) |
| `GET /api/usuarios-demo` | perfiles de ejemplo |
| `GET /api/usuarios/{id}/recomendaciones` | `k, categorias, lat, lon, radio_km, incluir_cola_larga` |
| `POST /api/recomendaciones` | `liked_poi_ids, categorias, lat, lon, radio_km, k, incluir_cola_larga` |
| `GET /api/modelo` | métricas de evaluación y configuración |

Documentación interactiva de FastAPI en `/docs` mientras corre el servidor.

Cada sugerencia incluye `afinidad` (0 a 1, relativa a los candidatos de esa consulta), `distancia_km` si se dio ubicación y
una `razon` ("Parecido a «X»" a partir del historial o los POIs elegidos).