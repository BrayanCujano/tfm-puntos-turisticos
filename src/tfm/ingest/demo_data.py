"""Generador de datos SINTÉTICOS con el mismo esquema que df_Madrid.pickle.

Sirve para probar el pipeline completo sin los datos reales (pruebas automáticas y humo).
No contiene ningún dato real. Las preferencias de los usuarios siguen grupos de gustos
plantados a propósito, de modo que los modelos colaborativos deberían superar a la popularidad.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]

GRUPOS = {
    "museos": (["Museos de arte", "Museos especializados"],
               ["cuadros", "pintura", "exposición", "obras", "colección", "artistas", "sala", "museo"]),
    "religioso": (["Iglesias y catedrales", "Lugares sagrados y religiosos"],
                  ["iglesia", "altar", "capilla", "catedral", "misa", "órgano", "retablo", "claustro"]),
    "parques": (["Parques", "Jardines"],
                ["parque", "paseo", "árboles", "jardín", "lago", "sombra", "pasear", "fuente"]),
    "patrimonio": (["Monumentos y estatuas", "Lugares históricos"],
                   ["monumento", "estatua", "historia", "plaza", "piedra", "siglo", "histórico", "puerta"]),
    "espectaculos": (["Teatros"],
                     ["teatro", "función", "actores", "escenario", "musical", "entradas", "obra", "butacas"]),
}
GENERICAS = ["madrid", "bonito", "visita", "recomendable", "centro", "gente", "muy", "lugar", "ciudad", "vale"]


def make_demo_raw(n_users: int = 2500, n_pois: int = 250, seed: int = 7) -> pd.DataFrame:
    """Genera reseñas sintéticas reproducibles con el esquema de entrada del proyecto."""
    rng = np.random.default_rng(seed)
    grupos = list(GRUPOS)
    poi_grupo = rng.choice(len(grupos), n_pois)
    poi_pop = rng.zipf(2.0, n_pois).astype(float).clip(max=20)
    poi_ids = [str(1000 + i) for i in range(n_pois)]
    lat = 40.416 + rng.normal(0, 0.02, n_pois)
    lon = -3.703 + rng.normal(0, 0.02, n_pois)
    sin_coord = rng.random(n_pois) < 0.05
    pois = []
    for i in range(n_pois):
        tags = list(GRUPOS[grupos[poi_grupo[i]]][0][: rng.integers(1, 3)])
        if rng.random() < 0.4:
            tags.append("Puntos emblemáticos y de interés")
        coords = [0.0, 0.0] if sin_coord[i] else [float(lat[i]), float(lon[i])]
        pois.append((poi_ids[i], f"Lugar demo {i} ({grupos[poi_grupo[i]]})", tags,
                     f"Calle Demo {i}, 28001 Madrid España", coords))

    filas = []
    for u in range(n_users):
        uid = hashlib.md5(f"user{u}".encode()).hexdigest().upper()
        g_pref = rng.choice(len(grupos), size=rng.integers(1, 3), replace=False)
        n_res = int(np.clip(rng.zipf(1.5), 1, 60))
        if rng.random() < 0.35:
            n_res = max(n_res, 6)  # asegura un núcleo de usuarios activos
        base_year = int(rng.integers(2012, 2019))
        vistos = set()
        for _ in range(n_res):
            if rng.random() < 0.85:
                cand = np.where(np.isin(poi_grupo, g_pref))[0]
            else:
                cand = np.arange(n_pois)
            p = poi_pop[cand] / poi_pop[cand].sum()
            j = int(rng.choice(cand, p=p))
            if j in vistos:
                continue
            vistos.add(j)
            en_gusto = poi_grupo[j] in g_pref
            rating = int(rng.choice([3, 4, 5], p=[0.1, 0.3, 0.6] if en_gusto else [0.4, 0.4, 0.2]))
            fecha = (f"{int(rng.integers(1, 29))} de {MESES[int(rng.integers(0, 12))]} "
                     f"de {base_year + int(rng.integers(0, 3))}")
            vocab = GRUPOS[grupos[poi_grupo[j]]][1]
            palabras = list(rng.choice(vocab, 6)) + list(rng.choice(GENERICAS, 4))
            rng.shuffle(palabras)
            pid, nombre, tags, direccion, coords = pois[j]
            filas.append({
                "imageId": [], "imageUrl": [], "idPOI": pid, "namePOI": nombre, "tagsPOI": tags,
                "locationPOI": direccion, "coordenatesPOI": coords, "geoId": "187514",
                "reviewId": f"r{len(filas)}", "LinkReview": "", "reviewTitle": "Reseña demo",
                "userId": uid, "userName": f"usuario_demo_{u}", "userLocation": "Demo, España",
                "text": " ".join(palabras), "dateReview": fecha, "rating": str(rating),
                "dateExperience": fecha,
            })
    return pd.DataFrame(filas)
