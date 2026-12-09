"""Macrocategorías a partir de las etiquetas (tagsPOI) de TripAdvisor.

Una etiqueta específica gana a la genérica "Puntos emblemáticos y de interés".
El orden de las reglas es la prioridad.
"""
from __future__ import annotations

import unicodedata

REGLAS = [
    ("Museos", ("museo",)),
    ("Religioso", ("iglesia", "catedral", "sagrad", "religios")),
    ("Parques y jardines", ("parque", "jardin", "zoo", "acuario")),
    ("Espectáculos", ("teatro", "espectacul", "concierto", "cine", "flamenco")),
    ("Arte y cultura", ("galeria", "arte", "cultural", "biblioteca")),
    ("Compras", ("comerci", "mercad", "tienda", "outlet")),
    ("Patrimonio y monumentos", ("monument", "estatua", "histor", "arquitect", "castillo", "palacio",
                                 "puente", "fuente")),
    ("Puntos de interés", ("emblem", "interes")),
]
OTROS = "Otros"
MACROS = [r[0] for r in REGLAS] + [OTROS]


def _norm(s: str) -> str:
    """Pasa el texto a minúsculas y elimina marcas diacríticas para comparar etiquetas."""
    s = unicodedata.normalize("NFD", str(s).lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def macro_categoria(tags) -> str:
    """Devuelve la macrocategoría de una lista (o arreglo) de etiquetas."""
    if tags is None or isinstance(tags, float):
        return OTROS
    if isinstance(tags, str):
        tags = [tags]
    normalizadas = [_norm(t) for t in tags]
    for nombre, claves in REGLAS:
        if any(c in t for t in normalizadas for c in claves):
            return nombre
    return OTROS
