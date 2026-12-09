"""Interpretación de fechas escritas en español."""

from __future__ import annotations

import re

import pandas as pd

MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
         "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}

_RX = re.compile(r"(\d{1,2})\s+de\s+([a-záéíóúñ]+)\s+de\s+(\d{4})", re.IGNORECASE)


def parse_fecha_es(texto) -> pd.Timestamp:
    """'27 de mayo de 2014' -> Timestamp(2014-05-27). Devuelve NaT si no se puede interpretar."""
    if not isinstance(texto, str):
        return pd.NaT
    m = _RX.search(texto)
    if not m:
        return pd.NaT
    dia, mes, anio = m.groups()
    mes_n = MESES.get(mes.lower())
    if mes_n is None:
        return pd.NaT
    try:
        return pd.Timestamp(int(anio), mes_n, int(dia))
    except ValueError:
        return pd.NaT
