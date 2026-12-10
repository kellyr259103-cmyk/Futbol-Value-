"""Fase 2 (b) — Factor de contexto del partido: rivalidad e importancia.

Multiplicador **sobre la media esperada** de los conteos (tarjetas, faltas,
corners); los goles (Dixon-Coles) no se tocan::

    factor = (1 + w_intensidad · (I − 1)) · (1 + w_importancia · (A − 0.5))

* ``I`` — **intensidad / rivalidad**: media ponderada con decaimiento del
  conteo (p. ej. tarjetas local+visita) en los partidos **cara a cara** entre
  los dos equipos, dividida por la media de liga y suavizada hacia 1 con un
  prior de ``suavizado`` partidos (misma fórmula que los factores de
  árbitro). Los derbis se detectan solos: su histórico de tarjetas/faltas
  queda por encima de la media de la liga (``I > 1``).
* ``A`` — **apuro / importancia**: posición en la tabla al corte; 0 en mitad
  de tabla y 1 en lucha por título o descenso (``A = 0.5`` cuando no hay
  datos ⇒ factor neutro en ese término).

Ambos términos son **configurables por familia** (pesos en Ajustes); con
peso 0 el factor es 1 y el mercado queda intacto. El factor se aplica como
``μ · factor`` en ``ModeloConteo.esperadas`` y conserva la proporción
local/visita (escala ambas expectativas por igual).

Sólo se usa en la pantalla de Predicción (el backtest no lo aplica), y el
contexto se **recorta en la fecha del partido**: sólo partidos anteriores,
sin fuga de información futura (ver ``fecha_corte`` en
:func:`calcular_contexto`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

from . import league_stats
from . import ratings

SEP = "\x1f"
"""Separador interno de los pares ordenados (no aparece en nombres de equipo)."""

PESOS_CONTEXTO_DEFECTO: dict[str, dict[str, float]] = {
    # familia → pesos (intensidad rivalidad, importancia tabla)
    "tarjetas": {"intensidad": 0.30, "importancia": 0.15},
    "faltas": {"intensidad": 0.25, "importancia": 0.12},
    "corners": {"intensidad": 0.10, "importancia": 0.05},
}
"""Pesos por defecto: tarjetas > faltas > corners (goles sin contexto)."""


def familia_de(nombre_conteo: str) -> str:
    """Familia de pesos de un modelo de conteo (``tarjetas_amarillas`` → ``tarjetas``)."""
    return "tarjetas" if str(nombre_conteo).startswith("tarjetas") else str(nombre_conteo)


def _clave_par(a: str, b: str) -> str:
    """Clave **no ordenada** del par (el orden local/visita no importa)."""
    x, y = str(a), str(b)
    return x + SEP + y if x <= y else y + SEP + x


@dataclass(frozen=True)
class ContextoLiga:
    """Tablas de contexto precalculadas para una liga (a la fecha de corte)."""

    intensidad: dict[str, dict[str, float]] = field(default_factory=dict)
    """``variable → "local|visita" → I`` (ratio cara a cara vs media de liga)."""

    apuro: dict[str, float] = field(default_factory=dict)
    """``equipo → A ∈ [0, 1]`` (0 = mitad de tabla, 1 = título/descenso)."""

    fecha_corte: pd.Timestamp | None = None
    n_cara_a_cara: dict[str, int] = field(default_factory=dict)
    """Partidos cara a cara observados por variable (transparencia)."""

    # ---------------------------------------------------------------- consultas
    def intensidad_de(self, variable: str, local: str, visitante: str) -> float:
        """``I`` del par para esa variable; 1.0 si no hay historial."""
        return float(self.intensidad.get(str(variable), {}).get(_clave_par(local, visitante), 1.0))

    def apuro_de(self, equipo: str) -> float:
        """``A`` del equipo; 0.5 (neutral) si no está en la tabla."""
        return float(self.apuro.get(str(equipo), 0.5))

    def apuro_partido(self, local: str, visitante: str) -> float:
        """Apuro medio del cruce: promedio del de ambos equipos."""
        return (self.apuro_de(local) + self.apuro_de(visitante)) / 2.0

    # ---------------------------------------------------------------- factor
    def factor(
        self,
        variable: str,
        local: str,
        visitante: str,
        *,
        peso_intensidad: float = 0.0,
        peso_importancia: float = 0.0,
    ) -> float:
        """Factor multiplicador de la media esperada (ver docstring del módulo).

        Recortado a ``[0.3, 3.0]`` para que ningún peso disparado rompa el
        modelo (los pesos configurables tienen límites en la UI).
        """
        f = 1.0
        pi = float(peso_intensidad)
        if pi != 0.0:
            f *= 1.0 + pi * (self.intensidad_de(variable, local, visitante) - 1.0)
        pa = float(peso_importancia)
        if pa != 0.0:
            f *= 1.0 + pa * (self.apuro_partido(local, visitante) - 0.5)
        if not math.isfinite(f):
            return 1.0
        return float(np.clip(f, 0.3, 3.0))

    def factores(
        self,
        local: str,
        visitante: str,
        pesos: Mapping[str, Mapping[str, float]] | None = None,
    ) -> dict[str, float]:
        """``{modelo_de_conteo: factor}`` para todas las variables con pesos.

        Las familias sin pesos configurados no aparecen (el llamador usa 1.0).
        """
        pesos = pesos or PESOS_CONTEXTO_DEFECTO
        salida: dict[str, float] = {}
        for variable in self.intensidad:
            w = pesos.get(familia_de(variable)) or pesos.get(variable)
            if not w:
                continue
            salida[variable] = self.factor(
                variable,
                local,
                visitante,
                peso_intensidad=float(w.get("intensidad", 0.0)),
                peso_importancia=float(w.get("importancia", 0.0)),
            )
        return salida


# --------------------------------------------------------------------------------------
# Estimación
# --------------------------------------------------------------------------------------


def _apuro_tabla(
    df: pd.DataFrame,
    equipo_local: str,
    equipo_visitante: str,
    goles_local: str,
    goles_visita: str,
) -> dict[str, float]:
    """Apuro por equipo según la clasificación al corte.

    Puntos (3/1/0) y diferencia de goles de **todos** los partidos del
    DataFrame (que ya está cortado en la fecha máxima, sin fugas):
    ``A = |posición − (n+1)/2| / ((n−1)/2)`` → 0 en mitad de tabla, 1 en
    los extremos (título y descenso).
    """
    h = df[equipo_local].astype(str)
    v = df[equipo_visitante].astype(str)
    equipos = sorted(set(h) | set(v))
    if len(equipos) < 2:
        return {}
    ftr = df["FTR"].astype(str) if "FTR" in df.columns else None
    hg = pd.to_numeric(df.get(goles_local), errors="coerce")
    ag = pd.to_numeric(df.get(goles_visita), errors="coerce")
    if ftr is None:
        ftr = pd.Series(
            np.where(hg.isna() | ag.isna(), "D", np.where(hg > ag, "H", np.where(hg < ag, "A", "D"))),
            index=df.index,
        )

    puntos = dict.fromkeys(equipos, 0)
    gf = dict.fromkeys(equipos, 0)
    gc = dict.fromkeys(equipos, 0)
    for lh, lv, r, x, y in zip(h, v, ftr, hg, ag):
        r = str(r)
        if r == "H":
            puntos[lh] += 3
        elif r == "A":
            puntos[lv] += 3
        elif r == "D":
            puntos[lh] += 1
            puntos[lv] += 1
        if np.isfinite(x) and np.isfinite(y):
            gf[lh] += int(x)
            gc[lh] += int(y)
            gf[lv] += int(y)
            gc[lv] += int(x)

    orden = sorted(equipos, key=lambda e: (-puntos[e], -(gf[e] - gc[e]), e))
    n = len(orden)
    salida: dict[str, float] = {}
    for pos, equipo in enumerate(orden, start=1):
        if n <= 1:
            salida[equipo] = 0.5
        else:
            salida[equipo] = float(np.clip(abs(pos - (n + 1) / 2.0) / ((n - 1) / 2.0), 0.0, 1.0))
    return salida


def calcular_contexto(
    df: pd.DataFrame,
    *,
    xi: float = ratings.XI_DEFECTO,
    fecha: str = "Date",
    equipo_local: str = "HomeTeam",
    equipo_visitante: str = "AwayTeam",
    goles_local: str = "FTHG",
    goles_visita: str = "FTAG",
    columnas: Mapping[str, tuple[str, str]] | None = None,
    suavizado: float = 5.0,
    fecha_corte: pd.Timestamp | None = None,
) -> ContextoLiga:
    """Estima intensidad cara a cara y apuro de tabla para cada variable.

    ``columnas`` mapea ``nombre_modelo_conteo → (columna_local, columna_visita)``
    (p. ej. ``{"corners": ("HC", "AC"), "tarjetas_amarillas": ("HY", "AY")}``).
    Las columnas ausentes o vacías se omiten. Todo se calcula con decaimiento
    temporal ``xi`` y a la fecha de corte del propio DataFrame.

    ``fecha_corte`` **sin fugas**: si se indica, sólo entran partidos con
    fecha *estrictamente anterior* (los del propio partido predicho y los
    posteriores se excluyen ⇒ nunca se usa información futura). Con un corte
    anterior a todos los partidos devuelve un contexto neutro (factor 1).
    """
    if df.empty:
        return ContextoLiga()
    trabajo = df.copy()
    trabajo[fecha] = pd.to_datetime(trabajo[fecha], errors="coerce")
    trabajo = trabajo.dropna(subset=[fecha])
    if fecha_corte is not None:
        corte = pd.Timestamp(fecha_corte)
        trabajo = trabajo.loc[trabajo[fecha] < corte]
    if trabajo.empty:
        return ContextoLiga()
    corte = trabajo[fecha].max() if fecha_corte is None else pd.Timestamp(fecha_corte)
    trabajo = trabajo.assign(_w=ratings.pesos_decaimiento(trabajo[fecha], xi, ref=corte))

    intensidad: dict[str, dict[str, float]] = {}
    conteos: dict[str, int] = {}
    for nombre, (col_h, col_a) in (columnas or {}).items():
        if col_h not in trabajo.columns or col_a not in trabajo.columns:
            continue
        total = pd.to_numeric(trabajo[col_h], errors="coerce") + pd.to_numeric(trabajo[col_a], errors="coerce")
        validas = total.notna()
        if not bool(validas.any()):
            continue
        sub = trabajo.loc[validas].assign(_total=total.loc[validas])
        # sub ya está recortado en la fecha de corte: sin fecha_corte aquí para
        # no excluir los partidos del día máximo (la media no depende del ref)
        media_liga = league_stats.media_columna(sub, "_total", xi=xi)
        if not math.isfinite(media_liga) or media_liga <= 0:
            continue
        pares = pd.Series(
            [_clave_par(a, b) for a, b in zip(sub[equipo_local].astype(str), sub[equipo_visitante].astype(str))],
            index=sub.index,
        )
        tabla: dict[str, float] = {}
        n_pares = 0
        for clave, grupo in sub.groupby(pares, sort=False):
            masa = float(grupo["_w"].sum())
            if masa <= 0:
                continue
            ratio = ratings.media_ponderada(grupo["_total"], grupo["_w"]) / media_liga
            # suavizado hacia 1 (prior de `suavizado` partidos), igual que árbitros
            i_s = ratings.suavizar(ratio, masa, suavizado)
            a, b = str(clave).split(SEP)
            tabla[_clave_par(a, b)] = float(i_s)
            n_pares += 1
        intensidad[str(nombre)] = tabla
        conteos[str(nombre)] = n_pares

    apuro = _apuro_tabla(trabajo, equipo_local, equipo_visitante, goles_local, goles_visita)
    return ContextoLiga(
        intensidad=intensidad,
        apuro=apuro,
        fecha_corte=corte,
        n_cara_a_cara=conteos,
    )
