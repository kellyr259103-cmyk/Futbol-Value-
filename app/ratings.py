"""Fase 2 (a) — Ratings de fuerza con decaimiento temporal.

Todos los ratings se estiman con **medias ponderadas exponencialmente**:

    w_j = exp(-xi * dias_desde_jornada_j)          (xi ≈ 0.0018/día, ~2 años de vida útil)

    media_ponderada = Σ (w_j · valor_j) / Σ w_j

Fuerzas por equipo y línea de conteo (corners, faltas, tarjetas):

    μ(local→visita) = media_liga · ataque_local[local] · defensa_visita[visita]

con

    ataque_local[i]   = media_pond(goles/corners que anotó i en casa)  / media_liga_local
    defensa_visita[j] = media_pond(lo que cedió j jugando fuera)       / media_liga_local

Es decir: *fuerza propia × debilidad rival × media de liga*. Los ratios se
someten a un suavizado hacia 1 (prior de `suavizado` partidos) para evitar
estimaciones extremas con pocos datos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

XI_DEFECTO = 0.0018


def pesos_decaimiento(
    fechas: pd.Series | np.ndarray, xi: float = XI_DEFECTO, ref: pd.Timestamp | None = None
) -> np.ndarray:
    """Peso exponencial ``exp(-xi · días)`` de cada partido.

    ``ref`` es la fecha de corte (por defecto la más reciente): los partidos
    más antiguos pesan menos al estimar la fuerza actual de un equipo.
    """
    f = pd.to_datetime(pd.Series(fechas))
    corte = pd.Timestamp(ref) if ref is not None else f.max()
    dias = (corte - f).dt.days.astype(float).to_numpy()
    dias = np.clip(dias, 0.0, None)
    return np.exp(-float(xi) * dias)


def media_ponderada(valores: np.ndarray | pd.Series, pesos: np.ndarray) -> float:
    """Media ponderada con normalización ``Σ(w·v)/Σw``."""
    v = np.asarray(valores, dtype=float)
    w = np.asarray(pesos, dtype=float)
    if v.size == 0:
        return float("nan")
    suma = w.sum()
    if suma <= 0:
        return float(v.mean())
    return float(np.sum(w * v) / suma)


def suavizar(estimado: float, n_efectivo: float, suavizado: float = 5.0) -> float:
    """Media entre el estimado y 1 (prior) ponderada por partidos observados.

    ``(n·r̂ + k·1)/(n + k)`` — con pocos partidos el ratio se acerca a 1
    (equipo «medio») y con muchos prevalece el dato.
    """
    if not math.isfinite(n_efectivo):
        return 1.0
    k = max(float(suavizado), 0.0)
    return float((max(n_efectivo, 0.0) * estimado + k * 1.0) / (max(n_efectivo, 0.0) + k))


@dataclass
class FuerzasConteo:
    """Fuerzas de ataque/defensa por equipo para una variable de conteo."""

    columna: str
    media_liga_local: float
    media_liga_visita: float
    ataque_local: dict[str, float] = field(default_factory=dict)
    ataque_visita: dict[str, float] = field(default_factory=dict)
    defensa_local: dict[str, float] = field(default_factory=dict)
    defensa_visita: dict[str, float] = field(default_factory=dict)
    n_partidos: dict[str, int] = field(default_factory=dict)

    def esperadas(self, local: str, visitante: str) -> tuple[float, float]:
        """Medias esperadas ``(local, visitante)`` del conteo para un partido.

        ``μ_local = media_liga_local · ataque_local[local] · defensa_visita[visitante]``
        ``μ_visita = media_liga_visita · ataque_visita[visitante] · defensa_local[local]``
        """
        a_l = self.ataque_local.get(local, 1.0)
        d_v = self.defensa_visita.get(visitante, 1.0)
        a_v = self.ataque_visita.get(visitante, 1.0)
        d_l = self.defensa_local.get(local, 1.0)
        mu_h = max(self.media_liga_local * a_l * d_v, 1e-6)
        mu_a = max(self.media_liga_visita * a_v * d_l, 1e-6)
        return mu_h, mu_a


def estimar_fuerzas_conteo(
    df: pd.DataFrame,
    columna_local: str,
    columna_visita: str,
    *,
    xi: float = XI_DEFECTO,
    suavizado: float = 5.0,
    fecha: str = "Date",
    equipo_local: str = "HomeTeam",
    equipo_visitante: str = "AwayTeam",
    medias: tuple[float, float] | None = None,
    fecha_corte: pd.Timestamp | None = None,
) -> FuerzasConteo:
    """Estima fuerzas de ataque/defensa para una variable de conteo.

    Delega en :func:`league_stats.fuerzas_columnas` (el cálculo de medias y
    ratios vive en ese módulo para todo el proyecto). Los equipos sin datos
    reciben ratio 1 (media de liga); ``medias`` inyecta las medias de liga
    ya calculadas por el llamador.
    """
    from . import league_stats  # import local: league_stats importa este módulo

    return league_stats.fuerzas_columnas(
        df,
        columna_local,
        columna_visita,
        xi=xi,
        k=suavizado,
        fecha=fecha,
        equipo_local=equipo_local,
        equipo_visitante=equipo_visitante,
        medias=medias,
        fecha_corte=fecha_corte,
    )


def factor_arbitro(
    df: pd.DataFrame,
    columna: str,
    *,
    xi: float = XI_DEFECTO,
    suavizado: float = 10.0,
    fecha: str = "Date",
    arbitro: str = "Referee",
) -> dict[str, float]:
    """Factor por árbitro: media del árbitro / media de liga, suavizado a 1.

    ``factor = (Σw·tarjetas_a + k·media_liga) / (Σw + k) / media_liga``
    — con pocos partidos del árbitro el factor se acerca a 1. La media de
    liga (denominador) sale de :func:`league_stats.media_columna`.
    """
    from . import league_stats  # import local: league_stats importa este módulo

    trabajo = df[[fecha, arbitro, columna]].copy()
    trabajo[columna] = pd.to_numeric(trabajo[columna], errors="coerce")
    trabajo = trabajo.dropna(subset=[columna])
    trabajo = trabajo[trabajo[arbitro].notna() & (trabajo[arbitro].astype(str).str.strip() != "")]
    if trabajo.empty:
        return {}
    trabajo["_w"] = pesos_decaimiento(trabajo[fecha], xi)
    liga = league_stats.media_columna(trabajo, columna, xi=xi, fecha=fecha)
    if not math.isfinite(liga) or liga <= 0:
        return {}
    k = max(float(suavizado), 0.0)
    factores: dict[str, float] = {}
    for ref, sub in trabajo.groupby(trabajo[arbitro].astype(str).str.strip()):
        masa = float(sub["_w"].sum())
        media_ref = media_ponderada(sub[columna], sub["_w"])
        factor = (masa * media_ref + k * liga) / (masa + k) / liga
        factores[ref] = float(factor)
    return factores


def fuerzas_iniciales_goles(
    df: pd.DataFrame,
    *,
    xi: float = XI_DEFECTO,
    fecha: str = "Date",
    equipo_local: str = "HomeTeam",
    equipo_visitante: str = "AwayTeam",
    goles_local: str = "FTHG",
    goles_visita: str = "FTAG",
    medias_liga: tuple[float, float] | None = None,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Punto de partida para Dixon-Coles: ``(ataque, defensa, mu, ventaja_local)``.

    La **media de liga** (``media_local``, ``media_visita``) es el valor inicial
    de ``μ`` y ``γ``: ``mu ≈ log(media_visita)`` y
    ``ventaja_local ≈ log(media_local / media_visita)``. Se inyecta con
    ``medias_liga=(local, visita)`` — sale de ``league_stats`` — y si no se
    indica se estima de la propia muestra con decaimiento temporal.

    ``ataque_i ≈ log(media_goles_a_favor_i / media_local)``,
    ``defensa_i ≈ log(media_goles_en_contra_i / media_local)`` (β>0 ⇒ encaja
    más que la media).
    """
    trabajo = df[[fecha, equipo_local, equipo_visitante, goles_local, goles_visita]].copy()
    for col in (goles_local, goles_visita):
        trabajo[col] = pd.to_numeric(trabajo[col], errors="coerce")
    trabajo = trabajo.dropna(subset=[goles_local, goles_visita])
    if trabajo.empty:
        return {}, {}, math.log(1.3), math.log(1.2)
    w = pesos_decaimiento(trabajo[fecha], xi)
    trabajo = trabajo.assign(_w=w)
    if medias_liga is not None:
        media_local = max(float(medias_liga[0]), 1e-6)
        media_visita = max(float(medias_liga[1]), 1e-6)
    else:
        media_local = max(media_ponderada(trabajo[goles_local], w), 1e-6)
        media_visita = max(media_ponderada(trabajo[goles_visita], w), 1e-6)
    media = media_local

    ataque: dict[str, float] = {}
    defensa: dict[str, float] = {}
    for equipo in sorted(set(trabajo[equipo_local]) | set(trabajo[equipo_visitante])):
        casa = trabajo[trabajo[equipo_local] == equipo]
        fuera = trabajo[trabajo[equipo_visitante] == equipo]
        anota_casa = media_ponderada(casa[goles_local], casa["_w"]) if len(casa) else media
        anota_fuera = media_ponderada(fuera[goles_visita], fuera["_w"]) if len(fuera) else media
        encaja_casa = media_ponderada(casa[goles_visita], casa["_w"]) if len(casa) else media
        encaja_fuera = media_ponderada(fuera[goles_local], fuera["_w"]) if len(fuera) else media
        anotados = (anota_casa + anota_fuera) / 2
        encajados = (encaja_casa + encaja_fuera) / 2
        ataque[equipo] = float(np.log(max(anotados, 1e-3) / media))
        # β = defensa: encaja más que la media ⇒ β > 0 (el rival anota más)
        defensa[equipo] = float(np.log(max(encajados, 1e-3) / media))
    return (
        ataque,
        defensa,
        float(np.log(media_visita)),
        float(np.log(media_local / media_visita)),
    )
