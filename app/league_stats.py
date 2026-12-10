"""Fase 4 — Medias de liga por mercado y fuerzas relativas a la media.

Módulo central de estadísticas de liga: **todos los modelos beben de aquí**
(Dixon-Coles para goles, conteos para corners/faltas/tarjetas, el factor del
árbitro y el factor de contexto). Si antes cada módulo calculaba sus medias a
su manera, ahora el cálculo vive sólo en este módulo.

1. **Medias por (liga, temporada, mercado)** — separadas de local y visitante:

       media = Σ(wⱼ · valorⱼ) / Σ wⱼ      wⱼ = exp(−ξ · días)   (mismo ξ que el modelo)

   Mercados soportados (:data:`MERCADOS`): goles (FTHG/FTAG), corners (HC/AC),
   faltas (HF/AF), tarjetas amarillas (HY/AY) y rojas (HR/AR), tiros (HS/AS)
   y tiros a puerta (HST/AST) si las columnas existen.

2. **Mezcla con la temporada anterior**: si una temporada tiene menos de
   ``n_min`` partidos (50, inicio de temporada),

       media = (n · media_actual + 50 · media_anterior) / (n + 50)

3. **Persistencia**: la tabla SQLite ``medias_liga`` con columnas
   ``liga, temporada, mercado, media_local, media_visitante, n_partidos`` se
   recalcula al importar datos nuevos (:func:`recalcular_medias`).

4. **Sin fugas**: :func:`get_league_avg` acepta ``fecha_corte`` y usa **sólo**
   partidos estrictamente anteriores — el backtest y la predicción nunca ven
   información futura. Con ``df=`` usa un DataFrame en memoria (backtest) y
   sin él lee la BD (UI/CLI).

Además centraliza las **fuerzas relativas a la media** que usan los modelos de
conteo (``λ = media_liga · ataque · defensa``) con suavizado hacia 1
(``k = 5`` configurable): :func:`fuerzas_columnas` / :func:`fuerzas_mercado`.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from . import ratings

XI_DEFECTO = ratings.XI_DEFECTO
"""ξ por defecto (mismo valor que ``ratings``/modelos)."""

N_MIN_TEMPORADA = 50
"""Partidos mínimos de una temporada antes de no mezclar con la anterior."""

K_SUAVIZADO_DEFECTO = 5.0
"""Prior de suavizado de las fuerzas hacia 1 (equipo «medio»)."""

MERCADOS: dict[str, tuple[str, str]] = {
    "goles": ("FTHG", "FTAG"),
    "corners": ("HC", "AC"),
    "faltas": ("HF", "AF"),
    "tarjetas_amarillas": ("HY", "AY"),
    "tarjetas_rojas": ("HR", "AR"),
    "tiros": ("HS", "AS"),
    "tiros_puerta": ("HST", "AST"),
}
"""Mercado → (columna_local, columna_visitante)."""

COLUMNAS_TABLA: tuple[str, ...] = (
    "liga",
    "temporada",
    "mercado",
    "media_local",
    "media_visitante",
    "n_partidos",
)
"""Columnas de la tabla ``medias_liga`` (fijadas por especificación)."""

SQL_MEDIAS_LIGA = (
    "CREATE TABLE IF NOT EXISTS medias_liga (\n"
    '    "liga" TEXT NOT NULL,\n'
    '    "temporada" TEXT NOT NULL,\n'
    '    "mercado" TEXT NOT NULL,\n'
    '    "media_local" REAL NOT NULL,\n'
    '    "media_visitante" REAL NOT NULL,\n'
    '    "n_partidos" INTEGER NOT NULL,\n'
    '    PRIMARY KEY ("liga", "temporada", "mercado")\n'
    ")"
)


# --------------------------------------------------------------------------------------
# Valor por mercado
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MediasLiga:
    """Media de liga de un mercado (local y visitante) con su nº de partidos."""

    liga: str
    temporada: str
    mercado: str
    media_local: float
    media_visitante: float
    n_partidos: int
    mezclada: bool = False
    """True si se mezcló con la temporada anterior (n < n_min)."""

    @property
    def valida(self) -> bool:
        """¿Hay medias positivas y finitas?"""
        return bool(
            math.isfinite(self.media_local)
            and math.isfinite(self.media_visitante)
            and self.media_local > 0
            and self.media_visitante > 0
        )


def columnas_mercado(mercado: str, columnas: tuple[str, str] | None = None) -> tuple[str, str]:
    """``(columna_local, columna_visita)`` de un mercado (o las dadas)."""
    if columnas is not None:
        return str(columnas[0]), str(columnas[1])
    try:
        col_h, col_a = MERCADOS[str(mercado)]
    except KeyError as exc:
        raise KeyError(f"Mercado desconocido: {mercado!r} (usa una clave de MERCADOS o columnas=)") from exc
    return col_h, col_a


def _limpiar(
    df: pd.DataFrame,
    columnas: Sequence[str] | tuple[str, ...],
    fecha: str,
    *,
    extras: Sequence[str] = (),
) -> pd.DataFrame:
    """Copia con las columnas a numérico, fechas parseadas y filas válidas.

    ``extras`` son columnas que se conservan sin convertir a numérico
    (p. ej. los nombres de equipo).
    """
    seleccion = [fecha] + [c for c in columnas if c != fecha] + [c for c in extras if c != fecha]
    trabajo = df.loc[:, [c for c in dict.fromkeys(seleccion) if c in df.columns]].copy()
    if fecha in trabajo.columns:
        trabajo[fecha] = pd.to_datetime(trabajo[fecha], errors="coerce")
    for c in columnas:
        if c in trabajo.columns:
            trabajo[c] = pd.to_numeric(trabajo[c], errors="coerce")
    return trabajo


def _medias_de(
    trabajo: pd.DataFrame,
    col_local: str,
    col_visita: str,
    *,
    xi: float,
    fecha: str,
    fecha_corte: pd.Timestamp | None = None,
) -> tuple[float, float, int]:
    """Medias ponderadas local/visitante de un marco ya limpio.

    Con ``fecha_corte`` sólo entran partidos estrictamente anteriores (sin
    fugas) y el peso se referencia en ese corte (la media no depende de la
    referencia: el factor común se cancela en la razón).
    """
    sub = trabajo
    if fecha_corte is not None:
        sub = sub.loc[sub[fecha] < pd.Timestamp(fecha_corte)]
    if sub.empty or col_local not in sub.columns or col_visita not in sub.columns:
        return float("nan"), float("nan"), 0
    sub = sub.dropna(subset=[col_local, col_visita])
    if sub.empty:
        return float("nan"), float("nan"), 0
    w = ratings.pesos_decaimiento(sub[fecha], xi, ref=fecha_corte)
    l_h = ratings.media_ponderada(sub[col_local], w)
    l_a = ratings.media_ponderada(sub[col_visita], w)
    return l_h, l_a, int(len(sub))


def medias_muestra(
    df: pd.DataFrame,
    mercado: str | None = None,
    *,
    columnas: tuple[str, str] | None = None,
    xi: float = XI_DEFECTO,
    fecha_corte: pd.Timestamp | None = None,
    fecha: str = "Date",
    liga: str = "",
    temporada: str = "",
) -> MediasLiga:
    """Medias ponderadas local/visitante de un mercado sobre un DataFrame.

    Es el núcleo del cálculo: lo usan todos los modelos para sus medias de
    liga. Con ``fecha_corte`` sólo se mira información anterior (sin fugas).
    """
    col_h, col_a = columnas_mercado(mercado or "", columnas)
    trabajo = _limpiar(df, (col_h, col_a), fecha)
    ml, mv, n = _medias_de(trabajo, col_h, col_a, xi=xi, fecha=fecha, fecha_corte=fecha_corte)
    return MediasLiga(str(liga), str(temporada), str(mercado or f"{col_h}/{col_a}"), ml, mv, n)


def media_columna(
    df: pd.DataFrame,
    columna: str,
    *,
    xi: float = XI_DEFECTO,
    fecha_corte: pd.Timestamp | None = None,
    fecha: str = "Date",
) -> float:
    """Media ponderada de una sola columna (p. ej. el total de un conteo).

    La usan el factor del árbitro y el factor de contexto como «media de
    liga» de su denominador — antes cada uno la calculaba a su manera.
    """
    trabajo = _limpiar(df, (columna,), fecha)
    m, _, _ = _medias_de(trabajo, columna, columna, xi=xi, fecha=fecha, fecha_corte=fecha_corte)
    return m


# --------------------------------------------------------------------------------------
# Fuerzas relativas a la media (ataque/defensa por equipo)
# --------------------------------------------------------------------------------------


def fuerzas_columnas(
    df: pd.DataFrame,
    columna_local: str,
    columna_visita: str,
    *,
    xi: float = XI_DEFECTO,
    k: float = K_SUAVIZADO_DEFECTO,
    fecha: str = "Date",
    equipo_local: str = "HomeTeam",
    equipo_visitante: str = "AwayTeam",
    medias: tuple[float, float] | None = None,
    fecha_corte: pd.Timestamp | None = None,
) -> ratings.FuerzasConteo:
    """Fuerzas de ataque/defensa por equipo para un par de columnas.

    Para cada equipo (ver docstring del módulo)::

        ataque_local   = media(lo que anota EN CASA)      / media_liga_local
        defensa_local  = media(lo que cede EN CASA)       / media_liga_visita
        ataque_visita  = media(lo que anota de VISITANTE) / media_liga_visita
        defensa_visita = media(lo que cede de VISITANTE)  / media_liga_local

    Suavizado hacia 1 con ``k`` partidos de prior: ``(n·r̂ + k)/(n + k)``.
    ``medias`` permite inyectar las medias de liga ya calculadas (si no, se
    estiman de la propia muestra con ``fecha_corte``).
    """
    trabajo = _limpiar(
        df, (columna_local, columna_visita), fecha, extras=(equipo_local, equipo_visitante)
    )
    if fecha_corte is not None and fecha in trabajo.columns:
        trabajo = trabajo.loc[trabajo[fecha] < pd.Timestamp(fecha_corte)]
    trabajo = trabajo.dropna(subset=[columna_local, columna_visita])
    if trabajo.empty:
        raise ValueError(f"Sin datos para la columna {columna_local!r}/{columna_visita!r}.")
    if medias is None:
        l_h, l_a, _ = _medias_de(
            trabajo, columna_local, columna_visita, xi=xi, fecha=fecha, fecha_corte=fecha_corte
        )
    else:
        l_h, l_a = float(medias[0]), float(medias[1])
    l_h = max(l_h, 1e-6)
    l_a = max(l_a, 1e-6)
    trabajo = trabajo.assign(_w=ratings.pesos_decaimiento(trabajo[fecha], xi, ref=fecha_corte))

    local = trabajo[equipo_local].astype(str)
    visi = trabajo[equipo_visitante].astype(str)
    equipos = sorted(set(local) | set(visi))

    fuerzas = ratings.FuerzasConteo(columna=columna_local, media_liga_local=l_h, media_liga_visita=l_a)
    for equipo in equipos:
        es_local = local == equipo
        es_visita = visi == equipo
        w_l = trabajo.loc[es_local, "_w"].to_numpy()
        w_v = trabajo.loc[es_visita, "_w"].to_numpy()

        fuerzas.ataque_local[equipo] = ratings.suavizar(
            ratings.media_ponderada(trabajo.loc[es_local, columna_local], w_l) / l_h,
            float(w_l.sum()),
            k,
        )
        fuerzas.ataque_visita[equipo] = ratings.suavizar(
            ratings.media_ponderada(trabajo.loc[es_visita, columna_visita], w_v) / l_a,
            float(w_v.sum()),
            k,
        )
        fuerzas.defensa_local[equipo] = ratings.suavizar(
            ratings.media_ponderada(trabajo.loc[es_local, columna_visita], w_l) / l_a,
            float(w_l.sum()),
            k,
        )
        fuerzas.defensa_visita[equipo] = ratings.suavizar(
            ratings.media_ponderada(trabajo.loc[es_visita, columna_local], w_v) / l_h,
            float(w_v.sum()),
            k,
        )
        fuerzas.n_partidos[equipo] = int(es_local.sum() + es_visita.sum())
    return fuerzas


def fuerzas_mercado(
    df: pd.DataFrame,
    mercado: str,
    *,
    columnas: tuple[str, str] | None = None,
    xi: float = XI_DEFECTO,
    k: float = K_SUAVIZADO_DEFECTO,
    fecha: str = "Date",
    fecha_corte: pd.Timestamp | None = None,
    medias: tuple[float, float] | None = None,
) -> ratings.FuerzasConteo:
    """Igual que :func:`fuerzas_columnas` identificando el mercado por nombre."""
    col_h, col_a = columnas_mercado(mercado, columnas)
    return fuerzas_columnas(
        df,
        col_h,
        col_a,
        xi=xi,
        k=k,
        fecha=fecha,
        fecha_corte=fecha_corte,
        medias=medias,
    )


# --------------------------------------------------------------------------------------
# Medias por temporada (con mezcla) y persistencia en SQLite
# --------------------------------------------------------------------------------------


def temporada_anterior(temporada: str) -> str | None:
    """``"2024/25" → "2023/24"``; ``None`` si el formato no se entiende."""
    try:
        arranque = int(str(temporada).split("/")[0])
    except (ValueError, TypeError, IndexError):
        return None
    return f"{arranque - 1}/{str(arranque % 100).zfill(2)}"


def medias_temporadas(
    df: pd.DataFrame,
    *,
    xi: float = XI_DEFECTO,
    n_min: int = N_MIN_TEMPORADA,
    fecha: str = "Date",
) -> pd.DataFrame:
    """Tabla de medias por (liga, temporada, mercado) con la mezcla de la
    temporada anterior cuando ``n < n_min``.

    Devuelve un DataFrame con las columnas :data:`COLUMNAS_TABLA`.
    """
    requeridas = {"Liga", "Temporada", fecha}
    if df.empty or not requeridas.issubset(df.columns):
        return pd.DataFrame(columns=list(COLUMNAS_TABLA))
    filas: list[tuple] = []
    for (liga, temporada), grupo in df.groupby(["Liga", "Temporada"], dropna=True, sort=True):
        for mercado, (col_h, col_a) in MERCADOS.items():
            if col_h not in df.columns or col_a not in df.columns:
                continue
            trabajo = _limpiar(grupo, (col_h, col_a), fecha)
            ml, mv, n = _medias_de(trabajo, col_h, col_a, xi=xi, fecha=fecha)
            if n == 0 or not math.isfinite(ml):
                continue
            if n < int(n_min):
                previa = temporada_anterior(str(temporada))
                if previa is not None:
                    sub_prev = df[(df["Liga"] == liga) & (df["Temporada"] == previa)]
                    if not sub_prev.empty:
                        tp = _limpiar(sub_prev, (col_h, col_a), fecha)
                        pl, pv, np_ = _medias_de(tp, col_h, col_a, xi=xi, fecha=fecha)
                        if np_ > 0 and math.isfinite(pl):
                            # (n·actual + n_min·anterior) / (n + n_min)
                            ml = (n * ml + int(n_min) * pl) / (n + int(n_min))
                            mv = (n * mv + int(n_min) * pv) / (n + int(n_min))
            filas.append((str(liga), str(temporada), mercado, float(ml), float(mv), int(n)))
    return pd.DataFrame(filas, columns=list(COLUMNAS_TABLA))


def _ruta_bd(db: str | Path | None = None) -> Path:
    if db is None:
        from .data import DB_PATH  # import local: ``data`` importa este módulo al importar

        return Path(DB_PATH)
    return Path(db)


def _leer_partidos(db: str | Path | None = None) -> pd.DataFrame:
    """Partidos de la BD como DataFrame (vacío si no existe)."""
    ruta = _ruta_bd(db)
    if not ruta.exists():
        return pd.DataFrame()
    with sqlite3.connect(str(ruta)) as conn:
        df = pd.read_sql_query("SELECT * FROM partidos", conn)
    if df.empty:
        return df
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def recalcular_medias(
    db: str | Path | None = None,
    *,
    xi: float | None = None,
    n_min: int = N_MIN_TEMPORADA,
) -> int:
    """Recalcula la tabla ``medias_liga`` desde los partidos de la BD.

    Se ejecuta al importar datos nuevos (ver ``data.importar``). Devuelve el
    nº de filas escritas.
    """
    ruta = _ruta_bd(db)
    if not ruta.exists():
        return 0
    df = _leer_partidos(ruta)
    with sqlite3.connect(str(ruta)) as conn:
        conn.execute(SQL_MEDIAS_LIGA)
        conn.execute("DELETE FROM medias_liga")
        if df.empty or not {"Liga", "Temporada"}.issubset(df.columns):
            return 0
        tabla = medias_temporadas(df, xi=XI_DEFECTO if xi is None else float(xi), n_min=int(n_min))
        if tabla.empty:
            return 0
        registros = [
            tuple(fila)
            for fila in tabla[list(COLUMNAS_TABLA)].itertuples(index=False, name=None)
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO medias_liga "
            "(liga, temporada, mercado, media_local, media_visitante, n_partidos) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            registros,
        )
        return len(registros)


def leer_medias_guardadas(db: str | Path | None = None) -> pd.DataFrame:
    """Filas guardadas de ``medias_liga`` (DataFrame con :data:`COLUMNAS_TABLA`)."""
    ruta = _ruta_bd(db)
    if not ruta.exists():
        return pd.DataFrame(columns=list(COLUMNAS_TABLA))
    with sqlite3.connect(str(ruta)) as conn:
        try:
            df = pd.read_sql_query(
                'SELECT "liga", "temporada", "mercado", "media_local", "media_visitante", '
                '"n_partidos" FROM medias_liga '
                'ORDER BY "liga", "temporada", "mercado"',
                conn,
            )
        except sqlite3.Error:
            return pd.DataFrame(columns=list(COLUMNAS_TABLA))
    if df.empty:
        return pd.DataFrame(columns=list(COLUMNAS_TABLA))
    return df


def get_league_avg(
    liga: str,
    temporada: str,
    mercado: str,
    fecha_corte: pd.Timestamp | None = None,
    *,
    xi: float = XI_DEFECTO,
    n_min: int = N_MIN_TEMPORADA,
    db: str | Path | None = None,
    df: pd.DataFrame | None = None,
    columnas: tuple[str, str] | None = None,
) -> MediasLiga:
    """Media de liga de (liga, temporada, mercado) **sin fugas de datos**.

    * ``fecha_corte``: sólo partidos con fecha estrictamente anterior — el
      backtest la pasa con la fecha de la jornada para no mirar el futuro.
    * ``n_min``: si la temporada tiene menos partidos, se mezcla con la
      temporada anterior de la misma liga: ``(n·act + n_min·ant)/(n + n_min)``.
    * ``df``: fuente en memoria (backtest); sin él se lee la BD.
    * ``temporada`` vacío/None ⇒ media de toda la liga hasta la fecha.
    """
    origen = df if df is not None else _leer_partidos(db)
    if origen is None or origen.empty:
        return MediasLiga(str(liga), str(temporada), str(mercado), float("nan"), float("nan"), 0)

    trabajo = origen
    if liga and "Liga" in trabajo.columns:
        trabajo = trabajo.loc[trabajo["Liga"].astype(str) == str(liga)]
    con_temporada = bool(temporada) and "Temporada" in trabajo.columns
    actual = trabajo.loc[trabajo["Temporada"].astype(str) == str(temporada)] if con_temporada else trabajo
    if fecha_corte is not None and "Date" in actual.columns:
        actual = actual.loc[pd.to_datetime(actual["Date"], errors="coerce") < pd.Timestamp(fecha_corte)]

    col_h, col_a = columnas_mercado(mercado, columnas)
    if col_h not in trabajo.columns or col_a not in trabajo.columns:
        return MediasLiga(str(liga), str(temporada), str(mercado), float("nan"), float("nan"), 0)

    ml, mv, n = _medias_de(actual, col_h, col_a, xi=xi, fecha="Date", fecha_corte=fecha_corte)
    mezclada = False
    if con_temporada and n < int(n_min):
        previa = temporada_anterior(str(temporada))
        if previa is not None:
            sub_prev = trabajo.loc[trabajo["Temporada"].astype(str) == previa]
            if fecha_corte is not None and "Date" in sub_prev.columns:
                sub_prev = sub_prev.loc[
                    pd.to_datetime(sub_prev["Date"], errors="coerce") < pd.Timestamp(fecha_corte)
                ]
            pl, pv, np_ = _medias_de(sub_prev, col_h, col_a, xi=xi, fecha="Date", fecha_corte=fecha_corte)
            if np_ > 0 and math.isfinite(pl):
                if n > 0:
                    ml = (n * ml + int(n_min) * pl) / (n + int(n_min))
                    mv = (n * mv + int(n_min) * pv) / (n + int(n_min))
                else:
                    ml, mv = pl, pv
                mezclada = True
    return MediasLiga(
        str(liga), str(temporada), str(mercado), float(ml), float(mv), int(n), mezclada
    )


def medias_para_ajuste(
    df: pd.DataFrame,
    mercado: str | None = None,
    *,
    columnas: tuple[str, str] | None = None,
    xi: float = XI_DEFECTO,
    liga: str = "",
    fecha_corte: pd.Timestamp | None = None,
    n_min: int = N_MIN_TEMPORADA,
    df_historico: pd.DataFrame | None = None,
) -> MediasLiga:
    """Medias de liga que usa un modelo al ajustarse.

    * Muestra de **una sola liga/temporada** → :func:`get_league_avg` con
      ``df_historico`` como fuente (incluye la temporada anterior, así que
      funciona la mezcla temprana de temporada).
    * Si no (multi-temporada o sin columnas de liga) → media ponderada de la
      propia muestra (:func:`medias_muestra`).
    """
    liga_df = str(liga) if liga else ""
    temporadas: list[str] = []
    if "Temporada" in df.columns:
        temporadas = [str(t) for t in df["Temporada"].dropna().unique()]
    if not liga_df and "Liga" in df.columns:
        ligas_u = df["Liga"].dropna().unique()
        if len(ligas_u) == 1:
            liga_df = str(ligas_u[0])
    if len(temporadas) == 1 and liga_df:
        origen = df_historico if df_historico is not None else df
        r = get_league_avg(
            liga_df,
            temporadas[0],
            mercado or "",
            fecha_corte,
            xi=xi,
            n_min=n_min,
            df=origen,
            columnas=columnas,
        )
        if r.valida:
            return r
    return medias_muestra(
        df,
        mercado,
        columnas=columnas,
        xi=xi,
        fecha_corte=fecha_corte,
        liga=liga_df,
        temporada=temporadas[0] if len(temporadas) == 1 else "",
    )
