"""Seguimiento de aciertos de la **jornada pasada** (todas las ligas).

Guarda el ``top 3`` de cada partido (cuando se pulsa «Predecir» o cuando se
calcula la jornada ya jugada) y, al importar los CSV con resultados, marca
acierto / fallo / push y calcula el beneficio con:

* **cuota justa del modelo**: ``1/p`` (la que sale en el pronóstico),
* **cuota real del CSV**: Pinnacle / Avg / B365 cuando football-data la trae,
* **cuota del usuario**: la que escribió en el ranking, si la hay.

Sólo se almacena una jornada nueva cuando ésta ya está jugada; el cálculo de
esa jornada usa modelos entrenados con partidos **estrictamente anteriores**
a ella, igual que el backtest walk-forward.
"""

from __future__ import annotations

import re
from pathlib import Path
from datetime import date
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import data as datos
from . import markets, value
from .models import ConjuntoModelos

_RE_LOCAL = re.compile(r"\blocal\b", re.IGNORECASE)
_RE_VISITA = re.compile(r"\b(?:visitante|visita)\b", re.IGNORECASE)

SQL_PREDICCIONES = """
CREATE TABLE IF NOT EXISTS predicciones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha_partido TEXT NOT NULL,
    liga TEXT NOT NULL,
    local TEXT NOT NULL,
    visitante TEXT NOT NULL,
    puesto INTEGER NOT NULL,
    mercado TEXT NOT NULL,
    seleccion TEXT NOT NULL,
    clave TEXT NOT NULL,
    prob_modelo REAL NOT NULL,
    cuota_justa REAL NOT NULL,
    cuota_usuario REAL,
    cuota_csv REAL,
    estado TEXT,
    beneficio_justa REAL,
    beneficio_csv REAL,
    beneficio_usuario REAL,
    fecha_resultado TEXT,
    creado TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (fecha_partido, liga, local, visitante, puesto)
)
"""

# Estado de la sesión que usa la UI para construir la tabla de mercados.
ESTADO_PREDICCION: dict = {
    "xi": 0.0018,
    "umbral_ev": 0.03,
    "fraccion_kelly": 0.25,
    "tope_stake": 0.05,
    "lineas_ou": [0.5, 1.5, 2.5, 3.5, 4.5],
    "temporadas": [],
    "fuente_cuotas": "Avg",
    "metodo_margen": "proporcional",
    "totales_equipo": False,
    "lineas_corners": "9.5",
    "lineas_faltas": "24.5",
    "lineas_tarjetas": "2.5, 3.5",
    "lineas_remates": "25.5, 26.5",
    "lineas_tiros_puerta": "8.5, 9.5",
    "blend_activo": False,
    "contexto_activo": True,
    "k_suavizado": 5.0,
    "n_min_temporada": 50,
}

_COLUMNAS_CONTEO: dict[str, tuple[str, str]] = {
    "corners": ("HC", "AC"),
    "faltas": ("HF", "AF"),
    "tarjetas_amarillas": ("HY", "AY"),
    "tarjetas_rojas": ("HR", "AR"),
    "tiros": ("HS", "AS"),
    "tiros_puerta": ("HST", "AST"),
}


# --------------------------------------------------------------------------------------
# Base de datos
# --------------------------------------------------------------------------------------


def crear_tabla(db: str | Path | None = None) -> None:
    """Crea la tabla ``predicciones`` si no existe (no toca ``partidos``)."""
    with datos.conectar(db or datos.DB_PATH) as conn:
        conn.execute(SQL_PREDICCIONES)


def _num(fila, columna: str, *, defecto: float = 0.0) -> float:
    try:
        valor = fila[columna]
    except (KeyError, IndexError, TypeError):
        return defecto
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return defecto
    try:
        return float(valor)
    except (TypeError, ValueError):
        return defecto


def guardar_top(
    db: str | Path | None,
    fecha: str,
    liga: str,
    local: str,
    visitante: str,
    top: Sequence[Mapping],
    *,
    cuotas_usuario: Mapping[str, float] | None = None,
) -> int:
    """Guarda (o actualiza) el top 3 del partido. Devuelve el nº de filas.

    Si la predicción ya estaba calibrada, se conservan ``estado`` y
    beneficios: repetir el cálculo no altera el resultado ya obtenido.
    """
    crear_tabla(db)
    filas: list[tuple] = []
    for puesto, f in enumerate(top[:3], start=1):
        p = float(f["Prob. modelo"])
        cuota = float(f["Cuota justa"])
        if not np.isfinite(p) or p <= 0 or not np.isfinite(cuota) or cuota <= 0:
            continue
        clave = str(f.get("clave", ""))
        manual = None
        if cuotas_usuario and clave in cuotas_usuario:
            try:
                manual = float(cuotas_usuario[clave])
            except (TypeError, ValueError):
                manual = None
        filas.append(
            (
                str(fecha)[:10], str(liga), str(local), str(visitante), puesto,
                str(f.get("Mercado", "")), str(f.get("Seleccion_texto", f.get("Selección", ""))),
                clave, p, cuota, manual,
            )
        )
    if not filas:
        return 0
    sql = """
    INSERT INTO predicciones
        (fecha_partido, liga, local, visitante, puesto, mercado, seleccion,
         clave, prob_modelo, cuota_justa, cuota_usuario)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT (fecha_partido, liga, local, visitante, puesto) DO UPDATE SET
        mercado=excluded.mercado, seleccion=excluded.seleccion,
        clave=excluded.clave, prob_modelo=excluded.prob_modelo,
        cuota_justa=excluded.cuota_justa, cuota_usuario=excluded.cuota_usuario
    """
    with datos.conectar(db or datos.DB_PATH) as conn:
        conn.executemany(sql, filas)
    return len(filas)


# --------------------------------------------------------------------------------------
# Resultado de una selección
# --------------------------------------------------------------------------------------


def _signo(valor: float, linea: float) -> int:
    if valor > linea + 1e-12:
        return 1
    if valor < linea - 1e-12:
        return -1
    return 0  # push


def _ou_estado(valor: float, linea: float, *, invertir: bool = False) -> str:
    """Ganador / perdedor / push de un Over con línea (incluye cuartos)."""
    fraccion = linea % 1.0
    if abs(fraccion - 0.25) < 1e-9 or abs(fraccion - 0.75) < 1e-9:
        partes = (linea - 0.25, linea + 0.25)
    else:
        partes = (linea,)
    total = sum(_signo(valor, p) for p in partes)
    if invertir:
        total = -total
    return "ganador" if total > 0 else "perdedor" if total < 0 else "push"


def _valor_conteo(clave: str, partido) -> float:
    m = re.fullmatch(
        r"(.+)_(\d+(?:\.\d+)?)(?:_(h|a))?_(over|under)", str(clave)
    )
    if m is None:
        return float("nan")
    nombre, _, lado, _ = m.groups()
    if nombre == "tarjetas_total":
        casa = _num(partido, "HY") + 2.0 * _num(partido, "HR")
        visita = _num(partido, "AY") + 2.0 * _num(partido, "AR")
    elif nombre in _COLUMNAS_CONTEO:
        col_h, col_a = _COLUMNAS_CONTEO[nombre]
        casa, visita = _num(partido, col_h), _num(partido, col_a)
    else:
        return float("nan")
    if lado == "h":
        return casa
    if lado == "a":
        return visita
    return casa + visita


def estado_seleccion(clave: str, partido) -> str:
    """Estado de una selección frente al resultado real del partido."""
    clave = str(clave)
    hg, ag = _num(partido, "FTHG", defecto=float("nan")), _num(partido, "FTAG", defecto=float("nan"))
    if np.isnan(hg) or np.isnan(ag):
        return "pendiente"

    if clave.startswith("1x2_"):
        ftr = str(partido.get("FTR", "") or "").strip().upper()
        esperado = {"1x2_1": "H", "1x2_X": "D", "1x2_2": "A"}.get(clave)
        if esperado is None:
            return "pendiente"
        return "ganador" if ftr == esperado else "perdedor"

    if clave.startswith("score_"):
        m = re.fullmatch(r"score_(\d+)_(\d+)", clave)
        if m is None:
            return "pendiente"
        return (
            "ganador"
            if (hg, ag) == (float(m.group(1)), float(m.group(2)))
            else "perdedor"
        )

    if clave.startswith("btts_"):
        ambos = hg > 0 and ag > 0
        if clave == "btts_si":
            return "ganador" if ambos else "perdedor"
        if clave == "btts_no":
            return "perdedor" if ambos else "ganador"
        return "pendiente"

    if clave.startswith("ou_"):
        m = re.fullmatch(r"ou_(\d+(?:\.\d+)?)(?:_(h|a))?_(over|under)", clave)
        if m is None:
            return "pendiente"
        linea, lado, lado_apuesta = float(m.group(1)), m.group(2), m.group(3)
        if lado == "h":
            valor = hg
        elif lado == "a":
            valor = ag
        else:
            valor = hg + ag
        estado = _ou_estado(valor, linea)
        return estado if lado_apuesta == "over" else {
            "ganador": "perdedor", "perdedor": "ganador", "push": "push"
        }[estado]

    if clave.startswith("ah_"):
        linea = _num(partido, "AHh", defecto=float("nan"))
        if np.isnan(linea):
            return "pendiente"
        estado = _ou_estado(hg - ag, -linea)
        if clave == "ah_visita":
            estado = {"ganador": "perdedor", "perdedor": "ganador", "push": "push"}[estado]
        elif clave != "ah_local":
            return "pendiente"
        return estado

    # conteos: corners/faltas/tarjetas/remates/tiros a puerta
    m = re.fullmatch(r"(.+)_(\d+(?:\.\d+)?)(?:_(h|a))?_(over|under)", clave)
    if m:
        valor = _valor_conteo(clave, partido)
        if np.isnan(valor):
            return "pendiente"
        estado = _ou_estado(valor, float(m.group(2)))
        return estado if m.group(4) == "over" else {
            "ganador": "perdedor", "perdedor": "ganador", "push": "push"
        }[estado]

    return "pendiente"


def cuota_csv_para(clave: str, partido, fuente: str = "PS") -> float:
    """Cuota real de football-data para la selección, si el CSV la trae."""
    grupos = markets.cuotas_dataset(partido, fuente)
    idx: dict[str, tuple[str, int]] = {
        "1x2_1": ("1x2", 0), "1x2_X": ("1x2", 1), "1x2_2": ("1x2", 2),
        "ah_local": ("ah", 0), "ah_visita": ("ah", 1),
    }
    m = re.fullmatch(r"ou_(\d+(?:\.\d+)?_(?:[ha]_)?(?:over|under))", str(clave))
    if m:
        idx[clave] = ("ou_" + m.group(1).split("_")[0], 1 if "under" in clave else 0)
        grupo, pos = idx[clave]
        valores = grupos.get(grupo, ())
        return float(valores[pos]) if len(valores) > pos else float("nan")
    if clave in idx:
        grupo, pos = idx[clave]
        valores = grupos.get(grupo, ())
        return float(valores[pos]) if len(valores) > pos else float("nan")
    return float("nan")


def _beneficio(cuota: float, estado: str) -> float:
    if estado == "push" or not np.isfinite(cuota) or cuota <= 0:
        return 0.0
    return (float(cuota) - 1.0) if estado == "ganador" else -1.0


def calificar_pendientes(db: str | Path | None = None) -> int:
    """Califica las predicciones con resultado ya importado. Devuelve el nº."""
    crear_tabla(db)
    ruta = db or datos.DB_PATH
    with datos.conectar(ruta) as conn:
        pendientes = pd.read_sql_query(
            "SELECT * FROM predicciones WHERE estado IS NULL", conn
        )
        if pendientes.empty:
            return 0
        partidos = pd.read_sql_query("SELECT * FROM partidos", conn)
    # se guarda como dict: los evaluadores leen por nombre de columna
    indice = {
        (
            str(f["Date"])[:10], str(f["Liga"]),
            str(f["HomeTeam"]), str(f["AwayTeam"]),
        ): f
        for f in partidos.to_dict("records")
    }
    actualizaciones: list[tuple] = []
    for fila in pendientes.itertuples():
        clave_idx = (str(fila.fecha_partido)[:10], str(fila.liga), str(fila.local), str(fila.visitante))
        partido = indice.get(clave_idx)
        if partido is None:
            continue
        estado = estado_seleccion(fila.clave, partido)
        if estado == "pendiente":
            continue
        csv = cuota_csv_para(fila.clave, partido)
        usuario = fila.cuota_usuario
        actualizaciones.append(
            (
                estado,
                _beneficio(fila.cuota_justa, estado),
                _beneficio(csv, estado) if np.isfinite(csv) else None,
                _beneficio(usuario, estado) if usuario is not None and np.isfinite(usuario) else None,
                csv if np.isfinite(csv) else None,
                str(partido["Date"])[:10],
                fila.id,
            )
        )
    if actualizaciones:
        with datos.conectar(ruta) as conn:
            conn.executemany(
                """
                UPDATE predicciones SET
                    estado=?, beneficio_justa=?, beneficio_csv=?, beneficio_usuario=?,
                    cuota_csv=?, fecha_resultado=?
                WHERE id=?
                """,
                actualizaciones,
            )
    return len(actualizaciones)


# --------------------------------------------------------------------------------------
# Generación de la jornada pasada
# --------------------------------------------------------------------------------------


def _lineas(texto: str) -> tuple[float, ...]:
    try:
        return tuple(float(x.strip()) for x in str(texto).split(",") if x.strip())
    except ValueError:
        return ()


def _con_lineas_equipo() -> dict[str, tuple[float, ...]]:
    lineas_tarjetas = _lineas(ESTADO_PREDICCION["lineas_tarjetas"])
    return {
        "corners": _lineas(ESTADO_PREDICCION["lineas_corners"]),
        "faltas": _lineas(ESTADO_PREDICCION["lineas_faltas"]),
        "tarjetas_amarillas": lineas_tarjetas,
        "tarjetas_total": lineas_tarjetas,
        "tiros": _lineas(ESTADO_PREDICCION["lineas_remates"]),
        "tiros_puerta": _lineas(ESTADO_PREDICCION["lineas_tiros_puerta"]),
    }


def _etiqueta(seleccion: str, local: str, visitante: str) -> str:
    if _RE_LOCAL.search(seleccion):
        return _RE_LOCAL.sub(local, seleccion)
    if _RE_VISITA.search(seleccion):
        return _RE_VISITA.sub(visitante, seleccion)
    return seleccion


def top3_para_partido(conjunto: ConjuntoModelos, partido) -> list[dict]:
    """Top 3 del partido con la misma lógica que la pantalla Predicción.

    Usa directamente los módulos puros (``markets`` / ``value``) para que el
    seguimiento funcione también cuando ``ui.py`` se ejecuta como script.
    """
    local, visitante = str(partido["HomeTeam"]), str(partido["AwayTeam"])
    arbitro = partido.get("Referee")
    if arbitro is None or pd.isna(arbitro) or not str(arbitro).strip():
        arbitro = None
    # contexto recortado en la fecha del partido, igual que en la UI
    factores = None
    try:
        en = getattr(conjunto, "contexto_en", None)
        ctx = en(str(partido.get("Date", ""))[:10]) if callable(en) else getattr(conjunto, "contexto", None)
        if ctx is not None:
            factores = ctx.factores(local, visitante)
    except (AttributeError, TypeError, ValueError):
        factores = None
    linea_ah = _num(partido, "AHh", defecto=float("nan"))

    predicciones = markets.predecir_mercados(
        conjunto, local, visitante,
        arbitro=str(arbitro) if arbitro else None,
        lineas_ou=tuple(ESTADO_PREDICCION["lineas_ou"]),
        lineas_conteo=_con_lineas_equipo(),
        linea_ah=linea_ah if np.isfinite(linea_ah) else None,
        totales_equipo=False,
        contexto=factores,
    )
    filas: list[dict] = []
    for f in predicciones:
        p = float(f.prob)
        if not np.isfinite(p) or p <= 0:
            continue
        try:
            justa = value.cuota_justa(p, f.push)
        except ValueError:
            continue
        filas.append(
            {
                "Mercado": f.categoria, "Selección": f.mercado, "clave": f.clave,
                "grupo": f.grupo, "Prob. modelo": p, "push": f.push,
                "Cuota justa": justa,
            }
        )
    if not filas:
        return []

    def _mejor(candidatos: list[dict]) -> dict | None:
        validos = [f for f in candidatos if np.isfinite(f["Prob. modelo"])]
        return max(validos, key=lambda x: float(x["Prob. modelo"])) if validos else None

    def _linea_central(categoria: str, familia: str, lado: str | None = None) -> list[dict]:
        grupos: dict[float, list[dict]] = {}
        for f in filas:
            grupo = str(f.get("grupo", ""))
            if f["Mercado"] != categoria or not grupo.startswith(familia + "_"):
                continue
            resto = grupo[len(familia) + 1:]
            if lado is not None:
                if not resto.endswith("_" + lado):
                    continue
                resto = resto[: -(len(lado) + 1)]
            try:
                linea = float(resto)
            except ValueError:
                continue
            grupos.setdefault(linea, []).append(f)
        if not grupos:
            return []
        return grupos[sorted(grupos)[len(grupos) // 2]]

    por_clave = {str(f["clave"]): f for f in filas}
    ganador = _mejor([f for f in (por_clave.get("1x2_1"), por_clave.get("1x2_2")) if f])
    ganador_label = None
    if ganador is not None:
        ganador_label = f"Gana {local}" if ganador["clave"] == "1x2_1" else f"Gana {visitante}"
    candidatos: list[tuple[str, dict | None, str | None]] = [
        ("Ganador", ganador, ganador_label),
        ("Empate", por_clave.get("1x2_X"), None),
        ("Resultado exacto", _mejor([f for f in filas if f["Mercado"] == "Resultado exacto"]), None),
        ("Goles", _mejor(_linea_central("Goles", "ou")), None),
        ("Corners", _mejor(_linea_central("Corners", "corners")), None),
        ("Corners local", _mejor(_linea_central("Corners", "corners", "h")), None),
        ("Corners visitante", _mejor(_linea_central("Corners", "corners", "a")), None),
        ("Tarjetas", _mejor(_linea_central("Tarjetas", "tarjetas_amarillas")), None),
        ("Faltas", _mejor(_linea_central("Faltas", "faltas")), None),
        ("Faltas local", _mejor(_linea_central("Faltas", "faltas", "h")), None),
        ("Faltas visitante", _mejor(_linea_central("Faltas", "faltas", "a")), None),
        ("Remates", _mejor(_linea_central("Remates", "tiros")), None),
        ("Remates local", _mejor(_linea_central("Remates", "tiros", "h")), None),
        ("Remates visitante", _mejor(_linea_central("Remates", "tiros", "a")), None),
        ("Tiros a puerta", _mejor(_linea_central("Tiros a puerta", "tiros_puerta")), None),
        ("Tiros a puerta local", _mejor(_linea_central("Tiros a puerta", "tiros_puerta", "h")), None),
        ("Tiros a puerta visitante", _mejor(_linea_central("Tiros a puerta", "tiros_puerta", "a")), None),
        ("Hándicap", _mejor([f for f in filas if f["Mercado"] == "Hándicap"]), None),
    ]
    pronosticos: list[dict] = []
    for nombre, base, extra in candidatos:
        if base is None:
            continue
        f = dict(base)
        f["Mercado"] = nombre
        if extra:
            f["Selección"] = extra
        pronosticos.append(f)
    top = sorted(pronosticos, key=lambda x: float(x["Prob. modelo"]), reverse=True)[:3]
    for f in top:
        f["Seleccion_texto"] = _etiqueta(str(f["Selección"]), local, visitante)
    return top


def jornada_pendiente(db: str | Path | None = None, dias: int = 7) -> pd.DataFrame:
    """Partidos jugados desde la última jornada registrada (o los últimos ``dias``)."""
    crear_tabla(db)
    with datos.conectar(db or datos.DB_PATH) as conn:
        max_fecha = conn.execute("SELECT MAX(Date) FROM partidos").fetchone()[0]
        if not max_fecha:
            return pd.DataFrame()
        ultima = conn.execute("SELECT MAX(fecha_partido) FROM predicciones").fetchone()[0]
        if ultima:
            # >= para no saltarse otros partidos de la misma fecha; NOT EXISTS
            # evita recalcular los que ya tienen predicción guardada.
            sql = """
            SELECT p.* FROM partidos AS p
            WHERE substr(p.Date,1,10) >= ?
              AND NOT EXISTS (
                  SELECT 1 FROM predicciones AS pr
                  WHERE pr.fecha_partido = substr(p.Date,1,10)
                    AND pr.liga = p.Liga
                    AND pr.local = p.HomeTeam
                    AND pr.visitante = p.AwayTeam
              )
            ORDER BY p.Date
            """
            return pd.read_sql_query(sql, conn, params=(str(ultima)[:10],))
        desde = (pd.to_datetime(str(max_fecha)[:10]).date() - pd.Timedelta(days=dias)).isoformat()
        sql = "SELECT * FROM partidos WHERE substr(Date,1,10) >= ? ORDER BY Date"
        return pd.read_sql_query(sql, conn, params=(desde,))


def generar_jornada(
    db: str | Path | None = None,
    *,
    dias: int = 7,
    xi: float = 0.0018,
    n_min_temporada: int = 50,
) -> tuple[int, int]:
    """Calcula y guarda el top 3 de la jornada pasada y la califica.

    Devuelve ``(partidos_procesados, predicciones_guardadas)``.
    """
    ruta = db or datos.DB_PATH
    pendiente = jornada_pendiente(ruta, dias=dias)
    if pendiente.empty:
        return 0, 0
    guardadas = 0
    for liga, grupo in pendiente.groupby("Liga", sort=True):
        corte = str(grupo["Date"].min())[:10]
        historico = datos.leer_partidos(ruta, ligas=[str(liga)])
        historico = historico[historico["Date"].astype(str).str[:10] < corte]
        if historico.empty:
            continue
        conjunto = ConjuntoModelos.ajustar(
            historico, xi=xi, liga=str(liga),
            k_suavizado=ESTADO_PREDICCION["k_suavizado"],
            n_min_temporada=n_min_temporada,
        )
        for _, partido in grupo.iterrows():
            top = top3_para_partido(conjunto, partido)
            if not top:
                continue
            guardadas += guardar_top(
                ruta, str(partido["Date"])[:10], str(liga),
                str(partido["HomeTeam"]), str(partido["AwayTeam"]), top,
            )
    calificar_pendientes(ruta)
    return int(len(pendiente)), int(guardadas)


# --------------------------------------------------------------------------------------
# Informes
# --------------------------------------------------------------------------------------


def predicciones_calculadas(
    db: str | Path | None = None,
    *,
    ligas: Sequence[str] | None = None,
    fecha: str | None = None,
) -> pd.DataFrame:
    """Predicciones ya calibradas, con la fecha de la última jornada por defecto."""
    crear_tabla(db)
    with datos.conectar(db or datos.DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM predicciones WHERE estado IS NOT NULL AND estado != 'pendiente'",
            conn,
        )
    if df.empty:
        return df
    if ligas:
        df = df[df["liga"].isin([str(x) for x in ligas])]
    if fecha:
        df = df[df["fecha_partido"].astype(str).str[:10] == str(fecha)[:10]]
    return asignar_jornadas(df).reset_index(drop=True)


def asignar_jornadas(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa fechas cercanas (≤ 7 días) en una misma jornada.

    Los partidos de una jornada se reparten entre varios días; un simple
    ``groupby(Date)`` dejaría fuera la mayoría. Las fechas separadas por más
    de una semana empiezan una jornada nueva.
    """
    out = df.copy()
    if out.empty:
        out["jornada"] = pd.Series(dtype=str)
        return out
    fechas = sorted(out["fecha_partido"].astype(str).str[:10].unique())
    grupos: list[list[str]] = []
    actual: list[str] = []
    for f in fechas:
        if actual and (date.fromisoformat(f) - date.fromisoformat(actual[-1])).days > 7:
            grupos.append(actual)
            actual = []
        actual.append(f)
    if actual:
        grupos.append(actual)
    mapa: dict[str, str] = {}
    for grupo in grupos:
        etiqueta = grupo[0] if len(grupo) == 1 else f"{grupo[0]} → {grupo[-1]}"
        for f in grupo:
            mapa[f] = etiqueta
    out["jornada"] = out["fecha_partido"].astype(str).str[:10].map(mapa)
    return out


def metricas(df: pd.DataFrame) -> dict[str, float]:
    """Win rate, ROI (justa / CSV / usuario) y cuota justa media."""
    if df.empty:
        return {
            "predicciones": 0, "aciertos": 0, "derrotas": 0, "pushes": 0,
            "win_rate": float("nan"), "roi_justa": float("nan"),
            "roi_csv": float("nan"), "roi_usuario": float("nan"),
            "cuota_justa_media": float("nan"),
        }
    gan = int((df["estado"] == "ganador").sum())
    per = int((df["estado"] == "perdedor").sum())
    push = int((df["estado"] == "push").sum())
    resueltas = gan + per
    roi_csv = df["beneficio_csv"].dropna()
    roi_usuario = df["beneficio_usuario"].dropna()
    return {
        "predicciones": int(len(df)),
        "aciertos": gan,
        "derrotas": per,
        "pushes": push,
        "win_rate": gan / resueltas if resueltas else float("nan"),
        "roi_justa": float(df["beneficio_justa"].sum() / len(df)),
        "roi_csv": float(roi_csv.sum() / len(roi_csv)) if len(roi_csv) else float("nan"),
        "roi_usuario": float(roi_usuario.sum() / len(roi_usuario)) if len(roi_usuario) else float("nan"),
        "cuota_justa_media": float(df["cuota_justa"].mean()),
    }


def por_mercado(df: pd.DataFrame) -> pd.DataFrame:
    """Balance por mercado, ordenado de mayor a menor ROI con cuota justa."""
    if "Mercado" not in df.columns and "mercado" in df.columns:
        df = df.rename(columns={"mercado": "Mercado"})
    if df.empty:
        return pd.DataFrame(
            columns=["Mercado", "N", "Aciertos", "Derrotas", "Pushes",
                     "Win rate", "ROI justa", "ROI CSV", "Cuota justa media"]
        )
    filas: list[dict] = []
    for mercado, g in df.groupby("Mercado", sort=True):
        m = metricas(g)
        filas.append(
            {
                "Mercado": str(mercado),
                "N": m["predicciones"],
                "Aciertos": m["aciertos"],
                "Derrotas": m["derrotas"],
                "Pushes": m["pushes"],
                "Win rate": m["win_rate"],
                "ROI justa": m["roi_justa"],
                "ROI CSV": m["roi_csv"],
                "Cuota justa media": m["cuota_justa_media"],
            }
        )
    return (
        pd.DataFrame(filas)
        .sort_values(["ROI justa", "N"], ascending=[False, False])
        .reset_index(drop=True)
    )
