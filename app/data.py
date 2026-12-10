"""Fase 1 — Datos: carga, limpieza e ingesta en SQLite.

El módulo lee los ficheros de https://football-data.co.uk (`.xlsx` con una hoja
por liga/temporada, o `.csv`), normaliza los nombres de columna a un esquema
canónico, limpia fechas/equipos y lo persiste en SQLite.

Clave de deduplicación: ``(fecha, local, visitante)``. Reimportar un fichero
nunca duplica partidos ya presentes (``INSERT OR IGNORE``).
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Rutas por defecto
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = PROJECT_ROOT / "db" / "futbol.db"
AJUSTES_PATH = PROJECT_ROOT / "db" / "ajustes.json"
"""Ajustes compartidos entre la interfaz y la CLI (vida media del decaimiento)."""
CARPETA_IMPORTACION = Path(r"D:\BASE DATA")
"""Carpeta por defecto con los CSV descargados de football-data.co.uk."""

# Códigos Div de football-data -> nombre legible (se muestran en la interfaz)
LIGAS: dict[str, str] = {
    "B1": "Bélgica · Jupiler Pro League",
    "D1": "Alemania · Bundesliga",
    "D2": "Alemania · 2. Bundesliga",
    "E0": "Inglaterra · Premier League",
    "E1": "Inglaterra · Championship",
    "E2": "Inglaterra · League One",
    "E3": "Inglaterra · League Two",
    "F1": "Francia · Ligue 1",
    "F2": "Francia · Ligue 2",
    "G1": "Grecia · Super League",
    "I1": "Italia · Serie A",
    "I2": "Italia · Serie B",
    "N1": "Países Bajos · Eredivisie",
    "P1": "Portugal · Primeira Liga",
    "SC0": "Escocia · Premiership",
    "SC1": "Escocia · Championship",
    "SP1": "España · LaLiga",
    "SP2": "España · LaLiga Hypermotion",
    "T1": "Turquía · Süper Lig",
}


def etiqueta_liga(codigo: str) -> str:
    """Etiqueta legible de un código Div; el código desconocido se muestra tal cual."""
    codigo = str(codigo)
    nombre = LIGAS.get(codigo)
    return f"{codigo} · {nombre}" if nombre else codigo


def codigo_liga_desde_nombre(nombre: str) -> str | None:
    """Deduce el código Div del nombre de fichero/hoja cuando no hay columna Div.

    ``B1 (3)`` -> ``B1``; ``premier league 2021 2022`` -> ``E0``.
    """
    texto = str(nombre).strip().lstrip("\ufeff")
    m = re.match(r"^([A-Z]{1,2}\d+)(?:\s*\(.*\))?$", texto, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    bajo = re.sub(r"[^a-z0-9]+", " ", texto.lower())
    if "premier league" in bajo:
        return "E0"
    return None


def _leer_ajustes() -> dict:
    """Lee ``db/ajustes.json`` como dict (vacío si no existe o está roto)."""
    try:
        crudo = json.loads(AJUSTES_PATH.read_text(encoding="utf-8"))
        return crudo if isinstance(crudo, dict) else {}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}


def _escribir_ajustes(payload: dict) -> None:
    AJUSTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    AJUSTES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def guardar_ajustes(vida_media_dias: float) -> None:
    """Persiste los ajustes que también usa la CLI (hoy: vida media en días).

    La escribe la pantalla Ajustes al cambiar el valor; ``main.py backtest``
    la lee para usar la misma vida media que la UI. **No pisa** el resto de
    claves del fichero (p. ej. la API key de football-data.org).
    """
    payload = _leer_ajustes()
    payload["vida_media_dias"] = float(vida_media_dias)
    _escribir_ajustes(payload)


def guardar_api_key_football(clave: str) -> None:
    """Guarda la API key de football-data.org en ``db/ajustes.json``."""
    payload = _leer_ajustes()
    payload["api_key_football"] = str(clave).strip()
    _escribir_ajustes(payload)


def cargar_api_key_football() -> str | None:
    """API key guardada en Ajustes; ``None`` si no hay.

    La variable de entorno ``FOOTBALL_DATA_API_KEY`` tiene prioridad en tiempo
    de uso (ver ``fixtures.token``).
    """
    valor = _leer_ajustes().get("api_key_football")
    if isinstance(valor, str) and valor.strip():
        return valor.strip()
    return None


def guardar_api_key_theodds(clave: str) -> None:
    """Guarda la API key de The Odds API en ``db/ajustes.json``."""
    payload = _leer_ajustes()
    payload["api_key_theodds"] = str(clave).strip()
    _escribir_ajustes(payload)


def cargar_api_key_theodds() -> str | None:
    """API key de The Odds API guardada en Ajustes (sin incluirla en el código)."""
    valor = _leer_ajustes().get("api_key_theodds")
    if isinstance(valor, str) and valor.strip():
        return valor.strip()
    return None


def cargar_vida_media() -> float | None:
    """Vida media guardada en Ajustes; ``None`` si no existe o no es válida."""
    try:
        valor = float(_leer_ajustes().get("vida_media_dias"))
    except (ValueError, TypeError):
        return None
    if not np.isfinite(valor) or valor < 0:
        return None
    return valor

# --------------------------------------------------------------------------------------
# Esquema canónico
# --------------------------------------------------------------------------------------


def _canon_key(name: object) -> str:
    """Clave canónica de un nombre de columna.

    Convierte ``"B365>2.5"`` en ``B365OVER25`` y ``"B365<2.5"`` en
    ``B365UNDER25`` para que los operadores de Over/Under no colisionen tras
    eliminar los símbolos.
    """
    s = str(name).strip().lstrip("\ufeff")  # BOM de los CSV de football-data
    s = s.replace(">", "OVER").replace("<", "UNDER")
    return re.sub(r"[^A-Za-z0-9]", "", s).upper()


# db_name -> alias de origen (incluido el nombre literal de football-data)
CAMPOS: dict[str, tuple[str, ...]] = {
    # identidad
    "Liga": ("Liga", "League", "Comp"),
    "Temporada": ("Temporada", "Season"),
    "Hoja": ("Hoja", "Sheet"),
    "Div": ("Div", "Division"),
    "Date": ("Date", "Fecha", "MatchDate"),
    "HomeTeam": ("HomeTeam", "Home", "Local", "home_team"),
    "AwayTeam": ("AwayTeam", "Away", "Visitante", "away_team"),
    "Referee": ("Referee", "Arbitro", "Ref"),
    # marcador
    "FTHG": ("FTHG", "HG", "HomeGoals", "GolesLocal"),
    "FTAG": ("FTAG", "AG", "AwayGoals", "GolesVisitante"),
    "FTR": ("FTR", "Result", "Resultado"),
    # estadísticas de juego
    "HS": ("HS", "HomeShots"),
    "AS": ("AS", "AwayShots"),
    "HST": ("HST", "HomeShotsOnTarget"),
    "AST": ("AST", "AwayShotsOnTarget"),
    "HF": ("HF", "HomeFouls"),
    "AF": ("AF", "AwayFouls"),
    "HC": ("HC", "HomeCorners"),
    "AC": ("AC", "AwayCorners"),
    "HY": ("HY", "HomeYellow"),
    "AY": ("AY", "AwayYellow"),
    "HR": ("HR", "HomeRed"),
    "AR": ("AR", "AwayRed"),
    # cuotas 1X2
    "B365H": ("B365H",),
    "B365D": ("B365D",),
    "B365A": ("B365A",),
    "PSH": ("PSH",),
    "PSD": ("PSD",),
    "PSA": ("PSA",),
    "AvgH": ("AvgH", "AvgHome"),
    "AvgD": ("AvgD", "AvgDraw"),
    "AvgA": ("AvgA", "AvgAway"),
    # Over/Under 2.5
    "B365Over25": ("B365>2.5", "B365Over2.5"),
    "B365Under25": ("B365<2.5", "B365Under2.5"),
    "POver25": ("P>2.5", "PS>2.5", "POver2.5"),
    "PUnder25": ("P<2.5", "PS<2.5", "PUnder2.5"),
    "AvgOver25": ("Avg>2.5", "AvgOver2.5"),
    "AvgUnder25": ("Avg<2.5", "AvgUnder2.5"),
    # hándicap asiático
    "AHh": ("AHh", "AHH", "AsianHandicap"),
    "B365AHH": ("B365AHH",),
    "B365AHA": ("B365AHA",),
    "PAHH": ("PAHH",),
    "PAHA": ("PAHA",),
    "AvgAHH": ("AvgAHH",),
    "AvgAHA": ("AvgAHA",),
}

# índice inverso: clave canónica de alias -> nombre db
_ALIAS_INDEX: dict[str, str] = {
    _canon_key(alias): db for db, aliases in CAMPOS.items() for alias in aliases
}
# el nombre del propio campo también es alias (así "Liga" y "Temporada" casan)
_ALIAS_INDEX.update({_canon_key(db): db for db in CAMPOS})

COLUMNAS_DB: tuple[str, ...] = tuple(CAMPOS)

# columnas numéricas (estadísticas + cuotas)
COLUMNAS_NUMERICAS: tuple[str, ...] = tuple(
    db
    for db in CAMPOS
    if db
    not in {
        "Liga",
        "Temporada",
        "Hoja",
        "Div",
        "Date",
        "HomeTeam",
        "AwayTeam",
        "Referee",
        "FTR",
    }
)

SQL_TABLA = (
    'CREATE TABLE IF NOT EXISTS partidos (\n'
    '    id INTEGER PRIMARY KEY AUTOINCREMENT,\n'
    + ",\n".join(
        f'    "{db}" ' + ("TEXT" if db in {"Liga", "Temporada", "Hoja", "Div", "Date",
                                          "HomeTeam", "AwayTeam", "Referee", "FTR"} else "REAL")
        for db in COLUMNAS_DB
    )
    + ",\n"
    '    UNIQUE ("Date", "HomeTeam", "AwayTeam")\n'
    ")\n"
)


@dataclass(frozen=True)
class ResultadoImportacion:
    """Resumen de una importación a la base de datos."""

    fichero: str
    leidos: int
    nuevos: int
    duplicados: int
    total: int
    ligas: tuple[str, ...]

    @property
    def mensajes(self) -> str:
        return (
            f"{self.fichero}: {self.leidos} filas leídas, {self.nuevos} nuevas, "
            f"{self.duplicados} duplicadas ignoradas, {self.total} partidos en BD."
        )


@dataclass(frozen=True)
class ResultadoCarpeta:
    """Resumen de una importación masiva (muchos ficheros, una sola pasada)."""

    ficheros: int
    leidos: int
    nuevos: int
    duplicados: int
    total: int
    ligas: tuple[str, ...]
    temporadas: tuple[str, ...]
    errores: tuple[str, ...] = ()

    @property
    def mensajes(self) -> str:
        return (
            f"{self.ficheros} ficheros: {self.leidos} filas leídas, {self.nuevos} nuevas, "
            f"{self.duplicados} duplicadas ignoradas, {self.total} partidos en BD · "
            f"{len(self.ligas)} ligas, {len(self.temporadas)} temporadas"
            + (f" · {len(self.errores)} errores" if self.errores else "")
            + "."
        )


# --------------------------------------------------------------------------------------
# Limpieza
# --------------------------------------------------------------------------------------


def parsear_fechas(valores: pd.Series) -> pd.Series:
    """Parsea fechas en formatos ``dd/mm/yy``, ``dd/mm/yyyy`` e ISO.

    Se intentan los formatos explícitos en orden y, si alguno queda sin
    interpretar, se recurre a ``format="mixed"`` con ``dayfirst=True``.
    """
    s = pd.Series(valores)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()

    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    intentos: Sequence[str] = ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y")
    pendiente = pd.Series(True, index=s.index)
    for fmt in intentos:
        if not pendiente.any():
            break
        intentos_fallback = pd.to_datetime(s[pendiente], format=fmt, errors="coerce")
        out.loc[pendiente] = intentos_fallback
        pendiente = out.isna() & s.notna()
    # lo que sobre: heurística
    if pendiente.any():
        try:
            out.loc[pendiente] = pd.to_datetime(
                s[pendiente], dayfirst=True, errors="coerce", format="mixed"
            )
        except (ValueError, TypeError):
            out.loc[pendiente] = pd.to_datetime(s[pendiente], dayfirst=True, errors="coerce")
    return out.dt.normalize()


def calcular_temporada(fechas: pd.Series) -> pd.Series:
    """Devuelve la temporada tipo ``2023/24`` a partir de la fecha del partido.

    Una temporada arranca el 1 de julio: partidos de julio-diciembre
    pertenecen al año en curso, los de enero-junio al anterior.
    """
    f = fechas if isinstance(fechas, pd.Series) else pd.Series(fechas)
    f = pd.to_datetime(f)
    arranque = np.where(f.dt.month >= 7, f.dt.year, f.dt.year - 1)
    fin = (arranque + 1) % 100
    return pd.Series(
        [f"{a}/{str(b).zfill(2)}" if pd.notna(a) else None for a, b in zip(arranque, fin)],
        index=f.index,
        dtype="object",
    )


def normalizar_equipos(df: pd.DataFrame, columnas: Iterable[str] = ("HomeTeam", "AwayTeam")) -> pd.DataFrame:
    """Unifica variaciones de nombre (mayúsculas, espacios dobles) por liga.

    Dentro de cada liga se elige una forma canónica (la más frecuente) para
    todas las variantes que coincidan al ignorar mayúsculas y espacios.
    """
    out = df.copy()
    for col in columnas:
        if col not in out.columns:
            continue
        s = out[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        clave = s.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
        out[col] = s
        for liga, idx in out.groupby("Liga", dropna=False).groups.items():
            if pd.isna(liga):
                continue
            sub = pd.DataFrame({"full": s.loc[idx], "key": clave.loc[idx]})
            sub = sub.dropna()
            if sub.empty:
                continue
            moda = (
                sub.groupby("key")["full"]
                .agg(lambda v: v.value_counts().index[0])
                .to_dict()
            )
            nuevos = s.loc[idx].where(~clave.loc[idx].isin(moda), clave.loc[idx].map(moda))
            out.loc[idx, col] = nuevos
    return out


def limpiar(df: pd.DataFrame, *, liga: str | None = None, hoja: str | None = None) -> pd.DataFrame:
    """Normaliza un DataFrame crudo de football-data al esquema canónico.

    - Renombra columnas (tolerante a ausentes: se rellenan con ``NaN``).
    - Parsea fechas y fuerza ``FTR`` si no existe.
    - Convierte a numérico estadísticas y cuotas.
    - Elimina filas sin goles (sin ``FTHG``/``FTAG``) o sin equipos/fecha.
    """
    renombrado: dict[str, str] = {}
    for col in df.columns:
        db_col = _ALIAS_INDEX.get(_canon_key(col))
        if db_col and db_col not in renombrado.values():
            renombrado[col] = db_col
    out = df.rename(columns=renombrado).copy()

    # esquema completo (tolerancia a columnas ausentes)
    for col in COLUMNAS_DB:
        if col not in out.columns:
            out[col] = np.nan
    out["FTR"] = out["FTR"].astype("object")

    out["Date"] = parsear_fechas(out["Date"])
    for col in COLUMNAS_NUMERICAS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # liga: columna Div si existe, si no la hoja/fichero indicado
    liga_col = out["Div"].astype("string").str.strip()
    liga_base = liga if liga else hoja
    out["Liga"] = liga_col.where(liga_col.notna() & (liga_col != ""), other=liga_base)
    out["Liga"] = out["Liga"].fillna(liga_base if liga_base else "Desconocida")
    out["Hoja"] = hoja if hoja else None
    if "Temporada" not in df.columns:
        out["Temporada"] = calcular_temporada(out["Date"])
    else:
        out["Temporada"] = out["Temporada"].where(out["Temporada"].notna(), None)
        falta = out["Temporada"].isna()
        if falta.any():
            out.loc[falta, "Temporada"] = calcular_temporada(out.loc[falta, "Date"])

    out["HomeTeam"] = out["HomeTeam"].astype("string").str.strip()
    out["AwayTeam"] = out["AwayTeam"].astype("string").str.strip()
    out["Referee"] = out["Referee"].astype("string").str.strip()

    # FTR derivado si falta
    sin_ftr = out["FTR"].isna() | (out["FTR"].astype("string").str.strip() == "")
    if sin_ftr.any():
        hg, ag = out["FTHG"], out["FTAG"]
        calculado = np.where(hg.isna() | ag.isna(), None,
                             np.where(hg > ag, "H", np.where(hg < ag, "A", "D")))
        out.loc[sin_ftr, "FTR"] = calculado[sin_ftr]

    # limpieza de filas
    out = out[out["HomeTeam"].notna() & out["AwayTeam"].notna() & out["Date"].notna()]
    out = out[out["FTHG"].notna() & out["FTAG"].notna()]
    out = out[out["FTHG"].ge(0) & out["FTAG"].ge(0)]

    out = normalizar_equipos(out)
    out = out.loc[:, [c for c in COLUMNAS_DB]]
    return out.reset_index(drop=True)


def _leer_csv(ruta: Path) -> pd.DataFrame:
    """Lee un CSV de football-data con BOM, sin BOM, coma o punto y coma."""
    intentos = (
        {"encoding": "utf-8-sig", "sep": ","},
        {"encoding": "utf-8-sig", "sep": None, "engine": "python"},
        {"encoding": "latin-1", "sep": ","},
        {"encoding": "latin-1", "sep": None, "engine": "python"},
    )
    ultimo: Exception | None = None
    for opciones in intentos:
        try:
            df = pd.read_csv(ruta, **opciones)
            if df.shape[1] > 1:
                return df
        except (UnicodeDecodeError, pd.errors.ParserError, csv.Error) as exc:
            ultimo = exc
    raise ValueError(f"No se pudo leer el CSV {ruta.name}: {ultimo}")


def cargar_dataset(ruta: str | Path) -> pd.DataFrame:
    """Lee un Excel (todas las hojas) o un CSV y devuelve el dataset limpio.

    Cada hoja se trata como una liga/temporada; se añaden las columnas
    ``Liga`` y ``Temporada`` y se concatenan en un único DataFrame.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el fichero: {ruta}")
    sufijo = ruta.suffix.lower()
    hojas: dict[str, pd.DataFrame] = {}
    if sufijo in {".xlsx", ".xlsm", ".xls"}:
        hojas = pd.read_excel(ruta, sheet_name=None, engine="openpyxl")
    elif sufijo == ".csv":
        df = _leer_csv(ruta)
        nombre_liga = None
        if "Div" in df.columns and df["Div"].notna().any():
            nombre_liga = str(df.loc[df["Div"].notna(), "Div"].iloc[0]).strip().lstrip("\ufeff")
        if not nombre_liga:
            nombre_liga = codigo_liga_desde_nombre(ruta.stem) or ruta.stem
        hojas = {nombre_liga: df}
    else:
        raise ValueError(f"Formato no soportado: {sufijo} (usa .xlsx o .csv)")

    piezas: list[pd.DataFrame] = []
    for nombre_hoja, hoja in hojas.items():
        if hoja is None or hoja.empty:
            continue
        # si la hoja trae la columna Div, la liga real es esa; si no, el nombre de la hoja
        tiene_div = "Div" in hoja.columns and hoja["Div"].notna().any()
        liga_hoja = None if tiene_div else (codigo_liga_desde_nombre(nombre_hoja) or nombre_hoja)
        limpio = limpiar(hoja, liga=liga_hoja, hoja=nombre_hoja)
        piezas.append(limpio)
    if not piezas:
        raise ValueError("El fichero no contiene datos legibles.")
    dataset = pd.concat(piezas, ignore_index=True)
    dataset["Temporada"] = dataset["Temporada"].fillna(calcular_temporada(dataset["Date"]))
    return dataset


# --------------------------------------------------------------------------------------
# SQLite
# --------------------------------------------------------------------------------------


def conectar(db: str | Path = DB_PATH) -> sqlite3.Connection:
    """Abre (creando si hace falta) la base de datos y la tabla ``partidos``."""
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(SQL_TABLA)
    return conn


def _filas_para_insert(df: pd.DataFrame) -> list[tuple]:
    cols = list(COLUMNAS_DB)
    registro = df.loc[:, cols].copy()
    registro["Date"] = registro["Date"].dt.strftime("%Y-%m-%d")
    return [tuple(None if pd.isna(v) else v for v in fila) for fila in registro.itertuples(index=False, name=None)]


def importar(
    ruta: str | Path,
    db: str | Path = DB_PATH,
    *,
    xi: float | None = None,
    n_min_temporada: int = 50,
) -> ResultadoImportacion:
    """Importa un fichero nuevo a la BD sin duplicar partidos.

    La clave única es ``(Date, HomeTeam, AwayTeam)``: cualquier fila ya
    presente se ignora, de modo que reimportar el mismo fichero (o ficheros
    solapados) es seguro.

    Después de importar se **recalcula la tabla ``medias_liga``** del módulo
    ``league_stats`` (medias por liga/temporada/mercado con el ξ indicado).
    """
    dataset = cargar_dataset(ruta)
    placeholders = ", ".join("?" for _ in COLUMNAS_DB)
    columnas_sql = ", ".join(f'"{c}"' for c in COLUMNAS_DB)
    sql = f'INSERT OR IGNORE INTO partidos ({columnas_sql}) VALUES ({placeholders})'
    with conectar(db) as conn:
        antes = conn.execute("SELECT COUNT(*) FROM partidos").fetchone()[0]
        conn.executemany(sql, _filas_para_insert(dataset))
        despues = conn.execute("SELECT COUNT(*) FROM partidos").fetchone()[0]
    # medias de liga al día con los datos recién importados (sin fugas: la
    # tabla es un snapshot; el cálculo con corte de fecha vive en get_league_avg)
    from . import league_stats  # import local: evita el ciclo con league_stats

    league_stats.recalcular_medias(db, xi=xi, n_min=n_min_temporada)
    leidos = len(dataset)
    nuevos = despues - antes
    return ResultadoImportacion(
        fichero=str(ruta),
        leidos=leidos,
        nuevos=nuevos,
        duplicados=leidos - nuevos,
        total=despues,
        ligas=tuple(sorted(dataset["Liga"].dropna().unique())),
    )


def importar_carpeta(
    carpeta: str | Path = CARPETA_IMPORTACION,
    db: str | Path = DB_PATH,
    *,
    xi: float | None = None,
    n_min_temporada: int = 50,
    recursivo: bool = False,
) -> ResultadoCarpeta:
    """Importa todos los CSV/Excel de una carpeta en una sola pasada.

    Por defecto lee ``D:\\BASE DATA`` (los ficheros descargados de
    football-data.co.uk), deduplica por ``(fecha, local, visitante)`` y
    recalcula ``medias_liga`` **una sola vez** al final: es la forma rápida
    de cargar las 6-7 temporadas de cada liga. Un fichero roto no detiene
    el resto y se informa en ``errores``.
    """
    base = Path(carpeta)
    if not base.exists():
        raise FileNotFoundError(f"No existe la carpeta: {base}")
    ficheros = sorted(
        p
        for p in (base.rglob("*") if recursivo else base.glob("*"))
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xlsm", ".xls"}
    )
    placeholders = ", ".join("?" for _ in COLUMNAS_DB)
    columnas_sql = ", ".join(f'"{c}"' for c in COLUMNAS_DB)
    sql = f'INSERT OR IGNORE INTO partidos ({columnas_sql}) VALUES ({placeholders})'
    leidos = 0
    ligas: set[str] = set()
    temporadas: set[str] = set()
    errores: list[str] = []
    with conectar(db) as conn:
        antes = conn.execute("SELECT COUNT(*) FROM partidos").fetchone()[0]
        for ruta in ficheros:
            try:
                dataset = cargar_dataset(ruta)
            except Exception as exc:  # noqa: BLE001 - un fichero roto no detiene el resto
                errores.append(f"{ruta.name}: {exc}")
                continue
            conn.executemany(sql, _filas_para_insert(dataset))
            leidos += len(dataset)
            ligas.update(str(v) for v in dataset["Liga"].dropna().unique())
            temporadas.update(str(v) for v in dataset["Temporada"].dropna().unique())
        despues = conn.execute("SELECT COUNT(*) FROM partidos").fetchone()[0]

    from . import league_stats  # import local: evita el ciclo con league_stats

    league_stats.recalcular_medias(db, xi=xi, n_min=n_min_temporada)
    return ResultadoCarpeta(
        ficheros=len(ficheros),
        leidos=leidos,
        nuevos=despues - antes,
        duplicados=leidos - (despues - antes),
        total=despues,
        ligas=tuple(sorted(ligas)),
        temporadas=tuple(sorted(temporadas)),
        errores=tuple(errores),
    )


def leer_partidos(
    db: str | Path = DB_PATH,
    *,
    ligas: Sequence[str] | None = None,
    temporadas: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Carga la tabla ``partidos`` como DataFrame ordenado por fecha."""
    if not Path(db).exists():
        return pd.DataFrame(columns=list(COLUMNAS_DB))
    with sqlite3.connect(str(db)) as conn:
        consulta = 'SELECT * FROM partidos'
        condiciones: list[str] = []
        argumentos: list[object] = []
        if ligas:
            condiciones.append('"Liga" IN (%s)' % ", ".join("?" for _ in ligas))
            argumentos.extend(ligas)
        if temporadas:
            condiciones.append('"Temporada" IN (%s)' % ", ".join("?" for _ in temporadas))
            argumentos.extend(temporadas)
        if condiciones:
            consulta += " WHERE " + " AND ".join(condiciones)
        consulta += ' ORDER BY "Date", "HomeTeam"'
        df = pd.read_sql_query(consulta, conn, params=argumentos)
    if df.empty:
        return df
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def resumen(db: str | Path = DB_PATH) -> pd.DataFrame:
    """Nº de partidos y rango de fechas por liga y temporada."""
    if not Path(db).exists():
        return pd.DataFrame(columns=["Liga", "Temporada", "Partidos", "Desde", "Hasta"])
    with sqlite3.connect(str(db)) as conn:
        return pd.read_sql_query(
            'SELECT "Liga", "Temporada", COUNT(*) AS "Partidos", '
            'MIN("Date") AS "Desde", MAX("Date") AS "Hasta" '
            'FROM partidos GROUP BY "Liga", "Temporada" ORDER BY "Liga", "Temporada"',
            conn,
        )
