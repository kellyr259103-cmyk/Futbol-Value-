"""Partidos próximos desde football-data.org (API REST v4).

Flujo:

1. ``obtener_proximos`` descarga los partidos ``SCHEDULED``/``TIMED`` de los
   próximos X días de una liga y mapea los nombres de la API a los nombres
   históricos de nuestra BD (sin mapeo el modelo se quedaría en fuerza 1.0).
2. ``guardar_proximos`` los deja en la tabla ``proximos`` de ``db/futbol.db``.
3. ``leer_proximos`` los devuelve como ``DataFrame`` para la pantalla Predicción.

El mapeo es de 3 niveles:

- alias en ``db/mapeos_equipos.json`` (``{"E0": {"API": "nuestro"}}``),
- comparación **por palabras** descartando títulos y prefijos
  («Chelsea FC» = «Chelsea», «SS Lazio» = «Lazio», «Manchester City FC»
  encaja con «Man City» porque ``man`` es prefijo de ``manchester``),
- si encajan dos equipos o ninguno, **no se adivina**: el partido queda
  «sin historial» y la UI ofrece el botón «Vincular» con el mejor candidato.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from . import data

API_BASE = "https://api.football-data.org/v4"
MAPEOS_PATH = data.PROJECT_ROOT / "db" / "mapeos_equipos.json"
DIAS_DEFECTO = 7
HORAS_CADUCIDAD = 12.0
ESTADOS_PREVISTO = frozenset({"SCHEDULED", "TIMED"})

# Nuestro código (columna Div) -> código de competición en football-data.org.
# Las ligas que falan aquí todavía no se pueden descargar.
LIGAS_API: dict[str, str] = {
    "E0": "PL",     # Premier League
    "E1": "ELC",    # Championship
    "SP1": "PD",    # LaLiga
    "SP2": "SD",    # LaLiga 2 / Segunda División
    "I1": "SA",     # Serie A
    "D1": "BL1",    # 1. Bundesliga
    "D2": "BL2",    # 2. Bundesliga
    "F1": "FL1",    # Ligue 1
    "F2": "FL2",    # Ligue 2
    "P1": "PPL",    # Primeira Liga
    "N1": "DED",    # Eredivisie
    "SC0": "SC",    # Scottish Premiership
}

_TITULOS = {"fc", "cf", "afc", "cfc"}


class FixtureError(Exception):
    """Error amigable para la UI (sin token, sin red, liga no incluida…)."""


@dataclass(frozen=True)
class PartidoProximo:
    """Un partido futuro ya mapeado contra nuestro histórico."""

    id: str
    liga: str
    fecha: str          # YYYY-MM-DD en hora local
    hora: str           # HH:MM en hora local
    local: str
    visitante: str
    local_api: str
    visitante_api: str
    jornada: int | None = None
    estado: str = "SCHEDULED"
    sin_historial: tuple[str, ...] = ()


# --------------------------------------------------------------------------------------
# API key
# --------------------------------------------------------------------------------------


def token() -> str | None:
    """Token a usar: variable de entorno ``FOOTBALL_DATA_API_KEY`` > Ajustes."""
    clave = (os.environ.get("FOOTBALL_DATA_API_KEY") or "").strip()
    if clave:
        return clave
    return data.cargar_api_key_football()


def origen_token() -> str | None:
    """De dónde sale la clave: ``"variable de entorno"``, ``"Ajustes"`` o ``None``."""
    if (os.environ.get("FOOTBALL_DATA_API_KEY") or "").strip():
        return "variable de entorno"
    if data.cargar_api_key_football():
        return "Ajustes"
    return None


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------


def _pedir(url: str, token: str, *, timeout: float = 20.0) -> dict:
    """GET JSON con ``X-Auth-Token``. Errores traducidos a ``FixtureError``."""
    req = urllib.request.Request(
        url, headers={"X-Auth-Token": token, "Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise FixtureError(
                "API key no válida (401). Revísala en Ajustes → «API key de "
                "football-data.org»."
            ) from exc
        if exc.code == 403:
            raise FixtureError(
                "football-data.org rechaza la petición (403): tu plan gratuito no "
                "incluye esta liga o se superó el límite diario."
            ) from exc
        if exc.code == 429:
            raise FixtureError(
                "Límite de peticiones alcanzado (10 por minuto). Espera un minuto "
                "y vuelve a pulsar «Actualizar»."
            ) from exc
        if exc.code == 404:
            raise FixtureError(
                "Liga no encontrada en football-data.org (404)."
            ) from exc
        raise FixtureError(f"football-data.org respondió error {exc.code}.") from exc
    except urllib.error.URLError as exc:
        raise FixtureError(
            "Sin conexión con football-data.org. Comprueba internet y reintenta."
        ) from exc
    except ValueError as exc:
        raise FixtureError("Respuesta ilegible de football-data.org.") from exc


# --------------------------------------------------------------------------------------
# Alias y nombres de equipo
# --------------------------------------------------------------------------------------


def cargar_alias() -> dict[str, dict[str, str]]:
    """``db/mapeos_equipos.json``: {liga: {nombre_api: nombre_nuestro}}."""
    try:
        crudo = json.loads(MAPEOS_PATH.read_text(encoding="utf-8"))
        if isinstance(crudo, dict):
            return {
                str(liga): {str(k): str(v) for k, v in interior.items()}
                for liga, interior in crudo.items()
                if isinstance(interior, dict)
            }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return {}


def guardar_alias(alias: dict[str, dict[str, str]]) -> None:
    MAPEOS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MAPEOS_PATH.write_text(
        json.dumps(alias, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _clave(nombre: object) -> str:
    """Clave de comparación: sin acentos, sin mayúsculas, sin puntuación."""
    texto = unicodedata.normalize("NFKD", str(nombre))
    texto = texto.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", texto.lower())


# palabras de relleno de los nombres de club: títulos (FC/CF), prefijos
# (SS/US/RC/CD…) y clubes; se ignoran al comparar
_RUIDO = frozenset({
    "fc", "cf", "afc", "cfc", "ac", "acf", "as", "ss", "ssc", "us", "ca",
    "cd", "ud", "sd", "rc", "rcd", "bc", "sc", "calcio", "club",
})


def _tokens(nombre: object) -> list[str]:
    """Palabras del nombre en minúsculas y sin acentos.

    «Bologna FC 1909» → ``['bologna', 'fc', '1909']``; «Nott'm Forest» →
    ``['nott', 'm', 'forest']`` (el apóstrofo parte la palabra).
    """
    texto = unicodedata.normalize("NFKD", str(nombre))
    texto = texto.encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", texto).strip().split()


def _tokens_clave(nombre: object) -> list[str]:
    """``_tokens`` sin títulos/prefijos (FC, AFC, SS…), años ni letras sueltas."""
    return [
        t for t in _tokens(nombre)
        if len(t) >= 2 and t not in _RUIDO and not t.isdigit()
    ]


def _mismo_token(a: str, b: str) -> bool:
    """Dos palabras del mismo equipo: iguales, una prefijo de la otra o
    casi iguales (misma raíz: ≥ 60 % común, p. ej. «nottm» ↔ «nottingham»).

    El 60 % evita confusiones reales como «valladolid» ↔ «vallecano»
    (sólo comparten `vall` = 40 %).
    """
    if a == b:
        return True
    if a.startswith(b) or b.startswith(a):
        return True
    comunes = 0
    for x, y in zip(a, b):
        if x != y:
            break
        comunes += 1
    return comunes >= 0.6 * min(len(a), len(b))


def _todos_prefijos(origen: list[str], destino: list[str]) -> bool:
    """¿Cada palabra de ``origen`` se empareja con una distinta de ``destino``?"""
    restantes = list(destino)
    for palabra in origen:
        for i, otra in enumerate(restantes):
            if _mismo_token(palabra, otra):
                restantes.pop(i)
                break
        else:
            return False
    return True


def _coincide(historico: list[str], api: list[str]) -> bool:
    """¿Los dos conjuntos de palabras describen al mismo equipo?"""
    if not historico or not api:
        return False
    a, b = set(historico), set(api)
    if a == b or a <= b or b <= a:
        return True
    return _todos_prefijos(historico, api) or _todos_prefijos(api, historico)


def equipos_historicos(liga: str, db: str | Path | None = None) -> set[str]:
    """Nombres de equipo con historial en la BD para esa liga."""
    ruta = Path(db) if db is not None else data.DB_PATH
    if not ruta.exists():
        return set()
    with sqlite3.connect(str(ruta)) as conn:
        filas = conn.execute(
            'SELECT DISTINCT "HomeTeam" FROM partidos WHERE "Liga" = ? '
            'UNION SELECT DISTINCT "AwayTeam" FROM partidos WHERE "Liga" = ?',
            (liga, liga),
        ).fetchall()
    return {str(f[0]) for f in filas if f[0]}


def mapear_equipo(
    nombre_api: str,
    liga: str,
    historicos: set[str],
    alias: dict[str, str] | None = None,
) -> tuple[str, bool]:
    """Devuelve ``(nombre nuestro, ¿tiene historial?).

    Reglas, en orden:

    1. alias de ``db/mapeos_equipos.json`` (sólo si apunta a un equipo real),
    2. comparación por palabras descartando títulos y prefijos
       («Chelsea FC» → ``chelsea`` = «Chelsea»; «SS Lazio» → ``lazio``;
       «Manchester City FC» → palabras ``manchester, city`` frente a las
       de «Man City» ``man, city``: una es prefijo de la otra),
    3. única coincidencia: si dos equipos encajan, **no se adivina** y se
       devuelve el nombre de la API con ``False`` (el botón «Vincular» de la
       UI resuelve esos casos con un clic).
    """
    if alias is None:
        alias = cargar_alias().get(liga, {})
    # 1) alias manual, sólo si apunta a un equipo que existe en el histórico
    destino = alias.get(nombre_api)
    if destino and destino in historicos:
        return str(destino), True
    # 2) coincidencia por palabras (con unicidad)
    api = _tokens_clave(nombre_api)
    candidatos = [h for h in historicos if _coincide(_tokens_clave(h), api)]
    if len(candidatos) == 1:
        return candidatos[0], True
    # 0 = nombre desconocido; >1 = ambiguo: nunca se fuerza una coincidencia
    return nombre_api, False


def sugerir_equipo(
    nombre_api: str, liga: str, historicos: Iterable[str] | None = None
) -> str | None:
    """Mejor candidato del histórico para un nombre de la API (o ``None``).

    Puntúa con similitud de texto (difflib) y bonus si comparten alguna
    palabra; es lo que ofrece el botón «Vincular» de la pantalla Predicción.
    """
    import difflib

    candidatos = [str(h) for h in (historicos if historicos is not None else equipos_historicos(liga))]
    if not candidatos:
        return None
    clave = _clave(nombre_api)
    palabras = set(_tokens_clave(nombre_api))
    mejor, mejor_ratio = None, 0.0
    for equipo in candidatos:
        ratio = difflib.SequenceMatcher(None, clave, _clave(equipo)).ratio()
        if palabras & set(_tokens_clave(equipo)):
            ratio += 0.15  # compartir una palabra (p. ej. «madrid») es buena señal
        if ratio > mejor_ratio:
            mejor, mejor_ratio = equipo, ratio
    if mejor is None or mejor_ratio < 0.40:
        return None
    return mejor


def vincular_equipo(liga: str, nombre_api: str, nombre_nuestro: str) -> None:
    """Guarda un alias (botón «Vincular»): la UI lo aplica al repintar."""
    alias = cargar_alias()
    alias.setdefault(str(liga), {})[str(nombre_api)] = str(nombre_nuestro)
    guardar_alias(alias)


def remapear(df: pd.DataFrame, db: str | Path | None = None) -> pd.DataFrame:
    """Vuelve a traducir ``local_api``/``visitante_api`` con los alias actuales.

    Así, una fila guardada como «sin historial» se arregla sola en cuanto hay
    alias o reglas nuevas, sin volver a descargar nada.
    """
    if df is None or df.empty or "local_api" not in df.columns:
        return df
    cache: dict[str, tuple[set[str], dict[str, str]]] = {}

    def _contexto(liga: str) -> tuple[set[str], dict[str, str]]:
        if liga not in cache:
            cache[liga] = (equipos_historicos(liga, db), cargar_alias().get(liga, {}))
        return cache[liga]

    locales: list[str] = []
    visitantes: list[str] = []
    sins: list[str] = []
    for fila in df.itertuples():
        liga = str(fila.liga)
        historicos, alias = _contexto(liga)
        local, ok_local = mapear_equipo(str(fila.local_api), liga, historicos, alias)
        visita, ok_visita = mapear_equipo(str(fila.visitante_api), liga, historicos, alias)
        locales.append(local)
        visitantes.append(visita)
        sins.append(
            "|".join(
                n for n, ok in ((local, ok_local), (visita, ok_visita)) if not ok
            )
        )
    salida = df.copy()
    salida["local"] = locales
    salida["visitante"] = visitantes
    salida["sin_historial"] = sins
    return salida


# --------------------------------------------------------------------------------------
# Descarga
# --------------------------------------------------------------------------------------


def obtener_proximos(
    liga: str,
    *,
    dias: int = DIAS_DEFECTO,
    token_: str | None = None,
    db: str | Path | None = None,
    hoy: date | None = None,
) -> list[PartidoProximo]:
    """Descarga y mapea los próximos partidos de ``liga`` (días por delante)."""
    clave = (token_ or "").strip() or (token() or "")
    if not clave:
        raise FixtureError(
            "Falta la API key de football-data.org. Guárdala en Ajustes → "
            "«API key de football-data.org»."
        )
    codigo = LIGAS_API.get(str(liga))
    if not codigo:
        raise FixtureError(
            f"La liga {liga} todavía no está disponible en football-data.org. "
            "Prueba con Premier League (E0) o LaLiga (SP1)."
        )
    inicio = hoy or date.today()
    fin = inicio + timedelta(days=int(dias))
    url = (
        f"{API_BASE}/competitions/{codigo}/matches"
        f"?status=SCHEDULED,TIMED&dateFrom={inicio.isoformat()}&dateTo={fin.isoformat()}"
    )
    payload = _pedir(url, clave)
    historicos = equipos_historicos(liga, db)
    alias = cargar_alias().get(str(liga), {})

    partidos: list[PartidoProximo] = []
    for match in payload.get("matches") or []:
        if str(match.get("status") or "") not in ESTADOS_PREVISTO:
            continue
        utc = str(match.get("utcDate") or "")
        if not utc:
            continue
        cuando = datetime.fromisoformat(utc.replace("Z", "+00:00")).astimezone()
        casa = str((match.get("homeTeam") or {}).get("name") or "").strip()
        fuera = str((match.get("awayTeam") or {}).get("name") or "").strip()
        if not casa or not fuera:
            continue
        local, ok_local = mapear_equipo(casa, liga, historicos, alias)
        visitante, ok_visitante = mapear_equipo(fuera, liga, historicos, alias)
        sin = tuple(
            n for n, ok in ((local, ok_local), (visitante, ok_visitante)) if not ok
        )
        jornada = match.get("matchday")
        partidos.append(
            PartidoProximo(
                id=str(match.get("id")),
                liga=str(liga),
                fecha=cuando.date().isoformat(),
                hora=cuando.strftime("%H:%M"),
                local=local,
                visitante=visitante,
                local_api=casa,
                visitante_api=fuera,
                jornada=int(jornada) if isinstance(jornada, int) else None,
                estado=str(match.get("status") or ""),
                sin_historial=sin,
            )
        )
    partidos.sort(key=lambda p: (p.fecha, p.hora, p.local))
    return partidos


# --------------------------------------------------------------------------------------
# Tabla `proximos` en futbol.db
# --------------------------------------------------------------------------------------

_SQL_PROXIMOS = """
CREATE TABLE IF NOT EXISTS proximos (
    id            TEXT PRIMARY KEY,
    liga          TEXT NOT NULL,
    fecha         TEXT NOT NULL,
    hora          TEXT,
    local         TEXT,
    visitante     TEXT,
    local_api     TEXT,
    visitante_api TEXT,
    jornada       INTEGER,
    estado        TEXT,
    sin_historial TEXT,
    actualizado   TEXT
)
"""


def guardar_proximos(
    partidos: list[PartidoProximo],
    db: str | Path | None = None,
    *,
    actualizado: str | None = None,
) -> int:
    """Upsert en la tabla ``proximos`` (``INSERT OR REPLACE`` por id)."""
    if not partidos:
        return 0
    ruta = Path(db) if db is not None else data.DB_PATH
    momento = actualizado or datetime.now().isoformat(timespec="seconds")
    filas = [
        (
            p.id, p.liga, p.fecha, p.hora, p.local, p.visitante,
            p.local_api, p.visitante_api, p.jornada, p.estado,
            "|".join(p.sin_historial), momento,
        )
        for p in partidos
    ]
    with sqlite3.connect(str(ruta)) as conn:
        conn.execute(_SQL_PROXIMOS)
        conn.executemany(
            "INSERT OR REPLACE INTO proximos (id, liga, fecha, hora, local, "
            "visitante, local_api, visitante_api, jornada, estado, sin_historial, "
            "actualizado) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            filas,
        )
    return len(filas)


def leer_proximos(
    db: str | Path | None = None,
    *,
    liga: str | None = None,
    desde: str | None = None,
) -> pd.DataFrame:
    """Partidos guardados (opcionalmente de una liga y desde una fecha)."""
    ruta = Path(db) if db is not None else data.DB_PATH
    if not ruta.exists():
        return pd.DataFrame()
    with sqlite3.connect(str(ruta)) as conn:
        try:
            filas = conn.execute("SELECT * FROM proximos").fetchall()
            columnas = [d[0] for d in conn.execute("SELECT * FROM proximos LIMIT 0").description]
        except sqlite3.OperationalError:
            return pd.DataFrame()
    if not filas:
        return pd.DataFrame()
    df = pd.DataFrame(filas, columns=columnas)
    if liga is not None:
        df = df[df["liga"] == str(liga)]
    if desde is not None:
        df = df[df["fecha"] >= str(desde)]
    return df.sort_values(["fecha", "hora"]).reset_index(drop=True)


def antiguedad_horas(db: str | Path | None = None, liga: str | None = None) -> float | None:
    """Horas desde la última descarga (``None`` si nunca se descargó)."""
    ruta = Path(db) if db is not None else data.DB_PATH
    if not ruta.exists():
        return None
    with sqlite3.connect(str(ruta)) as conn:
        try:
            if liga is None:
                fila = conn.execute("SELECT MAX(actualizado) FROM proximos").fetchone()
            else:
                fila = conn.execute(
                    "SELECT MAX(actualizado) FROM proximos WHERE liga = ?", (liga,)
                ).fetchone()
        except sqlite3.OperationalError:
            return None
    if not fila or not fila[0]:
        return None
    try:
        momento = datetime.fromisoformat(str(fila[0]))
    except ValueError:
        return None
    return max(0.0, (datetime.now() - momento).total_seconds() / 3600.0)


def datos_antiguos(
    db: str | Path | None = None, liga: str | None = None, max_horas: float = HORAS_CADUCIDAD
) -> bool:
    """¿Hay que refrescar? (sin datos de esa liga o con más de ``max_horas``)."""
    horas = antiguedad_horas(db, liga)
    return horas is None or horas > max_horas
