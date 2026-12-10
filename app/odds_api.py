"""Cuotas de The Odds API (v4) integradas con las ligas de ``db/futbol.db``.

* La clave se lee de ``THE_ODDS_API_KEY`` (tiene prioridad) o de
  ``db/ajustes.json`` (``api_key_theodds``), nunca del código.
* Las ligas que no existen en el API se descartan (F2 y SC1 hoy).
* Mercados principales: ``h2h`` (1X2), ``spreads`` (hándicap) y ``totals``
  (goles Over/Under). Corners/tarjetas y BTTS/doble oportunidad se piden
  **por evento** (``/events/{id}/odds``) porque el API no los da en
  ``/sports/{sport}/odds``.
* Coste: ``nº de mercados × nº de regiones`` por consulta. Con ``eu,uk`` y los
  3 mercados principales son **6 créditos por liga**. Las respuestas se
  guardan en ``db/odds_cache.json`` con TTL de 15 min: repintar la pantalla no
  gasta créditos; sólo el botón «Actualizar» los gasta.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from . import data as datos

BASE_URL = "https://api.the-odds-api.com/v4"
REGIONES_DEFECTO = "eu,uk"
MERCADOS_PRINCIPALES: tuple[str, ...] = ("h2h", "spreads", "totals")
# Sólo se pueden consultar con /events/{id}/odds (coste bajo si se piden sueltos)
MERCADOS_EXTRA: tuple[str, ...] = (
    "alternate_totals_corners",
    "alternate_totals_cards",
    "btts",
    "double_chance",
)
TTL_CUOTAS = 15 * 60.0
TTL_DEPORTES = 24 * 60 * 60.0
CACHE_PATH = datos.PROJECT_ROOT / "db" / "odds_cache.json"

# Código Div de nuestra BD -> sport key de The Odds API.
# None = el API no ofrece esa liga (se descarta sola al consultar /sports).
LIGAS_ODDS: dict[str, str | None] = {
    "B1": "soccer_belgium_first_div",
    "D1": "soccer_germany_bundesliga",
    "D2": "soccer_germany_bundesliga2",
    "E0": "soccer_epl",
    "E1": "soccer_efl_champ",
    "E2": "soccer_england_league1",
    "E3": "soccer_england_league2",
    "F1": "soccer_france_ligue_one",
    "F2": None,   # Ligue 2: no disponible en The Odds API
    "G1": "soccer_greece_super_league",
    "I1": "soccer_italy_serie_a",
    "I2": "soccer_italy_serie_b",
    "N1": "soccer_netherlands_eredivisie",
    "P1": "soccer_portugal_primeira_liga",
    "SC0": "soccer_spl",                  # Scottish Premiership
    "SC1": None,   # Scottish Championship: no disponible
    "SP1": "soccer_spain_la_liga",
    "SP2": "soccer_spain_segunda_division",
    "T1": "soccer_turkey_super_league",
}

_ETIQUETAS_EXTRA = {
    "alternate_totals_corners": "Córners",
    "alternate_totals_cards": "Tarjetas",
    "btts": "BTTS",
    "double_chance": "Doble oportunidad",
}


class OddsError(Exception):
    """Error amigable para la interfaz (sin clave, sin red, 429, etc.)."""


# --------------------------------------------------------------------------------------
# Clave y créditos
# --------------------------------------------------------------------------------------


def clave() -> str | None:
    """Clave a usar: variable de entorno ``THE_ODDS_API_KEY`` > Ajustes."""
    valor = (os.environ.get("THE_ODDS_API_KEY") or "").strip()
    return valor or datos.cargar_api_key_theodds()


def origen_clave() -> str | None:
    if (os.environ.get("THE_ODDS_API_KEY") or "").strip():
        return "variable de entorno"
    if datos.cargar_api_key_theodds():
        return "Ajustes"
    return None


def coste(mercados: Sequence[str] = MERCADOS_PRINCIPALES, regiones: str = REGIONES_DEFECTO) -> int:
    """Créditos que gasta una consulta: mercados × regiones."""
    return len(tuple(mercados)) * len([r for r in str(regiones).split(",") if r.strip()])


# --------------------------------------------------------------------------------------
# Caché en disco (para no quemar los 500 créditos mensuales)
# --------------------------------------------------------------------------------------


def _leer_cache(ruta: Path | None = None) -> dict:
    ruta = ruta or CACHE_PATH
    try:
        crudo = json.loads(ruta.read_text(encoding="utf-8"))
        return crudo if isinstance(crudo, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _escribir_cache(payload: dict, ruta: Path | None = None) -> None:
    ruta = ruta or CACHE_PATH
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporal.replace(ruta)


def creditos(ruta: Path | None = None) -> dict:
    """Últimos valores de ``x-requests-*`` vistos en el API."""
    return _leer_cache(ruta).get("creditos", {})


def _actualizar_creditos(cache: dict, headers: Mapping[str, str]) -> None:
    valores = {}
    for cabecera, campo in (
        ("x-requests-remaining", "restantes"),
        ("x-requests-used", "usados"),
        ("x-requests-last", "ultima_llamada"),
    ):
        crudo = headers.get(cabecera)
        if crudo is None:
            continue
        try:
            valores[campo] = int(crudo)
        except (TypeError, ValueError):
            continue
    if valores:
        valores["actualizado"] = time.time()
        cache["creditos"] = valores


def _fresco(entrada: Any, ttl: float) -> bool:
    if not isinstance(entrada, dict):
        return False
    try:
        return (time.time() - float(entrada.get("actualizado", 0))) < ttl
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------


def _peticion(ruta: str, params: Mapping[str, str]) -> tuple[Any, Mapping[str, str]]:
    """GET JSON. Devuelve ``(datos, cabeceras)``; errores traducidos a ``OddsError``."""
    token = clave()
    if not token:
        raise OddsError(
            "Falta la API key de The Odds API. Pégala en ⚙️ Ajustes o usa la "
            "variable de entorno THE_ODDS_API_KEY."
        )
    consulta = urlencode({**dict(params), "apiKey": token})
    peticion = Request(
        f"{BASE_URL}{ruta}?{consulta}",
        headers={"User-Agent": "futbol-value/1.0", "Accept": "application/json"},
    )
    try:
        with urlopen(peticion, timeout=25) as respuesta:
            crudo = respuesta.read().decode("utf-8")
            return json.loads(crudo) if crudo else {}, dict(respuesta.headers.items())
    except HTTPError as exc:
        detalle = ""
        try:
            cuerpo = json.loads(exc.read().decode("utf-8"))
            detalle = str(cuerpo.get("message") or "")
        except (ValueError, TypeError, AttributeError):
            detalle = ""
        if exc.code in (401, 403):
            raise OddsError(
                "La API key de The Odds API no es válida o tu plan no permite "
                "esa consulta (401/403). Revisa la clave en ⚙️ Ajustes."
            ) from exc
        if exc.code == 429:
            raise OddsError(
                "Límite de peticiones de The Odds API alcanzado. Espera un minuto "
                "y vuelve a pulsar «Actualizar»."
            ) from exc
        if exc.code == 422:
            raise OddsError(
                f"Mercado no disponible en The Odds API: {detalle or 'consulta rechazada'}."
            ) from exc
        raise OddsError(f"The Odds API devolvió {exc.code}: {detalle or 'error desconocido'}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise OddsError(f"No se pudo conectar con The Odds API: {exc}") from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise OddsError("The Odds API devolvió una respuesta que no es JSON.") from exc


# --------------------------------------------------------------------------------------
# Deportes y ligas
# --------------------------------------------------------------------------------------


def deportes(*, fuerza: bool = False, ruta_cache: Path | None = None) -> list[dict]:
    """Lista de sport keys activos (endpoint ``/sports``, sin coste de crédito)."""
    cache = _leer_cache(ruta_cache)
    entrada = cache.get("deportes")
    if not fuerza and _fresco(entrada, TTL_DEPORTES):
        return list(entrada.get("sports", []))
    crudo, _ = _peticion("/sports", {})
    if not isinstance(crudo, list):
        raise OddsError("The Odds API no devolvió la lista de deportes.")
    sports = [
        {"key": str(s.get("key", "")), "title": str(s.get("title", "")),
         "active": bool(s.get("active", True))}
        for s in crudo if s.get("key")
    ]
    cache["deportes"] = {"actualizado": time.time(), "sports": sports}
    _escribir_cache(cache, ruta_cache)
    return sports


def ligas_disponibles(*, ruta_cache: Path | None = None) -> dict[str, str]:
    """``{código Div: sport key}`` de las ligas de nuestra BD que ofrece el API."""
    claves = {s["key"] for s in deportes(ruta_cache=ruta_cache) if s.get("active", True)}
    return {codigo: key for codigo, key in LIGAS_ODDS.items() if key and key in claves}


# --------------------------------------------------------------------------------------
# Parseo de cuotas
# --------------------------------------------------------------------------------------


def _mismo_texto(a: Any, b: Any) -> bool:
    return str(a or "").strip().casefold() == str(b or "").strip().casefold()


def _seleccion(mercado: str, nombre: str, local: str, visitante: str) -> str:
    nombre = str(nombre or "").strip()
    if mercado == "h2h":
        if _mismo_texto(nombre, local):
            return "Gana local"
        if _mismo_texto(nombre, visitante):
            return "Gana visitante"
        if nombre.casefold() in {"draw", "empate"}:
            return "Empate"
        return nombre
    if mercado == "spreads":
        if _mismo_texto(nombre, local):
            return "Hándicap local"
        if _mismo_texto(nombre, visitante):
            return "Hándicap visitante"
        return nombre
    if mercado in ("totals", "alternate_totals_corners", "alternate_totals_cards"):
        prefijo = _ETIQUETAS_EXTRA.get(mercado, "")
        etiqueta = "Over" if nombre.casefold() == "over" else "Under" if nombre.casefold() == "under" else nombre
        return f"{prefijo} {etiqueta}".strip()
    if mercado == "btts":
        return "Sí" if nombre.casefold() in {"yes", "si", "sí"} else "No"
    return nombre


def mejores_cuotas(
    bookmakers: Iterable[Mapping],
    *,
    local: str,
    visitante: str,
    mercados: Iterable[str] | None = None,
) -> list[dict]:
    """Mejor cuota por (mercado, selección, línea), con la casa que la ofrece."""
    permitidos = set(mercados) if mercados is not None else None
    acumulado: dict[tuple, dict] = {}
    for casa in bookmakers:
        titulo = str(casa.get("title") or casa.get("key") or "?")
        for mercado in casa.get("markets", []) or []:
            clave_mercado = str(mercado.get("key", ""))
            if permitidos is not None and clave_mercado not in permitidos:
                continue
            nombre_mercado = _ETIQUETAS_EXTRA.get(clave_mercado, {
                "h2h": "1X2", "spreads": "Hándicap", "totals": "Goles",
            }.get(clave_mercado, clave_mercado))
            for outcome in mercado.get("outcomes", []) or []:
                try:
                    precio = float(outcome.get("price"))
                except (TypeError, ValueError):
                    continue
                if precio <= 0:
                    continue
                punto = outcome.get("point")
                try:
                    linea = float(punto) if punto is not None else None
                except (TypeError, ValueError):
                    linea = None
                seleccion = _seleccion(clave_mercado, str(outcome.get("name", "")), local, visitante)
                # El API expresa el hándicap con el signo del equipo apostado:
                # local -0.5 / visitante +0.5. Lo unificamos a la perspectiva
                # local para poder mostrar ambas cuotas en una sola línea.
                if (
                    clave_mercado == "spreads"
                    and seleccion == "Hándicap visitante"
                    and linea is not None
                ):
                    linea = -linea
                clave_agrupacion = (nombre_mercado, seleccion, linea)
                actual = acumulado.setdefault(
                    clave_agrupacion, {"cuota": -1.0, "casa": "", "casas": set()}
                )
                actual["casas"].add(titulo)
                if precio > actual["cuota"]:
                    actual.update(cuota=precio, casa=titulo)
    filas = []
    for (mercado, seleccion, linea), datos_mercado in acumulado.items():
        filas.append(
            {
                "mercado": mercado,
                "seleccion": seleccion,
                "linea": linea,
                "cuota": round(float(datos_mercado["cuota"]), 3),
                "casa": datos_mercado["casa"],
                "n_casas": len(datos_mercado["casas"]),
            }
        )
    orden = {"1X2": 0, "Hándicap": 1, "Goles": 2}
    filas.sort(key=lambda f: (orden.get(f["mercado"], 9), f["seleccion"], f["linea"] if f["linea"] is not None else 0))
    return filas


def linea_principal(mejores: Sequence[Mapping], mercado: str) -> float | None:
    """Línea con más casas cotizando un mercado (para el resumen compacto)."""
    conteo: dict[float, int] = {}
    for fila in mejores:
        if fila.get("mercado") != mercado or fila.get("linea") is None:
            continue
        linea = float(fila["linea"])
        conteo[linea] = conteo.get(linea, 0) + int(fila.get("n_casas", 0))
    if not conteo:
        return None
    return max(conteo, key=lambda linea: (conteo[linea], -abs(linea)))


def resumen_evento(mejores: Sequence[Mapping]) -> dict:
    """Cuotas clave de un evento en una sola fila para la tabla de la UI."""

    def buscar(mercado: str, seleccion: str, linea: float | None = None) -> dict | None:
        candidatos = [
            f for f in mejores
            if f.get("mercado") == mercado and f.get("seleccion") == seleccion
            and (linea is None or f.get("linea") == linea)
        ]
        if not candidatos:
            return None
        return max(candidatos, key=lambda f: float(f.get("cuota", 0)))

    ah = linea_principal(mejores, "Hándicap")
    goles = linea_principal(mejores, "Goles")
    return {
        "1": buscar("1X2", "Gana local"),
        "X": buscar("1X2", "Empate"),
        "2": buscar("1X2", "Gana visitante"),
        "linea_ah": ah,
        "ah_local": buscar("Hándicap", "Hándicap local", ah),
        "ah_visita": buscar("Hándicap", "Hándicap visitante", ah),
        "linea_goles": goles,
        "over": buscar("Goles", "Over", goles),
        "under": buscar("Goles", "Under", goles),
    }


def _parsear_eventos(crudo: Any, liga: str, sport_key: str, mercados: Sequence[str]) -> list[dict]:
    if not isinstance(crudo, list):
        return []
    eventos = []
    for evento in crudo:
        local = str(evento.get("home_team", ""))
        visitante = str(evento.get("away_team", ""))
        bookmakers = evento.get("bookmakers", []) or []
        mejores = mejores_cuotas(
            bookmakers, local=local, visitante=visitante, mercados=mercados
        )
        eventos.append(
            {
                "id": str(evento.get("id", "")),
                "liga": liga,
                "sport_key": sport_key,
                "fecha": str(evento.get("commence_time", "")),
                "local": local,
                "visitante": visitante,
                "n_casas": len(bookmakers),
                "mejores": mejores,
                "resumen": resumen_evento(mejores),
            }
        )
    return eventos


# --------------------------------------------------------------------------------------
# Consultas públicas
# --------------------------------------------------------------------------------------


def obtener_cuotas(
    ligas: Sequence[str] | None = None,
    *,
    regiones: str = REGIONES_DEFECTO,
    mercados: Sequence[str] = MERCADOS_PRINCIPALES,
    fuerza: bool = False,
    solo_cache: bool = False,
    ttl: float = TTL_CUOTAS,
    ruta_cache: Path | None = None,
) -> dict:
    """Cuotas de las ligas pedidas; las no disponibles se descartan.

    Con ``solo_cache=True`` **nunca** llama al API: muestra lo guardado aunque
    esté caducado. Es lo que hace la UI al repintarse sin que el usuario pulse
    «Actualizar», para no gastar los 500 créditos mensuales.

    Devuelve ``{eventos, ligas, descartadas, errores, creditos, coste, consultadas}``.
    """
    disponibles = ligas_disponibles(ruta_cache=ruta_cache)
    if ligas is None:
        elegidas = disponibles
    else:
        pedidas = [str(x) for x in ligas]
        elegidas = {c: disponibles[c] for c in pedidas if c in disponibles}
    descartadas = (
        [str(c) for c in ligas if str(c) not in disponibles] if ligas is not None
        else [c for c in LIGAS_ODDS if c not in disponibles]
    )
    cache = _leer_cache(ruta_cache)
    cache.setdefault("cuotas", {})
    eventos: list[dict] = []
    errores: list[str] = []
    consultadas: list[str] = []
    obsoletas: list[str] = []
    for codigo, sport_key in sorted(elegidas.items()):
        entrada = cache["cuotas"].get(sport_key)
        if not fuerza and _fresco(entrada, ttl):
            pass  # caché reciente: 0 créditos
        elif solo_cache:
            if entrada is None:
                continue
            obsoletas.append(codigo)
        else:
            try:
                crudo, headers = _peticion(
                    f"/sports/{sport_key}/odds",
                    {
                        "regions": regiones,
                        "markets": ",".join(mercados),
                        "oddsFormat": "decimal",
                    },
                )
                _actualizar_creditos(cache, headers)
                cache["cuotas"][sport_key] = {
                    "actualizado": time.time(),
                    "eventos": _parsear_eventos(crudo, codigo, sport_key, mercados),
                }
                consultadas.append(codigo)
                _escribir_cache(cache, ruta_cache)
            except OddsError as exc:
                errores.append(f"{datos.etiqueta_liga(codigo)}: {exc}")
                continue
        if isinstance(cache["cuotas"].get(sport_key), dict):
            eventos.extend(cache["cuotas"][sport_key].get("eventos", []))
    if not solo_cache or consultadas:
        _escribir_cache(cache, ruta_cache)
    return {
        "eventos": eventos,
        "ligas": elegidas,
        "descartadas": sorted(set(descartadas)),
        "errores": errores,
        "creditos": cache.get("creditos", {}),
        "coste": coste(mercados, regiones),
        "consultadas": consultadas,
        "obsoletas": obsoletas,
    }


def obtener_extra(
    evento_id: str,
    sport_key: str,
    *,
    regiones: str = "uk",
    mercados: Sequence[str] = MERCADOS_EXTRA,
    fuerza: bool = False,
    solo_cache: bool = False,
    ttl: float = TTL_CUOTAS,
    ruta_cache: Path | None = None,
) -> dict:
    """Mercados adicionales de un evento (córners/tarjetas/BTTS/doble op.)."""
    cache = _leer_cache(ruta_cache)
    cache.setdefault("extra", {})
    entrada = cache["extra"].get(str(evento_id))
    if solo_cache and (fuerza or not _fresco(entrada, ttl)):
        # la UI repinta sin botón: nunca se llama al API
        return {
            "mejores": entrada.get("mejores", []) if isinstance(entrada, dict) else [],
            "creditos": cache.get("creditos", {}),
            "coste": 0,
        }
    if fuerza or not _fresco(entrada, ttl):
        crudo, headers = _peticion(
            f"/sports/{sport_key}/events/{evento_id}/odds",
            {
                "regions": regiones,
                "markets": ",".join(mercados),
                "oddsFormat": "decimal",
            },
        )
        _actualizar_creditos(cache, headers)
        bookmakers = crudo.get("bookmakers", []) if isinstance(crudo, dict) else []
        local = str(crudo.get("home_team", "")) if isinstance(crudo, dict) else ""
        visitante = str(crudo.get("away_team", "")) if isinstance(crudo, dict) else ""
        cache["extra"][str(evento_id)] = {
            "actualizado": time.time(),
            "mejores": mejores_cuotas(
                bookmakers, local=local, visitante=visitante, mercados=mercados
            ),
        }
        _escribir_cache(cache, ruta_cache)
    return {
        "mejores": cache["extra"][str(evento_id)].get("mejores", []),
        "creditos": cache.get("creditos", {}),
        "coste": 0 if solo_cache else coste(mercados, regiones),
    }
