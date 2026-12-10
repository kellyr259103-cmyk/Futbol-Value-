"""Partidos próximos (``app/fixtures.py``): API, mapeo de equipos y tabla.

Ninguna prueba toca la red: ``_pedir`` se mockea o se le inyecta un
``urlopen`` falso.
"""

from __future__ import annotations

import io
import json
import sqlite3
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from app import data as datos
from app import fixtures


@pytest.fixture(autouse=True)
def _aislar(tmp_path, monkeypatch):
    """Sin red ni ficheros del proyecto: alias y API key en temporal."""
    monkeypatch.setattr(fixtures, "MAPEOS_PATH", tmp_path / "mapeos_equipos.json")
    monkeypatch.setattr(datos, "AJUSTES_PATH", tmp_path / "ajustes.json")
    monkeypatch.delenv("FOOTBALL_DATA_API_KEY", raising=False)
    return tmp_path


# --------------------------------------------------------------------------------------
# Cobertura y normalización de nombres
# --------------------------------------------------------------------------------------


def test_ligas_api_incluye_premier_y_laliga():
    assert fixtures.LIGAS_API["E0"] == "PL"
    assert fixtures.LIGAS_API["SP1"] == "PD"


def test_clave_normaliza_acentos_mayusculas_y_puntuacion():
    assert fixtures._clave("Atlético de Madrid") == "atleticodemadrid"
    assert fixtures._clave("ATLÉTICO  Madrid!!") == "atleticomadrid"
    assert fixtures._clave("Nott'm Forest") == fixtures._clave("Nottm Forest")


def test_mapeo_automatico_con_y_sin_titulo():
    historicos = {"Man City", "Liverpool", "Ath Madrid"}
    # sin títulos de club (FC/CF/AFC)
    assert fixtures.mapear_equipo("Liverpool FC", "E0", historicos, {}) == ("Liverpool", True)
    assert fixtures.mapear_equipo("Man City", "E0", historicos, {}) == ("Man City", True)
    # sin match: devuelve el nombre de la API y marca que no tiene historial
    nombre, ok = fixtures.mapear_equipo("Sheffield Wednesday", "E0", historicos, {})
    assert (nombre, ok) == ("Sheffield Wednesday", False)


def test_mapeo_por_alias_y_alias_invalido():
    historicos = {"Ath Madrid", "Barcelona"}
    alias = {"Atlético Madrid": "Ath Madrid", "RCD Espanyol": "No Existe"}
    assert fixtures.mapear_equipo("Atlético Madrid", "SP1", historicos, alias) == (
        "Ath Madrid",
        True,
    )
    # un alias que apunta a un equipo inexistente NO vale: se queda sin historial
    nombre, ok = fixtures.mapear_equipo("RCD Espanyol", "SP1", historicos, alias)
    assert ok is False and nombre == "RCD Espanyol"


def test_alias_se_guardan_y_se_leen(_aislar):
    fixtures.guardar_alias({"E0": {"Wolverhampton Wanderers FC": "Wolves"}})
    assert fixtures.cargar_alias() == {
        "E0": {"Wolverhampton Wanderers FC": "Wolves"}
    }


def test_cargar_alias_roto_devuelve_vacio(_aislar):
    fixtures.MAPEOS_PATH.write_text("{esto no es json", encoding="utf-8")
    assert fixtures.cargar_alias() == {}


# --------------------------------------------------------------------------------------
# Descarga (mockeada)
# --------------------------------------------------------------------------------------


def _payload_proximo(utc_casa: str = "2026-11-22T15:00:00Z") -> dict:
    return {
        "matches": [
            {
                "id": 1,
                "status": "TIMED",
                "utcDate": utc_casa,
                "matchday": 12,
                "homeTeam": {"name": "Manchester City FC"},
                "awayTeam": {"name": "Arsenal FC"},
            },
            {
                "id": 2,
                "status": "SCHEDULED",
                "utcDate": "2026-11-23T20:00:00Z",
                "matchday": None,
                "homeTeam": {"name": "Wolverhampton Wanderers FC"},
                "awayTeam": {"name": "Somebody United"},
            },
            # fuera de pantalla: ya jugado y partido sin equipo visitante
            {
                "id": 3,
                "status": "FINISHED",
                "utcDate": "2026-11-20T15:00:00Z",
                "homeTeam": {"name": "Chelsea FC"},
                "awayTeam": {"name": "Everton FC"},
            },
            {
                "id": 4,
                "status": "SCHEDULED",
                "utcDate": "2026-11-24T20:00:00Z",
                "homeTeam": {"name": "Leeds United"},
                "awayTeam": {},
            },
        ]
    }


def test_obtener_proximos_parsea_mapea_y_filtra(monkeypatch):
    historicos = {"Man City", "Arsenal", "Wolves"}
    # dos equipos entran por alias manual y uno sólo con el automático (Arsenal FC)
    fixtures.guardar_alias(
        {"E0": {"Manchester City FC": "Man City", "Wolverhampton Wanderers FC": "Wolves"}}
    )
    monkeypatch.setattr(fixtures, "equipos_historicos", lambda liga, db=None: set(historicos))
    llamadas: list[str] = []

    def falso_pedir(url, token, **kwargs):
        llamadas.append(url)
        return _payload_proximo()

    monkeypatch.setattr(fixtures, "_pedir", falso_pedir)

    hoy = date(2026, 11, 21)
    partidos = fixtures.obtener_proximos(
        "E0", dias=7, token_="secreta", db="no_usado.db", hoy=hoy
    )
    # sólo TIMED/SCHEDULED con los dos equipos informados
    assert [p.id for p in partidos] == ["1", "2"]
    assert llamadas[0].endswith(
        "/competitions/PL/matches?status=SCHEDULED,TIMED"
        "&dateFrom=2026-11-21&dateTo=2026-11-28"
    )
    uno, dos = partidos
    # nombres mapeados al histórico + conservación de los de la API
    assert (uno.local, uno.visitante) == ("Man City", "Arsenal")
    assert uno.local_api == "Manchester City FC"
    # fecha y hora convertidas a la hora local de la máquina
    cuando = datetime.fromisoformat("2026-11-22T15:00:00+00:00").astimezone()
    assert uno.fecha == cuando.date().isoformat()
    assert uno.hora == cuando.strftime("%H:%M")
    assert uno.jornada == 12 and uno.liga == "E0"
    # equipo sin historial: se queda con el nombre de la API y se avisa
    assert dos.local == "Wolves" and dos.visitante == "Somebody United"
    assert dos.sin_historial == ("Somebody United",)


def test_obtener_proximos_ordenado_por_fecha(monkeypatch):
    monkeypatch.setattr(fixtures, "equipos_historicos", lambda liga, db=None: set())
    payload = {
        "matches": [
            {
                "id": i,
                "status": "TIMED",
                "utcDate": f"2026-11-{dia:02d}T15:00:00Z",
                "homeTeam": {"name": f"A{i}"},
                "awayTeam": {"name": f"B{i}"},
            }
            for i, dia in enumerate([24, 22, 23], start=1)
        ]
    }
    monkeypatch.setattr(fixtures, "_pedir", lambda *a, **k: payload)
    partidos = fixtures.obtener_proximos(
        "E0", token_="k", db="x.db", hoy=date(2026, 11, 21)
    )
    assert [p.fecha for p in partidos] == sorted(p.fecha for p in partidos)


def test_obtener_proximos_sin_token_lanza_error(monkeypatch):
    monkeypatch.setattr(fixtures, "_pedir", lambda *a, **k: pytest.fail("no debe pedir"))
    with pytest.raises(fixtures.FixtureError) as exc:
        fixtures.obtener_proximos("E0", db="x.db")
    assert "API key" in str(exc.value)


def test_obtener_proximos_liga_no_disponible():
    with pytest.raises(fixtures.FixtureError) as exc:
        fixtures.obtener_proximos("ZZ9", token_="k", db="x.db")
    assert "ZZ9" in str(exc.value)


def test_equipos_historicos_lee_de_la_bd(tmp_path):
    db = tmp_path / "futbol.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            'CREATE TABLE partidos ("Liga" TEXT, "HomeTeam" TEXT, "AwayTeam" TEXT)'
        )
        conn.executemany(
            'INSERT INTO partidos VALUES (?, ?, ?)',
            [("E0", "Man City", "Arsenal"), ("E0", "Liverpool", "Man City"), ("I1", "Juventus", "Roma")],
        )
    assert fixtures.equipos_historicos("E0", db) == {"Man City", "Arsenal", "Liverpool"}
    assert fixtures.equipos_historicos("SP1", db) == set()


# --------------------------------------------------------------------------------------
# Errores HTTP traducidos
# --------------------------------------------------------------------------------------


class _Respuesta:
    def __init__(self, texto: bytes):
        self._texto = texto

    def read(self) -> bytes:
        return self._texto

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _lanza_urlopen(error):
    def falso(*args, **kwargs):
        raise error

    return falso


@pytest.mark.parametrize(
    "codigo,fragmento",
    [(401, "no válida"), (403, "403"), (429, "Límite"), (404, "no encontrada")],
)
def test_pedir_traduce_errores_http(monkeypatch, codigo, fragmento):
    error = urllib.error.HTTPError("https://x", codigo, "err", None, io.BytesIO(b"{}"))
    monkeypatch.setattr(urllib.request, "urlopen", _lanza_urlopen(error))
    with pytest.raises(fixtures.FixtureError) as exc:
        fixtures._pedir("https://x", "k")
    assert fragmento in str(exc.value)


def test_pedir_sin_conexion(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen", _lanza_urlopen(urllib.error.URLError("offline"))
    )
    with pytest.raises(fixtures.FixtureError) as exc:
        fixtures._pedir("https://x", "k")
    assert "conexión" in str(exc.value)


def test_pedir_respuesta_ilegible(monkeypatch):
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _Respuesta(b"esto no es json")
    )
    with pytest.raises(fixtures.FixtureError):
        fixtures._pedir("https://x", "k")


def test_pedir_envia_token_en_la_cabecera(monkeypatch):
    cabeceras: dict = {}

    class _Req:
        def __init__(self, url, headers=None):
            cabeceras.update(headers or {})

    monkeypatch.setattr(urllib.request, "Request", _Req)
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _Respuesta(b'{"matches": []}')
    )
    assert fixtures._pedir("https://x", "MI_TOKEN") == {"matches": []}
    assert cabeceras["X-Auth-Token"] == "MI_TOKEN"


# --------------------------------------------------------------------------------------
# Tabla `proximos`
# --------------------------------------------------------------------------------------


def _partido(pid: str = "10", liga: str = "E0", fecha: str | None = None, **kw) -> fixtures.PartidoProximo:
    base = dict(
        id=pid,
        liga=liga,
        fecha=fecha or date.today().isoformat(),
        hora="18:00",
        local="Man City",
        visitante="Arsenal",
        local_api="Manchester City FC",
        visitante_api="Arsenal FC",
        jornada=12,
        estado="TIMED",
        sin_historial=(),
    )
    base.update(kw)
    return fixtures.PartidoProximo(**base)


def test_guardar_y_leer_partidos(tmp_path):
    db = tmp_path / "futbol.db"
    hoy = date.today().isoformat()
    ayer = (date.today() - timedelta(days=1)).isoformat()
    assert (
        fixtures.guardar_proximos(
            [_partido(), _partido(pid="2", fecha="2099-01-01"), _partido(pid="3", fecha=ayer)],
            db,
        )
        == 3
    )

    df = fixtures.leer_proximos(db, liga="E0")
    assert list(df["id"]) == ["3", "10", "2"]  # ordenado por fecha
    # desde hoy: se queda fuera el partido de ayer
    assert fixtures.leer_proximos(db, liga="E0", desde=hoy)["id"].tolist() == ["10", "2"]
    assert fixtures.leer_proximos(db, liga="I1").empty

    # re-descarga: manda el id (INSERT OR REPLACE, sin duplicados)
    fixtures.guardar_proximos([_partido(estado="FINISHED")], db)
    df2 = fixtures.leer_proximos(db, liga="E0")
    assert len(df2) == 3
    assert df2[df2["id"] == "10"]["estado"].item() == "FINISHED"


def test_sin_historial_viaja_como_texto(tmp_path):
    db = tmp_path / "futbol.db"
    fixtures.guardar_proximos(
        [_partido(sin_historial=("Nobody FC", "Otro CF"))], db
    )
    valor = fixtures.leer_proximos(db)["sin_historial"].item()
    assert valor == "Nobody FC|Otro CF"


def test_leer_sin_tabla_devuelve_vacio(tmp_path):
    assert fixtures.leer_proximos(tmp_path / "no_existe.db").empty


def test_datos_antiguos_por_liga(tmp_path):
    db = tmp_path / "futbol.db"
    assert fixtures.datos_antiguos(db, "E0") is True  # nunca descargado

    viejo = (datetime.now() - timedelta(hours=25)).isoformat(timespec="seconds")
    fixtures.guardar_proximos([_partido()], db, actualizado=viejo)
    assert fixtures.datos_antiguos(db, "E0") is True
    assert fixtures.datos_antiguos(db, "E0", max_horas=48) is False
    assert fixtures.datos_antiguos(db, "SP1") is True  # otra liga: sin datos

    nuevo = datetime.now().isoformat(timespec="seconds")
    fixtures.guardar_proximos([_partido(liga="SP1")], db, actualizado=nuevo)
    assert fixtures.datos_antiguos(db, "SP1") is False


# --------------------------------------------------------------------------------------
# API key (Ajustes + variable de entorno)
# --------------------------------------------------------------------------------------


def test_token_preferencia_variable_de_entorno(monkeypatch, _aislar):
    datos.guardar_api_key_football("  DE_AJUSTES  ")
    assert datos.cargar_api_key_football() == "DE_AJUSTES"
    assert fixtures.token() == "DE_AJUSTES"
    assert fixtures.origen_token() == "Ajustes"

    monkeypatch.setenv("FOOTBALL_DATA_API_KEY", "DE_ENTORNO")
    assert fixtures.token() == "DE_ENTORNO"
    assert fixtures.origen_token() == "variable de entorno"


def test_sin_token(monkeypatch, _aislar):
    assert fixtures.token() is None
    assert fixtures.origen_token() is None


def test_guardar_ajustes_no_pisa_la_api_key(_aislar):
    datos.guardar_api_key_football("CLAVE123")
    datos.guardar_ajustes(180.0)
    assert datos.cargar_api_key_football() == "CLAVE123"
    assert datos.cargar_vida_media() == pytest.approx(180.0)

    datos.guardar_ajustes(90.0)
    assert datos.cargar_api_key_football() == "CLAVE123"
    assert datos.cargar_vida_media() == pytest.approx(90.0)


def test_cargar_api_key_vacia_o_rota(_aislar):
    assert datos.cargar_api_key_football() is None
    datos.AJUSTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    datos.AJUSTES_PATH.write_text(json.dumps({"api_key_football": "   "}), encoding="utf-8")
    assert datos.cargar_api_key_football() is None


# --------------------------------------------------------------------------------------
# Regresión: mapeo por palabras con los nombres REALES de la API
# (el bug del sufijo «afc» convertía «Chelsea FC» en «chels»)
# --------------------------------------------------------------------------------------


def test_regresion_sufijo_fc_no_se_come_el_nombre():
    historicos = {"Aston Villa", "Chelsea", "Sunderland", "Fulham", "Brentford"}
    casos = {
        "Aston Villa FC": "Aston Villa",
        "Chelsea FC": "Chelsea",
        "Sunderland AFC": "Sunderland",
        "Fulham FC": "Fulham",
        "Brentford FC": "Brentford",
    }
    for api, nuestro in casos.items():
        assert fixtures.mapear_equipo(api, "E0", historicos, {}) == (nuestro, True), api


def test_mapeo_nombres_reales_premier():
    historicos = {
        "Man City", "Man United", "Nott'm Forest", "Bournemouth", "Brighton",
        "Leeds", "Tottenham", "Hull", "Wolves", "Ipswich", "Coventry",
        "West Ham", "Newcastle", "Leicester", "Sheffield United",
    }
    casos = {
        "Manchester City FC": "Man City",
        "Manchester United FC": "Man United",
        "Nottingham Forest FC": "Nott'm Forest",
        "AFC Bournemouth": "Bournemouth",
        "Brighton & Hove Albion FC": "Brighton",
        "Leeds United FC": "Leeds",
        "Tottenham Hotspur FC": "Tottenham",
        "Hull City AFC": "Hull",
        "Wolverhampton Wanderers FC": "Wolves",
        "Ipswich Town FC": "Ipswich",
        "Coventry City FC": "Coventry",
        "West Ham United FC": "West Ham",
        "Newcastle United FC": "Newcastle",
        "Leicester City FC": "Leicester",
        "Sheffield United FC": "Sheffield United",
    }
    for api, nuestro in casos.items():
        assert fixtures.mapear_equipo(api, "E0", historicos, {})[0] == nuestro, api


def test_mapeo_nombres_reales_serie_a():
    historicos = {
        "Inter", "Milan", "Lazio", "Roma", "Napoli", "Bologna", "Como",
        "Sassuolo", "Fiorentina", "Atalanta", "Genoa",
    }
    alias = {"FC Internazionale Milano": "Inter"}
    casos = {
        "FC Internazionale Milano": "Inter",   # ambiguo con «Milan»: lo resuelve el alias
        "AC Milan": "Milan",
        "SS Lazio": "Lazio",
        "AS Roma": "Roma",
        "SSC Napoli": "Napoli",
        "Bologna FC 1909": "Bologna",
        "Como 1907": "Como",
        "US Sassuolo Calcio": "Sassuolo",
        "ACF Fiorentina": "Fiorentina",
        "Atalanta BC": "Atalanta",
        "Genoa CFC": "Genoa",
    }
    for api, nuestro in casos.items():
        assert fixtures.mapear_equipo(api, "I1", historicos, alias)[0] == nuestro, api
    # sin alias, «Inter» sería ambiguo con «Milan»: no se adivina
    assert fixtures.mapear_equipo("FC Internazionale Milano", "I1", historicos, {}) == (
        "FC Internazionale Milano",
        False,
    )


def test_mapeo_nombres_reales_laliga_sin_confundir_vallecano_valladolid():
    historicos = {
        "Alaves", "La Coruna", "Vallecano", "Betis", "Celta", "Sociedad",
        "Santander", "Ath Madrid", "Ath Bilbao", "Valladolid", "Real Madrid",
        "Mallorca",
    }
    casos = {
        "Deportivo Alavés": "Alaves",
        "RC Deportivo La Coruña": "La Coruna",
        "Rayo Vallecano de Madrid": "Vallecano",   # «Valladolid» NO debe empatar
        "Real Betis Balompié": "Betis",
        "RC Celta de Vigo": "Celta",
        "Real Sociedad de Fútbol": "Sociedad",
        "Real Racing Club de Santander": "Santander",
        "Real Valladolid CF": "Valladolid",
        "Real Madrid CF": "Real Madrid",
        "RCD Mallorca": "Mallorca",
    }
    for api, nuestro in casos.items():
        assert fixtures.mapear_equipo(api, "SP1", historicos, {})[0] == nuestro, api
    # los dos casos que sólo resuelve el alias del proyecto
    alias = {"Club Atlético de Madrid": "Ath Madrid", "Athletic Club": "Ath Bilbao"}
    assert fixtures.mapear_equipo("Club Atlético de Madrid", "SP1", historicos, alias) == (
        "Ath Madrid", True,
    )
    assert fixtures.mapear_equipo("Athletic Club", "SP1", historicos, alias) == (
        "Ath Bilbao", True,
    )


def test_dos_candidatos_es_ambiguo_y_no_se_adivina():
    historicos = {"Santander", "Racing"}
    nombre, ok = fixtures.mapear_equipo(
        "Real Racing Club de Santander", "SP1", historicos, {}
    )
    assert ok is False and nombre == "Real Racing Club de Santander"


def test_fichero_de_alias_del_proyecto():
    """Los alias reales del proyecto cubren los casos que no salen solos."""
    ruta = datos.PROJECT_ROOT / "db" / "mapeos_equipos.json"
    alias = json.loads(ruta.read_text(encoding="utf-8"))
    assert alias["E0"]["Manchester City FC"] == "Man City"
    assert alias["SP1"]["Club Atlético de Madrid"] == "Ath Madrid"
    assert alias["SP1"]["Athletic Club"] == "Ath Bilbao"
    assert alias["I1"]["FC Internazionale Milano"] == "Inter"


def test_remapear_arregla_filas_guardadas(tmp_path):
    db = tmp_path / "futbol.db"
    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            'CREATE TABLE partidos ("Liga" TEXT, "HomeTeam" TEXT, "AwayTeam" TEXT)'
        )
        conn.execute('INSERT INTO partidos VALUES ("E0", "Man City", "Arsenal")')
    # fila guardada con el mapeo viejo (todo «sin historial»)
    fixtures.guardar_proximos(
        [
            _partido(
                local="Manchester City FC", visitante="Arsenal FC",
                sin_historial="Manchester City FC|Arsenal FC",
            )
        ],
        db,
    )
    df = fixtures.remapear(fixtures.leer_proximos(db), db)
    assert df["local"].item() == "Man City"
    assert df["visitante"].item() == "Arsenal"
    assert df["sin_historial"].item() == ""


def test_sugerir_equipo_y_vincular(_aislar):
    historicos = {"Ath Madrid", "Ath Bilbao", "Real Madrid", "Barcelona"}
    assert fixtures.sugerir_equipo("Club Atlético de Madrid", "SP1", historicos) == "Ath Madrid"
    assert fixtures.sugerir_equipo("Athletic Club", "SP1", historicos) == "Ath Bilbao"
    assert fixtures.sugerir_equipo("ZZZ Sin Equipo Qqq", "SP1", historicos) is None

    fixtures.vincular_equipo("SP1", "Club Atlético de Madrid", "Ath Madrid")
    assert fixtures.cargar_alias()["SP1"]["Club Atlético de Madrid"] == "Ath Madrid"
    # ya con alias, el mapeo deja de ser «sin historial»
    assert fixtures.mapear_equipo(
        "Club Atlético de Madrid", "SP1", historicos
    ) == ("Ath Madrid", True)
