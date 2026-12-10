"""Integración de The Odds API: ligas disponibles, mejores cuotas y créditos.

Todas las pruebas son offline: ``_peticion`` se sustituye por respuestas falsas
y la caché apunta a un directorio temporal, así que ningún test gasta créditos.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from urllib.error import HTTPError

import pytest

from app import data as datos
from app import odds_api as odds

DEPORTES = [
    {"key": "soccer_epl", "title": "EPL", "active": True},
    {"key": "soccer_spl", "title": "Scottish Premiership", "active": True},
    {"key": "soccer_france_ligue_one", "title": "Ligue 1", "active": True},
]

PARTIDO = [
    {
        "id": "evt-1",
        "home_team": "Nottingham Forest",
        "away_team": "Chelsea",
        "commence_time": "2026-11-27T20:00:00Z",
        "bookmakers": [
            {
                "title": "Pinnacle",
                "markets": [
                    {"key": "h2h", "outcomes": [
                        {"name": "Nottingham Forest", "price": 2.10},
                        {"name": "Draw", "price": 3.40},
                        {"name": "Chelsea", "price": 3.20},
                    ]},
                    {"key": "spreads", "outcomes": [
                        {"name": "Nottingham Forest", "price": 2.00, "point": -0.5},
                        {"name": "Chelsea", "price": 1.80, "point": 0.5},
                    ]},
                    {"key": "totals", "outcomes": [
                        {"name": "Over", "price": 1.90, "point": 2.5},
                        {"name": "Under", "price": 1.95, "point": 2.5},
                    ]},
                ],
            },
            {
                "title": "Marathon Bet",
                "markets": [
                    {"key": "h2h", "outcomes": [
                        {"name": "Nottingham Forest", "price": 2.25},
                        {"name": "Draw", "price": 3.30},
                        {"name": "Chelsea", "price": 3.10},
                    ]},
                    {"key": "totals", "outcomes": [
                        {"name": "Over", "price": 2.05, "point": 2.5},
                        {"name": "Under", "price": 1.85, "point": 2.5},
                        {"name": "Over", "price": 3.10, "point": 3.5},
                        {"name": "Under", "price": 1.30, "point": 3.5},
                    ]},
                ],
            },
        ],
    }
]


@pytest.fixture()
def ruta_cache(tmp_path: Path, monkeypatch):
    ruta = tmp_path / "odds_cache.json"
    monkeypatch.setattr(odds, "CACHE_PATH", ruta)
    return ruta


def test_clave_env_tiene_prioridad(tmp_path, monkeypatch):
    ajustes = tmp_path / "ajustes.json"
    ajustes.write_text(json.dumps({"api_key_theodds": "CLAVE_CONFIG"}), encoding="utf-8")
    monkeypatch.setattr(datos, "AJUSTES_PATH", ajustes)
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    assert odds.clave() == "CLAVE_CONFIG"
    assert odds.origen_clave() == "Ajustes"
    monkeypatch.setenv("THE_ODDS_API_KEY", "CLAVE_ENV")
    assert odds.clave() == "CLAVE_ENV"
    assert odds.origen_clave() == "variable de entorno"


def test_coste_por_mercados_y_regiones():
    assert odds.coste() == 6
    assert odds.coste(odds.MERCADOS_EXTRA, "uk") == 4
    assert odds.coste(("h2h",)) == 2


def test_ligas_disponibles_descarta_las_que_no_ofrece_el_api(ruta_cache, monkeypatch):
    llamadas = []

    def falso(ruta, params):
        llamadas.append(ruta)
        return DEPORTES, {}

    monkeypatch.setattr(odds, "_peticion", falso)
    disponibles = odds.ligas_disponibles()
    assert disponibles["E0"] == "soccer_epl"
    assert disponibles["SC0"] == "soccer_spl"
    assert "F2" not in disponibles and "SC1" not in disponibles
    assert llamadas == ["/sports"]


def test_mejores_cuotas_y_resumen():
    mejores = odds.mejores_cuotas(
        PARTIDO[0]["bookmakers"],
        local="Nottingham Forest",
        visitante="Chelsea",
        mercados=odds.MERCADOS_PRINCIPALES,
    )
    local = next(f for f in mejores if f["seleccion"] == "Gana local")
    assert local["cuota"] == 2.25 and local["casa"] == "Marathon Bet"
    assert local["n_casas"] == 2

    resumen = odds.resumen_evento(mejores)
    assert resumen["1"]["cuota"] == 2.25
    assert resumen["X"]["cuota"] == 3.40
    assert resumen["2"]["cuota"] == 3.20
    assert resumen["linea_goles"] == 2.5
    assert resumen["over"]["cuota"] == 2.05
    assert resumen["under"]["cuota"] == 1.95
    assert resumen["linea_ah"] == -0.5
    assert resumen["ah_local"]["cuota"] == 2.00
    assert resumen["ah_visita"]["cuota"] == 1.80
    assert resumen["ah_visita"]["linea"] == -0.5  # signo unificado al local


def test_obtener_cuotas_guarda_cache_y_no_gasta_creditos_al_repetir(ruta_cache, monkeypatch):
    peticiones = []

    def falso(ruta, params):
        peticiones.append(ruta)
        headers = {"x-requests-remaining": "488", "x-requests-used": "12"}
        if ruta == "/sports":
            return DEPORTES, headers
        return PARTIDO, headers

    monkeypatch.setattr(odds, "_peticion", falso)
    monkeypatch.setenv("THE_ODDS_API_KEY", "TEST_KEY")

    resultado = odds.obtener_cuotas(["E0", "F2"], ruta_cache=ruta_cache)
    assert resultado["descartadas"] == ["F2"]
    assert resultado["ligas"] == {"E0": "soccer_epl"}
    assert resultado["consultadas"] == ["E0"]
    assert len(resultado["eventos"]) == 1
    assert resultado["eventos"][0]["local"] == "Nottingham Forest"
    assert resultado["creditos"]["restantes"] == 488
    assert peticiones == ["/sports", "/sports/soccer_epl/odds"]

    antes = list(peticiones)
    repetido = odds.obtener_cuotas(["E0"], ruta_cache=ruta_cache)
    assert peticiones == antes  # 0 llamadas: ni /sports ni /odds
    assert len(repetido["eventos"]) == 1
    assert repetido["consultadas"] == []


def test_solo_cache_nunca_toca_el_api(ruta_cache, monkeypatch):
    odds._escribir_cache(
        {"deportes": {"actualizado": time.time(), "sports": DEPORTES}}, ruta_cache
    )

    def prohibido(ruta, params):
        raise AssertionError("solo_cache no debe llamar al API")

    monkeypatch.setattr(odds, "_peticion", prohibido)
    monkeypatch.setenv("THE_ODDS_API_KEY", "TEST_KEY")
    resultado = odds.obtener_cuotas(["E0"], solo_cache=True, ruta_cache=ruta_cache)
    assert resultado["eventos"] == []
    assert resultado["consultadas"] == []


def test_obtener_extra_parsea_corners(ruta_cache, monkeypatch):
    respuesta = {
        "home_team": "Nottingham Forest",
        "away_team": "Chelsea",
        "bookmakers": [
            {"title": "LeoVegas", "markets": [
                {"key": "alternate_totals_corners", "outcomes": [
                    {"name": "Over", "price": 1.95, "point": 10.5},
                    {"name": "Under", "price": 1.80, "point": 10.5},
                ]},
                {"key": "btts", "outcomes": [
                    {"name": "Yes", "price": 1.57},
                    {"name": "No", "price": 2.25},
                ]},
            ]}
        ],
    }
    monkeypatch.setattr(
        odds, "_peticion", lambda ruta, params: (respuesta, {"x-requests-last": "3"})
    )
    monkeypatch.setenv("THE_ODDS_API_KEY", "TEST_KEY")
    extra = odds.obtener_extra("evt-1", "soccer_epl", ruta_cache=ruta_cache)
    corners = [f for f in extra["mejores"] if f["mercado"] == "Córners"]
    assert len(corners) == 2
    assert corners[0]["seleccion"] == "Córners Over"
    assert corners[0]["linea"] == 10.5 and corners[0]["cuota"] == 1.95
    assert any(f["mercado"] == "BTTS" and f["seleccion"] == "Sí" for f in extra["mejores"])
    assert extra["coste"] == 4

    # repintar sin botón: lee caché, 0 créditos
    monkeypatch.setattr(
        odds, "_peticion", lambda ruta, params: (_ for _ in ()).throw(
            AssertionError("no debe consultar")
        )
    )
    guardado = odds.obtener_extra("evt-1", "soccer_epl", solo_cache=True, ruta_cache=ruta_cache)
    assert len(guardado["mejores"]) == 4
    assert guardado["coste"] == 0


def test_error_401_se_traduce(monkeypatch):
    monkeypatch.setenv("THE_ODDS_API_KEY", "MALA")
    cuerpo = io.BytesIO(json.dumps({"message": "Invalid API key"}).encode("utf-8"))
    error = HTTPError("url", 401, "Unauthorized", {}, cuerpo)

    def lanzar(request, timeout):
        raise error

    monkeypatch.setattr(odds, "urlopen", lanzar)
    with pytest.raises(odds.OddsError, match="no es válida"):
        odds._peticion("/sports", {})
