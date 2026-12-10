"""Fase 6 — tests de la lógica de la interfaz (tabla de valor y utilidades)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import ui


ESTADO_BASE = {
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
}

PARTIDO = {
    "Liga": "E0",
    "Temporada": "2024/25",
    "Date": "2024-11-01",
    "HomeTeam": "Alpha FC",
    "AwayTeam": "Beta United",
    "B365H": 1.80,
    "B365D": 3.60,
    "B365A": 4.60,
    "AvgH": 1.83,
    "AvgD": 3.70,
    "AvgA": 4.75,
    "PSH": 1.85,
    "PSD": 3.75,
    "PSA": 4.80,
    "B365Over25": 1.90,
    "B365Under25": 1.95,
    "AvgOver25": 1.92,
    "AvgUnder25": 1.98,
    "AHh": -0.5,
    "B365AHH": 1.95,
    "B365AHA": 1.91,
    "AvgAHH": 1.97,
    "AvgAHA": 1.93,
}


@pytest.fixture(scope="module")
def conjunto(df_sintetico):
    from app import data
    from app.models import ConjuntoModelos

    df = data.limpiar(df_sintetico, liga="E0", hoja="E0")
    return ConjuntoModelos.ajustar(df, xi=0.0018, liga="E0")


@pytest.fixture()
def ajustes() -> ui.Ajustes:
    return ui.Ajustes(estado=dict(ESTADO_BASE))


def test_ajustes_con_estado_dict(ajustes):
    assert ajustes.xi == 0.0018
    assert ajustes.lineas_ou == (0.5, 1.5, 2.5, 3.5, 4.5)
    assert ajustes.umbral_ev == 0.03


def test_construir_tabla_columnas_y_origenes(conjunto, ajustes):
    filas = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    assert filas
    requeridas = {
        "Mercado", "Selección", "Prob. modelo", "Cuota justa", "Cuota casa",
        "Prob. sin margen", "EV %", "Veredicto", "es_valor",
    }
    for f in filas:
        assert requeridas <= set(f), f
        assert 0 <= f["Prob. modelo"] <= 1
        assert f["Cuota justa"] == pytest.approx(1 / f["Prob. modelo"]) or f["push"] > 0

    # los mercados con cuota en el dataset la traen
    uno = next(f for f in filas if f["clave"] == "1x2_1")
    assert uno["Cuota casa"] == pytest.approx(1.83)  # fuente Avg
    assert uno["origen"] == "dataset"
    assert uno["Veredicto"] in {"VALOR", "sin valor"}
    # sin cuota en el dataset (BTTS) → sin valor y sin veredicto
    btts = next(f for f in filas if f["clave"] == "btts_si")
    assert not np.isfinite(btts["Cuota casa"])
    assert btts["Veredicto"] == "—"
    assert not btts["es_valor"]


def test_cuota_manual_genera_valor(conjunto, ajustes):
    base = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    local = next(f for f in base if f["clave"] == "1x2_1")
    assert local["Cuota casa"] == pytest.approx(1.83)

    filas = ui.construir_tabla(
        conjunto,
        PARTIDO,
        "Alpha FC",
        "Beta United",
        ajustes=ajustes,
        cuotas_manual={"1x2_1": 3.0},  # cuota artificialmente alta
    )
    manual = next(f for f in filas if f["clave"] == "1x2_1")
    assert manual["Cuota casa"] == pytest.approx(3.0)
    assert manual["origen"] == "manual"
    # EV manual > EV con la cuota del dataset
    ev_base = next(f for f in base if f["clave"] == "1x2_1")["EV %"]
    assert manual["EV %"] > ev_base
    if manual["Prob. modelo"] * 3.0 - 1 > 0.03:
        assert manual["es_valor"]
        assert manual["Veredicto"] == "VALOR"


def test_ev_y_veredicto_coherentes(conjunto, ajustes):
    filas = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    for f in filas:
        if np.isfinite(f["Cuota casa"]) and f["Cuota casa"] > 0:
            assert f["EV %"] == pytest.approx((f["Prob. modelo"] * f["Cuota casa"] - 1) * 100)
            assert f["es_valor"] == (f["EV %"] > 3.0)
            assert (f["Veredicto"] == "VALOR") == f["es_valor"]


def test_html_tabla_resalta_filas_con_valor(conjunto, ajustes):
    filas = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    # forzar una fila con valor para comprobar el resaltado
    filas[0]["es_valor"] = True
    filas[0]["EV %"] = 12.5
    tabla = ui.html_tabla(filas, ajustes.umbral_ev)
    assert "fv-valor" in tabla
    assert "VALOR" in tabla
    assert tabla.count('<tr class="') == len(filas)  # una fila por selección
    assert "Prob. modelo" in tabla and "Cuota justa" in tabla
    assert "Veredicto" in tabla
    # las cuotas del Excel ya no se muestran: la columna «Prob. sin margen» se retira
    assert "Prob. sin margen" not in tabla


def test_mejor_apuesta_es_la_mas_probable(conjunto, ajustes):
    """La recomendación es por PROBABILIDAD, nunca por EV."""
    filas = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    esperada = max(filas, key=lambda f: f["Prob. modelo"])
    # con todo sin valor, sigue recomendando la más probable
    for f in filas:
        f["EV %"] = -1.0
    mejor = ui.mejor_apuesta(filas)
    assert mejor is not None
    assert mejor["Prob. modelo"] == pytest.approx(esperada["Prob. modelo"])
    # aunque otra selección tenga EV enorme, la recomendación no cambia
    otro = next(f for f in filas if f is not esperada)
    otro["EV %"] = 99.0
    assert ui.mejor_apuesta(filas)["Prob. modelo"] == pytest.approx(esperada["Prob. modelo"])
    assert ui.mejor_apuesta([]) is None


def test_top_probables_descarta_el_resto(conjunto, ajustes):
    """Sólo se quedan las N selecciones de mayor probabilidad."""
    filas = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    assert len(filas) > 3
    top = ui.top_probables(filas, 3)
    assert len(top) == 3
    probs = [f["Prob. modelo"] for f in top]
    assert probs == sorted(probs, reverse=True)  # ordenado de mayor a menor
    assert top[0]["Prob. modelo"] == pytest.approx(max(f["Prob. modelo"] for f in filas))
    assert ui.top_probables(filas, 0) == []
    assert len(ui.top_probables(filas, 10_000)) == len(filas)


def test_construir_tabla_solo_cuotas_manuales(conjunto, ajustes):
    """Sin cuotas del Excel: sólo la que escribe el usuario (usar_cuotas_dataset=False)."""
    filas = ui.construir_tabla(
        conjunto,
        PARTIDO,
        "Alpha FC",
        "Beta United",
        ajustes=ajustes,
        usar_cuotas_dataset=False,
    )
    uno = next(f for f in filas if f["clave"] == "1x2_1")
    assert not np.isfinite(uno["Cuota casa"])  # nada prellenado del Excel
    assert uno["Veredicto"] == "—"
    assert not uno["es_valor"]
    # la cuota justa sigue saliendo del modelo
    assert uno["Cuota justa"] == pytest.approx(1 / uno["Prob. modelo"])

    con_manual = ui.construir_tabla(
        conjunto,
        PARTIDO,
        "Alpha FC",
        "Beta United",
        ajustes=ajustes,
        usar_cuotas_dataset=False,
        cuotas_manual={"1x2_1": 3.0},
    )
    manual = next(f for f in con_manual if f["clave"] == "1x2_1")
    assert manual["Cuota casa"] == pytest.approx(3.0)
    assert manual["origen"] == "manual"
    assert manual["EV %"] == pytest.approx((manual["Prob. modelo"] * 3.0 - 1) * 100)
    assert manual["Veredicto"] in {"VALOR", "sin valor"}


def test_pronosticos_mercados(conjunto, ajustes):
    """Un pronóstico por mercado (probabilidad + cuota justa) y el top ordenado."""
    filas = ui.construir_tabla(
        conjunto,
        PARTIDO,
        "Alpha FC",
        "Beta United",
        ajustes=ajustes,
        lineas_conteo=ui.lineas_conteo_configuradas(ajustes),
        usar_cuotas_dataset=False,
    )
    pronosticos, top = ui.pronosticos_mercados(
        filas, local="Alpha FC", visitante="Beta United", n_top=3
    )

    # los 19 mercados pedidos, en su orden, uno por mercado
    assert [p["Mercado"] for p in pronosticos] == [
        "Ganador", "Empate", "Resultado exacto", "Goles", "Ambos marcan",
        "Corners", "Corners local", "Corners visitante",
        "Tarjetas", "Faltas", "Faltas local", "Faltas visitante",
        "Remates", "Remates local", "Remates visitante",
        "Tiros a puerta", "Tiros a puerta local", "Tiros a puerta visitante",
        "Hándicap",
    ]
    for p in pronosticos:
        assert 0.0 < p["Prob. modelo"] < 1.0
        assert np.isfinite(p["Cuota justa"]) and p["Cuota justa"] >= 1.0
        assert not np.isfinite(p["Cuota casa"])  # el pronóstico no usa cuotas de casa

    # ganador: el equipo más probable, nunca el empate
    assert pronosticos[0]["clave"] in ("1x2_1", "1x2_2")
    assert pronosticos[0]["Selección"] in ("Gana Alpha FC", "Gana Beta United")
    # empate: la selección X
    assert pronosticos[1]["clave"] == "1x2_X"
    # resultado exacto: marcador con forma «x-y»
    assert pronosticos[2]["clave"].startswith("score_")
    assert pronosticos[2]["Selección"].replace("-", "").isdigit()
    # Over/Under de la línea central configurada (2.5, 9.5, 3.5, 24.5)
    assert pronosticos[3]["Selección"].startswith(("Over", "Under"))
    assert "2.5" in pronosticos[3]["Selección"]  # goles
    assert pronosticos[4]["Mercado"] == "Ambos marcan"
    assert pronosticos[4]["clave"] in ("btts_si", "btts_no")
    assert pronosticos[4]["Selección"] in ("Sí", "No")
    assert "9.5" in pronosticos[5]["Selección"]  # corners
    assert "3.5" in pronosticos[8]["Selección"]  # tarjetas amarillas
    assert "24.5" in pronosticos[9]["Selección"]  # faltas

    # corners y faltas por equipo: claves _h / _a y etiquetas con «local»/«visita»
    for i in (6, 10):
        assert pronosticos[i]["clave"].endswith(("_h_over", "_h_under"))
        assert "local" in pronosticos[i]["Selección"].lower()
    for i in (7, 11):
        assert pronosticos[i]["clave"].endswith(("_a_over", "_a_under"))
        assert "visita" in pronosticos[i]["Selección"].lower()

    # remates / tiros a puerta: total con línea central configurada
    assert "26.5" in pronosticos[12]["Selección"]  # remates total (25.5, 26.5)
    assert "9.5" in pronosticos[15]["Selección"]  # tiros a puerta total (8.5, 9.5)
    # local y visitante siempre presentes, con claves por equipo (_h / _a)
    assert pronosticos[13]["clave"].endswith(("_h_over", "_h_under"))  # remates local
    assert pronosticos[14]["clave"].endswith(("_a_over", "_a_under"))  # remates visitante
    assert pronosticos[16]["clave"].endswith(("_h_over", "_h_under"))  # t. puerta local
    assert pronosticos[17]["clave"].endswith(("_a_over", "_a_under"))  # t. puerta visitante

    # top3: de mejor a peor por probabilidad
    assert len(top) == 3
    probs = [p["Prob. modelo"] for p in top]
    assert probs == sorted(probs, reverse=True)
    assert top[0]["Prob. modelo"] == pytest.approx(
        max(p["Prob. modelo"] for p in pronosticos)
    )
    assert (
        ui.pronosticos_mercados(
            filas, local="Alpha FC", visitante="Beta United", n_top=0
        )[1]
        == []
    )


def test_tabla_resultados_columnas(conjunto, ajustes):
    filas = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    df = ui.tabla_resultados(filas)
    assert list(df.columns) == [
        "Mercado", "Selección", "Prob. modelo", "Cuota justa", "Cuota casa",
        "EV %", "Veredicto",
    ]
    assert len(df) == len(filas)
    assert ui.tabla_resultados([]).empty


def test_lineas_desde_texto():
    assert ui.lineas_desde_texto("7.5, 8.5 ; 9.5") == (7.5, 8.5, 9.5)
    assert ui.lineas_desde_texto("") == ()
    assert ui.lineas_desde_texto("abc, 2.5") == (2.5,)


def test_prefijo_y_filtrado_de_cuotas_manuales():
    pref = ui.prefijo_cuotas("E0", "Alpha FC", "Beta United")
    tabla = {
        pref + "1x2_1": 3.0,
        "E0|Gamma City|Delta Rovers|1x2_1": 9.9,
    }
    assert ui.filtrar_cuotas_manuales(tabla, pref) == {"1x2_1": 3.0}


def test_lineas_conteo_configuradas(ajustes):
    lineas = ui.lineas_conteo_configuradas(ajustes)
    assert lineas["corners"] == (9.5,)
    assert lineas["tarjetas_amarillas"] == (2.5, 3.5)


def test_css_tema_oscuro():
    """El CSS debe usar la paleta pedida (fondo, texto, verde y rojo)."""
    import inspect

    fuente = inspect.getsource(ui.inyectar_css)
    assert "monospace" in fuente
    # la paleta se declara en las constantes del módulo y se usa en el CSS
    assert (ui.FONDO, ui.TEXTO, ui.VERDE, ui.ROJO) == ("#0d1117", "#c9d1d9", "#3fb950", "#f85149")
    for const in (ui.FONDO, ui.TEXTO, ui.VERDE, ui.ROJO, ui.BORDE):
        assert const in inspect.getsource(ui), const


def _por_clave(filas: list[dict]) -> dict[str, dict]:
    return {str(f["clave"]): f for f in filas}


# ------------------------------------------------- ajustes: vida media (#1)
def test_ajustes_vida_media_y_xi():
    """La UI guarda la vida media (días) y ξ = ln2/vida se deriva de ella."""
    a = ui.Ajustes(estado=dict(ESTADO_BASE, vida_media_dias=180.0))
    assert a.vida_media == 180.0
    assert a.xi == pytest.approx(np.log(2.0) / 180.0)
    # sólo "xi" (estado antiguo/tests) → se conserva y la vida se deriva
    b = ui.Ajustes(estado=dict(ESTADO_BASE))
    assert b.xi == 0.0018
    assert b.vida_media == pytest.approx(np.log(2.0) / 0.0018)
    # vida 0 → sin decaimiento
    c = ui.Ajustes(estado=dict(ESTADO_BASE, vida_media_dias=0.0))
    assert c.xi == 0.0


def test_ajustes_medias_de_liga():
    """Suavizado de fuerzas (k) y partidos mínimos por temporada editables."""
    # estado antiguo / tests sin esas claves → defaults de la especificación
    base = ui.Ajustes(estado=dict(ESTADO_BASE))
    assert base.k_suavizado == pytest.approx(5.0)
    assert base.n_min_temporada == 50
    # valores editados desde la pantalla Ajustes
    a = ui.Ajustes(estado=dict(ESTADO_BASE, k_suavizado=12.0, n_min_temporada=80.0))
    assert a.k_suavizado == pytest.approx(12.0)
    assert a.n_min_temporada == 80


def test_ajustes_defaults_nuevos(ajustes):
    """Blend OFF por defecto, contexto ON y Kelly clásico (pesos tarjetas>corners)."""
    assert ajustes.blend_activo is False
    assert ajustes.blend_peso_modelo == pytest.approx(0.7)
    assert ajustes.contexto_activo is True
    assert ajustes.modo_kelly == "clasico"
    p = ajustes.contexto_pesos
    assert p["tarjetas"]["intensidad"] > p["faltas"]["intensidad"] > p["corners"]["intensidad"]
    assert "goles" not in p


# ---------------------------------------------------------------- blend (#6)
def test_construir_tabla_blend_solo_valor(conjunto, ajustes):
    """El blend cambia la prob. de valor; la prob. modelo (recomendación) no."""
    a_blend = ui.Ajustes(estado=dict(ESTADO_BASE, blend_activo=True, blend_peso_modelo=0.5))
    con = _por_clave(
        ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=a_blend)
    )
    sin = _por_clave(
        ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    )

    f1 = con["1x2_1"]
    # prob. modelo intacta → el ranking y la recomendación no cambian
    assert f1["Prob. modelo"] == pytest.approx(sin["1x2_1"]["Prob. modelo"])
    # mezcla = 0.5·modelo + 0.5·mercado sin margen (fuente Avg del PARTIDO)
    cuotas = (PARTIDO["AvgH"], PARTIDO["AvgD"], PARTIDO["AvgA"])
    impl = np.array([1.0 / c for c in cuotas])
    mercado_local = float(impl[0] / impl.sum())
    esperado = 0.5 * f1["Prob. modelo"] + 0.5 * mercado_local
    assert f1["Prob. mixta"] == pytest.approx(esperado)
    # la cuota justa sale de la mezcla
    assert f1["Cuota justa"] == pytest.approx((1.0 - f1["push"]) / f1["Prob. mixta"])
    # sólo los grupos con cuotas del Excel (1X2, O/U 2.5, Hándicap) se mezclan
    assert con["ou_2.5_over"]["Prob. mixta"] is not None
    assert con["ah_local"]["Prob. mixta"] is not None
    assert con["corners_9.5_over"]["Prob. mixta"] is None
    # sin blend → nada mezclado (comportamiento clásico)
    assert all(f["Prob. mixta"] is None for f in sin.values())


def test_blend_cambia_ev_y_no_el_orden(conjunto, ajustes):
    a_blend = ui.Ajustes(estado=dict(ESTADO_BASE, blend_activo=True, blend_peso_modelo=0.5))
    manuales = {"1x2_1": 3.0}
    con = _por_clave(
        ui.construir_tabla(
            conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=a_blend, cuotas_manual=manuales
        )
    )
    sin = _por_clave(
        ui.construir_tabla(
            conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes, cuotas_manual=manuales
        )
    )
    fc, fs = con["1x2_1"], sin["1x2_1"]
    assert fc["EV %"] == pytest.approx((fc["Prob. mixta"] * 3.0 - 1) * 100)
    assert fs["EV %"] == pytest.approx((fs["Prob. modelo"] * 3.0 - 1) * 100)
    assert fc["EV %"] != pytest.approx(fs["EV %"])
    # el top sigue ordenado por la prob. pura del modelo: mismo orden
    top_con = ui.top_probables(list(con.values()), 3)
    top_sin = ui.top_probables(list(sin.values()), 3)
    assert [f["clave"] for f in top_con] == [f["clave"] for f in top_sin]


def test_html_muestra_prob_mixta_solo_si_activa(conjunto, ajustes):
    a_blend = ui.Ajustes(estado=dict(ESTADO_BASE, blend_activo=True, blend_peso_modelo=0.5))
    con = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=a_blend)
    sin = ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    assert "Prob. mixta" in ui.html_tabla(con, 0.03)
    assert "Prob. mixta" not in ui.html_tabla(sin, 0.03)
    assert "Prob. mixta" in ui.html_pronostico(con)
    assert "Prob. mixta" not in ui.html_pronostico(sin)


def test_etiqueta_apuesta_muestra_el_nombre_del_equipo():
    """«local/visita» no sirve para apostar: se sustituye por el equipo real."""
    local, visitante = "Alpha FC", "Beta United"
    casos = [
        ({"Selección": "AH -0.5 Local"}, "AH -0.5 Alpha FC"),
        ({"Selección": "AH -0.5 Visitante"}, "AH -0.5 Beta United"),
        ({"Selección": "Remates Over 26.5 local"}, "Remates Over 26.5 Alpha FC"),
        ({"Selección": "Corners Over 9.5 visita"}, "Corners Over 9.5 Beta United"),
        ({"Selección": "Gana Alpha FC"}, "Gana Alpha FC"),
        ({"Selección": "Over 2.5 goles"}, "Over 2.5 goles"),
        ({"Selección": "Empate (X)"}, "Empate (X)"),
    ]
    for fila, esperado in casos:
        assert ui.etiqueta_apuesta(fila, local, visitante) == esperado
    # sin nombres (llamada directa a las tablas) no cambia nada
    assert ui.etiqueta_apuesta({"Selección": "AH -0.5 Local"}) == "AH -0.5 Local"


def test_tablas_muestran_nombres_de_equipo():
    fila = {"Mercado": "Hándicap", "Selección": "AH -0.5 Local",
            "Prob. modelo": 0.6, "Cuota justa": 1.67}
    tabla = ui.html_tabla(
        [dict(fila, **{"Cuota casa": float("nan"), "EV %": 0.0,
                       "Veredicto": "sin valor", "es_valor": False})],
        0.03, local="Alpha FC", visitante="Beta United",
    )
    pronostico = ui.html_pronostico([fila], local="Alpha FC", visitante="Beta United")
    for html in (tabla, pronostico):
        assert "AH -0.5 Alpha FC" in html
        assert "AH -0.5 Local" not in html


# ------------------------------------------------------------- contexto (#3)
def test_construir_tabla_contexto(conjunto, ajustes, monkeypatch):
    """contexto_activo pasa factores a los conteos; desactivado, no."""
    ctx = conjunto.contexto
    assert ctx is not None
    llamadas: list[tuple] = []

    def espia(self, local, visitante, pesos=None):
        llamadas.append((local, visitante))
        return {"corners": 1.4}

    monkeypatch.setattr(type(ctx), "factores", espia)
    con = _por_clave(
        ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    )
    assert llamadas, "no se pidieron los factores de contexto"

    llamadas.clear()
    off = ui.Ajustes(estado=dict(ESTADO_BASE, contexto_activo=False))
    sin = _por_clave(
        ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=off)
    )
    assert not llamadas, "con contexto desactivado no deben pedirse factores"
    # el factor 1.4 cambia los corners; los goles no reciben contexto
    assert con["corners_9.5_over"]["Prob. modelo"] != pytest.approx(
        sin["corners_9.5_over"]["Prob. modelo"]
    )
    assert con["ou_2.5_over"]["Prob. modelo"] == pytest.approx(
        sin["ou_2.5_over"]["Prob. modelo"]
    )


# ------------------------------------------------ fecha del partido (sin fugas)
def test_construir_tabla_pide_contexto_en_la_fecha(conjunto, ajustes, monkeypatch):
    """La UI pide el contexto recortado en la fecha del partido elegido."""
    llamadas: list = []
    original = type(conjunto).contexto_en

    def espia(self, fecha=None):
        llamadas.append(fecha)
        return original(self, fecha)

    monkeypatch.setattr(type(conjunto), "contexto_en", espia)
    ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=ajustes)
    assert llamadas == [pd.Timestamp("2024-11-01")]
    # con contexto desactivado no se pide nada
    llamadas.clear()
    off = ui.Ajustes(estado=dict(ESTADO_BASE, contexto_activo=False))
    ui.construir_tabla(conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=off)
    assert llamadas == []


# --------------------------------------------------------- kelly robusto (#7)
def test_construir_tabla_kelly_robusto(conjunto):
    base = ui.Ajustes(estado=dict(ESTADO_BASE))
    rob = ui.Ajustes(estado=dict(ESTADO_BASE, modo_kelly="robusto"))
    manuales = {"1x2_1": 3.0}
    f_c = _por_clave(
        ui.construir_tabla(
            conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=base, cuotas_manual=manuales
        )
    )["1x2_1"]
    f_r = _por_clave(
        ui.construir_tabla(
            conjunto, PARTIDO, "Alpha FC", "Beta United", ajustes=rob, cuotas_manual=manuales
        )
    )["1x2_1"]
    # el stake robusto baja (muestra finita), pero EV y veredicto intactos
    assert 0.0 < f_r["Kelly %"] < f_c["Kelly %"]
    assert f_r["EV %"] == pytest.approx(f_c["EV %"])
    assert f_r["Veredicto"] == f_c["Veredicto"]
