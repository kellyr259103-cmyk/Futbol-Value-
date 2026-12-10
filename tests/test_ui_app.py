"""Fase 6 — prueba de humo: la app Streamlit arranca y no revienta.

Usa ``streamlit.testing.v1.AppTest`` para ejecutar cada pantalla tal cual la
vería el usuario (con una BD sintética temporal).
"""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit.testing.v1", reason="AppTest no disponible")

from app import data  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
UI = RAIZ / "app" / "ui.py"
PAGINAS = ["📊 Datos", "🎯 Predicción", "📈 Backtest", "⚙️ Ajustes"]


@pytest.fixture()
def app_test(tmp_path, monkeypatch, excel_sintetico):
    """AppTest con una BD sintética temporal en lugar de la del proyecto."""
    db = tmp_path / "futbol.db"
    data.importar(excel_sintetico, db)
    monkeypatch.setattr(data, "DB_PATH", db)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path / "data")
    # sin API key ni ajustes reales: las pantallas nunca deben tocar la red
    monkeypatch.setattr(data, "AJUSTES_PATH", tmp_path / "ajustes.json")
    monkeypatch.delenv("FOOTBALL_DATA_API_KEY", raising=False)
    (tmp_path / "data").mkdir(exist_ok=True)
    at = streamlit.AppTest.from_file(str(UI), default_timeout=60)
    at.run()
    return at


def _navegar(at, pagina: str):
    at.sidebar.radio[0].set_value(pagina)
    at.run()
    return at


def test_pantalla_datos_arranca(app_test):
    assert not app_test.exception, app_test.exception
    assert any("Datos" in str(t.value) for t in app_test.title)


def test_pantalla_prediccion_genera_tabla(app_test):
    _navegar(app_test, "🎯 Predicción")
    assert not app_test.exception, app_test.exception
    html = "".join(str(m.value) for m in app_test.markdown)
    assert "fv-tabla" in html, "no se pintó la tabla de valor"
    assert "Prob. modelo" in html and "Cuota justa" in html
    assert "EV %" in html and "Veredicto" in html
    # mercados nuevos: remates y tiros a puerta (total, local y visitante)
    assert "Remates" in html and "Tiros a puerta" in html
    # corners y faltas por equipo, y resultado exacto del partido
    assert "Corners local" in html and "Corners visitante" in html
    assert "Faltas local" in html and "Faltas visitante" in html
    assert "Resultado exacto" in html
    assert "Ambos marcan" in html
    # goles esperados por equipo (xG), al final del pronóstico
    assert "Goles esperados local" in html and "Goles esperados visitante" in html
    # la auditoría de λ (media de liga · fuerzas · λ final) está desplegable
    etiquetas = [str(e.label) for e in app_test.expander]
    assert any("Auditoría de" in e for e in etiquetas), etiquetas


def test_pantalla_resultados_arranca(app_test):
    _navegar(app_test, "📋 Resultados")
    assert not app_test.exception, app_test.exception
    assert any("Resultados" in str(t.value) for t in app_test.title)


def test_pantalla_backtest_arranca(app_test):
    _navegar(app_test, "📈 Backtest")
    assert not app_test.exception, app_test.exception


def test_pantalla_ranking_ligas_arranca(app_test):
    at = _navegar(app_test, "🏆 Ranking ligas")
    assert not at.exception, at.exception
    assert any("Ranking ligas" in str(t.value) for t in at.title)

    cuotas = [t for t in at.number_input if "Cuota casa (opcional)" in t.label]
    assert len(cuotas) == 1
    cuotas[0].set_value(2.0)
    at = at.run()
    assert not at.exception, at.exception
    columnas = [list(df.value.columns) for df in at.dataframe]
    assert any("Cuota justa" in cols and "Cuota casa" in cols and "EV %" in cols for cols in columnas), columnas


def test_pantalla_monte_carlo_cuota_manual_por_linea(app_test):
    """Cada línea Over/Under debe tener su propia cuota de casa manual."""
    at = _navegar(app_test, "🎲 Monte Carlo")
    assert not at.exception, at.exception
    assert any("Monte Carlo" in str(t.value) for t in at.title)

    botones = [b for b in at.button if "Simular partido" in b.label]
    assert len(botones) == 1, [b.label for b in at.button]
    botones[0].set_value(True)
    at = at.run(timeout=120)
    assert not at.exception, at.exception

    html = "".join(str(m.value) for m in at.markdown)
    assert "Probabilidades Over/Under (simuladas)" in html

    cuotas = {n.label: n for n in at.number_input if n.label.startswith("Cuota Over")}
    assert "Cuota Over 20.5" in cuotas, list(cuotas)
    assert "Cuota Over 21.5" in cuotas, list(cuotas)
    cuotas["Cuota Over 20.5"].set_value(2.00)
    cuotas["Cuota Over 21.5"].set_value(3.00)
    at = at.run(timeout=120)
    assert not at.exception, at.exception

    valores = {n.label: n.value for n in at.number_input if n.label.startswith("Cuota Over")}
    assert valores["Cuota Over 20.5"] == pytest.approx(2.00)
    assert valores["Cuota Over 21.5"] == pytest.approx(3.00)
    html = "".join(str(m.value) for m in at.markdown)
    assert "EV Over" in html and "EV Under" in html

    # Mercado por equipo: por defecto corners, local y visitante, 2.5–9.5.
    etiquetas = [n.label for n in at.number_input]
    assert any(
        "(local)" in etiqueta and "Corners Over 2.5" in etiqueta
        for etiqueta in etiquetas
    ), etiquetas
    assert any(
        "(visitante)" in etiqueta and "Corners Under 9.5" in etiqueta
        for etiqueta in etiquetas
    ), etiquetas
    assert any("Mercado por equipo" in str(m.value) for m in at.markdown)


def test_pantalla_ajustes_arranca(app_test):
    _navegar(app_test, "⚙️ Ajustes")
    assert not app_test.exception, app_test.exception
    assert app_test.number_input, "faltan controles de ajustes"
    valores = [n.label for n in app_test.number_input]
    assert any("decaimiento" in v for v in valores)
    assert any("Umbral EV" in v for v in valores)
    # parámetros de las medias de liga (league_stats)
    assert any("Suavizado de fuerzas" in v for v in valores)
    assert any("Partidos mínimos" in v for v in valores)
    # líneas de los mercados de conteo nuevos
    textos = [str(t.label) for t in app_test.text_input]
    assert any("Líneas remates" in t for t in textos), textos
    assert any("Líneas tiros a puerta" in t for t in textos), textos
    k = next(n for n in app_test.number_input if "Suavizado de fuerzas" in n.label)
    assert float(k.value) == pytest.approx(5.0)
    n_min = next(n for n in app_test.number_input if "Partidos mínimos" in n.label)
    assert float(n_min.value) == pytest.approx(50.0)


def test_ejecutar_backtest_desde_la_ui(app_test):
    _navegar(app_test, "📈 Backtest")
    app_test.button[0].set_value(True)
    at = app_test.run(timeout=300)
    assert not at.exception, at.exception


def test_desplegable_de_ligas_en_prediccion(app_test):
    """El desplegable «Ligas» debe estar en la pantalla y cambiar la liga activa."""
    _navegar(app_test, "🎯 Predicción")
    selectores = [s for s in app_test.selectbox if s.label == "Ligas"]
    assert len(selectores) == 1
    opciones = set(selectores[0].options)  # con format_func, AppTest ve las etiquetas
    assert any(op.startswith("E0 · ") for op in opciones)
    opcion_i1 = next(op for op in opciones if op.startswith("I1 · "))
    selectores[0].set_value(opcion_i1).run()
    assert not app_test.exception, app_test.exception
    assert app_test.session_state["liga"] == "I1"


def test_prediccion_orden_de_controles():
    """Orden pedido: Ligas → Temporadas → Local → Visitante."""
    import inspect

    from app import ui

    fuente = inspect.getsource(ui.pagina_prediccion)
    posiciones = [fuente.index(f'"{nombre}"') for nombre in
                  ("Ligas", "Temporadas", "Local", "Visitante")]
    assert posiciones == sorted(posiciones)
    assert "st.columns([3, 2, 2, 2])" in fuente


# ---------------------------------------------------------------------------------------
# Partidos próximos (football-data.org)
# ---------------------------------------------------------------------------------------


def test_prediccion_muestra_la_seccion_de_proximos(app_test):
    _navegar(app_test, "🎯 Predicción")
    assert not app_test.exception, app_test.exception
    html = "".join(str(m.value) for m in app_test.markdown)
    assert "Próximos partidos" in html
    assert any(s.label == "Días hacia adelante" for s in app_test.selectbox)
    assert any("Actualizar partidos" in b.label for b in app_test.button)
    # sin API key: sólo aviso, nunca un error rojo ni una excepción
    assert not app_test.error, app_test.error


def test_ajustes_tiene_campo_para_la_api_key(app_test):
    _navegar(app_test, "⚙️ Ajustes")
    assert not app_test.exception, app_test.exception
    campos = [t.label for t in app_test.text_input]
    assert "API key de football-data.org" in campos, campos
    assert "API key de The Odds API" in campos, campos
    assert any(b.label == "Guardar API key" for b in app_test.button)
    assert any(b.label == "Guardar API key The Odds" for b in app_test.button)


def test_prediccion_muestra_la_seccion_de_cuotas_sin_key(app_test):
    """Sin clave, la sección avisa pero no consulta ni lanza errores."""
    _navegar(app_test, "🎯 Predicción")
    assert not app_test.exception, app_test.exception
    html = "".join(str(m.value) for m in app_test.markdown)
    assert "Cuotas de casas (The Odds API)" in html
    assert not app_test.error, app_test.error


def test_predecir_partido_futuro_rellena_local_y_visitante(app_test):
    """El botón «Predecir» de la lista cambia los desplegables Local/Visitante."""
    from datetime import date

    from app import fixtures as fixtures_mod

    _navegar(app_test, "🎯 Predicción")
    liga = app_test.session_state["liga"]
    df = data.leer_partidos(str(data.DB_PATH), ligas=[liga])
    equipos = sorted(set(df["HomeTeam"].astype(str)) | set(df["AwayTeam"].astype(str)))[:2]
    fixtures_mod.guardar_proximos(
        [
            fixtures_mod.PartidoProximo(
                id="999", liga=liga, fecha=date.today().isoformat(), hora="18:00",
                local=equipos[0], visitante=equipos[1],
                local_api=equipos[0], visitante_api=equipos[1],
                jornada=1, estado="TIMED",
            )
        ],
        data.DB_PATH,
    )
    _navegar(app_test, "🎯 Predicción")
    assert not app_test.exception, app_test.exception
    botones = [b for b in app_test.button if b.label == "Predecir"]
    assert botones, "no apareció el partido próximo guardado"
    botones[0].set_value(True).run()
    assert not app_test.exception, app_test.exception
    # la selección queda aplicada en los desplegables (o pendiente para el siguiente pintado)
    aplicado = app_test.session_state.get("local_pred")
    pendiente = app_test.session_state.get("fixture_pendiente")
    assert aplicado == equipos[0] or (pendiente or {}).get("local") == equipos[0]
    if aplicado:
        assert app_test.session_state.get("visitante_pred") == equipos[1]


def test_cambiar_umbral_ev_en_ajustes(app_test):
    _navegar(app_test, "⚙️ Ajustes")
    umbral = next(n for n in app_test.number_input if "Umbral EV" in n.label)
    umbral.set_value(0.10).run()
    assert not app_test.exception, app_test.exception
    assert float(app_test.session_state["umbral_ev"]) == pytest.approx(0.10)
