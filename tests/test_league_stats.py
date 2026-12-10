"""Tests del módulo ``league_stats``: medias de liga por mercado.

Cubre lo pedido en la especificación:

* medias separadas local/visitante con decaimiento exponencial (mismo ξ);
* **sin fugas**: ``fecha_corte`` sólo usa partidos anteriores (BD y DataFrame);
* mezcla con la temporada anterior si ``n < 50`` partidos;
* tabla SQLite ``medias_liga`` recalculada al importar;
* fuerzas relativas: equipo promedio (fuerzas = 1) predice la media de liga;
* suma de λ de todos los partidos ≈ media total de la liga;
* coherencia de Dixon-Coles con su media de liga;
* auditoría de λ de la pestaña Predicción (media · fuerzas · λ final).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import backtest, data, league_stats, markets, models, ratings

XI = 0.0018


@pytest.fixture(scope="module")
def df(df_sintetico) -> pd.DataFrame:
    df = data.limpiar(df_sintetico, liga="E0", hoja="E0")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def _esperada_a_mano(
    frame: pd.DataFrame, columna: str, xi: float, fecha_corte=None
) -> float:
    """Media ponderada independiente: Σ exp(−ξ·días)·v / Σ exp(−ξ·días)."""
    ref = frame["Date"].max() if fecha_corte is None else pd.Timestamp(fecha_corte)
    dias = (ref - frame["Date"]).dt.days.to_numpy(float)
    pesos = np.exp(-xi * dias)
    return float(np.average(frame[columna].astype(float), weights=pesos))


def _marco_dos_temporadas(n_prev: int = 60, n_actual: int = 10) -> pd.DataFrame:
    """Liga E0 de juguete: 2023/24 con 2.0/1.0 y 2024/25 con 4.0/0.0."""
    filas: list[dict] = []
    for i in range(n_prev):
        filas.append(
            {
                "Liga": "E0",
                "Temporada": "2023/24",
                "Date": pd.Timestamp("2023-08-12") + pd.Timedelta(days=i % 200),
                "HomeTeam": f"Prev-{i % 8}",
                "AwayTeam": f"PrevS-{(i + 3) % 8}",
                "FTHG": 2.0,
                "FTAG": 1.0,
            }
        )
    for i in range(n_actual):
        filas.append(
            {
                "Liga": "E0",
                "Temporada": "2024/25",
                "Date": pd.Timestamp("2024-08-10") + pd.Timedelta(days=i),
                "HomeTeam": f"Act-{i % 8}",
                "AwayTeam": f"ActS-{(i + 3) % 8}",
                "FTHG": 4.0,
                "FTAG": 0.0,
            }
        )
    return pd.DataFrame(filas)


# ------------------------------------------------------------ medias de la muestra
def test_medias_muestra_local_y_visitante_separadas(df):
    """Media local y visitante distintas y iguales a la media ponderada a mano."""
    m = league_stats.medias_muestra(df, "goles", xi=XI)
    assert m.n_partidos == len(df)
    assert m.media_local == pytest.approx(_esperada_a_mano(df, "FTHG", XI))
    assert m.media_visitante == pytest.approx(_esperada_a_mano(df, "FTAG", XI))
    # el sintético tiene ventaja local → no puede salir la misma media
    assert m.media_local > m.media_visitante
    assert m.mezclada is False and m.valida


def test_medias_muestra_todos_los_mercados(df):
    """Los 7 mercados de la especificación calculan con sus pares de columnas."""
    for mercado, (col_h, col_a) in league_stats.MERCADOS.items():
        m = league_stats.medias_muestra(df, mercado, xi=XI)
        assert m.media_local == pytest.approx(_esperada_a_mano(df, col_h, XI))
        assert m.media_visitante == pytest.approx(_esperada_a_mano(df, col_a, XI))


def test_medias_muestra_sin_fuga_de_datos(df):
    """Con fecha_corte sólo entran partidos estrictamente anteriores."""
    corte = pd.Timestamp("2024-11-01")
    m = league_stats.medias_muestra(df, "goles", xi=XI, fecha_corte=corte)
    sub = df[df["Date"] < corte]
    assert m.n_partidos == len(sub)
    assert len(sub) < len(df), "el corte debe recortar la muestra"
    assert m.media_local == pytest.approx(_esperada_a_mano(sub, "FTHG", XI, corte))
    # y difiere de la media con todos los datos (si no, el filtro no haría nada)
    completo = league_stats.medias_muestra(df, "goles", xi=XI)
    assert m.media_local != pytest.approx(completo.media_local)


def test_media_columna_de_una_sola_columna(df):
    """media_columna es la media ponderada de esa columna (árbitro / contexto)."""
    m = league_stats.media_columna(df, "HC", xi=XI)
    assert m == pytest.approx(_esperada_a_mano(df, "HC", XI))
    assert m > 0


# ------------------------------------------------------------------ sin fugas (BD)
def test_get_league_avg_lee_de_la_bd_sin_fuga(excel_sintetico, db_tmp):
    data.importar(excel_sintetico, db_tmp)
    corte = pd.Timestamp("2024-11-01")
    r = league_stats.get_league_avg("E0", "2024/25", "goles", corte, xi=XI, db=db_tmp)

    origen = data.leer_partidos(db_tmp)
    sub = origen[
        (origen["Liga"] == "E0")
        & (origen["Temporada"] == "2024/25")
        & (origen["Date"] < corte)
    ]
    assert (sub["Date"] < corte).all(), "hubo partidos futuros en el corte"
    assert r.n_partidos == len(sub)
    assert r.media_local == pytest.approx(_esperada_a_mano(sub, "FTHG", XI, corte))
    assert r.media_visitante == pytest.approx(_esperada_a_mano(sub, "FTAG", XI, corte))

    # sin corte se usan todos → más partidos y otra media
    total = league_stats.get_league_avg("E0", "2024/25", "goles", None, xi=XI, db=db_tmp)
    assert total.n_partidos > r.n_partidos
    assert total.media_local != pytest.approx(r.media_local)


def test_get_league_avg_acepta_df_en_memoria(df):
    """La ruta con ``df=`` (backtest) no toca la BD y respeta el corte."""
    corte = df["Date"].sort_values().iloc[60]
    r = league_stats.get_league_avg(
        "E0", "2024/25", "corners", corte, xi=XI, df=df, n_min=50
    )
    sub = df[df["Date"] < corte]
    assert r.n_partidos == len(sub)
    assert r.media_local == pytest.approx(_esperada_a_mano(sub, "HC", XI, corte))


# ------------------------------------------------------------------ mezcla de temporadas
def test_temporada_anterior():
    assert league_stats.temporada_anterior("2024/25") == "2023/24"
    assert league_stats.temporada_anterior("2019/20") == "2018/19"
    assert league_stats.temporada_anterior("basura") is None
    assert league_stats.temporada_anterior("") is None


def test_mezcla_con_temporada_anterior_si_pocos_partidos():
    """n = 10 < 50 ⇒ media = (n·actual + 50·anterior)/(n + 50) exacta."""
    marco = _marco_dos_temporadas(n_prev=60, n_actual=10)
    r = league_stats.get_league_avg(
        "E0", "2024/25", "goles", None, xi=0.0, n_min=50, df=marco
    )
    assert r.n_partidos == 10
    assert r.mezclada is True
    esperado_local = (10 * 4.0 + 50 * 2.0) / 60
    esperado_visita = (10 * 0.0 + 50 * 1.0) / 60
    assert r.media_local == pytest.approx(esperado_local)
    assert r.media_visitante == pytest.approx(esperado_visita)


def test_sin_temporada_anterior_no_mezcla():
    """Sin histórico disponible la temporada queda con su propia media."""
    marco = _marco_dos_temporadas(n_prev=0, n_actual=10)
    r = league_stats.get_league_avg(
        "E0", "2024/25", "goles", None, xi=0.0, n_min=50, df=marco
    )
    assert r.n_partidos == 10
    assert r.mezclada is False
    assert r.media_local == pytest.approx(4.0)


def test_con_muchos_partidos_no_mezcla():
    marco = _marco_dos_temporadas(n_prev=60, n_actual=60)
    r = league_stats.get_league_avg(
        "E0", "2024/25", "goles", None, xi=0.0, n_min=50, df=marco
    )
    assert r.n_partidos == 60
    assert r.mezclada is False
    assert r.media_local == pytest.approx(4.0)


def test_medias_para_ajuste_usa_el_historico_para_mezclar():
    """El ajuste de modelos mezcla con la temporada anterior si se le pasa."""
    marco = _marco_dos_temporadas(n_prev=60, n_actual=10)
    actual = marco[marco["Temporada"] == "2024/25"]

    con_historico = league_stats.medias_para_ajuste(
        actual, "goles", xi=0.0, liga="E0", n_min=50, df_historico=marco
    )
    assert con_historico.mezclada is True
    assert con_historico.media_local == pytest.approx((10 * 4.0 + 50 * 2.0) / 60)

    # sin histórico → sólo la temporada actual (sin mezcla posible)
    sin_historico = league_stats.medias_para_ajuste(
        actual, "goles", xi=0.0, liga="E0", n_min=50
    )
    assert sin_historico.mezclada is False
    assert sin_historico.media_local == pytest.approx(4.0)

    # muestra multi-temporada → media ponderada de la propia muestra
    multitemp = league_stats.medias_para_ajuste(marco, "goles", xi=0.0, liga="E0")
    assert multitemp.media_local == pytest.approx((60 * 2.0 + 10 * 4.0) / 70)


# ------------------------------------------------------------- tabla SQLite medias_liga
def test_importar_recalcula_la_tabla_medias_liga(excel_sintetico, db_tmp):
    res = data.importar(excel_sintetico, db_tmp)
    assert res.nuevos > 0

    tabla = league_stats.leer_medias_guardadas(db_tmp)
    assert not tabla.empty, "importar debe recalcular medias_liga"
    # columnas exactas de la especificación
    assert list(tabla.columns) == list(league_stats.COLUMNAS_TABLA)
    # todos los mercados del módulo, sin duplicados por clave
    assert set(league_stats.MERCADOS) <= set(tabla["mercado"])
    assert not tabla.duplicated(["liga", "temporada", "mercado"]).any()

    e0 = tabla[tabla["liga"] == "E0"]
    assert set(e0["temporada"]) == {"2024/25"}
    assert (e0["n_partidos"] > 0).all()
    assert (e0["media_local"] >= 0).all() and (e0["media_visitante"] >= 0).all()
    goles = e0[e0["mercado"] == "goles"].iloc[0]
    assert float(goles["media_local"]) > 0 and float(goles["media_visitante"]) > 0

    # la tabla guardada coincide con get_league_avg sin corte (misma fuente)
    r = league_stats.get_league_avg("E0", "2024/25", "goles", None, xi=XI, db=db_tmp)
    assert float(goles["media_local"]) == pytest.approx(r.media_local, rel=1e-9)
    assert int(goles["n_partidos"]) == r.n_partidos


def test_recalcular_medias_es_idempotente(excel_sintetico, db_tmp):
    data.importar(excel_sintetico, db_tmp)
    n1 = league_stats.recalcular_medias(db_tmp, xi=XI, n_min=50)
    n2 = league_stats.recalcular_medias(db_tmp, xi=XI, n_min=50)
    assert n1 == n2
    tabla = league_stats.leer_medias_guardadas(db_tmp)
    assert len(tabla) == n2
    assert not tabla.duplicated(["liga", "temporada", "mercado"]).any()


# -------------------------------------------------------------------------- fuerzas
def test_equipo_promedio_predice_la_media_de_liga():
    """Fuerzas = 1 (equipo sin datos = equipo medio) ⇒ λ = media de liga."""
    f = ratings.FuerzasConteo(columna="HC", media_liga_local=5.0, media_liga_visita=4.5)
    mu_h, mu_v = f.esperadas("Equipo Sin Datos", "Otro Equipo Sin Datos")
    assert mu_h == pytest.approx(5.0)
    assert mu_v == pytest.approx(4.5)


def test_fuerzas_mercado_con_medias_inyectadas(df):
    f = league_stats.fuerzas_mercado(df, "corners", xi=XI, medias=(10.0, 8.0))
    assert f.media_liga_local == 10.0 and f.media_liga_visita == 8.0
    assert f.esperadas("No Existe FC", "Tampoco Existe") == (10.0, 8.0)
    # con datos, las fuerzas son ratios de la muestra frente a esas medias
    m = league_stats.medias_muestra(df, "corners", xi=XI)
    f2 = league_stats.fuerzas_mercado(df, "corners", xi=XI)
    assert f2.media_liga_local == pytest.approx(m.media_local)
    assert f2.media_liga_visita == pytest.approx(m.media_visitante)
    equipo = "Alpha FC"
    obs_casa = df[df["HomeTeam"] == equipo]
    # misma referencia de pesos que el modelo: la fecha máxima de la muestra
    w = np.exp(-XI * (df["Date"].max() - obs_casa["Date"]).dt.days.to_numpy(float))
    ratio = float(np.average(obs_casa["HC"].astype(float), weights=w)) / m.media_local
    n = float(w.sum())
    assert f2.ataque_local[equipo] == pytest.approx((n * ratio + 5.0) / (n + 5.0))


def test_suma_de_lambdas_aproxima_a_la_media_de_liga(df):
    """La media de los λ de todos los partidos ≈ la media de liga (contenidos)."""
    m = models.ModeloConteo.desde_datos(df, "HC", "AC", nombre="corners", xi=XI)
    mu_h, mu_v = models._medias_vectorizadas(df, m.fuerzas, "HC", "AC")
    w = ratings.pesos_decaimiento(df["Date"], XI)
    media_pred_h = float(np.average(mu_h, weights=w))
    media_pred_v = float(np.average(mu_v, weights=w))
    assert media_pred_h == pytest.approx(m.fuerzas.media_liga_local, rel=0.15)
    assert media_pred_v == pytest.approx(m.fuerzas.media_liga_visita, rel=0.15)
    assert media_pred_h + media_pred_v == pytest.approx(
        m.fuerzas.media_liga_local + m.fuerzas.media_liga_visita, rel=0.15
    )


def test_dixon_coles_coherente_con_su_media_de_liga(df):
    """Los λ ajustados son coherentes con la media de liga usada como init."""
    dc = models.DixonColes.desde_datos(df, xi=XI)
    coh = dc.coherencia
    assert coh, "falta la comprobación de coherencia"
    assert coh["ok"] is True
    assert 0.75 <= coh["ratio_local"] <= 1.25
    assert 0.75 <= coh["ratio_visita"] <= 1.25
    assert coh["lambda_local"] == pytest.approx(
        dc.media_liga_local * coh["ratio_local"]
    )
    # la media almacenada es la de la muestra (init por defecto)
    m = league_stats.medias_muestra(df, "goles", xi=XI)
    assert dc.media_liga_local == pytest.approx(m.media_local)
    assert dc.media_liga_visita == pytest.approx(m.media_visitante)


def test_dixon_coles_usa_las_medias_inyectadas(df):
    dc = models.DixonColes.desde_datos(df, xi=XI, medias_liga=(2.0, 1.0))
    assert dc.exito, "el ajuste debe converger con cualquier init"
    assert dc.media_liga_local == 2.0
    assert dc.media_liga_visita == 1.0
    assert dc.resumen()["media_liga_local"] == 2.0
    # la coherencia se mide frente a esas medias
    assert dc.coherencia["ratio_local"] == pytest.approx(dc.coherencia["lambda_local"] / 2.0)
    assert dc.coherencia["ratio_visita"] == pytest.approx(dc.coherencia["lambda_visita"] / 1.0)


def test_fuerzas_iniciales_de_goles_usa_la_media_de_liga(df):
    """μ = log(media_visita) y γ = log(media_local/media_visita) inyectadas."""
    _, _, mu, gamma = ratings.fuerzas_iniciales_goles(df, xi=XI, medias_liga=(2.0, 1.0))
    assert mu == pytest.approx(np.log(1.0))
    assert gamma == pytest.approx(np.log(2.0))
    # sin inyectar, se derivan de la media de liga de la muestra
    _, _, mu2, gamma2 = ratings.fuerzas_iniciales_goles(df, xi=XI)
    m = league_stats.medias_muestra(df, "goles", xi=XI)
    assert mu2 == pytest.approx(np.log(m.media_visitante))
    assert gamma2 == pytest.approx(np.log(m.media_local / m.media_visitante))


# ------------------------------------------------------------------------ backtest
def test_backtest_medias_init_sin_fugas(df):
    """La media de liga para inicializar Dixon-Coles en walk-forward: sin fugas."""
    cfg = backtest.ConfigBacktest(xi=XI, n_min_temporada=50)
    jornada = pd.Timestamp(sorted(df["Date"].unique())[12])
    entrenamiento = df[df["Date"] < jornada]
    predecir = df[df["Date"] == jornada]
    assert not entrenamiento.empty and not predecir.empty

    m = backtest._medias_liga_init(entrenamiento, predecir, cfg, jornada)
    assert m is not None
    # sólo partidos del entrenamiento (nada de la jornada ni del futuro)
    w = np.exp(-cfg.xi * (jornada - entrenamiento["Date"]).dt.days.to_numpy(float))
    esperado = float(np.average(entrenamiento["FTHG"].astype(float), weights=w))
    assert m[0] == pytest.approx(esperado, rel=1e-9)
    assert (entrenamiento["Date"] < jornada).all()

    # sin columnas de liga/temporada → None (el modelo usa su propia muestra)
    crudo = df[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
    assert backtest._medias_liga_init(crudo, crudo.head(1), cfg, jornada) is None


# ------------------------------------------------------------------------ auditoría
def test_auditar_lambdas_de_media_fuerza_y_lambda(df):
    """La auditoría de la UI devuelve media de liga, fuerzas y λ final por mercado."""
    c = models.ConjuntoModelos.ajustar(df, xi=XI, liga="E0")
    filas = markets.auditar_lambdas(
        c, "Alpha FC", "Beta United", arbitro="A. Perez", factores={"corners": 1.1}
    )
    por_mercado = {f["Mercado"]: f for f in filas}

    goles = por_mercado.get("Goles (Dixon-Coles)")
    assert goles is not None, "falta la fila de goles en la auditoría"
    lh, la = c.goles.lambdas("Alpha FC", "Beta United")
    assert goles["λ local"] == pytest.approx(lh)
    assert goles["λ visita"] == pytest.approx(la)
    assert goles["Media liga L"] == pytest.approx(c.goles.media_liga_local)
    assert goles["Media liga V"] == pytest.approx(c.goles.media_liga_visita)
    assert "coherencia" in goles["Notas"]

    corners = por_mercado.get("Corners")
    assert corners is not None
    esperado_h, esperado_v = c.conteos["corners"].esperadas(
        "Alpha FC", "Beta United", "A. Perez", factor=1.1
    )
    assert corners["λ local"] == pytest.approx(esperado_h)
    assert corners["λ visita"] == pytest.approx(esperado_v)
    f = c.conteos["corners"].fuerzas
    assert corners["Media liga L"] == pytest.approx(f.media_liga_local)
    assert corners["Fuerza L"] == pytest.approx(
        f.ataque_local["Alpha FC"] * f.defensa_visita["Beta United"]
    )
    assert corners["Fuerza V"] == pytest.approx(
        f.ataque_visita["Beta United"] * f.defensa_local["Alpha FC"]
    )
    factor_arbitro = c.conteos["corners"].factores_arbitro.get("A. Perez", 1.0)
    assert corners["Factor"] == pytest.approx(1.1 * factor_arbitro)
    assert "árbitro" in corners["Notas"] and "contexto" in corners["Notas"]

    # todos los mercados de conteo ajustados aparecen en la auditoría
    assert {
        "Goles (Dixon-Coles)", "Corners", "Faltas", "Tarjetas amarillas",
        "Remates", "Tiros a puerta",
    } <= set(por_mercado)
    for fila in filas:
        assert np.isfinite(fila["λ local"]) and fila["λ local"] > 0
        assert np.isfinite(fila["λ visita"]) and fila["λ visita"] > 0


def test_conjunto_usa_medias_de_liga_en_sus_modelos(df):
    """Todos los modelos del conjunto beben de league_stats."""
    c = models.ConjuntoModelos.ajustar(df, xi=XI, liga="E0")
    m = league_stats.medias_muestra(df, "goles", xi=XI)
    assert c.goles.media_liga_local == pytest.approx(m.media_local)
    assert c.goles.media_liga_visita == pytest.approx(m.media_visitante)
    for nombre in ("corners", "faltas", "tarjetas_amarillas", "tiros", "tiros_puerta"):
        mc = league_stats.medias_muestra(df, nombre, xi=XI)
        f = c.conteos[nombre].fuerzas
        assert f.media_liga_local == pytest.approx(mc.media_local, rel=1e-9)
        assert f.media_liga_visita == pytest.approx(mc.media_visitante, rel=1e-9)
