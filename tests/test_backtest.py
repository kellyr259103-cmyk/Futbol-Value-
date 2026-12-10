"""Fase 5 — tests del backtest walk-forward (métricas y ausencia de fugas)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import backtest, data


@pytest.fixture(scope="module")
def df_limpio(df_sintetico) -> pd.DataFrame:
    df = data.limpiar(df_sintetico, liga="E0", hoja="E0")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@pytest.fixture(scope="module")
def resultados(df_limpio) -> backtest.ResultadosBacktest:
    cfg = backtest.ConfigBacktest(xi=0.0018, umbral_ev=0.03, min_historico=40)
    return backtest.walk_forward(df_limpio, cfg)


def test_no_hay_fuga_de_datos_futuros(resultados):
    """Ninguna predicción puede usar partidos posteriores a su fecha."""
    p = resultados.predicciones
    assert not p.empty
    assert (p["fecha_corte_train"] < p["fecha"]).all(), "¡datos futuros filtrados!"
    assert (p["n_train"] > 0).all()
    # el corte de entrenamiento nunca avanza más allá de la jornada previa
    assert p["fecha_corte_train"].max() < p["fecha"].max()


def test_modificar_el_futuro_no_cambia_el_pasado(df_limpio):
    """Prueba dura de fuga: alterar los últimos partidos no altera predicciones previas."""
    cfg = backtest.ConfigBacktest(xi=0.0018, umbral_ev=0.03, min_historico=40)
    base = backtest.walk_forward(df_limpio, cfg).predicciones
    corte = df_limpio["Date"].quantile(0.9)

    alterado = df_limpio.copy()
    futuro = alterado["Date"] > corte
    # goles absurdos en el futuro (si el modelo los usaría, las predicciones cambiarían)
    alterado.loc[futuro, "FTHG"] = 9
    alterado.loc[futuro, "FTAG"] = 0
    alterado.loc[futuro, "FTR"] = "H"
    otro = backtest.walk_forward(alterado, cfg).predicciones

    claves = ["fecha", "local", "visitante", "clave", "seleccion"]
    a = base[base["fecha"] <= corte].sort_values(claves).reset_index(drop=True)
    b = otro[otro["fecha"] <= corte].sort_values(claves).reset_index(drop=True)
    assert len(a) > 0
    assert len(a) == len(b)
    pd.testing.assert_series_equal(a["prob_modelo"], b["prob_modelo"], check_exact=False, rtol=1e-10)


def test_metricas_completas(resultados):
    m = resultados.metricas
    assert not m.empty
    assert {"mercado", "brier_modelo", "brier_casa", "log_loss_modelo", "log_loss_casa"}.issubset(m.columns)
    assert m["brier_modelo"].between(0, 2).all()  # multiclase ≤ 2
    assert m["brier_casa"].between(0, 2).all()
    assert np.isfinite(m["log_loss_modelo"]).all()
    assert np.isfinite(m["log_loss_casa"]).all()
    # con datos sintéticos generados por Poisson, el modelo debe batir o igualar
    # al menos en un mercado a la casa (no obligatorio: solo comprobar rangos)
    assert (m["n"] > 0).all()


def test_calibracion_y_roi(resultados):
    cal = resultados.calibracion
    assert {"bin_inferior", "prob_media", "frecuencia_real", "n_predicciones"}.issubset(cal.columns)
    rellenos = cal[cal["n_predicciones"] > 0]
    assert not rellenos.empty
    assert rellenos["frecuencia_real"].between(0, 1).all()

    roi = resultados.roi
    if not roi.empty:
        assert {"fecha", "apuestas", "beneficio_acum", "roi_acum"}.issubset(roi.columns)
        assert roi["beneficio_acum"].iloc[-1] == pytest.approx(resultados.beneficio)


def test_regla_de_apuesta_por_ev(resultados):
    p = resultados.predicciones
    assert p["ev"].notna().all()
    # se apuesta exactamente cuando EV > umbral
    assert (p.loc[p["apuesta"], "ev"] > 0.03).all()
    assert (p.loc[~p["apuesta"], "ev"] <= 0.03).all()
    # beneficio plano: + (cuota − 1) si acierta, −1 si falla
    ap = p[p["apuesta"]]
    esperado = np.where(ap["acertada"], ap["cuota_casa"] - 1.0, -1.0)
    assert np.allclose(ap["beneficio"], esperado)
    assert resultados.roi_total == pytest.approx(ap["beneficio"].sum() / len(ap))


def test_probabilidades_validas(resultados):
    p = resultados.predicciones
    assert p["prob_modelo"].between(0, 1).all()
    assert p["prob_casa_novig"].between(0, 1).all()
    assert (p["cuota_casa"] > 1).all()
    # las probabilidades de cada partido en 1X2 deben sumar 1
    uno = p[p["clave"] == "1x2"]
    suma = uno.groupby(["fecha", "local", "visitante"])["prob_modelo"].sum()
    assert np.allclose(suma, 1.0, atol=1e-9)
    # y las de Over/Under también
    for _, g in p[p["clave"] != "1x2"].groupby(["fecha", "local", "visitante", "clave"]):
        assert g["prob_modelo"].sum() == pytest.approx(1.0, abs=1e-9)


def test_guardar_csv(resultados, tmp_path):
    rutas = resultados.guardar(tmp_path)
    for nombre, ruta in rutas.items():
        assert ruta.exists(), nombre
        leido = pd.read_csv(ruta)
        assert len(leido) > 0


def test_ejecutar_desde_bd(excel_sintetico, db_tmp, tmp_path):
    data.importar(excel_sintetico, db_tmp)
    res = backtest.ejecutar(
        db_tmp,
        backtest.ConfigBacktest(xi=0.0018, min_historico=30, max_jornadas=20),
        guardar=True,
        carpeta=tmp_path,  # los CSV de prueba no ensucian el proyecto
    )
    assert res.n_predicciones > 0
    assert res.n_apuestas >= 0
    assert (tmp_path / "predicciones.csv").exists()
    assert (tmp_path / "metricas.csv").exists()


def test_metricas_brier_log_loss_basicos():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    assert backtest.brier_binario(p, y) == pytest.approx(np.mean((p - y) ** 2))
    assert backtest.log_loss(p, y) == pytest.approx(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    # predicción perfecta → 0; predicción mala → alto
    assert backtest.log_loss(np.array([1.0 - 1e-15]), np.array([1.0])) < 1e-10

    pm = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]])
    ym = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert backtest.brier_multiclase(pm, ym) == pytest.approx(
        np.mean([(0.3**2 + 0.2**2 + 0.1**2), (0.1**2 + 0.4**2 + 0.3**2)])
    )


def test_pendiente_calibracion():
    rng = np.random.default_rng(0)
    p = np.clip(rng.uniform(0.1, 0.9, 500), 0.01, 0.99)
    y = (rng.random(500) < p).astype(float)
    res = backtest.pendiente_calibracion(p, y)
    assert np.isfinite(res["pendiente"])
    assert 0.3 < res["pendiente"] < 3.0
