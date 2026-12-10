"""Pruebas del Monte Carlo por mercado (pasos 1-6 y walk-forward)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import mc_backtest, montecarlo


def _df_liga(df_sintetico: pd.DataFrame) -> pd.DataFrame:
    out = df_sintetico.copy()
    out["Liga"] = "E0"
    out["Temporada"] = "2024/25"
    return out


def test_asignar_jornadas_no_mezcla_semanas():
    df = pd.DataFrame(
        {
            "Date": [
                "2025-08-15",
                "2025-08-16",
                "2025-08-22",
                "2025-08-23",
                "2025-09-05",
            ]
        }
    )
    salida = mc_backtest.asignar_jornadas(df)
    assert salida["_jornada"].tolist() == [1, 1, 2, 2, 3]


def test_fuerzas_tasas_y_rho(df_sintetico):
    df = _df_liga(df_sintetico)
    cfg = montecarlo.ConfigMC(n_sim=500, semilla=11)
    modelo = montecarlo.ajustar_competicion(df, cfg)

    assert set(montecarlo.MERCADOS) - {"Ambos marcan"} <= set(modelo.mercados)
    assert np.isfinite(modelo.rho)
    assert cfg.rho_min <= modelo.rho <= cfg.rho_max
    assert 0.05 <= modelo.ratio_hst_liga_local <= 0.95
    assert 0.05 <= modelo.ratio_hst_liga_visita <= 0.95

    tasas = modelo.tasas_esperadas("Alpha FC", "Beta United")
    assert not tasas.empty
    assert (tasas["Local"] > 0).all()
    assert (tasas["Visitante"] > 0).all()
    # La tasa de remates a puerta no debe superar a la de remates totales.
    fila_hst = tasas.loc[tasas["Mercado"] == "Remates a puerta"].iloc[0]
    fila_shots = tasas.loc[tasas["Mercado"] == "Remates totales"].iloc[0]
    assert fila_hst["Local"] <= fila_shots["Local"]
    assert fila_hst["Visitante"] <= fila_shots["Visitante"]


def test_simulacion_todos_los_mercados_y_reproducible(df_sintetico):
    df = _df_liga(df_sintetico)
    cfg = montecarlo.ConfigMC(n_sim=600, semilla=22)
    modelo = montecarlo.ajustar_competicion(df, cfg)
    res = modelo.simular("Alpha FC", "Beta United")

    assert res["n_sim"] == 600
    assert res["semilla"] == 22
    assert res["btts"]["si"] + res["btts"]["no"] == pytest.approx(1.0)
    assert sum(res["1x2"][k] for k in ("local", "empate", "visitante")) == pytest.approx(1.0)

    for mercado, spec in montecarlo.MERCADOS.items():
        if mercado == "Ambos marcan":
            continue
        assert mercado in res["mercados"], mercado
        for linea in spec["lineas"]:
            probs = res["mercados"][mercado]["lineas"][float(linea)]
            assert 0.0 <= probs["over"] <= 1.0
            assert 0.0 <= probs["under"] <= 1.0
            assert probs["over"] + probs["under"] + probs["push"] == pytest.approx(1.0)

    equipos_goles = res["mercados"]["Goles"]["equipos"]
    assert set(equipos_goles) == {"local", "visita"}
    for lado in ("local", "visita"):
        assert set(equipos_goles[lado]) == set(montecarlo.LINEAS_GOLES_EQUIPO)
        for linea in montecarlo.LINEAS_GOLES_EQUIPO:
            probs = equipos_goles[lado][float(linea)]
            assert 0.0 <= probs["over"] <= 1.0
            assert 0.0 <= probs["under"] <= 1.0

    # También debe existir el desglose por equipo de corners (y demás mercados
    # de conteo), con sus propias líneas Over/Under.
    equipos_corners = res["mercados"]["Corners"]["equipos"]
    assert set(equipos_corners) == {"local", "visita"}
    for lado in ("local", "visita"):
        assert set(equipos_corners[lado]) == set(montecarlo.LINEAS_EQUIPO["Corners"])
        for linea in montecarlo.LINEAS_EQUIPO["Corners"]:
            probs = equipos_corners[lado][float(linea)]
            assert 0.0 <= probs["over"] <= 1.0
            assert 0.0 <= probs["under"] <= 1.0

    shots = res["simulaciones"]["Remates totales"]
    hst = res["simulaciones"]["Remates a puerta"]
    assert np.all(hst["local"] <= shots["local"])
    assert np.all(hst["visita"] <= shots["visita"])

    # Misma semilla => mismos resultados.
    res2 = modelo.simular("Alpha FC", "Beta United")
    assert np.array_equal(res["simulaciones"]["Goles"]["local"], res2["simulaciones"]["Goles"]["local"])
    assert np.array_equal(res["simulaciones"]["Corners"]["total"], res2["simulaciones"]["Corners"]["total"])


def test_resultado_dataframe_y_csv(df_sintetico, tmp_path):
    df = _df_liga(df_sintetico)
    res = montecarlo.simular_partido(
        df, "Alpha FC", "Beta United", config=montecarlo.ConfigMC(n_sim=300, semilla=3)
    )
    tabla = montecarlo.resultado_a_dataframe(res)
    assert {"Mercado", "Linea", "Over", "Under", "Cuota_over", "Cuota_under"} <= set(tabla.columns)
    assert "Goles" in set(tabla["Mercado"])
    assert "Goles local" in set(tabla["Mercado"])
    assert "Goles visitante" in set(tabla["Mercado"])
    assert "Corners local" in set(tabla["Mercado"])
    assert "Corners visitante" in set(tabla["Mercado"])
    assert "Ambos marcan" in set(tabla["Mercado"])
    assert "1X2" in set(tabla["Mercado"])

    ruta = montecarlo.exportar_csv(res, tmp_path / "mc.csv")
    assert ruta.exists()
    leido = pd.read_csv(ruta)
    assert len(leido) == len(tabla)


def test_backtest_walk_forward_minimo(df_sintetico, tmp_path):
    df = _df_liga(df_sintetico)
    cfg = montecarlo.ConfigMC(n_sim=200, semilla=5)
    res = mc_backtest.backtest_walk_forward(
        df,
        liga="E0",
        config=cfg,
        min_train=40,
        max_jornadas=20,
    )
    assert res.n_partidos > 0
    assert not res.detalle.empty
    assert not res.resumen.empty
    assert not res.calibracion.empty
    assert {
        "brier", "logloss", "real", "prob", "mercado", "seleccion"
    } <= set(res.detalle.columns)
    # Debe haber comparación con cuotas de cierre en 1X2 y O/U 2.5.
    assert res.detalle["prob_mercado"].notna().any()
    assert (res.detalle["mercado"] == "1X2").any()

    rutas = res.guardar(tmp_path / "resultados")
    assert all(r.exists() for r in rutas.values())
