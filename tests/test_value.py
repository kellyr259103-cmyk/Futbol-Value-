"""Fase 4 — tests de valor: cuota justa, margen, EV y Kelly."""

from __future__ import annotations

import numpy as np
import pytest

from app import value


# ------------------------------------------------------------------ cuota justa
def test_cuota_justa_es_inverso_de_probabilidad():
    for p in (0.05, 0.2, 0.33, 0.5, 0.75, 0.99):
        assert value.cuota_justa(p) == pytest.approx(1 / p)
    assert value.cuota_justa(0.25) == pytest.approx(4.0)


def test_cuota_justa_con_push_es_neutra():
    """(1 − p_push)/p hace que el EV de la apuesta sea exactamente 0."""
    p, push = 0.6, 0.1
    c = value.cuota_justa(p, push)
    # ganar: + (c − 1); empujar: 0; perder: −1 (por unidad)
    ev = p * (c - 1) - (1 - p - push)
    assert ev == pytest.approx(0.0, abs=1e-12)
    assert value.cuota_justa(0.6, 0.0) == pytest.approx(1 / 0.6)


def test_cuota_justa_prob_invalida():
    assert value.cuota_justa(0.0) == float("inf")
    with pytest.raises(ValueError):
        value.cuota_justa(0.9, 0.2)  # p + push > 1


# ---------------------------------------------------------------------- margen
def test_overround_y_margen():
    cuotas = [2.0, 3.5, 4.0]
    assert value.overround(cuotas) == pytest.approx(0.5 + 1 / 3.5 + 0.25)
    assert value.margen_casa(cuotas) == pytest.approx(value.overround(cuotas) - 1)


def test_quitar_margen_proporcional_suma_uno():
    cuotas = [1.90, 3.60, 4.20]
    probs, e = value.quitar_margen(cuotas, "proporcional")
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)
    assert e == pytest.approx(value.overround(cuotas))
    # cada prob. sin margen es menor que la implícita
    assert all(p < 1 / c for p, c in zip(probs, cuotas))


def test_quitar_margen_shin_suma_uno_y_es_diferente():
    cuotas = [1.90, 3.60, 4.20]
    prop, _ = value.quitar_margen(cuotas, "proporcional")
    shin, _ = value.quitar_margen(cuotas, "shin")
    assert shin.sum() == pytest.approx(1.0, abs=1e-9)
    assert not np.allclose(prop, shin)
    # Shin penaliza más a los outsider (cuota larga)
    assert shin[2] < prop[2]
    assert shin[0] >= prop[0] - 1e-9


def test_sin_margen_con_cuotas_justas_no_cambia():
    cuotas = [1 / 0.5, 1 / 0.3, 1 / 0.2]
    probs, e = value.quitar_margen(cuotas, "proporcional")
    assert e == pytest.approx(1.0, abs=1e-9)
    assert np.allclose(probs, [0.5, 0.3, 0.2])


# ------------------------------------------------------------------ EV / Kelly
def test_ev():
    assert value.ev(0.5, 2.2) == pytest.approx(0.1)
    assert value.ev(0.4, 2.0) == pytest.approx(-0.2)


def test_kelly_fraccionado_y_tope():
    # p = 0.5, o = 2.2 → f* = (0.5*2.2 − 1)/(2.2 − 1) = 0.1/1.2 = 0.0833
    assert value.kelly(0.5, 2.2, fraccion=1.0) == pytest.approx(0.1 / 1.2)
    assert value.kelly(0.5, 2.2, fraccion=0.25) == pytest.approx(0.1 / 1.2 * 0.25)
    assert value.kelly(0.5, 2.2, fraccion=1.0, tope=0.05) == pytest.approx(0.05)
    # sin valor → 0
    assert value.kelly(0.4, 2.0) == 0.0
    assert value.kelly(0.5, 1.0) == 0.0


# ---------------------------------------------------------------- evaluar / tabla
def test_evaluar_valor():
    res = value.evaluar(
        mercado="Local (1)",
        prob_modelo=0.6,
        cuota_casa=2.0,
        umbral_ev=0.03,
        cuotas_referencia=[2.0, 3.9, 4.5],
    )
    assert res.ev == pytest.approx(0.2)
    assert res.es_valor
    assert res.veredicto == "VALOR"
    assert res.cuota_justa == pytest.approx(1 / 0.6)
    assert res.kelly > 0
    # sin margen: prob. normalizada de las tres cuotas
    assert res.prob_sin_margen == pytest.approx((1 / 2.0) / (1 / 2 + 1 / 3.9 + 1 / 4.5))


def test_evaluar_sin_valor():
    res = value.evaluar(mercado="X", prob_modelo=0.25, cuota_casa=3.8, umbral_ev=0.03)
    assert res.ev < 0
    assert not res.es_valor
    assert res.veredicto == "sin valor"
    assert res.kelly == 0.0


def test_evaluar_umbral_configurable():
    args = dict(mercado="m", prob_modelo=0.4, cuota_casa=2.6)  # EV = 4 %
    assert value.evaluar(**args, umbral_ev=0.03).es_valor
    assert not value.evaluar(**args, umbral_ev=0.05).es_valor


def test_evaluar_selecciones_usa_margen_del_grupo():
    res = value.evaluar_selecciones(
        mercado="Over 2.5",
        probabilidades=[0.48, 0.52],
        cuotas_casa=[2.10, 1.78],
        seleccion=0,
    )
    e = 1 / 2.10 + 1 / 1.78
    assert res.prob_sin_margen == pytest.approx((1 / 2.10) / e)
    assert res.ev == pytest.approx(0.48 * 2.10 - 1)
    assert res.overround == pytest.approx(e)


def test_evaluar_cuota_invalida():
    res = value.evaluar(mercado="m", prob_modelo=0.5, cuota_casa=float("nan"))
    assert res.veredicto == "—"
    assert not res.es_valor


def test_evaluar_con_push():
    res = value.evaluar(mercado="AH -1", prob_modelo=0.5, cuota_casa=2.0, push=0.15)
    assert res.cuota_justa == pytest.approx((1 - 0.15) / 0.5)
    assert res.ev == pytest.approx(0.0)  # 0.5 · 2.0 − 1


def test_doble_oportunidad_suma_objetivo_dos():
    """En 1X/X2/12 las probabilidades verdaderas suman 2, no 1."""
    cuotas = [1.30, 1.60, 1.30]
    probs, _ = value.quitar_margen(cuotas, "proporcional", suma_objetivo=2.0)
    assert probs.sum() == pytest.approx(2.0, abs=1e-9)
    # con objetivo 1 las probabilidades se subestimarían a la mitad
    probs1, _ = value.quitar_margen(cuotas, "proporcional")
    assert probs1.sum() == pytest.approx(1.0)
    assert np.allclose(probs, probs1 * 2)

    res = value.evaluar_selecciones(
        mercado="1X",
        probabilidades=[0.76, 0.64, 0.77],
        cuotas_casa=cuotas,
        seleccion=0,
        suma_objetivo=2.0,
    )
    assert res.prob_sin_margen == pytest.approx(2.0 * (1 / 1.30) / sum(1 / c for c in cuotas))


# ------------------------------------------------------- Kelly robusto (incertidumbre)
def test_incertidumbre_y_kelly_robusto():
    # sin muestra conocida → coincide con el Kelly clásico
    assert value.incertidumbre(0.5, None) == 0.0
    assert value.incertidumbre(0.5, 0) == 0.0
    assert value.incertidumbre(0.5, float("nan")) == 0.0
    assert value.kelly_robusto(0.5, 2.2, None) == pytest.approx(value.kelly(0.5, 2.2))
    # con muestra reducida el stake baja (pero sigue siendo positivo)
    clasico = value.kelly(0.5, 2.2, fraccion=1.0)
    robusto = value.kelly_robusto(0.5, 2.2, 400, fraccion=1.0)
    assert 0.0 < robusto < clasico
    # con muy poca muestra el −1 DE puede incluso bloquear el stake (p ≤ 1/o)
    assert value.kelly_robusto(0.5, 2.2, 25, fraccion=1.0) == 0.0
    # muestra enorme → casi igual que el clásico
    casi = value.kelly_robusto(0.5, 2.2, 10_000_000, fraccion=1.0)
    assert casi == pytest.approx(clasico, rel=0.01)
    # la DE sigue la fórmula binomial √(p(1−p)/n)
    assert value.incertidumbre(0.5, 100) == pytest.approx(np.sqrt(0.25 / 100))


def test_evaluar_modo_kelly_robusto():
    args = dict(mercado="m", prob_modelo=0.5, cuota_casa=2.2, umbral_ev=0.0)
    a = value.evaluar(**args, modo_kelly="clasico")
    b = value.evaluar(**args, modo_kelly="robusto", n_efectivo=400)
    assert 0.0 < b.kelly < a.kelly
    # sólo cambia el stake: EV y veredicto intactos
    assert b.ev == pytest.approx(a.ev)
    assert b.es_valor == a.es_valor
    # sin n_efectivo el robusto no penaliza nada
    c = value.evaluar(**args, modo_kelly="robusto")
    assert c.kelly == pytest.approx(a.kelly)
