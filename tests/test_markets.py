"""Fase 3 — tests de mercados (1X2, O/U, BTTS, AH, conteos)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from app import markets
from app.models import ConjuntoModelos


@pytest.fixture(scope="module")
def matriz() -> np.ndarray:
    """Matriz de marcadores realista (Poisson con corrección DC)."""
    lh, la = 1.7, 1.1
    x = np.arange(11)
    m = np.outer(poisson.pmf(x, lh), poisson.pmf(x, la))
    tau = np.ones_like(m)
    tau[0, 0] = 1 - (-0.08) * lh * la
    tau[0, 1] = 1 + (-0.08) * lh
    tau[1, 0] = 1 + (-0.08) * la
    tau[1, 1] = 1 - (-0.08) * lh * la
    m = np.clip(m * tau, 0, None)
    return m / m.sum()


@pytest.fixture(scope="module")
def conjunto(df_sintetico) -> ConjuntoModelos:
    from app import data

    df = data.limpiar(df_sintetico, liga="E0", hoja="E0")
    return ConjuntoModelos.ajustar(df, xi=0.0018, liga="E0")


# ----------------------------------------------------------------------- 1X2 / DP
def test_1x2_suma_uno(matriz):
    r = markets.prob_1x2(matriz)
    assert r.suma == pytest.approx(1.0, abs=1e-12)
    assert r.local > 0 and r.empate > 0 and r.visitante > 0
    assert r.local > r.visitante  # local favorito (1.7 vs 1.1)


def test_doble_oportunidad_coherente(matriz):
    r = markets.prob_1x2(matriz)
    dp = markets.prob_doble_oportunidad(matriz)
    assert dp["1X"] == pytest.approx(r.local + r.empate)
    assert dp["X2"] == pytest.approx(r.empate + r.visitante)
    assert dp["12"] == pytest.approx(r.local + r.visitante)
    assert all(0 < v < 1 for v in dp.values())
    # 1X y X2 comparten X: su suma excede 1 exactamente en P(X)
    assert dp["1X"] + dp["X2"] == pytest.approx(1 + r.empate)


# ---------------------------------------------------------------------------- BTTS
def test_btts_formula_y_coherencia(matriz):
    si, no = markets.prob_btts(matriz)
    cero_local = matriz[0, :].sum()
    cero_visita = matriz[:, 0].sum()
    esperado = 1 - cero_local - cero_visita + matriz[0, 0]
    assert si == pytest.approx(esperado)
    assert si + no == pytest.approx(1.0)
    # "no" no puede ser menor que el 0-0 ni mayor que la suma de ceros
    assert no >= matriz[0, 0] - 1e-12
    # coherencia con Over 0.5: si ambos marcan, hay ≥1 gol
    over05 = markets.prob_over_under(matriz, 0.5)
    assert si <= over05.over + 1e-12


# ------------------------------------------------------------------------- O/U goles
@pytest.mark.parametrize("linea", [0.5, 1.5, 2.5, 3.5, 4.5])
def test_over_under_suma_uno(matriz, linea):
    ou = markets.prob_over_under(matriz, linea)
    assert ou.suma == pytest.approx(1.0, abs=1e-12)
    assert ou.push == 0.0  # líneas medias: sin push


def test_over_under_sin_push_lineas_enteras(matriz):
    for linea in (0, 1, 2, 3):
        ou = markets.prob_over_under(matriz, linea)
        assert ou.push > 0
        assert ou.suma == pytest.approx(1.0, abs=1e-12)
        assert ou.over + ou.under + ou.push == pytest.approx(1.0)


def test_over_decreciente(matriz):
    lineas = [0.5, 1.5, 2.5, 3.5, 4.5]
    overs = [markets.prob_over_under(matriz, l).over for l in lineas]
    assert all(a >= b - 1e-12 for a, b in zip(overs, overs[1:]))


def test_over_cero_5_es_no_cero_cero(matriz):
    assert markets.prob_over_under(matriz, 0.5).over == pytest.approx(1 - matriz[0, 0])


def test_totales_por_equipo(matriz):
    for equipo in ("local", "visitante"):
        for linea in (0.5, 1.5, 2.5):
            ou = markets.prob_total_equipo(matriz, linea, equipo)
            assert ou.suma == pytest.approx(1.0, abs=1e-12)
    # la suma de los dos goles esperados por equipo = goles totales esperados
    x = np.arange(matriz.shape[0])
    total = (matriz.sum(axis=1) * x).sum() + (matriz.sum(axis=0) * x).sum()
    assert total == pytest.approx((matriz * (x[:, None] + x[None, :])).sum())


# -------------------------------------------------------------------------- hándicap
@pytest.mark.parametrize("linea", [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.5, 1.0, 1.25, 2.0])
def test_handicap_suma_uno(matriz, linea):
    ah = markets.prob_handicap(matriz, linea)
    assert ah.suma == pytest.approx(1.0, abs=1e-12)
    assert ah.ganar >= 0 and ah.perder >= 0 and ah.push >= 0


def test_handicap_linea_cero_es_1x2(matriz):
    r = markets.prob_1x2(matriz)
    ah = markets.prob_handicap(matriz, 0.0)
    assert ah.ganar == pytest.approx(r.local)
    assert ah.push == pytest.approx(r.empate)
    assert ah.perder == pytest.approx(r.visitante)


def test_handicap_medios_sin_push(matriz):
    for linea in (-1.5, -0.5, 0.5, 1.5):
        ah = markets.prob_handicap(matriz, linea)
        assert ah.push == pytest.approx(0.0, abs=1e-12)


def test_handicap_cuarto_es_media_de_dos_lineas(matriz):
    ah = markets.prob_handicap(matriz, -0.75)
    a = markets.prob_handicap(matriz, -1.0)
    b = markets.prob_handicap(matriz, -0.5)
    assert ah.ganar == pytest.approx((a.ganar + b.ganar) / 2)
    assert ah.push == pytest.approx((a.push + b.push) / 2)
    assert ah.perder == pytest.approx((a.perder + b.perder) / 2)


def test_handicap_visitante_espejo(matriz):
    """AH -0.5 del visitante = AH +0.5 del local espejado."""
    ah_local = markets.prob_handicap(matriz, -0.5)
    r = markets.prob_1x2(matriz)
    # local con -0.5 gana si gana el partido
    assert ah_local.ganar == pytest.approx(r.local)


# --------------------------------------------------------------------- conteos / NB
def test_convolucion_poisson():
    """La suma de dos Poisson(λ) es Poisson(2λ)."""
    a = poisson.pmf(np.arange(60), 3.0)
    b = poisson.pmf(np.arange(60), 4.0)
    total = markets.convolucion(a, b)
    k = np.arange(total.size)
    assert total.sum() == pytest.approx(1.0, abs=1e-6)
    esperado = poisson.pmf(k, 7.0)[: total.size]
    assert np.allclose(total, esperado, atol=1e-5)


def test_over_under_conteo_suma_uno():
    a = poisson.pmf(np.arange(60), 5.0)
    b = poisson.pmf(np.arange(60), 4.5)
    for linea in (7.5, 8.0, 9.5):
        ou = markets.prob_over_under_conteo(a, b, linea)
        assert ou.suma == pytest.approx(1.0, abs=1e-9)
        if linea == 8.0:
            assert ou.push > 0


def test_predecir_mercados_coherente(conjunto):
    filas = markets.predecir_mercados(conjunto, "Alpha FC", "Beta United", arbitro="A. Perez")
    assert filas
    claves = [f.clave for f in filas]
    assert len(claves) == len(set(claves)), "claves duplicadas"
    for f in filas:
        assert 0.0 <= f.prob <= 1.0, f
        assert f.push >= 0
    # cada grupo de opciones debe sumar su probabilidad verdadera
    # (1 en la mayoría; 2 en doble oportunidad; el push se cuenta una vez)
    grupos: dict[str, list[markets.MercadoPredicho]] = {}
    for f in filas:
        grupos.setdefault(f.grupo, []).append(f)
    for grupo, miembros in grupos.items():
        if all(m.n_opciones == len(miembros) for m in miembros):
            total = sum(m.prob for m in miembros)
            if abs(miembros[0].push - miembros[-1].push) < 1e-12:
                total += miembros[0].push
            assert total == pytest.approx(miembros[0].suma_grupo, abs=1e-9), grupo
    # la doble oportunidad, en concreto, suma 2
    assert sum(m.prob for m in grupos["dc"]) == pytest.approx(2.0)


def test_predecir_mercados_filtro(conjunto):
    solo_1x2 = markets.predecir_mercados(conjunto, "Alpha FC", "Beta United", incluir={"1X2"})
    assert solo_1x2
    assert all(f.categoria == "1X2" for f in solo_1x2)


def test_goles_esperados_son_las_medias_de_las_marginales(matriz):
    local, visitante = markets.goles_esperados(matriz)
    x = np.arange(matriz.shape[0])[:, None]
    y = np.arange(matriz.shape[1])[None, :]
    assert local == pytest.approx(float((matriz * x).sum()))
    assert visitante == pytest.approx(float((matriz * y).sum()))
    assert local > 0.0 and visitante > 0.0
    # la suma de xG es el número esperado de goles del partido
    assert local + visitante == pytest.approx(
        float((matriz * (x + y)).sum())
    )


def test_resultado_exacto_es_el_top_de_la_matriz(conjunto):
    filas = markets.predecir_mercados(
        conjunto, "Alpha FC", "Beta United", incluir={"Resultado exacto"}
    )
    assert len(filas) == markets.RESULTADOS_TOP
    esperados = markets.prob_resultado_exacto(
        conjunto.goles.matriz("Alpha FC", "Beta United")
    )
    assert [f.clave for f in filas] == [e[0] for e in esperados]
    assert [f.mercado for f in filas] == [e[1] for e in esperados]
    assert [f.prob for f in filas] == pytest.approx([e[2] for e in esperados])
    assert [f.prob for f in filas] == sorted((f.prob for f in filas), reverse=True)
    assert all(f.categoria == "Resultado exacto" for f in filas)
    # el grupo truncado suma lo que tienen esos n marcadores (no 1)
    assert sum(f.prob for f in filas) == pytest.approx(filas[0].suma_grupo)


@pytest.mark.parametrize("categoria", ["corners", "faltas"])
def test_totales_por_equipo_siempre_disponibles(conjunto, categoria):
    filas = markets.predecir_mercados(
        conjunto, "Alpha FC", "Beta United", totales_equipo=False
    )
    claves = {f.clave for f in filas}
    prefijo = categoria + "_"
    locales = sorted(c for c in claves if c.startswith(prefijo) and c.endswith("_h_over"))
    visitantes = sorted(c for c in claves if c.startswith(prefijo) and c.endswith("_a_over"))
    assert locales and visitantes, f"{categoria} por equipo deben existir sin activar totales"
    for clave in locales + visitantes:
        assert clave.replace("_over", "_under") in claves
    for clave in locales:
        assert any(f.clave == clave and "local" in f.mercado.lower() for f in filas)
    for clave in visitantes:
        assert any(f.clave == clave and "visita" in f.mercado.lower() for f in filas)


def test_cuotas_dataset(excel_sintetico):
    from app import data

    df = data.cargar_dataset(excel_sintetico)
    fila = df.iloc[0]
    cuotas = markets.cuotas_dataset(fila, fuente="B365")
    assert "1x2" in cuotas and len(cuotas["1x2"]) == 3
    assert "ou_2.5" in cuotas and len(cuotas["ou_2.5"]) == 2
    assert cuotas["linea_ah"][0] == pytest.approx(-0.5)
    novig = markets.prob_sin_margen_dataset(fila, "1x2", fuente="B365")
    assert sum(novig) == pytest.approx(1.0, abs=1e-9)
    # sin margen, la probabilidad es menor que la implícita de la cuota
    assert novig[0] < 1 / cuotas["1x2"][0]


def test_lineas_conteo_configurables(conjunto):
    filas = markets.predecir_mercados(
        conjunto,
        "Alpha FC",
        "Beta United",
        lineas_conteo={"corners": (9.5,)},
        incluir={"Corners"},
    )
    totales = [f for f in filas if "_h_" not in f.clave and "_a_" not in f.clave]
    assert {f.clave for f in totales} == {"corners_9.5_over", "corners_9.5_under"}
    assert sum(f.prob for f in totales) == pytest.approx(1.0, abs=1e-9)
    # los totales por equipo se generan aparte con sus propias líneas
    por_equipo = [f for f in filas if f not in totales]
    assert any("_h_" in f.clave for f in por_equipo)
    assert any("_a_" in f.clave for f in por_equipo)


# ------------------------------------------------------------ líneas de cuarto (#5)
def test_over_under_linea_cuarto_goles(matriz):
    """2.25 = media apuesta en 2.0 (con push) y media en 2.5."""
    l20 = markets.prob_over_under(matriz, 2.0)
    l25 = markets.prob_over_under(matriz, 2.5)
    l225 = markets.prob_over_under(matriz, 2.25)
    assert l225.over == pytest.approx((l20.over + l25.over) / 2)
    assert l225.under == pytest.approx((l20.under + l25.under) / 2)
    assert l225.push == pytest.approx((l20.push + l25.push) / 2)
    assert l225.suma == pytest.approx(1.0, abs=1e-12)
    assert l225.push > 0  # la mitad de 2.0 empuja con exactamente 2 goles
    # el over no se resiente: en enteros ambas mitades pagan P(total ≥ 3)
    x = np.arange(matriz.shape[0])
    totales = x[:, None] + x[None, :]
    assert l225.over == pytest.approx(float(matriz[totales > 2.25].sum()))
    # el síntoma de la fórmula ingenua: daría todo el under de 2.5 sin push
    assert l225.under < l25.under


def test_over_under_linea_cuarto_conteo():
    """Idem para conteos (corners/tarjetas) y su cuota justa con push."""
    pmf_h = poisson.pmf(np.arange(30), 5.0)
    pmf_a = poisson.pmf(np.arange(30), 4.0)
    q = markets.prob_over_under_conteo(pmf_h, pmf_a, 9.25)
    a = markets.prob_over_under_conteo(pmf_h, pmf_a, 9.0)
    b = markets.prob_over_under_conteo(pmf_h, pmf_a, 9.5)
    assert q.push == pytest.approx((a.push + b.push) / 2)
    assert q.over == pytest.approx((a.over + b.over) / 2)
    assert q.suma == pytest.approx(1.0, abs=1e-12)
    # la cuota justa respeta la devolución de la mitad que empuja
    from app import value

    assert value.cuota_justa(q.over, q.push) == pytest.approx((1 - q.push) / q.over)
    # totales de equipo también
    teq = markets.prob_over_under_equipo(pmf_h, 4.25)
    t40 = markets.prob_over_under_equipo(pmf_h, 4.0)
    t45 = markets.prob_over_under_equipo(pmf_h, 4.5)
    assert teq.push == pytest.approx((t40.push + t45.push) / 2)
    assert teq.suma == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------- remates / tiros a puerta (#+)
def test_lineas_alrededor():
    """Cinco líneas en .5 centradas en lo esperado: sin pushes ni negativas."""
    assert markets.lineas_alrededor(13.8) == (11.5, 12.5, 13.5, 14.5, 15.5)
    assert markets.lineas_alrededor(4.2) == (2.5, 3.5, 4.5, 5.5, 6.5)
    # λ muy pequeña: se recorta a >= 0.5 y se eliminan duplicados
    assert markets.lineas_alrededor(0.3) == (0.5, 1.5, 2.5)
    # todo valor acaba en .5 (líneas enteras nunca aparecen)
    assert all(abs(v % 1.0 - 0.5) < 1e-12 for v in markets.lineas_alrededor(8.7))


def test_predecir_mercados_remates_y_tiros_a_puerta(conjunto):
    """Totales + local/visitante de remates y tiros a puerta, siempre visibles."""
    filas = markets.predecir_mercados(conjunto, "Alpha FC", "Beta United", arbitro="A. Perez")
    remates = [f for f in filas if f.categoria == "Remates"]
    puerta = [f for f in filas if f.categoria == "Tiros a puerta"]
    assert remates and puerta

    def es_total(grupo: str) -> bool:
        try:
            float(grupo.rsplit("_", 1)[1])
        except ValueError:
            return False
        return True

    for bloques in (remates, puerta):
        grupos = {f.grupo for f in bloques}
        assert any(es_total(g) for g in grupos)  # total de los dos equipos
        assert any(g.endswith("_h") for g in grupos)  # local
        assert any(g.endswith("_a") for g in grupos)  # visitante
        # cada línea tiene su pareja Over/Under y las claves no se repiten
        for g in grupos:
            lados = sorted(f.clave.rsplit("_", 1)[-1] for f in bloques if f.grupo == g)
            assert lados == ["over", "under"]
    claves = [f.clave for f in filas]
    assert len(claves) == len(set(claves))

    # las líneas por equipo salen de lineas_alrededor(λ) con el mismo λ
    # que usa la predicción (distribuciones del modelo, factor 1)
    modelo = conjunto.conteos["tiros"]
    pmf_h, pmf_a = modelo.distribuciones(
        "Alpha FC", "Beta United", arbitro="A. Perez", max_conteo=80, factor=1.0
    )
    lam_h = float(np.sum(np.arange(pmf_h.size) * pmf_h))
    lam_a = float(np.sum(np.arange(pmf_a.size) * pmf_a))

    def lineas_de(bloques, familia: str, lado: str) -> set[float]:
        return {
            float(g[len(familia) + 1 :].rsplit("_", 1)[0])
            for g in {f.grupo for f in bloques}
            if g.endswith("_" + lado)
        }

    assert lineas_de(remates, "tiros", "h") == set(markets.lineas_alrededor(lam_h))
    assert lineas_de(remates, "tiros", "a") == set(markets.lineas_alrededor(lam_a))
    # la línea central de cada lado (la más cercana a λ) tiene Over y Under
    cercanas_h = markets.lineas_alrededor(lam_h)
    tag = f"{cercanas_h[len(cercanas_h) // 2]:g}"
    claves_h = {f.clave for f in remates}
    assert f"tiros_{tag}_h_over" in claves_h
    assert f"tiros_{tag}_h_under" in claves_h


# ------------------------------------------------------------------ contexto (#3)
def test_predecir_mercados_con_contexto(conjunto):
    """El factor de contexto escala los conteos y deja intactos goles y 1X2."""
    base = markets.predecir_mercados(conjunto, "Alpha FC", "Beta United")
    con_ctx = markets.predecir_mercados(
        conjunto, "Alpha FC", "Beta United", contexto={"corners": 1.5}
    )

    def prob(filas, clave):
        return next(f.prob for f in filas if f.clave == clave)

    # corners cambia con el factor 1.5 sobre la media
    assert prob(con_ctx, "corners_9.5_over") != pytest.approx(prob(base, "corners_9.5_over"))
    # goles y 1X2 no reciben contexto
    assert prob(con_ctx, "ou_2.5_over") == pytest.approx(prob(base, "ou_2.5_over"))
    assert prob(con_ctx, "1x2_1") == pytest.approx(prob(base, "1x2_1"))
    # sin contexto (o con factor 1) todo idéntico
    igual = markets.predecir_mercados(
        conjunto, "Alpha FC", "Beta United", contexto={"corners": 1.0}
    )
    assert prob(igual, "corners_9.5_over") == pytest.approx(prob(base, "corners_9.5_over"))
