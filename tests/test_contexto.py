"""Tests del factor de contexto (#3): rivalidad cara a cara e importancia de tabla."""

from __future__ import annotations

import pandas as pd
import pytest

from app import contexto

EQUIPOS = ["Alpha", "Beta", "Gamma", "Delta"]
PARES = [
    ("Alpha", "Beta"),
    ("Gamma", "Delta"),
    ("Alpha", "Gamma"),
    ("Beta", "Delta"),
    ("Alpha", "Delta"),
    ("Beta", "Gamma"),
]


def _df_contexto() -> pd.DataFrame:
    """Liga de 4 equipos, ida y vuelta.

    - Alpha gana siempre (será 1º → apuro máximo).
    - Los cruces Alpha-Beta destrozan tarjetas (6 por partido); el resto, 2.
    - Corners constantes (5/4): sin variación → intensidad 1 exacta.
    """
    filas: list[dict] = []
    fecha0 = pd.Timestamp("2024-08-10")
    n = 0
    for vuelta in (0, 1):
        for a, b in PARES:
            local, visita = (a, b) if vuelta == 0 else (b, a)
            fisico = {local, visita} == {"Alpha", "Beta"}
            if local == "Alpha":
                hg, ag = 2, 0
            elif visita == "Alpha":
                hg, ag = 0, 1
            else:
                hg, ag = 1, 1
            filas.append(
                {
                    "Date": fecha0 + pd.Timedelta(days=7 * n),
                    "HomeTeam": local,
                    "AwayTeam": visita,
                    "FTHG": hg,
                    "FTAG": ag,
                    "FTR": "H" if hg > ag else ("A" if hg < ag else "D"),
                    "HY": 4 if fisico else 1,
                    "AY": 2 if fisico else 1,
                    "HC": 5,
                    "AC": 4,
                }
            )
            n += 1
    return pd.DataFrame(filas)


@pytest.fixture(scope="module")
def ctx():
    df = _df_contexto()
    return contexto.calcular_contexto(
        df,
        xi=0.0,  # sin decaimiento: valores exactos y fáciles de verificar
        columnas={"tarjetas_amarillas": ("HY", "AY"), "corners": ("HC", "AC")},
    )


# ------------------------------------------------------------------- intensidad
def test_intensidad_cara_a_cara(ctx):
    # media de liga = (6+6+10·2)/12 = 32/12; Alpha-Beta media 6 con masa 2
    # ratio = 6 / (32/12) = 2.25 → suavizado (2·2.25 + 5·1)/(2+5) = 9.5/7
    i_ab = ctx.intensidad_de("tarjetas_amarillas", "Alpha", "Beta")
    assert i_ab == pytest.approx(9.5 / 7)
    # simétrico en el orden local/visita (el derbi es el mismo partido)
    assert ctx.intensidad_de("tarjetas_amarillas", "Beta", "Alpha") == pytest.approx(i_ab)
    # el resto de pares está por debajo (2 tarjetas < media de liga)
    i_gd = ctx.intensidad_de("tarjetas_amarillas", "Gamma", "Delta")
    assert i_gd == pytest.approx((2 * 0.75 + 5) / 7)
    assert i_gd < 1.0 < i_ab
    # variables sin variación → intensidad exactamente 1 (no inventa señal)
    assert ctx.intensidad_de("corners", "Alpha", "Beta") == pytest.approx(1.0)
    # par/variable sin historial → neutro
    assert ctx.intensidad_de("tarjetas_amarillas", "Alpha", "Zeta") == 1.0


# ----------------------------------------------------------------------- apuro
def test_apuro_tabla(ctx):
    # Alpha gana todos → 1º → apuro 1. Beta/Delta/Gamma empatan a 4 pts y el
    # desempate por nombre deja Beta 2ª (1/3), Delta 3ª (1/3) y Gamma 4ª (1)
    assert ctx.apuro_de("Alpha") == pytest.approx(1.0)
    assert ctx.apuro_de("Beta") == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert ctx.apuro_de("Delta") == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert ctx.apuro_de("Gamma") == pytest.approx(1.0)
    # equipo desconocido → neutro
    assert ctx.apuro_de("Zeta") == 0.5


# ---------------------------------------------------------------------- factor
def test_factor_intensidad_e_importancia(ctx):
    # con peso 0 el factor es 1 (mercado intacto)
    assert ctx.factor("tarjetas_amarillas", "Alpha", "Beta") == 1.0
    # intensidad: el derbi Alpha-Beta multiplica más que un cruce tranquilo
    f_ab = ctx.factor("tarjetas_amarillas", "Alpha", "Beta", peso_intensidad=0.3)
    f_gd = ctx.factor("tarjetas_amarillas", "Gamma", "Delta", peso_intensidad=0.3)
    assert f_ab > 1.0 > f_gd
    assert f_ab == pytest.approx(1 + 0.3 * (9.5 / 7 - 1))
    # importancia: cruce de extremos (Alpha 1ª-Gamma 4ª) > mitad de tabla
    f_imp_alta = ctx.factor("corners", "Alpha", "Gamma", peso_importancia=0.2)
    f_imp_baja = ctx.factor("corners", "Beta", "Delta", peso_importancia=0.2)
    assert f_imp_alta > 1.0 > f_imp_baja
    # recorte de seguridad: un peso disparado no rompe el modelo
    assert 0.3 <= ctx.factor("tarjetas_amarillas", "Alpha", "Beta", peso_intensidad=50.0) <= 3.0


def test_pesos_defecto_ordenados():
    """La intención del usuario: tarjetas > faltas > corners; goles sin contexto."""
    p = contexto.PESOS_CONTEXTO_DEFECTO
    assert p["tarjetas"]["intensidad"] > p["faltas"]["intensidad"] > p["corners"]["intensidad"]
    assert p["tarjetas"]["importancia"] > p["faltas"]["importancia"] > p["corners"]["importancia"]
    assert all(v > 0 for familia in p.values() for v in familia.values())
    assert "goles" not in p
    assert contexto.familia_de("tarjetas_amarillas") == "tarjetas"
    assert contexto.familia_de("tarjetas_total") == "tarjetas"
    assert contexto.familia_de("corners") == "corners"


def test_factores_por_variable(ctx):
    """Devuelve un factor por modelo de conteo, respetando los pesos por familia."""
    factores = ctx.factores("Alpha", "Beta", contexto.PESOS_CONTEXTO_DEFECTO)
    assert set(factores) == {"tarjetas_amarillas", "corners"}
    assert factores["tarjetas_amarillas"] > factores["corners"]
    assert all(v > 0 for v in factores.values())
    # sin pesos para la familia → esa variable no aparece (el llamador usa 1.0)
    solo_corners = ctx.factores("Alpha", "Beta", {"corners": {"intensidad": 0.1, "importancia": 0.0}})
    assert set(solo_corners) == {"corners"}


def test_contexto_vacio():
    """Un DataFrame vacío no revienta y devuelve un contexto neutro."""
    vacio = contexto.calcular_contexto(pd.DataFrame(), columnas={"corners": ("HC", "AC")})
    assert vacio.intensidad == {} and vacio.apuro == {}
    assert vacio.factor("corners", "A", "B", peso_intensidad=0.3, peso_importancia=0.2) == 1.0


# --------------------------------------------------- recorte por fecha (sin fugas)
def test_contexto_recorta_por_fecha():
    """Sólo partidos con fecha estrictamente anterior a la del partido."""
    df = _df_contexto()
    columnas = {"tarjetas_amarillas": ("HY", "AY")}
    # corte tras la primera vuelta (6 partidos: fechas día 0..35)
    corte = df["Date"].min() + pd.Timedelta(days=7 * 6)
    parcial = contexto.calcular_contexto(df, xi=0.0, fecha_corte=corte, columnas=columnas)
    completo = contexto.calcular_contexto(df, xi=0.0, columnas=columnas)

    # parcial: liga = (6 + 5·2)/6 = 16/6 ⇒ ratio A-B = 2.25 con masa 1
    #   suavizado = (1·2.25 + 5)/6 = 7.25/6  (el derbi sólo se ve una vez)
    assert parcial.intensidad_de("tarjetas_amarillas", "Alpha", "Beta") == pytest.approx(7.25 / 6)
    # completo: 12 partidos, masa 2 ⇒ (2·2.25 + 5)/7 = 9.5/7 (más evidencia)
    assert completo.intensidad_de("tarjetas_amarillas", "Alpha", "Beta") == pytest.approx(9.5 / 7)
    # corte anterior a todos los partidos ⇒ contexto neutro (factor 1)
    previo = contexto.calcular_contexto(
        df, xi=0.0, fecha_corte=df["Date"].min(), columnas=columnas
    )
    assert previo.intensidad == {} and previo.apuro == {}
    assert previo.factor("tarjetas_amarillas", "Alpha", "Beta", peso_intensidad=0.3) == 1.0
    # fecha igual a un partido: ese partido NO cuenta (estrictamente anterior)
    mismo_dia = contexto.calcular_contexto(
        df, xi=0.0, fecha_corte=df["Date"].iloc[0], columnas=columnas
    )
    assert mismo_dia.intensidad == {}
