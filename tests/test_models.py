"""Fase 2 — tests de ratings y modelos (Dixon-Coles, Poisson/NB)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import data, models, ratings


@pytest.fixture(scope="module")
def df(df_sintetico):
    df = data.limpiar(df_sintetico, liga="E0", hoja="E0")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@pytest.fixture(scope="module")
def dc(df):
    return models.DixonColes.desde_datos(df, xi=0.0018)


# --------------------------------------------------------------------------- ratings
def test_pesos_decaimiento():
    fechas = pd.to_datetime(["2024-01-01", "2024-01-09", "2024-01-31"])
    w = ratings.pesos_decaimiento(fechas, xi=0.0018)
    # por defecto la referencia es la fecha más reciente
    assert w[-1] == pytest.approx(1.0)
    assert np.all(np.diff(w) > 0)  # más antiguo, menos peso
    # con referencia explícita, solo se dechan los partidos anteriores a esa fecha
    # (los posteriores quedan recortados a 1: nunca se usa información futura)
    w0 = ratings.pesos_decaimiento(fechas, xi=0.0018, ref=pd.Timestamp("2024-01-09"))
    assert w0[1] == pytest.approx(1.0)
    assert w0[2] == pytest.approx(1.0)
    assert w0[0] == pytest.approx(np.exp(-0.0018 * 8))


def test_fuerzas_conteo_coherentes(df):
    f = ratings.estimar_fuerzas_conteo(df, "HC", "AC", xi=0.0018)
    assert f.media_liga_local > 0 and f.media_liga_visita > 0
    mu_h, mu_a = f.esperadas(df["HomeTeam"].iloc[0], df["AwayTeam"].iloc[1])
    assert mu_h > 0 and mu_a > 0
    # ratios de los equipos razonables (0.4 .. 2.5)
    for ratios in (f.ataque_local, f.defensa_visita, f.ataque_visita, f.defensa_local):
        assert all(0.4 <= v <= 2.5 for v in ratios.values())


def test_factor_arbitro_suavizado(df):
    factores = ratings.factor_arbitro(df, "HY", xi=0.0018, suavizado=10)
    assert factores
    assert all(0.5 <= v <= 1.5 for v in factores.values())


# ------------------------------------------------------------------------- dixon-coles
def test_dixon_coles_ajusta(dc):
    assert dc.n_partidos > 100
    assert dc.exito
    assert np.isfinite(dc.log_verosimilitud)
    # el ajuste ha convergido de verdad (no el sentinela de fallo ni x0)
    assert dc.log_verosimilitud > -models.DixonColes.FALLO_AJUSTE / 2
    assert dc.n_iteraciones > 0
    # la restricción de identificación se cumple
    assert dc.alfa.sum() == pytest.approx(0.0, abs=1e-9)
    assert dc.beta.sum() == pytest.approx(0.0, abs=1e-9)
    assert dc.rho_min <= dc.rho <= dc.rho_max
    # los datos sintéticos tienen ventaja local (γ ≈ 0.25) ⇒ γ > 0
    assert 0.0 < dc.ventaja_local < 1.0


def test_matriz_normalizada(dc):
    m = dc.matriz("Alpha FC", "Beta United")
    assert m.shape == (11, 11)
    assert m.sum() == pytest.approx(1.0, abs=1e-9)
    assert (m >= 0).all()


def test_gradiente_analitico_coincide_con_diferencias(dc, df):
    """El gradiente analítico debe igualar al de diferencias finitas."""
    import scipy.optimize as so

    datos = df.sort_values("Date").reset_index(drop=True)
    equipos = dc.equipos
    indice = {e: i for i, e in enumerate(equipos)}
    h = datos["HomeTeam"].map(indice).to_numpy()
    a = datos["AwayTeam"].map(indice).to_numpy()
    x = np.clip(datos["FTHG"].to_numpy(int), 0, dc.max_goles)
    y = np.clip(datos["FTAG"].to_numpy(int), 0, dc.max_goles)
    w = ratings.pesos_decaimiento(datos["Date"], dc.xi, ref=dc.fecha_corte)
    libres = [i for i in range(len(equipos)) if i != dc.referencia]
    k = len(libres)
    arr = (h, a, x, y, w, libres, k)
    theta = np.concatenate(
        [dc.alfa[libres], dc.beta[libres], [dc.mu, dc.ventaja_local, dc.rho]]
    )

    v, g = dc._valor_gradiente(theta, arr)
    assert np.isfinite(v) and v < models.DixonColes.FALLO_AJUSTE / 2
    g_num = so.approx_fprime(theta, lambda t: dc._valor_gradiente(t, arr)[0], 1e-6)
    assert np.allclose(g, g_num, atol=1e-3, rtol=1e-3), np.max(np.abs(g - g_num))


def _arr_gradiente(dc, df):
    """``(h, a, x, y, w, libres, k)`` como espera ``_valor_gradiente``."""
    datos = df.sort_values("Date").reset_index(drop=True)
    indice = {e: i for i, e in enumerate(dc.equipos)}
    h = datos["HomeTeam"].map(indice).to_numpy()
    a = datos["AwayTeam"].map(indice).to_numpy()
    x = np.clip(datos["FTHG"].to_numpy(int), 0, dc.max_goles)
    y = np.clip(datos["FTAG"].to_numpy(int), 0, dc.max_goles)
    w = ratings.pesos_decaimiento(datos["Date"], dc.xi, ref=dc.fecha_corte)
    libres = [i for i in range(len(dc.equipos)) if i != dc.referencia]
    return h, a, x, y, w, libres, len(libres)


def test_gradiente_en_zona_recortada(dc, df):
    """Con λ recortadas o τ negativa el gradiente debe ser 0 y no desbordarse.

    Regresión: antes se dividía por τ ≈ 1e-10 ⇒ gradientes de 1e11, la
    búsqueda de línea de L-BFGS-B abortaba (n_iter = 0) y el modelo se
    quedaba sin ajustar.
    """
    import scipy.optimize as so

    arr = _arr_gradiente(dc, df)
    k = arr[-1]
    casos = {
        # λ enorme (recorte en 50) y τ negativa en celdas (0,1)/(1,0)
        "todo recortado": np.array([3.0] * (2 * k) + [3.0, 3.0, -0.3]),
        # mezcla: un equipo con λ = e³ (τ negativa) y el resto con τ sana
        "mixto": np.concatenate(
            [np.array([3.0] + [0.0] * (k - 1)), np.zeros(k), [0.0, 0.0, -0.3]]
        ),
    }
    for nombre, theta in casos.items():
        v, g = dc._valor_gradiente(theta, arr)
        assert np.isfinite(v) and v < models.DixonColes.FALLO_AJUSTE / 2, nombre
        assert np.isfinite(g).all(), nombre
        assert np.max(np.abs(g)) < 1e7, f"{nombre}: gradiente desbordado ({np.max(np.abs(g)):.3g})"
        g_num = so.approx_fprime(theta, lambda t: dc._valor_gradiente(t, arr)[0], 1e-6)
        assert np.allclose(g, g_num, atol=1e-3, rtol=1e-3), (nombre, np.max(np.abs(g - g_num)))


def test_ajuste_con_init_sesgada_no_explota():
    """La init del ataque no suma cero: sin centrar, la referencia explotaba.

    Con locales muy fuertes (9-10) y un equipo de referencia que marca 0-1,
    Σα_init ≈ −10: el equipo de referencia arrancaba con λ ≈ 10⁴ (recortada
    en 50), τ salía negativa en sus celdas (0,0)/(0,1)/(1,0)/(1,1) ⇒ 0
    iteraciones con el gradiente viejo, o "atrapado" en la zona plana con
    λ finales absurdas ⇒ matriz uniforme (Over 2.5 = 95 % falso).
    """
    equipos = [
        "Alpha FC", "Beta United", "Gamma City", "Delta Rovers", "Epsilon Town",
        "Zeta Athletic", "Eta FC", "Theta Town", "Iota FC", "Kappa Rovers",
        "Lambda City", "Mu United", "Nu Athletic", "Xi Town",
    ]
    fecha0 = pd.Timestamp("2024-08-10")
    filas = []
    n = 0
    for local in equipos:
        for visita in equipos:
            if local == visita:
                continue
            if local == "Alpha FC":
                # el de referencia (empatado en partidos ⇒ el primero alfabético)
                # marca 0-1 en casa: crea las celdas τ donde τ se recorta
                hl, va = n % 2, (n // 2) % 2
            else:
                # locales fuertes (9-10) con visitantes casi nulos: sesgo máximo
                hl, va = 9 + (n % 2), 1 if n % 5 == 0 else 0
            filas.append(
                {
                    "Date": fecha0 + pd.Timedelta(days=5 * n),
                    "HomeTeam": local,
                    "AwayTeam": visita,
                    "FTHG": hl,
                    "FTAG": va,
                }
            )
            n += 1
    datos = pd.DataFrame(filas)

    # el fixture reproduce el sesgo de la init (Σα lejos de cero)
    a0, _, _, _ = ratings.fuerzas_iniciales_goles(datos, xi=0.0)
    assert abs(sum(a0.values())) > 1.5

    dc = models.DixonColes.desde_datos(datos, xi=0.0)
    assert dc.exito and dc.n_iteraciones > 0
    assert dc.alfa.sum() == pytest.approx(0.0, abs=1e-9)

    # λ futbolísticas en todos los cruces: ni λ recortada (≥50) ni 10⁴
    for h in equipos:
        for v in equipos:
            if h == v:
                continue
            lh, la = dc.lambdas(h, v)
            assert 0.02 <= lh <= 15.0 and 0.02 <= la <= 15.0, (h, v, lh, la)

    m = dc.matriz("Alpha FC", "Beta United")
    assert m.max() > 3.0 / m.size  # no es el fallback uniforme (celda = 1/121)


def test_lambdas_positivas_y_local_favorito():
    """Con la ventaja local, el equipo fuerte en casa debe tener más λ."""
    rng = np.random.default_rng(0)
    filas = []
    for k in range(80):
        local, visitante = ("Fuerte", "Debil") if k % 2 == 0 else ("Debil", "Fuerte")
        lh = 3.0 if local == "Fuerte" else 0.9
        la = 0.6 if visitante == "Debil" else 1.7
        filas.append(
            {
                "Date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=7 * (k // 2)),
                "HomeTeam": local,
                "AwayTeam": visitante,
                "FTHG": int(rng.poisson(lh)),
                "FTAG": int(rng.poisson(la)),
            }
        )
    dc = models.DixonColes.desde_datos(pd.DataFrame(filas), xi=0.0)
    lh_f, la_f = dc.lambdas("Fuerte", "Debil")
    lh_d, la_d = dc.lambdas("Debil", "Fuerte")
    assert lh_f > lh_d          # Fuerte en casa marca más que Debil en casa
    assert la_f < la_d          # Debil fuera marca menos que Fuerte fuera
    assert 0.1 < min(lh_f, la_f, lh_d, la_d) < 10


def test_equipo_desconocido_usa_neutros(dc):
    lh, la = dc.lambdas("Equipo Inexistente", "Alpha FC")
    assert np.isfinite(lh) and np.isfinite(la) and lh > 0 and la > 0


def test_ventaja_local_se_estima():
    """Dos equipos idénticos con ventaja local: el local anota más (γ > 0)."""
    rng = np.random.default_rng(3)
    filas = []
    for k in range(120):
        local, visitante = ("Norte", "Sur") if k % 2 == 0 else ("Sur", "Norte")
        filas.append(
            {
                "Date": pd.Timestamp("2024-02-01") + pd.Timedelta(days=5 * (k // 2)),
                "HomeTeam": local,
                "AwayTeam": visitante,
                "FTHG": int(rng.poisson(1.7)),  # local
                "FTAG": int(rng.poisson(1.2)),  # visitante
            }
        )
    dc = models.DixonColes.desde_datos(pd.DataFrame(filas), xi=0.0)
    assert dc.exito and dc.n_iteraciones > 0
    assert dc.ventaja_local > 0.1  # log(1.7/1.2) ≈ 0.35
    lh_ab, la_ab = dc.lambdas("Norte", "Sur")
    lh_ba, la_ba = dc.lambdas("Sur", "Norte")
    assert lh_ab > la_ab  # en el mismo partido, el local anota más
    assert lh_ba > la_ba


def test_ajuste_recupera_fortalezas_verdaderas(df):
    """El MLE debe acercarse a las fortalezas del generador sintético."""
    from conftest import ATAQUE, DEFENSA, LAMBDA_BASE, VENTAJA_LOCAL

    dc = models.DixonColes.desde_datos(df, xi=0.0018)
    assert dc.exito and dc.n_iteraciones > 0
    assert dc.mu == pytest.approx(np.log(LAMBDA_BASE), abs=0.3)
    assert dc.ventaja_local == pytest.approx(VENTAJA_LOCAL, abs=0.2)
    lh, la = dc.lambdas("Alpha FC", "Beta United")
    lh_v = float(
        np.exp(np.log(LAMBDA_BASE) + VENTAJA_LOCAL + ATAQUE["Alpha FC"] + DEFENSA["Beta United"])
    )
    la_v = float(np.exp(np.log(LAMBDA_BASE) + ATAQUE["Beta United"] + DEFENSA["Alpha FC"]))
    assert lh == pytest.approx(lh_v, rel=0.4)
    assert la == pytest.approx(la_v, rel=0.4)


# ------------------------------------------------------------------- conteos / NB
def test_estimar_dispersion():
    rng = np.random.default_rng(1)
    mu = np.full(3000, 5.0)
    y_poisson = rng.poisson(mu)
    assert models.estimar_dispersion(mu, y_poisson) is None  # varianza ≈ media → Poisson
    # Binomial Negativa con r = 3
    y_nb = rng.negative_binomial(3, 3 / (3 + mu))
    r = models.estimar_dispersion(mu, y_nb)
    assert r is not None
    assert 1.0 < r < 12.0


def test_pmf_conteo_suma_uno():
    for r in (None, 2.0, 10.0):
        pmf = models.pmf_conteo(4.5, r, max_conteo=200)
        assert pmf.sum() == pytest.approx(1.0, abs=1e-6)
        assert (pmf >= 0).all()


def test_modelo_conteo_corners(df):
    m = models.ModeloConteo.desde_datos(df, "HC", "AC", nombre="corners", xi=0.0018)
    mu_h, mu_a = m.esperadas("Alpha FC", "Beta United")
    assert 1 < mu_h < 20 and 1 < mu_a < 20
    pmf_h, pmf_a = m.distribuciones("Alpha FC", "Beta United", max_conteo=60)
    assert pmf_h.sum() == pytest.approx(1.0, abs=1e-6)
    assert pmf_a.sum() == pytest.approx(1.0, abs=1e-6)


def test_factor_arbitro_modifica_tarjetas(df):
    m = models.ModeloConteo.desde_datos(
        df, "HY", "AY", nombre="tarjetas", xi=0.0018, columna_arbitro="Referee"
    )
    assert m.factores_arbitro
    base = m.esperadas("Alpha FC", "Beta United")
    arbitros = sorted(m.factores_arbitro, key=lambda r: m.factores_arbitro[r])
    bajo = m.esperadas("Alpha FC", "Beta United", arbitro=arbitros[0])[0]
    alto = m.esperadas("Alpha FC", "Beta United", arbitro=arbitros[-1])[0]
    assert bajo < base[0] < alto


def test_conjunto_modelos(df):
    c = models.ConjuntoModelos.ajustar(df, xi=0.0018, liga="E0", temporadas=("2024/25",))
    assert c.goles is not None
    assert {"corners", "faltas", "tarjetas_amarillas", "tarjetas_total",
            "tiros", "tiros_puerta"} <= set(c.conteos)
    assert c.fecha_corte is not None


def test_decaimiento_temporal_cambia_parametros(df):
    """Un xi grande da más peso a lo reciente: los parámetros cambian."""
    df_ext = pd.concat([df, df.assign(Date=df["Date"] + pd.DateOffset(days=365))], ignore_index=True)
    lento = models.DixonColes.desde_datos(df_ext, xi=0.0)
    rapido = models.DixonColes.desde_datos(df_ext, xi=0.01)
    assert not np.allclose(lento.alfa, rapido.alfa)


# ------------------------------------------------------ n_efectivo (Kelly robusto)
def test_n_efectivo_dixon_coles(dc):
    """Kish de los pesos: nº de partidos "equivalentes" (0 < n_eff ≤ n)."""
    assert 0.0 < dc.n_efectivo <= dc.n_partidos
    # sin decaimiento todos los pesos valen 1 ⇒ n_efectivo = n_partidos
    dc_plano = models.DixonColes.desde_datos(
        pd.DataFrame(
            {
                "Date": pd.date_range("2024-01-01", periods=10, freq="7D"),
                "HomeTeam": ["A", "B"] * 5,
                "AwayTeam": ["B", "A"] * 5,
                "FTHG": [1, 0, 2, 1, 0, 1, 3, 0, 1, 2],
                "FTAG": [0, 1, 1, 1, 0, 2, 0, 0, 1, 1],
            }
        ),
        xi=0.0,
    )
    assert dc_plano.n_efectivo == pytest.approx(dc_plano.n_partidos)


def test_n_efectivo_modelo_conteo(df):
    m = models.ModeloConteo.desde_datos(df, "HC", "AC", nombre="corners", xi=0.0018)
    assert 0.0 < m.n_efectivo <= m.n_partidos


# ------------------------------------------------------------------- contexto (#3)
def test_conjunto_calcula_contexto(df):
    """ConjuntoModelos precalcula rivalidad cara a cara y apuro de tabla."""
    c = models.ConjuntoModelos.ajustar(df, xi=0.0018, liga="E0", temporadas=("2024/25",))
    ctx = c.contexto
    assert ctx is not None
    assert set(ctx.intensidad) & {"corners", "faltas", "tarjetas_amarillas", "tarjetas_total"}
    # el apuro cubre a todos los equipos y está normalizado
    equipos = set(c.equipos())
    assert equipos <= set(ctx.apuro)
    assert all(0.0 <= a <= 1.0 for a in ctx.apuro.values())
    # los ratios cara a cara son simétricos y positivos
    par = sorted(equipos)[:2]
    i1 = ctx.intensidad_de("corners", par[0], par[1])
    i2 = ctx.intensidad_de("corners", par[1], par[0])
    assert i1 > 0 and i1 == pytest.approx(i2)


def test_contexto_en_sin_fugas(df):
    """``contexto_en(fecha)`` sólo usa partidos anteriores (sin look-ahead)."""
    c = models.ConjuntoModelos.ajustar(df, xi=0.0018, liga="E0", temporadas=("2024/25",))
    # sin fecha → el contexto completo (mismo objeto)
    assert c.contexto_en(None) is c.contexto
    # fecha anterior a todos los partidos ⇒ sin información ⇒ factor neutro
    viejo = c.contexto_en(pd.Timestamp("1900-01-01"))
    assert viejo is not None and viejo.intensidad == {} and viejo.apuro == {}
    assert viejo.factor("corners", "Alpha FC", "Beta United", peso_intensidad=0.3) == 1.0
    # fecha futura → con tablas y cacheada (2ª llamada, mismo objeto)
    futuro = c.contexto_en(c.fecha_corte + pd.Timedelta(days=30))
    assert futuro is not None and futuro.apuro and futuro.intensidad
    assert c.contexto_en(c.fecha_corte + pd.Timedelta(days=30)) is futuro
    # recortar en el tiempo cambia el resultado (menos partidos que mirar)
    mitad = c.contexto_en(c.fecha_corte - pd.Timedelta(days=365 * 5))
    assert mitad is not None
