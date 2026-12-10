"""Fixtures comunes de los tests: dataset sintético tipo football-data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

EQUIPOS = [
    "Alpha FC",
    "Beta United",
    "Gamma City",
    "Delta Rovers",
    "Epsilon Town",
    "Zeta Athletic",
    "Eta Wanderers",
    "Theta Borough",
]

# fortalezas verdaderas (ataque/defensa) usadas para generar los goles
ATAQUE = {e: v for e, v in zip(EQUIPOS, [0.35, 0.20, 0.05, -0.05, -0.15, -0.20, -0.10, -0.10])}
DEFENSA = {e: v for e, v in zip(EQUIPOS, [-0.25, -0.10, 0.00, 0.05, 0.10, 0.15, 0.20, 0.15])}
VENTAJA_LOCAL = 0.25
LAMBDA_BASE = 1.30


def _calendario(n_equipo: int, vueltas: int = 4) -> list[list[tuple[int, int]]]:
    """Calendario round-robin (método del círculo) con localía alternada."""
    fijo, rot = 0, list(range(1, n_equipo))
    rondas: list[list[tuple[int, int]]] = []
    for r in range(n_equipo - 1):
        lista = [fijo] + rot
        ronda: list[tuple[int, int]] = []
        for i in range(n_equipo // 2):
            a, b = lista[i], lista[n_equipo - 1 - i]
            ronda.append((a, b) if (r + i) % 2 == 0 else (b, a))
        rondas.append(ronda)
        rot = [rot[-1]] + rot[:-1]
    jornadas: list[list[tuple[int, int]]] = []
    for v in range(vueltas):
        for ronda in rondas:
            if v % 2 == 0:
                jornadas.append(ronda)
            else:
                jornadas.append([(b, a) for a, b in ronda])
    return jornadas


def _prob_reales(lh: float, la: float, max_goles: int = 12) -> tuple[float, float, float]:
    """(local, empate, visitante) con Poisson independientes."""
    from scipy.stats import poisson

    x = np.arange(max_goles + 1)
    m = np.outer(poisson.pmf(x, lh), poisson.pmf(x, la))
    i, j = np.indices(m.shape)
    return (
        float(m[i > j].sum()),
        float(np.trace(m)),
        float(m[i < j].sum()),
    )


def _prob_over(lh: float, la: float, linea: float, max_goles: int = 40) -> tuple[float, float]:
    """(over, under) para una línea de goles."""
    from scipy.stats import poisson

    x = np.arange(max_goles + 1)
    m = np.outer(poisson.pmf(x, lh), poisson.pmf(x, la))
    tot = x[:, None] + x[None, :]
    p_over = float(m[tot > linea].sum())
    return p_over, float(m[tot <= linea].sum())


def _prob_ah(diferencia: int, linea: float) -> tuple[float, float]:
    """(prob ganar, prob push) de una apuesta al local con la línea dada."""
    if float(linea).is_integer():
        return float(diferencia + linea > 0), float(diferencia + linea == 0)
    a = np.floor(linea)
    w1, p1 = _prob_ah(diferencia, a)
    w2, p2 = _prob_ah(diferencia, a + 1)
    return (w1 + w2) / 2, (p1 + p2) / 2


def generar_partidos(n_jornadas: int = 28, semilla: int = 7) -> pd.DataFrame:
    """Genera un DataFrame crudo con goles, tiros, faltas, corners y tarjetas."""
    rng = np.random.default_rng(semilla)
    jornadas = _calendario(len(EQUIPOS), vueltas=4)[:n_jornadas]
    inicio = pd.Timestamp("2024-08-10")
    arbitros = ["A. Perez", "B. Gomez", "C. Lopez"]
    filas: list[dict] = []
    for j, partidos in enumerate(jornadas):
        fecha = inicio + pd.Timedelta(days=7 * j)
        for local_i, visitante_i in partidos:
            local, visitante = EQUIPOS[local_i], EQUIPOS[visitante_i]
            lh = float(np.exp(np.log(LAMBDA_BASE) + VENTAJA_LOCAL + ATAQUE[local] + DEFENSA[visitante]))
            la = float(np.exp(np.log(LAMBDA_BASE) + ATAQUE[visitante] + DEFENSA[local]))
            fthg = int(rng.poisson(lh))
            ftag = int(rng.poisson(la))
            p_h, p_d, p_a = _prob_reales(lh, la)
            p_o, p_u = _prob_over(lh, la, 2.5)
            fila: dict = {
                "Div": "E0",
                "Date": fecha.strftime("%d/%m/%Y"),
                "HomeTeam": local,
                "AwayTeam": visitante,
                "FTHG": fthg,
                "FTAG": ftag,
                "FTR": "H" if fthg > ftag else ("A" if fthg < ftag else "D"),
                "Referee": arbitros[int(rng.integers(0, len(arbitros)))],
                "HS": max(0, int(rng.normal(5 + 2 * lh, 2))),
                "AS": max(0, int(rng.normal(4 + 2 * la, 2))),
                "HST": max(0, int(rng.normal(2.5 + lh, 1.5))),
                "AST": max(0, int(rng.normal(2 + la, 1.5))),
                "HF": max(0, int(rng.normal(11, 3))),
                "AF": max(0, int(rng.normal(12, 3))),
                "HC": max(0, int(rng.normal(5 + 0.6 * lh, 2))),
                "AC": max(0, int(rng.normal(4.5 + 0.6 * la, 2))),
                "HY": max(0, int(rng.normal(1.4, 1.0))),
                "AY": max(0, int(rng.normal(1.6, 1.0))),
                "HR": int(rng.choice([0, 1], p=[0.96, 0.04])),
                "AR": int(rng.choice([0, 1], p=[0.96, 0.04])),
                # cuotas sintéticas coherentes con la probabilidad verdadera + margen
                # (la casa multiplica la implícita: cuota = 1/(p · 1+margen))
                "B365H": round(1.0 / (p_h * 1.05), 2),
                "B365D": round(1.0 / (p_d * 1.05), 2),
                "B365A": round(1.0 / (p_a * 1.05), 2),
                "PSH": round(1.0 / (p_h * 1.04), 2),
                "PSD": round(1.0 / (p_d * 1.04), 2),
                "PSA": round(1.0 / (p_a * 1.04), 2),
                "AvgH": round(1.0 / (p_h * 1.055), 2),
                "AvgD": round(1.0 / (p_d * 1.055), 2),
                "AvgA": round(1.0 / (p_a * 1.055), 2),
                "B365>2.5": round(1.0 / (p_o * 1.05), 2),
                "B365<2.5": round(1.0 / (p_u * 1.05), 2),
                "P>2.5": round(1.0 / (p_o * 1.03), 2),
                "P<2.5": round(1.0 / (p_u * 1.03), 2),
                "Avg>2.5": round(1.0 / (p_o * 1.06), 2),
                "Avg<2.5": round(1.0 / (p_u * 1.06), 2),
            }
            w, pushea = _prob_ah(fthg - ftag, -0.5)
            fila.update(
                {
                    "AHh": -0.5,
                    "B365AHH": round(1.0 / (max(w, 1e-6) * 1.04), 2),
                    "B365AHA": round(1.0 / (max(1 - w - pushea, 1e-6) * 1.04), 2),
                    "PAHH": round(1.0 / (max(w, 1e-6) * 1.03), 2),
                    "PAHA": round(1.0 / (max(1 - w - pushea, 1e-6) * 1.03), 2),
                }
            )
            filas.append(fila)
    return pd.DataFrame(filas)


@pytest.fixture(scope="session")
def df_sintetico() -> pd.DataFrame:
    """Partidos sintéticos crudos (formato football-data, fechas dd/mm/YYYY)."""
    return generar_partidos()


@pytest.fixture(scope="session")
def excel_sintetico(tmp_path_factory, df_sintetico: pd.DataFrame) -> Path:
    """Excel de dos hojas (E0 e I1) con el dataset sintético."""
    ruta = tmp_path_factory.mktemp("datos") / "futbol.xlsx"
    hoja_e0 = df_sintetico.copy()
    hoja_e0["Div"] = "E0"
    hoja_i1 = df_sintetico.head(40).copy()
    hoja_i1["Div"] = "I1"
    # otra liga => otros equipos (no solapa claves con E0)
    hoja_i1["HomeTeam"] = "IT-" + hoja_i1["HomeTeam"].astype(str)
    hoja_i1["AwayTeam"] = "IT-" + hoja_i1["AwayTeam"].astype(str)
    with pd.ExcelWriter(ruta, engine="openpyxl") as escritor:
        hoja_e0.to_excel(escritor, sheet_name="E0", index=False)
        hoja_i1.to_excel(escritor, sheet_name="I1", index=False)
    return ruta


@pytest.fixture()
def db_tmp(tmp_path) -> Path:
    return tmp_path / "futbol.db"
