"""Monte Carlo por mercado para futbol-value.

El simulador anterior usaba una única distribución de Poisson alimentada con
promedios simples.  Este módulo separa el problema en **un modelo por mercado**
y mantiene una simulación conjunta del partido para que los mercados no sean
independientes entre sí.

Flujo
-----
1. Para cada mercado se estiman fuerzas de ataque/defensa por equipo y
   condición (local/visitante), con pesos exponenciales de vida media 60 días
   y ``shrinkage`` hacia la media de la liga (``k`` partidos, por defecto 5).
2. Se obtiene la tasa esperada del partido::

       λ_local = media_liga_local · ataque_local · defensa_visitante
       λ_visitante = media_liga_visitante · ataque_visitante · defensa_local

3. Cada mercado usa su distribución:

   * goles: Poisson con corrección Dixon-Coles (``rho`` por máxima
     verosimilitud) para 0-0, 1-0, 0-1 y 1-1;
   * remates, corners, faltas y amarillas: binomial negativa con dispersión
     estimada por momentos (si ``var <= media`` cae a Poisson);
   * remates a puerta: binomial sobre los remates totales simulados, de modo
     que nunca superan el total;
   * ambos marcan: se deriva de la misma simulación de goles.

4. En cada iteración se sortea un factor Gamma (media 1) para la tasa de cada
   mercado y un factor latente común de ritmo del partido.  El factor común se
   aplica a goles, remates, remates a puerta y corners (y de forma suave a
   faltas/amarillas), ensanchando las colas y conservando la correlación.
5. La semilla es fija por defecto (``SEMILLA_DEFECTO``) y ``N=20_000``.

Todo el cálculo es vectorizado con NumPy.  Las funciones públicas principales
son :func:`ajustar_competicion`, :func:`simular_partido` y
:func:`resultado_a_dataframe`; el backtest walk-forward vive en
``app/mc_backtest.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import poisson

SEMILLA_DEFECTO = 20261130
N_SIM_DEFECTO = 20_000
VIDA_MEDIA_DIAS = 60.0
K_SUAVIZADO_DEFECTO = 5.0
MAX_GOLES = 10
SIGMA_LATENTE = 0.035
DISPERSION_MIN_PARTIDOS = 10
LINEAS_GOLES_EQUIPO = (2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5)
"""Líneas de goles por equipo que muestra la pestaña Monte Carlo."""

#: Líneas Over/Under para el total de **cada equipo** en cada mercado.
#: El total del partido usa las líneas de :data:`MERCADOS`; estas son las
#: que se muestran en la sección "Mercado por equipo" de la pestaña Monte Carlo.
LINEAS_EQUIPO: dict[str, tuple[float, ...]] = {
    "Goles": LINEAS_GOLES_EQUIPO,
    "Corners": (2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5),
    "Remates totales": (5.5, 7.5, 9.5, 11.5, 13.5, 15.5, 17.5, 19.5),
    "Remates a puerta": (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5),
    "Faltas": (5.5, 7.5, 9.5, 11.5, 13.5, 15.5, 17.5, 19.5),
    "Tarjetas amarillas": (0.5, 1.5, 2.5, 3.5, 4.5, 5.5),
}
"""Mercados que tienen desglose local/visitante y sus líneas por equipo."""

#: Mercados del simulador.  ``tipo`` decide cómo se simula cada uno.
MERCADOS: dict[str, dict] = {
    "Remates totales": {
        "h": "HS", "a": "AS", "lineas": (20.5, 21.5, 22.5, 23.5, 24.5, 25.5, 26.5),
        "tipo": "negbin", "shape": 35.0,
    },
    "Remates a puerta": {
        "h": "HST", "a": "AST", "lineas": (6.5, 7.5, 8.5, 9.5, 10.5, 11.5),
        "tipo": "fraccion", "shape": 50.0,
    },
    "Goles": {
        "h": "FTHG", "a": "FTAG", "lineas": (1.5, 2.5, 3.5, 4.5),
        "tipo": "dixon_coles", "shape": 80.0,
    },
    "Tarjetas amarillas": {
        "h": "HY", "a": "AY", "lineas": (2.5, 3.5, 4.5, 5.5, 6.5),
        "tipo": "negbin", "shape": 40.0,
    },
    "Faltas": {
        "h": "HF", "a": "AF", "lineas": (20.5, 22.5, 24.5, 26.5, 28.5),
        "tipo": "negbin", "shape": 45.0,
    },
    "Corners": {
        "h": "HC", "a": "AC", "lineas": (7.5, 8.5, 9.5, 10.5, 11.5),
        "tipo": "negbin", "shape": 35.0,
    },
    "Ambos marcan": {
        "h": "FTHG", "a": "FTAG", "lineas": (),
        "tipo": "btts", "shape": 80.0,
    },
}

_TODAS_COLUMNAS = tuple(
    dict.fromkeys(
        [c for spec in MERCADOS.values() for c in (spec["h"], spec["a"])]
        + ["HS", "AS", "HST", "AST", "HF", "AF", "HY", "AY"]
    )
)


@dataclass
class ConfigMC:
    """Parámetros del simulador (todos configurables)."""

    n_sim: int = N_SIM_DEFECTO
    semilla: int = SEMILLA_DEFECTO
    vida_media_dias: float = VIDA_MEDIA_DIAS
    shrinkage_k: float = K_SUAVIZADO_DEFECTO
    max_goles: int = MAX_GOLES
    sigma_latente: float = SIGMA_LATENTE
    dispersion_min_partidos: int = DISPERSION_MIN_PARTIDOS
    rho_min: float = -0.3
    rho_max: float = 0.3
    gamma_shape: dict[str, float] = field(
        default_factory=lambda: {k: float(v.get("shape", 50.0)) for k, v in MERCADOS.items()}
    )

    def __post_init__(self) -> None:
        self.n_sim = max(100, int(self.n_sim))
        self.vida_media_dias = max(1.0, float(self.vida_media_dias))
        self.shrinkage_k = max(0.0, float(self.shrinkage_k))
        self.max_goles = max(4, int(self.max_goles))
        self.sigma_latente = max(0.0, float(self.sigma_latente))


@dataclass
class ModeloFuerzas:
    """Fuerzas y tasas de un mercado concreto."""

    mercado: str
    col_h: str
    col_a: str
    media_local: float
    media_visita: float
    ataque_local: dict[str, float] = field(default_factory=dict)
    defensa_local: dict[str, float] = field(default_factory=dict)
    ataque_visita: dict[str, float] = field(default_factory=dict)
    defensa_visita: dict[str, float] = field(default_factory=dict)
    n_local: dict[str, int] = field(default_factory=dict)
    n_visita: dict[str, int] = field(default_factory=dict)
    dispersion: float | None = None
    """Tamaño ``n`` de la binomial negativa (``None`` => Poisson)."""

    def tasas(self, local: str, visitante: str) -> tuple[float, float]:
        """Tasas esperadas ``(local, visitante)`` del mercado."""
        ah = float(self.ataque_local.get(str(local), 1.0))
        dh = float(self.defensa_local.get(str(local), 1.0))
        av = float(self.ataque_visita.get(str(visitante), 1.0))
        dv = float(self.defensa_visita.get(str(visitante), 1.0))
        lh = self.media_local * ah * dv
        la = self.media_visita * av * dh
        return max(float(lh), 1e-6), max(float(la), 1e-6)


@dataclass
class ModeloCompeticion:
    """Modelo ajustado con todos los mercados de una liga/temporada."""

    config: ConfigMC
    mercados: dict[str, ModeloFuerzas]
    rho: float = 0.0
    ratio_hst_local: dict[str, float] = field(default_factory=dict)
    ratio_hst_visita: dict[str, float] = field(default_factory=dict)
    ratio_hst_liga_local: float = 0.33
    ratio_hst_liga_visita: float = 0.33
    factor_arbitro_faltas: dict[str, float] = field(default_factory=dict)
    factor_arbitro_amarillas: dict[str, float] = field(default_factory=dict)
    media_faltas_total: float = 0.0
    fecha_ref: pd.Timestamp | None = None
    equipos: tuple[str, ...] = ()

    # ------------------------------------------------------------------ ajuste
    def factor_faltas(self, arbitro: str | None) -> float:
        if not arbitro:
            return 1.0
        return float(self.factor_arbitro_faltas.get(str(arbitro), 1.0))

    def factor_amarillas(self, arbitro: str | None) -> float:
        if not arbitro:
            return 1.0
        return float(self.factor_arbitro_amarillas.get(str(arbitro), 1.0))

    def tasas_esperadas(
        self, local: str, visitante: str, arbitro: str | None = None
    ) -> pd.DataFrame:
        """Tabla con las tasas esperadas antes de la incertidumbre Gamma."""
        filas: list[dict] = []
        for nombre, modelo in self.mercados.items():
            if nombre == "Ambos marcan":
                continue
            lh, la = modelo.tasas(str(local), str(visitante))
            if nombre == "Faltas":
                f = self.factor_faltas(arbitro)
                lh *= f
                la *= f
            elif nombre == "Tarjetas amarillas":
                factor = self.factor_amarillas(arbitro)
                modelo_faltas = self.mercados.get("Faltas")
                if modelo_faltas is not None and self.media_faltas_total > 0:
                    fh, fa = modelo_faltas.tasas(str(local), str(visitante))
                    fh *= self.factor_faltas(arbitro)
                    fa *= self.factor_faltas(arbitro)
                    factor *= float(
                        np.clip(
                            ((fh + fa) / self.media_faltas_total) ** 0.15,
                            0.75,
                            1.25,
                        )
                    )
                lh *= factor
                la *= factor
            elif nombre == "Remates a puerta" and "Remates totales" in self.mercados:
                sh, sa = self.mercados["Remates totales"].tasas(str(local), str(visitante))
                lh = sh * self.ratio_hst_local.get(str(local), self.ratio_hst_liga_local)
                la = sa * self.ratio_hst_visita.get(str(visitante), self.ratio_hst_liga_visita)
            filas.append(
                {
                    "Mercado": nombre,
                    "Local": float(lh),
                    "Visitante": float(la),
                    "Total": float(lh + la),
                    "Dispersión NB": modelo.dispersion,
                }
            )
        return pd.DataFrame(filas)

    # --------------------------------------------------------------- simulación
    def simular(
        self,
        local: str,
        visitante: str,
        *,
        arbitro: str | None = None,
        n_sim: int | None = None,
        semilla: int | None = None,
    ) -> dict:
        """Simula todos los mercados del partido y devuelve un diccionario."""
        local, visitante = str(local), str(visitante)
        n = max(100, int(n_sim if n_sim is not None else self.config.n_sim))
        rng = np.random.default_rng(int(self.config.semilla if semilla is None else semilla))

        sigma = float(self.config.sigma_latente)
        if sigma > 0:
            ritmo = rng.lognormal(mean=-0.5 * sigma * sigma, sigma=sigma, size=n)
        else:
            ritmo = np.ones(n)
        # Evita que un único partido con ritmo extremo domine las colas.
        ritmo = np.clip(ritmo, 0.60, 1.70)

        def gamma_factor(nombre: str) -> np.ndarray:
            forma = float(self.config.gamma_shape.get(nombre, 50.0))
            forma = max(forma, 1e-6)
            return np.clip(rng.gamma(forma, 1.0 / forma, size=n), 0.20, 3.00)

        simulaciones: dict[str, dict[str, np.ndarray]] = {}

        # ---------------------------------------------------------------- goles
        goles_local = goles_visita = None
        modelo_goles = self.mercados.get("Goles")
        if modelo_goles is not None:
            lh, la = modelo_goles.tasas(local, visitante)
            lh = lh * ritmo * gamma_factor("Goles")
            la = la * ritmo * gamma_factor("Goles")
            goles_local, goles_visita = _simular_dixon_coles(
                lh, la, self.rho, self.config.max_goles, rng
            )
            simulaciones["Goles"] = {
                "local": goles_local,
                "visita": goles_visita,
                "total": goles_local + goles_visita,
            }

        # ------------------------------------------------------- remates/corners
        remates_local = remates_visita = None
        for nombre in ("Remates totales", "Corners"):
            modelo = self.mercados.get(nombre)
            if modelo is None:
                continue
            lh, la = modelo.tasas(local, visitante)
            lh = lh * ritmo * gamma_factor(nombre)
            la = la * ritmo * gamma_factor(nombre)
            sh = _simular_conteo(lh, modelo.dispersion, rng)
            sa = _simular_conteo(la, modelo.dispersion, rng)
            simulaciones[nombre] = {
                "local": sh,
                "visita": sa,
                "total": sh + sa,
            }
            if nombre == "Remates totales":
                remates_local, remates_visita = sh, sa

        # ----------------------------------------------- remates a puerta
        if "Remates a puerta" in self.mercados:
            if remates_local is not None and remates_visita is not None:
                p_h = float(self.ratio_hst_local.get(local, self.ratio_hst_liga_local))
                p_a = float(self.ratio_hst_visita.get(visitante, self.ratio_hst_liga_visita))
                hst_h = rng.binomial(remates_local, np.clip(p_h, 0.02, 0.95))
                hst_a = rng.binomial(remates_visita, np.clip(p_a, 0.02, 0.95))
            else:
                modelo = self.mercados["Remates a puerta"]
                lh, la = modelo.tasas(local, visitante)
                lh = lh * ritmo * gamma_factor("Remates a puerta")
                la = la * ritmo * gamma_factor("Remates a puerta")
                hst_h = _simular_conteo(lh, modelo.dispersion, rng)
                hst_a = _simular_conteo(la, modelo.dispersion, rng)
            simulaciones["Remates a puerta"] = {
                "local": hst_h,
                "visita": hst_a,
                "total": hst_h + hst_a,
            }

        # ------------------------------------------------------- faltas/amarillas
        f_arbitro_faltas = self.factor_faltas(arbitro)
        f_arbitro_amarillas = self.factor_amarillas(arbitro)

        # Factor pequeño de las tarjetas según las faltas esperadas del partido.
        factor_faltas_tarjetas = 1.0
        modelo_faltas = self.mercados.get("Faltas")
        if modelo_faltas is not None and self.media_faltas_total > 0:
            fh, fa = modelo_faltas.tasas(local, visitante)
            faltas_partido = (fh + fa) * f_arbitro_faltas
            factor_faltas_tarjetas = float(
                np.clip((faltas_partido / self.media_faltas_total) ** 0.15, 0.75, 1.25)
            )

        for nombre in ("Faltas", "Tarjetas amarillas"):
            modelo = self.mercados.get(nombre)
            if modelo is None:
                continue
            lh, la = modelo.tasas(local, visitante)
            factor = 1.0
            if nombre == "Faltas":
                factor = f_arbitro_faltas
            else:
                factor = f_arbitro_amarillas * factor_faltas_tarjetas
            # El ritmo entra suave para que faltas/amarillas también covaríen
            # con el resto de conteos sin dominar su distribución.
            lh = lh * (ritmo ** 0.35) * gamma_factor(nombre) * factor
            la = la * (ritmo ** 0.35) * gamma_factor(nombre) * factor
            sh = _simular_conteo(lh, modelo.dispersion, rng)
            sa = _simular_conteo(la, modelo.dispersion, rng)
            simulaciones[nombre] = {
                "local": sh,
                "visita": sa,
                "total": sh + sa,
            }

        # ------------------------------------------------------------ resultados
        mercados_salida: dict[str, dict] = {}
        for nombre, spec in MERCADOS.items():
            if nombre == "Ambos marcan":
                continue
            sim = simulaciones.get(nombre)
            if sim is None:
                continue
            lineas = {
                float(linea): _prob_linea(sim["total"], float(linea))
                for linea in spec["lineas"]
            }
            mercados_salida[nombre] = {
                "lineas": lineas,
                "media_local": float(sim["local"].mean()),
                "media_visita": float(sim["visita"].mean()),
                "media_total": float(sim["total"].mean()),
            }
            if nombre in LINEAS_EQUIPO:
                mercados_salida[nombre]["equipos"] = {
                    "local": {
                        float(linea): _prob_linea(sim["local"], float(linea))
                        for linea in LINEAS_EQUIPO[nombre]
                    },
                    "visita": {
                        float(linea): _prob_linea(sim["visita"], float(linea))
                        for linea in LINEAS_EQUIPO[nombre]
                    },
                }

        btts = None
        uno_x2 = None
        if goles_local is not None and goles_visita is not None:
            btts = _prob_btts(goles_local, goles_visita)
            uno_x2 = _prob_1x2(goles_local, goles_visita)
            if "Goles" in mercados_salida:
                mercados_salida["Goles"]["btts"] = btts
                mercados_salida["Goles"]["1x2"] = uno_x2

        return {
            "local": local,
            "visitante": visitante,
            "n_sim": n,
            "semilla": int(self.config.semilla if semilla is None else semilla),
            "rho": float(self.rho),
            "fecha_ref": self.fecha_ref,
            "mercados": mercados_salida,
            "simulaciones": simulaciones,
            "btts": btts,
            "1x2": uno_x2,
            "tasas": self.tasas_esperadas(local, visitante, arbitro),
            "arbitro": arbitro,
        }


# --------------------------------------------------------------------------------------
# Limpieza y estimación
# --------------------------------------------------------------------------------------


def _preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Copia con fechas y columnas de conteo numéricas."""
    out = df.copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    for col in _TODAS_COLUMNAS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "HomeTeam" in out.columns:
        out["HomeTeam"] = out["HomeTeam"].astype(str)
    if "AwayTeam" in out.columns:
        out["AwayTeam"] = out["AwayTeam"].astype(str)
    if "Referee" in out.columns:
        out["Referee"] = out["Referee"].astype(str).replace({"nan": np.nan, "None": np.nan})
    return out


def _filtrar_corte(df: pd.DataFrame, fecha_corte: pd.Timestamp | str | None) -> pd.DataFrame:
    if fecha_corte is None:
        return df
    corte = pd.Timestamp(fecha_corte)
    if "Date" not in df.columns:
        return df
    return df.loc[df["Date"].notna() & (df["Date"] < corte)].copy()


def _pesos(
    fechas: pd.Series | Sequence, ref: pd.Timestamp | None, vida_media_dias: float
) -> np.ndarray:
    """Pesos exponenciales ``w = exp(-ln(2)·días / vida_media)``."""
    f = pd.to_datetime(pd.Series(fechas), errors="coerce")
    if ref is None or f.isna().all():
        return np.ones(len(f), dtype=float)
    dias = (pd.Timestamp(ref) - f).dt.total_seconds().to_numpy(dtype=float) / 86400.0
    dias = np.where(np.isfinite(dias), np.maximum(dias, 0.0), 0.0)
    w = np.exp(-math.log(2.0) * dias / max(float(vida_media_dias), 1e-9))
    if not np.isfinite(w).any() or float(np.nansum(w)) <= 0:
        return np.ones(len(f), dtype=float)
    return w


def _media_pond(valores: pd.Series | Sequence, pesos: Sequence | None = None) -> float:
    v = pd.to_numeric(pd.Series(valores), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(v)
    if not mask.any():
        return float("nan")
    if pesos is None:
        return float(v[mask].mean())
    w = np.asarray(pesos, dtype=float)[mask]
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if float(w.sum()) <= 0:
        return float(v[mask].mean())
    return float((v[mask] * w).sum() / w.sum())


def _varianza_pond(valores: Sequence, media: float, pesos: Sequence | None = None) -> float:
    v = pd.to_numeric(pd.Series(valores), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(v) & np.isfinite(media)
    if not mask.any():
        return float("nan")
    if pesos is None:
        return float(v[mask].var())
    w = np.asarray(pesos, dtype=float)[mask]
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if float(w.sum()) <= 0:
        return float(v[mask].var())
    return float(((v[mask] - media) ** 2 * w).sum() / w.sum())


def _ratio_suavizado(
    valores: Sequence,
    pesos: Sequence,
    media_liga: float,
    n: int,
    k: float,
) -> float:
    if n <= 0 or media_liga <= 0:
        return 1.0
    media = _media_pond(valores, pesos)
    if not math.isfinite(media) or media <= 0:
        return 1.0
    bruto = float(media) / float(media_liga)
    # tasa_final = (n·tasa_equipo + k·tasa_liga) / (n+k)
    return float((n * bruto + k) / (n + k))


def _ajustar_mercado(
    df: pd.DataFrame,
    nombre: str,
    config: ConfigMC,
    fecha_corte: pd.Timestamp | None,
) -> ModeloFuerzas | None:
    spec = MERCADOS[nombre]
    col_h, col_a = spec["h"], spec["a"]
    if col_h not in df.columns or col_a not in df.columns:
        return None
    sub = df.dropna(subset=[col_h, col_a]).copy()
    if sub.empty:
        return None

    ref = fecha_corte
    if ref is None and "Date" in sub.columns and sub["Date"].notna().any():
        ref = pd.Timestamp(sub["Date"].max())
    w = _pesos(sub["Date"], ref, config.vida_media_dias) if "Date" in sub.columns else np.ones(len(sub))

    media_local = _media_pond(sub[col_h], w)
    media_visita = _media_pond(sub[col_a], w)
    if not math.isfinite(media_local) or media_local <= 0:
        media_local = _media_pond(sub[col_h], None)
    if not math.isfinite(media_visita) or media_visita <= 0:
        media_visita = _media_pond(sub[col_a], None)
    if not math.isfinite(media_local) or media_local <= 0:
        return None
    if not math.isfinite(media_visita) or media_visita <= 0:
        return None

    k = float(config.shrinkage_k)
    modelo = ModeloFuerzas(
        mercado=nombre,
        col_h=col_h,
        col_a=col_a,
        media_local=float(media_local),
        media_visita=float(media_visita),
    )
    local = sub["HomeTeam"].astype(str)
    visi = sub["AwayTeam"].astype(str)
    equipos = sorted(set(local) | set(visi))

    for equipo in equipos:
        es_local = (local == equipo).to_numpy()
        es_visita = (visi == equipo).to_numpy()
        n_l = int(es_local.sum())
        n_v = int(es_visita.sum())
        modelo.n_local[equipo] = n_l
        modelo.n_visita[equipo] = n_v
        modelo.ataque_local[equipo] = _ratio_suavizado(
            sub.loc[es_local, col_h], w[es_local], media_local, n_l, k
        )
        modelo.defensa_local[equipo] = _ratio_suavizado(
            sub.loc[es_local, col_a], w[es_local], media_visita, n_l, k
        )
        modelo.ataque_visita[equipo] = _ratio_suavizado(
            sub.loc[es_visita, col_a], w[es_visita], media_visita, n_v, k
        )
        modelo.defensa_visita[equipo] = _ratio_suavizado(
            sub.loc[es_visita, col_h], w[es_visita], media_local, n_v, k
        )

    # Dispersión binomial negativa por momentos sobre los conteos históricos.
    valores = np.concatenate(
        [sub[col_h].to_numpy(dtype=float), sub[col_a].to_numpy(dtype=float)]
    )
    pesos = np.concatenate([w, w])
    mu = _media_pond(valores, pesos)
    var = _varianza_pond(valores, mu, pesos)
    if (
        len(valores) >= int(config.dispersion_min_partidos) * 2
        and math.isfinite(mu)
        and math.isfinite(var)
        and var > mu * 1.01
    ):
        tamaño = (mu * mu) / (var - mu)
        if math.isfinite(tamaño) and tamaño > 0:
            modelo.dispersion = max(float(tamaño), 0.2)
    return modelo


def _ajustar_ratios_hst(
    df: pd.DataFrame,
    config: ConfigMC,
    fecha_corte: pd.Timestamp | None,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Ratios remates a puerta / remates totales con shrinkage."""
    columnas = ("HS", "AS", "HST", "AST")
    if any(c not in df.columns for c in columnas):
        return {}, {}, 0.33, 0.33
    sub = df.dropna(subset=list(columnas)).copy()
    sub = sub[(sub["HS"] > 0) & (sub["AS"] > 0)]
    if sub.empty:
        return {}, {}, 0.33, 0.33
    ref = fecha_corte
    if ref is None and "Date" in sub.columns and sub["Date"].notna().any():
        ref = pd.Timestamp(sub["Date"].max())
    w = _pesos(sub["Date"], ref, config.vida_media_dias) if "Date" in sub.columns else np.ones(len(sub))

    media_hs = _media_pond(sub["HS"], w)
    media_as = _media_pond(sub["AS"], w)
    liga_h = _media_pond(sub["HST"], w) / media_hs if media_hs > 0 else 0.33
    liga_a = _media_pond(sub["AST"], w) / media_as if media_as > 0 else 0.33
    liga_h = float(np.clip(liga_h if math.isfinite(liga_h) else 0.33, 0.05, 0.90))
    liga_a = float(np.clip(liga_a if math.isfinite(liga_a) else 0.33, 0.05, 0.90))

    local = sub["HomeTeam"].astype(str)
    visi = sub["AwayTeam"].astype(str)
    k = float(config.shrinkage_k)
    ratio_local: dict[str, float] = {}
    ratio_visita: dict[str, float] = {}
    for equipo in sorted(set(local) | set(visi)):
        es_local = (local == equipo).to_numpy()
        es_visita = (visi == equipo).to_numpy()
        n_l = int(es_local.sum())
        n_v = int(es_visita.sum())
        if n_l:
            hs = _media_pond(sub.loc[es_local, "HS"], w[es_local])
            hst = _media_pond(sub.loc[es_local, "HST"], w[es_local])
            bruto = hst / hs if hs > 0 else liga_h
            ratio_local[equipo] = float(np.clip((n_l * bruto + k * liga_h) / (n_l + k), 0.05, 0.95))
        if n_v:
            as_ = _media_pond(sub.loc[es_visita, "AS"], w[es_visita])
            ast = _media_pond(sub.loc[es_visita, "AST"], w[es_visita])
            bruto = ast / as_ if as_ > 0 else liga_a
            ratio_visita[equipo] = float(np.clip((n_v * bruto + k * liga_a) / (n_v + k), 0.05, 0.95))
    return ratio_local, ratio_visita, liga_h, liga_a


def _ajustar_factor_arbitro(
    df: pd.DataFrame,
    col_h: str,
    col_a: str,
    config: ConfigMC,
    fecha_corte: pd.Timestamp | None,
) -> tuple[dict[str, float], float]:
    """Factor del árbitro sobre el total del mercado."""
    if "Referee" not in df.columns or col_h not in df.columns or col_a not in df.columns:
        return {}, 0.0
    sub = df.dropna(subset=["Referee", col_h, col_a]).copy()
    if sub.empty:
        return {}, 0.0
    sub["_total"] = sub[col_h] + sub[col_a]
    ref = fecha_corte
    if ref is None and "Date" in sub.columns and sub["Date"].notna().any():
        ref = pd.Timestamp(sub["Date"].max())
    sub["_w"] = _pesos(sub["Date"], ref, config.vida_media_dias) if "Date" in sub.columns else 1.0
    media_liga = _media_pond(sub["_total"], sub["_w"])
    if not math.isfinite(media_liga) or media_liga <= 0:
        return {}, 0.0
    k = float(config.shrinkage_k)
    factores: dict[str, float] = {}
    for arbitro, grupo in sub.groupby("Referee"):
        n = len(grupo)
        if n < 2:
            continue
        media = _media_pond(grupo["_total"], grupo["_w"])
        if not math.isfinite(media):
            continue
        factor = (n * (media / media_liga) + k) / (n + k)
        factores[str(arbitro)] = float(np.clip(factor, 0.60, 1.60))
    return factores, float(media_liga)


def _tau_dc(
    lh: np.ndarray, la: np.ndarray, x: np.ndarray, y: np.ndarray, rho: float
) -> np.ndarray:
    """Factor Dixon-Coles para 0-0, 1-0, 0-1 y 1-1."""
    tau = np.ones_like(lh, dtype=float)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    tau[m00] += -rho * lh[m00] * la[m00]
    tau[m01] += rho * lh[m01]
    tau[m10] += rho * la[m10]
    tau[m11] += -rho * lh[m11] * la[m11]
    return tau


def _estimar_rho(
    df: pd.DataFrame,
    modelo: ModeloFuerzas | None,
    config: ConfigMC,
) -> float:
    """Estima ``rho`` por máxima verosimilitud con las lambdas del modelo."""
    if modelo is None or "FTHG" not in df.columns or "FTAG" not in df.columns:
        return 0.0
    sub = df.dropna(subset=["FTHG", "FTAG"]).copy()
    if len(sub) < 20:
        return 0.0
    ah = sub["HomeTeam"].astype(str).map(modelo.ataque_local).fillna(1.0).to_numpy(float)
    dh = sub["HomeTeam"].astype(str).map(modelo.defensa_local).fillna(1.0).to_numpy(float)
    av = sub["AwayTeam"].astype(str).map(modelo.ataque_visita).fillna(1.0).to_numpy(float)
    dv = sub["AwayTeam"].astype(str).map(modelo.defensa_visita).fillna(1.0).to_numpy(float)
    lh = np.maximum(modelo.media_local * ah * dv, 1e-6)
    la = np.maximum(modelo.media_visita * av * dh, 1e-6)
    x = sub["FTHG"].to_numpy(float)
    y = sub["FTAG"].to_numpy(float)
    ref = pd.Timestamp(sub["Date"].max()) if "Date" in sub.columns and sub["Date"].notna().any() else None
    w = _pesos(sub["Date"], ref, config.vida_media_dias) if "Date" in sub.columns else np.ones(len(sub))
    log_factorial = gammaln(x + 1.0) + gammaln(y + 1.0)

    def nll(rho: float) -> float:
        tau = _tau_dc(lh, la, x, y, rho)
        tau = np.clip(tau, 1e-10, None)
        ll = w * (
            x * np.log(lh)
            - lh
            + y * np.log(la)
            - la
            - log_factorial
            + np.log(tau)
        )
        valor = -float(np.nansum(ll))
        return valor if math.isfinite(valor) else 1e12

    resultado = minimize_scalar(
        nll,
        bounds=(float(config.rho_min), float(config.rho_max)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    if not resultado.success or not math.isfinite(float(resultado.x)):
        return 0.0
    return float(np.clip(resultado.x, config.rho_min, config.rho_max))


def ajustar_competicion(
    df: pd.DataFrame,
    config: ConfigMC | None = None,
    fecha_corte: pd.Timestamp | str | None = None,
) -> ModeloCompeticion:
    """Ajusta todos los mercados con partidos anteriores a ``fecha_corte``.

    Si ``fecha_corte`` es ``None`` se usa toda la muestra.  Para un backtest
    walk-forward pásale la fecha del primer partido de la jornada a predecir:
    así no hay fugas de información.
    """
    config = config or ConfigMC()
    trabajo = _preparar(df)
    corte = pd.Timestamp(fecha_corte) if fecha_corte is not None else None
    trabajo = _filtrar_corte(trabajo, corte)
    if trabajo.empty:
        raise ValueError("No hay partidos para ajustar el modelo Monte Carlo.")

    mercados: dict[str, ModeloFuerzas] = {}
    for nombre in MERCADOS:
        modelo = _ajustar_mercado(trabajo, nombre, config, corte)
        if modelo is not None:
            mercados[nombre] = modelo
    if not mercados:
        raise ValueError("No hay columnas de mercados suficientes para ajustar el modelo.")

    rho = _estimar_rho(trabajo, mercados.get("Goles"), config)
    ratio_l, ratio_v, liga_l, liga_v = _ajustar_ratios_hst(trabajo, config, corte)
    factores_faltas, media_faltas = _ajustar_factor_arbitro(
        trabajo, "HF", "AF", config, corte
    )
    factores_amarillas, _ = _ajustar_factor_arbitro(trabajo, "HY", "AY", config, corte)

    fecha_ref = corte
    if fecha_ref is None and "Date" in trabajo.columns and trabajo["Date"].notna().any():
        fecha_ref = pd.Timestamp(trabajo["Date"].max())

    equipos = tuple(
        sorted(
            set(trabajo["HomeTeam"].astype(str))
            | set(trabajo["AwayTeam"].astype(str))
        )
    )
    return ModeloCompeticion(
        config=config,
        mercados=mercados,
        rho=rho,
        ratio_hst_local=ratio_l,
        ratio_hst_visita=ratio_v,
        ratio_hst_liga_local=liga_l,
        ratio_hst_liga_visita=liga_v,
        factor_arbitro_faltas=factores_faltas,
        factor_arbitro_amarillas=factores_amarillas,
        media_faltas_total=media_faltas,
        fecha_ref=fecha_ref,
        equipos=equipos,
    )


def simular_partido(
    df: pd.DataFrame,
    local: str,
    visitante: str,
    *,
    config: ConfigMC | None = None,
    fecha_corte: pd.Timestamp | str | None = None,
    arbitro: str | None = None,
    n_sim: int | None = None,
    semilla: int | None = None,
) -> dict:
    """Ajusta el modelo y simula un partido (atajo para la interfaz)."""
    cfg = config or ConfigMC()
    if n_sim is not None:
        cfg = ConfigMC(
            n_sim=n_sim,
            semilla=cfg.semilla if semilla is None else int(semilla),
            vida_media_dias=cfg.vida_media_dias,
            shrinkage_k=cfg.shrinkage_k,
            max_goles=cfg.max_goles,
            sigma_latente=cfg.sigma_latente,
            dispersion_min_partidos=cfg.dispersion_min_partidos,
            rho_min=cfg.rho_min,
            rho_max=cfg.rho_max,
            gamma_shape=dict(cfg.gamma_shape),
        )
    modelo = ajustar_competicion(df, cfg, fecha_corte=fecha_corte)
    return modelo.simular(
        local, visitante, arbitro=arbitro, n_sim=n_sim, semilla=semilla
    )


# --------------------------------------------------------------------------------------
# Distribuciones y probabilidades
# --------------------------------------------------------------------------------------


def _simular_conteo(
    medias: np.ndarray, dispersion: float | None, rng: np.random.Generator
) -> np.ndarray:
    medias = np.clip(np.asarray(medias, dtype=float), 1e-6, None)
    if dispersion is None or not math.isfinite(float(dispersion)) or dispersion <= 0:
        return rng.poisson(medias)
    p = float(dispersion) / (float(dispersion) + medias)
    return rng.negative_binomial(float(dispersion), p)


def _simular_dixon_coles(
    lh: np.ndarray,
    la: np.ndarray,
    rho: float,
    max_goles: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simula marcadores exactos con la corrección Dixon-Coles."""
    lh = np.clip(np.asarray(lh, dtype=float), 1e-6, 30.0)
    la = np.clip(np.asarray(la, dtype=float), 1e-6, 30.0)
    n = lh.size
    # Para N grande se trocea y así la matriz (n × 11 × 11) no dispara la RAM.
    if n > 25_000:
        partes_h: list[np.ndarray] = []
        partes_a: list[np.ndarray] = []
        for inicio in range(0, n, 20_000):
            h, a = _simular_dixon_coles(
                lh[inicio : inicio + 20_000],
                la[inicio : inicio + 20_000],
                rho,
                max_goles,
                rng,
            )
            partes_h.append(h)
            partes_a.append(a)
        return np.concatenate(partes_h), np.concatenate(partes_a)
    x = np.arange(max_goles + 1, dtype=int)
    ph = poisson.pmf(x[None, :], lh[:, None])
    pa = poisson.pmf(x[None, :], la[:, None])
    matriz = ph[:, :, None] * pa[:, None, :]

    # Corrección Dixon-Coles en las cuatro celdas bajas.
    tau00 = np.clip(1.0 - rho * lh * la, 1e-12, None)
    tau01 = np.clip(1.0 + rho * lh, 1e-12, None)
    tau10 = np.clip(1.0 + rho * la, 1e-12, None)
    tau11 = tau00
    matriz[:, 0, 0] *= tau00
    matriz[:, 0, 1] *= tau01
    matriz[:, 1, 0] *= tau10
    matriz[:, 1, 1] *= tau11

    suma = matriz.sum(axis=(1, 2), keepdims=True)
    matriz /= np.clip(suma, 1e-15, None)
    plano = matriz.reshape(n, -1)
    cdf = np.cumsum(plano, axis=1)
    cdf[:, -1] = 1.0
    u = rng.random(n)
    indice = (cdf < u[:, None]).sum(axis=1)
    indice = np.minimum(indice, plano.shape[1] - 1)
    ancho = max_goles + 1
    return indice // ancho, indice % ancho


def _cuota(p: float) -> float:
    return float("inf") if p <= 0 else 1.0 / float(p)


def _prob_linea(total: np.ndarray, linea: float) -> dict[str, float]:
    total = np.asarray(total, dtype=float)
    over = float((total > linea).mean())
    under = float((total < linea).mean())
    push = float((total == linea).mean())
    return {
        "over": over,
        "under": under,
        "push": push,
        "cuota_over": _cuota(over),
        "cuota_under": _cuota(under),
    }


def prob_linea(valores: np.ndarray, linea: float) -> dict[str, float]:
    """Probabilidades Over/Under/Push y cuotas justas de una línea.

    Es la versión pública de :func:`_prob_linea` para que la interfaz pueda
    recalcular mercados por equipo a partir de una simulación ya guardada.
    """
    return _prob_linea(valores, linea)


def _prob_btts(gh: np.ndarray, ga: np.ndarray) -> dict[str, float]:
    si = float(((gh > 0) & (ga > 0)).mean())
    no = 1.0 - si
    return {"si": si, "no": no, "cuota_si": _cuota(si), "cuota_no": _cuota(no)}


def _prob_1x2(gh: np.ndarray, ga: np.ndarray) -> dict[str, float]:
    local = float((gh > ga).mean())
    empate = float((gh == ga).mean())
    visita = float((gh < ga).mean())
    return {
        "local": local,
        "empate": empate,
        "visitante": visita,
        "cuota_local": _cuota(local),
        "cuota_empate": _cuota(empate),
        "cuota_visitante": _cuota(visita),
    }


# --------------------------------------------------------------------------------------
# Salida / exportación
# --------------------------------------------------------------------------------------


def resultado_a_dataframe(resultado: Mapping) -> pd.DataFrame:
    """Convierte el diccionario de :meth:`ModeloCompeticion.simular` en filas.

    Una fila por mercado/línea; los mercados sin línea (ambos marcan) llevan
    ``Linea = NaN``.  Es el formato que se exporta a CSV.
    """
    filas: list[dict] = []
    for mercado, datos in (resultado.get("mercados") or {}).items():
        for linea, probs in (datos.get("lineas") or {}).items():
            filas.append(
                {
                    "Mercado": mercado,
                    "Linea": float(linea),
                    "Over": probs["over"],
                    "Under": probs["under"],
                    "Push": probs.get("push", 0.0),
                    "Cuota_over": probs["cuota_over"],
                    "Cuota_under": probs["cuota_under"],
                    "BTTS_si": np.nan,
                    "BTTS_no": np.nan,
                }
            )
        for lado, sufijo in (("local", "local"), ("visita", "visitante")):
            for linea, probs in ((datos.get("equipos") or {}).get(lado) or {}).items():
                filas.append(
                    {
                        "Mercado": f"{mercado} {sufijo}",
                        "Linea": float(linea),
                        "Over": probs["over"],
                        "Under": probs["under"],
                        "Push": probs.get("push", 0.0),
                        "Cuota_over": probs["cuota_over"],
                        "Cuota_under": probs["cuota_under"],
                        "BTTS_si": np.nan,
                        "BTTS_no": np.nan,
                    }
                )
        btts = datos.get("btts") or (resultado.get("btts") if mercado == "Goles" else None)
        if btts:
            filas.append(
                {
                    "Mercado": "Ambos marcan",
                    "Linea": np.nan,
                    "Over": np.nan,
                    "Under": np.nan,
                    "Push": np.nan,
                    "Cuota_over": np.nan,
                    "Cuota_under": np.nan,
                    "BTTS_si": btts["si"],
                    "BTTS_no": btts["no"],
                }
            )
        uno = datos.get("1x2")
        if uno:
            filas.append(
                {
                    "Mercado": "1X2",
                    "Linea": np.nan,
                    "Over": uno["local"],
                    "Under": uno["visitante"],
                    "Push": uno["empate"],
                    "Cuota_over": uno["cuota_local"],
                    "Cuota_under": uno["cuota_visitante"],
                    "BTTS_si": np.nan,
                    "BTTS_no": np.nan,
                }
            )
    salida = pd.DataFrame(filas)
    if not salida.empty:
        columnas = [
            "Mercado", "Linea", "Over", "Under", "Push",
            "Cuota_over", "Cuota_under", "BTTS_si", "BTTS_no",
        ]
        salida = salida.loc[:, columnas]
    return salida


def exportar_csv(resultado: Mapping, ruta: str | Path) -> Path:
    """Guarda el resultado en CSV (UTF-8 con BOM para Excel)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    resultado_a_dataframe(resultado).to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta
