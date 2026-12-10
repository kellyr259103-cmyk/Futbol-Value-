"""Fase 2 — Modelos de predicción.

Dos familias:

1. **Dixon-Coles** para goles de equipo (1X2, O/U, BTTS, AH):

       λ_local  = exp(μ + γ + α_local + β_visitante)   γ = ventaja local
       λ_visita = exp(μ + α_visitante + β_local)       μ = media base

       P(x, y) ∝ Pois(x; λ_local) · Pois(y; λ_visita) · τ(x, y)

   con la corrección de marcadores bajos (Dixon & Coles, 1997):

       τ(0,0) = 1 − λ_l·λ_v·ρ      τ(1,1) = 1 − λ_l·λ_v·ρ
       τ(0,1) = 1 + λ_l·ρ          τ(1,0) = 1 + λ_v·ρ      τ(otros) = 1

   La verosimilitud se pondera con decaimiento temporal
   ``w_j = exp(−ξ·días)`` (ξ configurable, 0.0018/día por defecto) y se
   restringe ``Σᵢ≠ref αᵢ = 0`` (el equipo de referencia absorbe el sesgo).
   El ajuste es maximización de verosimilitud por L-BFGS-B con gradiente
   analítico.

2. **Binomial Negativa / Poisson** para corners, faltas, tarjetas, remates
   y tiros a puerta, con
   **parámetros de ataque y defensa por equipo** (mismo espíritu que
   Dixon-Coles: ``μ = media_liga · ataque_propio · defensa_rival``, ver
   ``ratings.FuerzasConteo``) más el **factor del árbitro** como
   multiplicador adicional. La dispersión ``r`` se estima de los datos por
   momentos:

       E[(y − μ)²] = μ + μ²/r   ⇒   r̂ = Σ μᵢ² / Σ[(yᵢ − μᵢ)² − μᵢ]

   si el denominador no es positivo (varianza ≤ media) se usa Poisson.

Ambos modelos guardan ``n_efectivo`` (tamaño de Kish de los pesos de
decaimiento, ``(Σw)²/Σw²``) que usa el **Kelly robusto** de ``value`` para
reducir el stake según la incertidumbre de ``p``.

``ConjuntoModelos`` precalcula además el **factor de contexto** de la liga
(ver ``contexto``): rivalidad cara a cara e importancia de la tabla, que la
UI multiplica sobre las medias de conteos (tarjetas > faltas > corners;
goles intactos).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom, poisson

from . import contexto as contexto_mod
from . import league_stats
from . import ratings

XI_DEFECTO = 0.0018
MAX_GOLES = 10
LOG_FACTORIAL = gammaln(np.arange(MAX_GOLES + 2) + 1)
"""``LOG_FACTORIAL[x] = log(x!)`` (``gammaln(x+1)``); indexar en ``x`` sin más."""


# --------------------------------------------------------------------------------------
# Dixon-Coles
# --------------------------------------------------------------------------------------


@dataclass
class DixonColes:
    """Modelo Dixon-Coles de goles con decaimiento temporal.

    Parámetros: ``α`` (ataque), ``β`` (defensa), ``μ`` (media base), ``γ``
    (ventaja local) y ``ρ`` (corrección de marcadores bajos). Ver docstring
    del módulo.
    """

    xi: float = XI_DEFECTO
    max_goles: int = MAX_GOLES
    max_iter: int = 200
    rho_min: float = -0.3
    rho_max: float = 0.3
    rho_inicial: float = -0.1

    # parámetros ajustados
    equipos: list[str] = field(default_factory=list)
    alfa: np.ndarray = field(default_factory=lambda: np.zeros(0))
    beta: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mu: float = 0.0
    ventaja_local: float = 0.0
    rho: float = 0.0
    referencia: int = -1
    fecha_corte: pd.Timestamp | None = None
    n_partidos: int = 0
    n_efectivo: float = 0.0
    """Tamaño de Kish de los pesos de decaimiento ``(Σw)²/Σw²`` (Kelly robusto)."""
    log_verosimilitud: float = float("nan")
    n_iteraciones: int = 0
    exito: bool = False
    media_liga_local: float = float("nan")
    """Media de goles del local usada como valor inicial de μ/γ (de league_stats)."""
    media_liga_visita: float = float("nan")
    """Media de goles del visitante usada como valor inicial de μ/γ."""
    coherencia: dict[str, Any] = field(default_factory=dict)
    """Verificación de que los λ ajustados son coherentes con la media de liga:
    ``{"lambda_local", "lambda_visita", "ratio_local", "ratio_visita", "ok"}``."""

    FALLO_AJUSTE: ClassVar[float] = 1e12
    """Valor de retorno cuando la verosimilitud no es finita (ajuste fallido)."""

    # ---------------------------------------------------------------- construcción
    @classmethod
    def desde_datos(
        cls,
        df: pd.DataFrame,
        *,
        xi: float = XI_DEFECTO,
        equipo_local: str = "HomeTeam",
        equipo_visitante: str = "AwayTeam",
        goles_local: str = "FTHG",
        goles_visita: str = "FTAG",
        fecha: str = "Date",
        inicio: tuple[np.ndarray, tuple[str, ...]] | None = None,
        medias_liga: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> "DixonColes":
        """Ajusta el modelo a un DataFrame de partidos (sin datos futuros).

        ``inicio`` (salida de :meth:`exportar_theta`) permite un arranque en
        caliente reutilizando los parámetros de un entrenamiento anterior —
        imprescindible para que el walk-forward sea rápido.

        ``medias_liga=(local, visita)`` inyecta la media de goles de la liga
        (de ``league_stats``); si no se indica se estima de la muestra.
        """
        return cls(xi=xi, **kwargs).ajustar(
            df,
            equipo_local=equipo_local,
            equipo_visitante=equipo_visitante,
            goles_local=goles_local,
            goles_visita=goles_visita,
            fecha=fecha,
            inicio=inicio,
            medias_liga=medias_liga,
        )

    def ajustar(
        self,
        df: pd.DataFrame,
        *,
        equipo_local: str = "HomeTeam",
        equipo_visitante: str = "AwayTeam",
        goles_local: str = "FTHG",
        goles_visita: str = "FTAG",
        fecha: str = "Date",
        inicio: tuple[np.ndarray, tuple[str, ...]] | None = None,
        medias_liga: tuple[float, float] | None = None,
    ) -> "DixonColes":
        """Maximiza la verosimilitud ponderada por ``exp(−ξ·días)``.

        La **media de liga** entra como valor inicial de ``μ``/``γ`` (si no se
        inyecta, se calcula con ``league_stats.medias_muestra``) y tras el
        ajuste se verifica la coherencia ``λ̄ ≈ media_de_liga``.
        """
        datos = df[[fecha, equipo_local, equipo_visitante, goles_local, goles_visita]].copy()
        datos[goles_local] = pd.to_numeric(datos[goles_local], errors="coerce")
        datos[goles_visita] = pd.to_numeric(datos[goles_visita], errors="coerce")
        datos = datos.dropna(subset=[goles_local, goles_visita, equipo_local, equipo_visitante])
        if datos.empty:
            raise ValueError("No hay partidos válidos para ajustar Dixon-Coles.")
        datos = datos.sort_values(fecha).reset_index(drop=True)

        self.equipos = sorted(set(datos[equipo_local].astype(str)) | set(datos[equipo_visitante].astype(str)))
        indice = {e: i for i, e in enumerate(self.equipos)}
        h = datos[equipo_local].astype(str).map(indice).to_numpy()
        a = datos[equipo_visitante].astype(str).map(indice).to_numpy()
        x = datos[goles_local].astype(int).to_numpy()
        y = datos[goles_visita].astype(int).to_numpy()
        x = np.clip(x, 0, self.max_goles)
        y = np.clip(y, 0, self.max_goles)
        fechas = pd.to_datetime(datos[fecha])
        self.fecha_corte = fechas.max()
        self.n_partidos = len(datos)
        w = ratings.pesos_decaimiento(fechas, self.xi, ref=self.fecha_corte)
        # muestras efectivas (Kish) de los pesos: nº de partidos "equivalentes"
        suma_w = float(np.sum(w))
        self.n_efectivo = (suma_w * suma_w) / float(np.sum(w * w)) if w.size and np.sum(w * w) > 0 else 0.0

        # media de liga (valores iniciales de μ/γ): inyectada o de la muestra
        if medias_liga is not None and all(
            math.isfinite(float(v)) and float(v) > 0 for v in medias_liga
        ):
            ml, mv = float(medias_liga[0]), float(medias_liga[1])
        else:
            m = league_stats.medias_muestra(
                datos, "goles", xi=self.xi, fecha=fecha, fecha_corte=None
            )
            ml, mv = m.media_local, m.media_visitante
        ml = max(ml, 1e-6)
        mv = max(mv, 1e-6)
        self.media_liga_local, self.media_liga_visita = ml, mv

        # equipo de referencia = el que más partidos disputa (siempre observado)
        apariciones = np.bincount(np.concatenate([h, a]), minlength=len(self.equipos))
        self.referencia = int(np.argmax(apariciones))
        libres = [i for i in range(len(self.equipos)) if i != self.referencia]

        a0, b0, mu0, gamma0 = ratings.fuerzas_iniciales_goles(datos, xi=self.xi, fecha=fecha,
                                                      equipo_local=equipo_local,
                                                      equipo_visitante=equipo_visitante,
                                                      goles_local=goles_local, goles_visita=goles_visita,
                                                      medias_liga=(ml, mv))
        alfa_init = np.array([a0.get(e, 0.0) for e in self.equipos], dtype=float)
        beta_init = np.array([b0.get(e, 0.0) for e in self.equipos], dtype=float)
        # La parametrización fija la referencia como −Σ(libres): exige Σα = Σβ = 0.
        # Centramos aquí y compensamos μ (λ intactas). Sin esto la referencia arranca
        # desplazada (p. ej. α = +7 ⇒ λ = 10⁴), τ sale negativa, el gradiente se
        # desborda y el optimizador no da ni un paso (n_iter = 0): el modelo queda
        # sin ajustar y la matriz de marcadores cae al fallback uniforme.
        media_a = float(alfa_init.mean()) if alfa_init.size else 0.0
        media_b = float(beta_init.mean()) if beta_init.size else 0.0
        if media_a != 0.0:
            alfa_init = alfa_init - media_a
            mu0 = float(mu0) + media_a
        if media_b != 0.0:
            beta_init = beta_init - media_b
            mu0 = float(mu0) + media_b
        k = len(libres)
        limites = ([(-3.0, 3.0)] * k) + ([(-3.0, 3.0)] * k) + [
            (-2.0, 3.0),  # μ (media base)
            (-2.0, 3.0),  # γ (ventaja local)
            (self.rho_min, self.rho_max),
        ]

        # arranque en caliente si los parámetros previos corresponden a los mismos equipos
        theta0 = None
        if inicio is not None and len(inicio) == 2:
            previo, equipos_previos = inicio
            if previo is not None and tuple(equipos_previos) == tuple(self.equipos) and len(previo) == 2 * k + 3:
                theta0 = np.array(
                    [np.clip(v, lo, hi) for v, (lo, hi) in zip(np.asarray(previo, dtype=float), limites)],
                    dtype=float,
                )
        if theta0 is None:
            theta0 = np.concatenate(
                [alfa_init[libres], beta_init[libres], [mu0, gamma0, self.rho_inicial]]
            )

        datos_arr = (h, a, x, y, w, libres, k)
        resultado = minimize(
            fun=lambda t: self._valor_gradiente(t, datos_arr),
            x0=theta0,
            jac=True,
            method="L-BFGS-B",
            bounds=limites,
            options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-6},
        )
        self._desempaquetar(resultado.x, k, libres)
        self.log_verosimilitud = -float(resultado.fun)
        self.n_iteraciones = int(getattr(resultado, "nit", 0))
        # un log-v igual al sentinela de fallo (o peor) no es un ajuste válido
        self.exito = bool(
            np.isfinite(self.log_verosimilitud) and self.log_verosimilitud > -self.FALLO_AJUSTE / 2
        )
        self.coherencia = self._coherencia_liga(h, a, w, ml, mv)
        self._theta_ajuste = np.asarray(resultado.x, dtype=float)
        return self

    def _coherencia_liga(
        self,
        h: np.ndarray,
        a: np.ndarray,
        w: np.ndarray,
        media_local: float,
        media_visita: float,
    ) -> dict[str, Any]:
        """Verifica que los λ ajustados son coherentes con la media de liga.

        La ecuación de primer orden de μ (y de γ) iguala la media ponderada
        de goles observados con la de los λ ajustados, así que
        ``λ̄ / media_liga ≈ 1`` cuando el ajuste converge. Se registra para
        auditarlo en la UI (``ok`` si ambas razones caen en ``[0.75, 1.25]``).
        """
        if not self.exito or w.size == 0 or w.sum() <= 0:
            return {
                "lambda_local": float("nan"),
                "lambda_visita": float("nan"),
                "ratio_local": float("nan"),
                "ratio_visita": float("nan"),
                "ok": False,
            }
        lh = np.exp(self.mu + self.ventaja_local + self.alfa[h] + self.beta[a])
        la = np.exp(self.mu + self.alfa[a] + self.beta[h])
        lambda_local = float(np.sum(w * lh) / np.sum(w))
        lambda_visita = float(np.sum(w * la) / np.sum(w))
        r_l = lambda_local / max(media_local, 1e-6)
        r_v = lambda_visita / max(media_visita, 1e-6)
        ok = bool(
            math.isfinite(r_l) and math.isfinite(r_v) and 0.75 <= r_l <= 1.25 and 0.75 <= r_v <= 1.25
        )
        return {
            "lambda_local": lambda_local,
            "lambda_visita": lambda_visita,
            "ratio_local": float(r_l),
            "ratio_visita": float(r_v),
            "ok": ok,
        }

    def exportar_theta(self) -> np.ndarray | None:
        """Vector de parámetros del último ajuste (para reiniciar otro modelo).

        Útil en el walk-forward: el siguiente entrenamiento arranca desde
        aquí si los equipos coinciden (:meth:`desde_datos` con ``inicio=``).
        """
        t = getattr(self, "_theta_ajuste", None)
        return None if t is None else np.array(t, copy=True)

    # ---------------------------------------------------------------- utilidades
    def _desempaquetar(self, theta: np.ndarray, k: int, libres: list[int]) -> None:
        n = len(self.equipos)
        alfa = np.zeros(n)
        beta = np.zeros(n)
        alfa[libres] = theta[:k]
        beta[libres] = theta[k : 2 * k]
        alfa[self.referencia] = -float(theta[:k].sum())
        beta[self.referencia] = -float(theta[k : 2 * k].sum())
        self.alfa, self.beta = alfa, beta
        self.mu = float(theta[2 * k])
        self.ventaja_local = float(theta[2 * k + 1])
        self.rho = float(theta[2 * k + 2])

    def _desempaquetar_gradiente(self, grad: np.ndarray, k: int, libres: list[int]) -> np.ndarray:
        """Propaga el gradiente a través de la restricción α_ref = −Σ α_libres."""
        n = len(self.equipos)
        salida = np.zeros(2 * n + 3)
        g_alfa = np.zeros(n)
        g_beta = np.zeros(n)
        g_alfa[libres] = grad[:k]
        g_beta[libres] = grad[k : 2 * k]
        g_alfa[self.referencia] = -float(grad[:k].sum())
        g_beta[self.referencia] = -float(grad[k : 2 * k].sum())
        salida[:n] = g_alfa
        salida[n : 2 * n] = g_beta
        salida[2 * n] = grad[2 * k]
        salida[2 * n + 1] = grad[2 * k + 1]
        salida[2 * n + 2] = grad[2 * k + 2]
        return salida

    def _tau_componentes(
        self, lh: np.ndarray, la: np.ndarray, x: np.ndarray, y: np.ndarray, rho: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Devuelve ``τ``, ``∂τ/∂λ_local`` y ``∂τ/∂λ_visita`` por partido."""
        n = x.size
        tau = np.ones(n)
        d_h = np.zeros(n)
        d_a = np.zeros(n)
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)
        comun = -rho * lh * la
        tau[m00] += comun[m00]
        tau[m11] += comun[m11]
        d_h[m00] = -la[m00] * rho
        d_a[m00] = -lh[m00] * rho
        tau[m01] += rho * lh[m01]
        d_h[m01] = rho
        tau[m10] += rho * la[m10]
        d_a[m10] = rho
        d_h[m11] = -la[m11] * rho
        d_a[m11] = -lh[m11] * rho
        return tau, d_h, d_a

    def _valor_gradiente(self, theta: np.ndarray, datos: tuple) -> tuple[float, np.ndarray]:
        """(-log-verosimilitud, gradiente) analítico de Dixon-Coles."""
        h, a, x, y, w, libres, k = datos
        n = len(self.equipos)
        alfa = np.zeros(n)
        beta = np.zeros(n)
        alfa[libres] = theta[:k]
        beta[libres] = theta[k : 2 * k]
        alfa[self.referencia] = -float(theta[:k].sum())
        beta[self.referencia] = -float(theta[k : 2 * k].sum())
        mu = float(theta[2 * k])
        gamma = float(theta[2 * k + 1])
        rho = float(theta[2 * k + 2])

        lh_pre = np.exp(mu + gamma + alfa[h] + beta[a])
        la_pre = np.exp(mu + alfa[a] + beta[h])
        # En la región recortada la verosimilitud es plana: el gradiente real es 0.
        # (Si no, dividir por τ ≈ 1e-10 desborda el gradiente y la búsqueda de
        # línea de L-BFGS-B aborta sin iterar.)
        lh_ok = (lh_pre > 1e-9) & (lh_pre < 50.0)
        la_ok = (la_pre > 1e-9) & (la_pre < 50.0)
        lh = np.clip(lh_pre, 1e-9, 50.0)
        la = np.clip(la_pre, 1e-9, 50.0)

        tau, d_tau_h, d_tau_a = self._tau_componentes(lh, la, x, y, rho)
        tau_ok = tau > 1e-10
        tau = np.where(tau_ok, tau, 1e-10)
        d_tau_h = np.where(tau_ok, d_tau_h, 0.0)
        d_tau_a = np.where(tau_ok, d_tau_a, 0.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            ll_local = x * np.log(lh) - lh - LOG_FACTORIAL[x]
            ll_visita = y * np.log(la) - la - LOG_FACTORIAL[y]
        ll = w * (ll_local + ll_visita + np.log(tau))
        nll = -float(ll.sum())
        if not math.isfinite(nll):
            return self.FALLO_AJUSTE, np.zeros(theta.shape)

        # derivadas "por partido" respecto a cada lambda
        dlog_h = x / lh - 1.0 + d_tau_h / tau
        dlog_a = y / la - 1.0 + d_tau_a / tau
        g_lh = -w * dlog_h * lh
        g_la = -w * dlog_a * la
        g_lh = np.where(lh_ok, g_lh, 0.0)
        g_la = np.where(la_ok, g_la, 0.0)

        g_mu = float(g_lh.sum() + g_la.sum())
        # γ solo entra en los goles del local
        g_gamma = float(g_lh.sum())
        # ∂τ/∂ρ por partido: (−λ_l·λ_v) en (0,0)/(1,1), λ_l en (0,1), λ_v en (1,0)
        n_part = x.size
        d_tau_rho = np.zeros(n_part)
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)
        d_tau_rho[m00] = -lh[m00] * la[m00]
        d_tau_rho[m11] = -lh[m11] * la[m11]
        d_tau_rho[m01] = lh[m01]
        d_tau_rho[m10] = la[m10]
        d_tau_rho = np.where(tau_ok, d_tau_rho, 0.0)
        g_rho = -float((w * d_tau_rho / tau).sum())

        g_alfa = np.bincount(h, weights=g_lh, minlength=n) + np.bincount(a, weights=g_la, minlength=n)
        g_beta = np.bincount(a, weights=g_lh, minlength=n) + np.bincount(h, weights=g_la, minlength=n)

        # restricción: α_ref = −Σ α_libres ⇒ ∂/∂α_libre_i = g[i] − g[ref]
        g_alfa_libre = g_alfa[libres] - g_alfa[self.referencia]
        g_beta_libre = g_beta[libres] - g_beta[self.referencia]
        grad = np.concatenate([g_alfa_libre, g_beta_libre, [g_mu, g_gamma, g_rho]])
        return nll, grad

    # ---------------------------------------------------------------- predicción
    def lambdas(self, local: str, visitante: str) -> tuple[float, float]:
        """``(λ_local, λ_visitante)``; equipos desconocidos valen 0 (neutros)."""
        if not self.equipos:
            raise RuntimeError("Modelo sin ajustar: llama a .ajustar() primero.")
        i = self.equipos.index(local) if local in self.equipos else None
        j = self.equipos.index(visitante) if visitante in self.equipos else None
        a_l = float(self.alfa[i]) if i is not None else 0.0
        b_l = float(self.beta[i]) if i is not None else 0.0
        a_v = float(self.alfa[j]) if j is not None else 0.0
        b_v = float(self.beta[j]) if j is not None else 0.0
        lh = float(np.exp(self.mu + self.ventaja_local + a_l + b_v))
        la = float(np.exp(self.mu + a_v + b_l))
        return lh, la

    def matriz(self, local: str, visitante: str) -> np.ndarray:
        """Matriz de marcadores ``[0..max]×[0..max]`` normalizada a 1.

        ``P(x,y) = Pois(x;λ_l)·Pois(y;λ_v)·τ(x,y) / Σ Pois·τ`` — la
        renormalización es necesaria porque ``τ`` no preserva exactamente la
        suma en las cuatro celdas corregidas.
        """
        lh, la = self.lambdas(local, visitante)
        x = np.arange(self.max_goles + 1)
        m = np.outer(poisson.pmf(x, lh), poisson.pmf(x, la))
        tau = np.ones_like(m)
        tau[0, 0] = 1 - self.rho * lh * la
        tau[0, 1] = 1 + self.rho * lh
        tau[1, 0] = 1 + self.rho * la
        tau[1, 1] = 1 - self.rho * lh * la
        m = np.clip(m * tau, 0.0, None)
        total = m.sum()
        if not math.isfinite(total) or total <= 0:
            m = np.full_like(m, 1.0 / m.size)
        else:
            m = m / total
        return m

    def resumen(self) -> dict[str, Any]:
        """Resumen legible del ajuste (para la UI)."""
        return {
            "partidos": self.n_partidos,
            "equipos": len(self.equipos),
            "xi": self.xi,
            "mu": round(self.mu, 4),
            "ventaja_local": round(self.ventaja_local, 4),
            "rho": round(self.rho, 4),
            "log_v": round(self.log_verosimilitud, 2),
            "iteraciones": self.n_iteraciones,
            "media_liga_local": round(self.media_liga_local, 3),
            "media_liga_visita": round(self.media_liga_visita, 3),
            "coherencia_ok": bool(self.coherencia.get("ok", False)),
            "fecha_corte": str(self.fecha_corte.date()) if self.fecha_corte is not None else None,
        }


# --------------------------------------------------------------------------------------
# Binomial negativa / Poisson para conteos
# --------------------------------------------------------------------------------------


LIMITE_R = 100.0
"""Por encima de este ``r`` la sobredispersión es irrelevante (Var ≈ μ(1+μ/r)) y se usa Poisson."""


def estimar_dispersion(medias: np.ndarray, valores: np.ndarray) -> float | None:
    """Estima ``r`` de la Binomial Negativa por momentos de Pearson.

    ``r̂ = Σ μᵢ² / Σ[(yᵢ − μᵢ)² − μᵢ]``. Devuelve ``None`` (→ Poisson) si la
    varianza observada no supera la media o si ``r̂ > 100`` (sobredispersión
    estadísticamente irrelevante).
    """
    mu = np.asarray(medias, dtype=float)
    y = np.asarray(valores, dtype=float)
    if mu.size < 2:
        return None
    denominador = float(np.sum((y - mu) ** 2 - mu))
    if denominador <= 0 or not math.isfinite(denominador):
        return None
    numerador = float(np.sum(mu**2))
    r = numerador / denominador
    if not math.isfinite(r) or r <= 0 or r > LIMITE_R:
        return None
    return float(r)


def pmf_conteo(media: float, r: float | None, max_conteo: int = 80) -> np.ndarray:
    """Función de masa de Poisson (``r is None``) o Binomial Negativa.

    Parametrización de ``scipy.stats.nbinom``: ``n = r``, ``p = r/(r+μ)``, de
    modo que ``E[y] = r(1−p)/p = μ`` y ``Var[y] = μ + μ²/r``.
    """
    k = np.arange(max_conteo + 1)
    mu = max(float(media), 1e-9)
    if r is None or not math.isfinite(r):
        return poisson.pmf(k, mu)
    p = r / (r + mu)
    return nbinom.pmf(k, r, p)


@dataclass
class ModeloConteo:
    """Modelo de conteo (corners/faltas/tarjetas/remates/tiros a puerta) local y visitante separados.

    La media de cada partido sale de ``ratings.FuerzasConteo``: **ataque y
    defensa por equipo** (``μ = media_liga · ataque_propio · defensa_rival``,
    igual que en Dixon-Coles pero en forma de ratio) con decaimiento temporal;
    el **factor del árbitro** entra como multiplicador adicional de ``esperadas``.
    La dispersión se estima por momentos y, si no es significativa, se usa
    Poisson. ``n_efectivo`` (Kish de los pesos) alimenta al Kelly robusto.
    """

    nombre: str
    columna_local: str
    columna_visita: str
    xi: float = XI_DEFECTO
    fuerzas: ratings.FuerzasConteo | None = None
    r_local: float | None = None
    r_visita: float | None = None
    factores_arbitro: dict[str, float] = field(default_factory=dict)
    fecha_corte: pd.Timestamp | None = None
    n_partidos: int = 0
    n_efectivo: float = 0.0
    """Tamaño de Kish de los pesos de decaimiento ``(Σw)²/Σw²`` (Kelly robusto)."""
    n_arbitros: int = 0

    @classmethod
    def desde_datos(
        cls,
        df: pd.DataFrame,
        columna_local: str,
        columna_visita: str,
        *,
        nombre: str | None = None,
        xi: float = XI_DEFECTO,
        columna_arbitro: str | None = None,
        suavizado_fuerzas: float = 5.0,
        suavizado_arbitro: float = 10.0,
        medias_liga: tuple[float, float] | None = None,
    ) -> "ModeloConteo":
        """Ajusta fuerzas y dispersión a partir de un DataFrame de partidos.

        ``medias_liga=(local, visita)`` inyecta las medias de liga (de
        ``league_stats``); si no se indican, se estiman de la propia muestra.
        """
        nombre = nombre or columna_local
        trabajo = df.copy()
        trabajo["Date"] = pd.to_datetime(trabajo["Date"])
        fuerzas = ratings.estimar_fuerzas_conteo(
            trabajo,
            columna_local,
            columna_visita,
            xi=xi,
            suavizado=suavizado_fuerzas,
            medias=medias_liga,
        )
        mediciones = trabajo[[columna_local, columna_visita]].apply(pd.to_numeric, errors="coerce")
        validas = mediciones.notna().all(axis=1)
        mu_h, mu_a = _medias_vectorizadas(trabajo[validas], fuerzas, columna_local, columna_visita)
        r_local = estimar_dispersion(mu_h, mediciones.loc[validas, columna_local].to_numpy(float))
        r_visita = estimar_dispersion(mu_a, mediciones.loc[validas, columna_visita].to_numpy(float))
        # muestras efectivas (Kish) de los pesos: nº de partidos "equivalentes"
        pesos_v = ratings.pesos_decaimiento(trabajo.loc[validas, "Date"], xi)
        suma_w = float(np.sum(pesos_v))
        n_efectivo = (
            (suma_w * suma_w) / float(np.sum(pesos_v * pesos_v))
            if pesos_v.size and float(np.sum(pesos_v * pesos_v)) > 0
            else 0.0
        )
        factores: dict[str, float] = {}
        if columna_arbitro and columna_arbitro in trabajo.columns:
            # el árbitro afecta al total del partido (local + visitante)
            trabajo["_total"] = mediciones[columna_local] + mediciones[columna_visita]
            factores = ratings.factor_arbitro(
                trabajo.dropna(subset=["_total"]), "_total", xi=xi, suavizado=suavizado_arbitro
            )
        return cls(
            nombre=nombre,
            columna_local=columna_local,
            columna_visita=columna_visita,
            xi=xi,
            fuerzas=fuerzas,
            r_local=r_local,
            r_visita=r_visita,
            factores_arbitro=factores,
            fecha_corte=trabajo["Date"].max(),
            n_partidos=int(validas.sum()),
            n_efectivo=float(n_efectivo),
            n_arbitros=len(factores),
        )

    # ---------------------------------------------------------------- predicción
    def esperadas(
        self, local: str, visitante: str, arbitro: str | None = None, factor: float = 1.0
    ) -> tuple[float, float]:
        """Medias ``(local, visitante)`` del conteo para un partido.

        El factor del árbitro (y ``factor`` extra) escala **ambas**
        expectativas, conservando la proporción local/visita.
        """
        assert self.fuerzas is not None, "Modelo sin ajustar"
        mu_h, mu_v = self.fuerzas.esperadas(str(local), str(visitante))
        f = factor
        if arbitro and self.factores_arbitro:
            f *= self.factores_arbitro.get(str(arbitro).strip(), 1.0)
        return max(mu_h * f, 1e-6), max(mu_v * f, 1e-6)

    def distribuciones(
        self,
        local: str,
        visitante: str,
        arbitro: str | None = None,
        *,
        max_conteo: int = 80,
        factor: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """PMFs ``(local, visitante)`` truncadas en ``max_conteo``."""
        mu_h, mu_a = self.esperadas(local, visitante, arbitro, factor=factor)
        return pmf_conteo(mu_h, self.r_local, max_conteo), pmf_conteo(mu_a, self.r_visita, max_conteo)


def _medias_vectorizadas(
    df: pd.DataFrame,
    fuerzas: ratings.FuerzasConteo,
    col_h: str,
    col_a: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Medias esperadas por partido sin pasar por bucles de Python."""
    local = df["HomeTeam"].astype(str)
    visi = df["AwayTeam"].astype(str)
    a_l = local.map(fuerzas.ataque_local).fillna(1.0).to_numpy(float)
    d_v = visi.map(fuerzas.defensa_visita).fillna(1.0).to_numpy(float)
    a_v = visi.map(fuerzas.ataque_visita).fillna(1.0).to_numpy(float)
    d_l = local.map(fuerzas.defensa_local).fillna(1.0).to_numpy(float)
    mu_h = fuerzas.media_liga_local * a_l * d_v
    mu_a = fuerzas.media_liga_visita * a_v * d_l
    return np.maximum(mu_h, 1e-6), np.maximum(mu_a, 1e-6)


# --------------------------------------------------------------------------------------
# Contenedor de todos los modelos de una liga
# --------------------------------------------------------------------------------------


@dataclass
class ConjuntoModelos:
    """Todos los modelos ajustados sobre una misma muestra (una liga).

    Lo usa la UI (``st.cache_resource``) y el backtest.
    """

    goles: DixonColes | None = None
    conteos: dict[str, ModeloConteo] = field(default_factory=dict)
    liga: str = ""
    temporadas: tuple[str, ...] = ()
    xi: float = XI_DEFECTO
    fecha_corte: pd.Timestamp | None = None
    contexto: contexto_mod.ContextoLiga | None = None
    """Rivalidad cara a cara + apuro de tabla precalculados (ver ``contexto``)."""
    datos: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    """Muestra ajustada: permite recalcular el contexto por fecha del partido."""
    contexto_cache: dict = field(default_factory=dict, repr=False, compare=False)
    """``fecha → ContextoLiga`` ya calculado (evita repetir el recorte)."""

    # columnas de conteo soportadas: nombre -> (local, visitante)
    CONTEOS: ClassVar[dict[str, tuple[str, str]]] = {
        "corners": ("HC", "AC"),
        "faltas": ("HF", "AF"),
        "tarjetas_amarillas": ("HY", "AY"),
        "tiros": ("HS", "AS"),
        "tiros_puerta": ("HST", "AST"),
    }
    SIN_CONTEXTO: ClassVar[frozenset[str]] = frozenset({"tiros", "tiros_puerta"})
    """Mercados sin factor de contexto (rivalidad/importancia): sólo sus datos."""

    @classmethod
    def ajustar(
        cls,
        df: pd.DataFrame,
        *,
        xi: float = XI_DEFECTO,
        liga: str = "",
        temporadas: tuple[str, ...] = (),
        con_tarjetas_total: bool = True,
        peso_rojas: float = 2.0,
        k_suavizado: float = league_stats.K_SUAVIZADO_DEFECTO,
        n_min_temporada: int = league_stats.N_MIN_TEMPORADA,
        df_medias: pd.DataFrame | None = None,
    ) -> "ConjuntoModelos":
        """Ajusta Dixon-Coles y los modelos de conteo disponibles en ``df``.

        Todas las **medias de liga** salen de ``league_stats``
        (:func:`league_stats.medias_para_ajuste`): media de la temporada con
        corte de fecha y mezcla con la anterior si ``n < n_min_temporada``.
        ``df_medias`` es la fuente con la historia completa de la liga (la
        pasa la UI para poder mezclar con la temporada anterior); si no se
        indica se usa la propia muestra.

        ``k_suavizado`` es el prior de las fuerzas hacia 1 (ver ``league_stats``).
        """
        conjunto = cls(liga=liga, temporadas=temporadas, xi=xi)
        datos = df.copy()
        datos["Date"] = pd.to_datetime(datos["Date"])
        if datos.empty:
            raise ValueError("No hay datos para ajustar modelos.")
        conjunto.fecha_corte = datos["Date"].max()

        def _medias(mercado: str, columnas: tuple[str, str] | None = None,
                    historico: pd.DataFrame | None = None) -> tuple[float, float] | None:
            # sin fecha_corte: la muestra de ajuste ya es histórica (sin fugas)
            m = league_stats.medias_para_ajuste(
                datos,
                mercado,
                columnas=columnas,
                xi=xi,
                liga=liga,
                fecha_corte=None,
                n_min=n_min_temporada,
                df_historico=df_medias if historico is None else historico,
            )
            return (m.media_local, m.media_visitante) if m.valida else None

        conjunto.goles = DixonColes.desde_datos(datos, xi=xi, medias_liga=_medias("goles"))
        for nombre, (col_h, col_a) in cls.CONTEOS.items():
            if col_h in datos.columns and col_a in datos.columns and datos[[col_h, col_a]].notna().any().all():
                hay_arbitro = "Referee" in datos.columns and datos["Referee"].notna().any()
                conjunto.conteos[nombre] = ModeloConteo.desde_datos(
                    datos,
                    col_h,
                    col_a,
                    nombre=nombre,
                    xi=xi,
                    columna_arbitro="Referee" if hay_arbitro else None,
                    suavizado_fuerzas=k_suavizado,
                    medias_liga=_medias(nombre, (col_h, col_a)),
                )
        if con_tarjetas_total and {"HY", "AY", "HR", "AR"}.issubset(datos.columns):
            def _con_rojas(frame: pd.DataFrame) -> pd.DataFrame:
                out = frame.copy()
                out["HY"] = pd.to_numeric(out["HY"], errors="coerce").fillna(0) + float(peso_rojas) * pd.to_numeric(
                    out["HR"], errors="coerce"
                ).fillna(0)
                out["AY"] = pd.to_numeric(out["AY"], errors="coerce").fillna(0) + float(peso_rojas) * pd.to_numeric(
                    out["AR"], errors="coerce"
                ).fillna(0)
                return out

            total = _con_rojas(datos)
            if total[["HY", "AY"]].notna().any().all():
                # el histórico (si lo hay) se transforma igual: mismas unidades
                historico_total = (
                    _con_rojas(df_medias)
                    if df_medias is not None and {"HY", "AY", "HR", "AR"}.issubset(df_medias.columns)
                    else None
                )
                conjunto.conteos["tarjetas_total"] = ModeloConteo.desde_datos(
                    total,
                    "HY",
                    "AY",
                    nombre="tarjetas_total",
                    xi=xi,
                    columna_arbitro="Referee" if "Referee" in total.columns else None,
                    suavizado_fuerzas=k_suavizado,
                    medias_liga=_medias("tarjetas_total", ("HY", "AY"), historico_total),
                )
        # factor de contexto por variable de conteo (rivalidad + importancia);
        # remates y tiros a puerta no reciben contexto (sólo sus propios datos)
        columnas_ctx: dict[str, tuple[str, str]] = {
            nombre: cols
            for nombre, cols in cls.CONTEOS.items()
            if nombre in conjunto.conteos and nombre not in cls.SIN_CONTEXTO
        }
        if "tarjetas_total" in conjunto.conteos:
            columnas_ctx["tarjetas_total"] = ("HY", "AY")
        if columnas_ctx:
            conjunto.contexto = contexto_mod.calcular_contexto(datos, xi=xi, columnas=columnas_ctx)
        conjunto.datos = datos  # para recortar el contexto por fecha de partido
        return conjunto

    def columnas_contexto(self) -> dict[str, tuple[str, str]]:
        """Columnas de conteo disponibles para calcular el contexto.

        Los mercados de ``SIN_CONTEXTO`` (remates y tiros a puerta) quedan
        fuera: el factor de rivalidad/importancia sólo afecta a las familias
        con pesos (tarjetas, faltas y corners).
        """
        columnas = {
            nombre: cols
            for nombre, cols in self.CONTEOS.items()
            if nombre in self.conteos and nombre not in self.SIN_CONTEXTO
        }
        if "tarjetas_total" in self.conteos:
            columnas["tarjetas_total"] = ("HY", "AY")
        return columnas

    def contexto_en(self, fecha: "pd.Timestamp | str | None") -> "contexto_mod.ContextoLiga | None":
        """Contexto de la liga recortado en ``fecha``: **sin fugas**.

        Sólo usa partidos con fecha estrictamente anterior a ``fecha`` (la del
        partido predicho), de modo que nunca se mira información futura.
        ``fecha=None`` devuelve el contexto al corte de la muestra completo.
        Se cachea por fecha (hasta 64 fechas distintas).
        """
        if fecha is None:
            return self.contexto
        columnas = self.columnas_contexto()
        if self.datos is None or not columnas:
            return self.contexto
        ts = pd.Timestamp(fecha)
        if ts in self.contexto_cache:
            return self.contexto_cache[ts]
        ctx = contexto_mod.calcular_contexto(
            self.datos, xi=self.xi, columnas=columnas, fecha_corte=ts
        )
        if len(self.contexto_cache) >= 64:
            self.contexto_cache.clear()
        self.contexto_cache[ts] = ctx
        return ctx

    def equipos(self) -> list[str]:
        return list(self.goles.equipos) if self.goles else []
