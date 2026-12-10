"""Fase 4 — Valor: cuota justa, margen, EV y Kelly.

Fórmulas (todas en cuotas decimales):

* **Cuota justa**: ``FC = 1/p`` (mercados sin devolución). Con **push**
  (hándicap entero / línea entera) el stake se devuelve, así que la cuota
  neutra resuelve

      ``p_win·(FC − 1) − p_loss = 0  ⇒  FC = (1 − p_push) / p_win``

* **Overround** de la casa: ``E = Σᵢ 1/oᵢ`` (``margen = E − 1``).
* **Proporcional**: ``pᵢ = (1/oᵢ)/E``.
* **Shin** (Shin, 1992) — una fracción ``z`` de dinero informado explica el
  margen: ``pᵢ = (1/oᵢ − z)/(1 − z·E)`` con ``z = (E − 1)/(n − E)`` (raíz de
  la condición ``Σpᵢ = 1``).
* **Valor esperado**: ``EV = p_modelo·o_casa − 1``.
* **Kelly**: ``f* = (p·o − 1)/(o − 1) = EV/(o − 1)``; se aplica una fracción
  ``k`` (25 % por defecto) y un tope de stake.
* **Kelly robusto** (opcional): antes del Kelly se reduce la probabilidad
  un margen de incertidumbre ``λ·DE`` con ``DE = √(p·(1−p)/n_efectivo)``
  (``n_efectivo`` = partidos efectivos de la muestra, tamaño de Kish de los
  pesos de decaimiento). Así, con pocas observaciones el stake baja solo;
  ``λ = 1`` (un error estándar) por defecto. El EV y el veredicto **no**
  cambian: la incertidumbre sólo modifica el tamaño de la apuesta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

MetodoMargen = Literal["proporcional", "shin"]


def cuota_justa(prob: float, push: float = 0.0) -> float:
    """Cuota decimal justa para una probabilidad (y su probabilidad de push).

    ``1/p`` si no hay devoluciones; con push, ``(1 − p_push)/p``.
    """
    p = float(prob)
    if p <= 0:
        return float("inf")
    if p + float(push) > 1 + 1e-9:
        raise ValueError(f"prob + push = {p + push:.4f} > 1")
    return (1.0 - float(push)) / p


def overround(cuotas: Sequence[float]) -> float:
    """``E = Σ 1/oᵢ`` — el inverso de la cuota implícita suma > 1 por el margen."""
    arr = np.asarray(cuotas, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return float("nan")
    return float(np.sum(1.0 / arr))


def margen_casa(cuotas: Sequence[float]) -> float:
    """Margen en tanto por uno: ``E − 1``."""
    e = overround(cuotas)
    return e - 1.0 if np.isfinite(e) else float("nan")


def quitar_margen(
    cuotas: Sequence[float],
    metodo: MetodoMargen = "proporcional",
    suma_objetivo: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Probabilidades sin margen ``(pᵢ)`` y overround ``E``.

    - ``proporcional``: normaliza ``1/oᵢ`` para que sumen ``suma_objetivo``.
    - ``shin``: corrige por dinero informado (ver docstring del módulo).

    ``suma_objetivo`` es la suma que deben alcanzar las probabilidades
    verdaderas del mercado: ``1`` en casi todos, pero **2** en doble
    oportunidad (1X + X2 + 12 = 2·1) — sin esto, todas las cuotas de doble
    oportunidad parecerían tener valor.
    """
    arr = np.asarray(cuotas, dtype=float)
    invalidas = ~np.isfinite(arr) | (arr <= 0)
    if invalidas.all():
        return np.full(len(arr), np.nan), float("nan")
    arr = np.where(invalidas, np.nan, arr)
    impl = np.where(invalidas, 0.0, 1.0 / np.where(invalidas, 1.0, arr))
    e = float(np.nansum(impl))
    n = int((~invalidas).sum())
    objetivo = float(suma_objetivo)
    if e <= 0 or n <= 1:
        return np.full(len(arr), np.nan), e
    if abs(e - objetivo) <= 1e-9:
        probs = np.where(invalidas, np.nan, impl)
        return probs, e
    if metodo == "shin":
        denominador_z = n - objetivo * e
        z = (e - objetivo) / denominador_z if abs(denominador_z) > 1e-12 else np.inf
        if np.isfinite(z) and 0.0 <= z <= 0.5:
            denom = 1.0 - z * e
            if denom > 1e-9:
                cand = np.where(invalidas, np.nan, (impl - z) / denom)
                if np.all(cand[np.isfinite(cand)] >= -1e-12):
                    probs = np.clip(cand, 0.0, None)
                    return _normalizar(probs, objetivo), e
        # Shin no aplicable (z fuera de rango) → proporcional
    probs = np.where(invalidas, np.nan, impl / e * objetivo)
    return _normalizar(probs, objetivo), e


def _normalizar(probs: np.ndarray, objetivo: float) -> np.ndarray:
    """Reajusta para que las opciones válidas sumen exactamente ``objetivo``."""
    suma = float(np.nansum(probs))
    if suma > 0 and abs(suma - objetivo) > 1e-12:
        probs = np.where(np.isfinite(probs), probs * (objetivo / suma), np.nan)
    return probs


def prob_sin_margen(cuotas: Sequence[float], metodo: MetodoMargen = "proporcional") -> np.ndarray:
    """Solo las probabilidades sin margen (ver :func:`quitar_margen`)."""
    return quitar_margen(cuotas, metodo)[0]


def ev(prob: float, cuota: float) -> float:
    """Valor esperado por unidad apostada: ``EV = p·o − 1``."""
    return float(prob) * float(cuota) - 1.0


def kelly(prob: float, cuota: float, fraccion: float = 0.25, tope: float | None = None) -> float:
    """Stake Kelly fraccionado: ``f = k · (p·o − 1)/(o − 1)``.

    Devuelve 0 si la apuesta no tiene valor. ``tope`` limita la fracción de
    bankroll (por ejemplo ``0.05`` = 5 % máximo).
    """
    o = float(cuota)
    p = float(prob)
    if not np.isfinite(o) or o <= 1.0 or not np.isfinite(p):
        return 0.0
    f = (p * o - 1.0) / (o - 1.0)
    f *= max(float(fraccion), 0.0)
    if tope is not None:
        f = min(f, float(tope))
    return float(max(f, 0.0))


def incertidumbre(prob: float, n_efectivo: float | None) -> float:
    """Error estándar de ``p`` estimado con ``n_efectivo`` observaciones.

    ``DE = √(p·(1−p)/n)`` (fórmula binomial). Devuelve 0 si no hay muestra
    conocida (sin incertidumbre estimable ⇒ Kelly clásico).
    """
    p = float(prob)
    if not np.isfinite(p) or n_efectivo is None:
        return 0.0
    n = float(n_efectivo)
    if not np.isfinite(n) or n <= 0:
        return 0.0
    return float(np.sqrt(max(p * (1.0 - p), 0.0) / n))


def kelly_robusto(
    prob: float,
    cuota: float,
    n_efectivo: float | None,
    fraccion: float = 0.25,
    tope: float | None = None,
    lambda_se: float = 1.0,
) -> float:
    """Kelly con incertidumbre: reduce ``p`` a ``p − λ·DE`` y aplica Kelly.

    Con ``n_efectivo`` desconocido o muy grande coincide con el Kelly
    clásico. ``lambda_se`` = 1 (un error estándar) por defecto.
    """
    p = float(prob)
    p_seguro = max(p - float(lambda_se) * incertidumbre(p, n_efectivo), 0.0)
    return kelly(p_seguro, cuota, fraccion, tope)


@dataclass(frozen=True)
class ResultadoValor:
    """Todas las columnas de la tabla de valor de la UI."""

    mercado: str
    prob_modelo: float
    cuota_justa: float
    cuota_casa: float
    prob_sin_margen: float
    overround: float
    ev: float
    kelly: float
    es_valor: bool

    @property
    def ev_pct(self) -> float:
        """EV en porcentaje (10 % → 10.0)."""
        return self.ev * 100.0

    @property
    def veredicto(self) -> str:
        if not np.isfinite(self.cuota_casa) or self.cuota_casa <= 0:
            return "—"
        return "VALOR" if self.es_valor else "sin valor"


def evaluar(
    *,
    mercado: str,
    prob_modelo: float,
    cuota_casa: float,
    push: float = 0.0,
    umbral_ev: float = 0.03,
    fraccion_kelly: float = 0.25,
    tope_stake: float | None = 0.05,
    cuotas_referencia: Sequence[float] | None = None,
    indice_seleccion: int = 0,
    metodo_margen: MetodoMargen = "proporcional",
    suma_objetivo: float = 1.0,
    modo_kelly: Literal["clasico", "robusto"] = "clasico",
    n_efectivo: float | None = None,
    lambda_se: float = 1.0,
) -> ResultadoValor:
    """Evalúa una selección: cuota justa, sin margen, EV, Kelly y veredicto.

    ``cuotas_referencia`` son las cuotas de casa de **todas** las opciones del
    mercado (p. ej. las tres del 1X2) para calcular el overround y la
    probabilidad sin margen de nuestra opción (`indice_seleccion`). Si solo
    hay una cuota disponible no existe margen que eliminar y se devuelve
    ``1/o`` como probabilidad sin margen.

    ``suma_objetivo`` = 2 para doble oportunidad (ver :func:`quitar_margen`).

    ``modo_kelly`` = ``"robusto"`` usa :func:`kelly_robusto` con
    ``n_efectivo`` (partidos efectivos de la muestra); el EV y el veredicto
    no se tocan — sólo cambia el stake.
    """
    p = float(prob_modelo)
    o = float(cuota_casa) if cuota_casa is not None else float("nan")
    justa = cuota_justa(p, push)

    ref = list(cuotas_referencia) if cuotas_referencia else []
    con_margen = [c for c in ref if c is not None and np.isfinite(c) and c > 0]
    if len(con_margen) >= 2:
        probs, e = quitar_margen(ref, metodo_margen, suma_objetivo)
        prob_libre = float(probs[indice_seleccion]) if indice_seleccion < len(probs) else float("nan")
    elif np.isfinite(o) and o > 0:
        prob_libre, e = 1.0 / o, 1.0 / o
    else:
        prob_libre, e = float("nan"), float("nan")

    valor = ev(p, o)
    if modo_kelly == "robusto":
        stake = kelly_robusto(p, o, n_efectivo, fraccion_kelly, tope_stake, lambda_se)
    else:
        stake = kelly(p, o, fraccion_kelly, tope_stake)
    return ResultadoValor(
        mercado=mercado,
        prob_modelo=p,
        cuota_justa=justa,
        cuota_casa=o,
        prob_sin_margen=prob_libre,
        overround=float(e),
        ev=valor,
        kelly=stake,
        es_valor=bool(np.isfinite(valor) and valor > umbral_ev and np.isfinite(o) and o > 0),
    )


def evaluar_selecciones(
    *,
    mercado: str,
    probabilidades: Sequence[float],
    cuotas_casa: Sequence[float],
    seleccion: int,
    push: float = 0.0,
    umbral_ev: float = 0.03,
    fraccion_kelly: float = 0.25,
    tope_stake: float | None = 0.05,
    metodo_margen: MetodoMargen = "proporcional",
    suma_objetivo: float = 1.0,
    modo_kelly: Literal["clasico", "robusto"] = "clasico",
    n_efectivo: float | None = None,
    lambda_se: float = 1.0,
) -> ResultadoValor:
    """Evalúa una opción conociendo las cuotas de casa de todas las opciones.

    El overround y la probabilidad sin margen se calculan sobre el conjunto
    completo (``cuotas_casa``), lo que permite detectar valor incluso dentro
    de mercados donde solo se tiene la cuota de nuestra selección.
    """
    return evaluar(
        mercado=mercado,
        prob_modelo=probabilidades[seleccion],
        cuota_casa=cuotas_casa[seleccion],
        push=push,
        umbral_ev=umbral_ev,
        fraccion_kelly=fraccion_kelly,
        tope_stake=tope_stake,
        cuotas_referencia=cuotas_casa,
        indice_seleccion=seleccion,
        metodo_margen=metodo_margen,
        suma_objetivo=suma_objetivo,
        modo_kelly=modo_kelly,
        n_efectivo=n_efectivo,
        lambda_se=lambda_se,
    )
