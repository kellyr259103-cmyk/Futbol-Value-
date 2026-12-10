"""Fase 3 — Mercados: probabilidades a partir de los modelos.

Todas las fórmulas se calculan sobre la **matriz de marcadores** ``M[x][y]``
(goles del local ``x``, del visitante ``y``, ``Σ M = 1``) o sobre las PMF de
corners/faltas/tarjetas/remates/tiros a puerta:

* **1X2**: ``P(local) = Σ_{x>y} M``, ``P(X) = Σ_x M[x][x]``,
  ``P(visitante) = Σ_{x<y} M``.
* **Doble oportunidad**: ``P(1X) = P(1) + P(X)``, ``P(X2) = P(X) + P(2)``,
  ``P(12) = P(1) + P(2)``.
* **Over/Under (total)**: ``P(over L) = Σ_{x+y > L} M``,
  ``P(under L) = Σ_{x+y ≤ L} M``; si ``L`` es entero,
  ``P(push) = Σ_{x+y = L} M`` y el under es ``Σ_{x+y < L}``.
  Las **líneas de cuarto** (2.25, 9.75…) se promedian con las dos
  adyacentes (``L−0.25`` con su push y ``L+0.25``), igual que el hándicap:
  media apuesta en cada una.
* **Totales por equipo**: ``P(over L) = Σ_{x > L, y} M`` (idem visitante).
* **BTTS**: ``P(sí) = 1 − P(x = 0) − P(y = 0) + P(0,0)``.
* **Hándicap asiático** sobre ``d = x − y`` con línea ``h`` aplicada al
  local: gana si ``d + h > 0``, empieza/push si ``d + h = 0``, pierde si
  ``d + h < 0``. Las líneas de cuarto (−0.25, −0.75…) se dividen en dos
  apuestas (``h − 0.25`` y ``h + 0.25``) y se promedian las probabilidades.
* **Resultado exacto**: los marcadores más probables de ``M[x][y]``
  (p. ej. ``1-0``), ordenados por probabilidad; cuota justa ``1/p``.
* **Corners/faltas/tarjetas/remates/tiros a puerta**: convolución
  ``P(total = k) = Σ_i P_h(i)·P_a(k−i)`` de las dos distribuciones
  (Binomial Negativa/Poisson por equipo). Los totales **por equipo**
  (local/visitante) usan la PMF de un solo lado; en corners, faltas,
  remates y tiros a puerta las líneas se generan solas con
  :func:`lineas_alrededor`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import value
from .models import ConjuntoModelos

LINEAS_OU_DEFECTO: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5, 4.5)

LINEAS_CONTEO_DEFECTO: dict[str, tuple[float, ...]] = {
    "corners": (7.5, 8.5, 9.5, 10.5, 11.5),
    "faltas": (20.5, 22.5, 24.5, 26.5),
    "tarjetas_amarillas": (1.5, 2.5, 3.5, 4.5),
    "tarjetas_total": (2.5, 3.5, 4.5, 5.5),
    "tiros": (24.5, 25.5, 26.5, 27.5, 28.5),
    "tiros_puerta": (6.5, 7.5, 8.5, 9.5, 10.5),
}

SIEMPRE_EQUIPO: frozenset[str] = frozenset(
    {"corners", "faltas", "tiros", "tiros_puerta"}
)
"""Totales por equipo **siempre visibles** (mercados de local y visitante)."""

RESULTADOS_TOP = 5
"""Cuántos marcadores del mercado «Resultado exacto» se muestran."""

CATEGORIAS = (
    "1X2",
    "Doble oportunidad",
    "Resultado exacto",
    "Goles",
    "Hándicap",
    "Corners",
    "Faltas",
    "Tarjetas",
    "Remates",
    "Tiros a puerta",
)


# --------------------------------------------------------------------------------------
# Resultados
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class UnoX2:
    """Probabilidades del mercado 1X2 (suman 1)."""

    local: float
    empate: float
    visitante: float

    @property
    def suma(self) -> float:
        return self.local + self.empate + self.visitante

    def como_dict(self) -> dict[str, float]:
        return {"1": self.local, "X": self.empate, "2": self.visitante}


@dataclass(frozen=True)
class OverUnder:
    """Probabilidades de un mercado de totales (suman 1: over+under+push)."""

    linea: float
    over: float
    under: float
    push: float = 0.0

    @property
    def suma(self) -> float:
        return self.over + self.under + self.push


@dataclass(frozen=True)
class Handicap:
    """Hándicap asiático del local con la línea ``linea`` (suman 1)."""

    linea: float
    ganar: float
    push: float
    perder: float

    @property
    def suma(self) -> float:
        return self.ganar + self.push + self.perder


@dataclass(frozen=True)
class MercadoPredicho:
    """Una fila de la tabla de predicción de la UI."""

    mercado: str
    """Etiqueta visible, p. ej. ``Local (1)``, ``Over 2.5``, ``AH -0.5 Local``."""
    clave: str
    """Identificador único de la selección, p. ej. ``1x2_1``, ``ou_2.5_over``."""
    grupo: str
    """Grupo de opciones del mismo mercado (para quitar el margen)."""
    indice: int
    """Posición de la selección dentro de ``grupo``."""
    n_opciones: int
    categoria: str
    prob: float
    push: float = 0.0
    suma_grupo: float = 1.0
    """Suma de las probabilidades verdaderas del grupo (2.0 en doble oportunidad)."""
    detalles: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Probabilidades de goles
# --------------------------------------------------------------------------------------


def prob_1x2(matriz: np.ndarray) -> UnoX2:
    """1X2 desde la matriz de marcadores (triángulos y diagonal)."""
    m = np.asarray(matriz, dtype=float)
    i, j = np.indices(m.shape)
    return UnoX2(
        local=float(m[i > j].sum()),
        empate=float(np.trace(m)),
        visitante=float(m[i < j].sum()),
    )


def prob_doble_oportunidad(matriz: np.ndarray) -> dict[str, float]:
    """Doble oportunidad: ``1X = P(1)+P(X)``, ``X2 = P(X)+P(2)``, ``12 = P(1)+P(2)``."""
    r = prob_1x2(matriz)
    return {"1X": r.local + r.empate, "X2": r.empate + r.visitante, "12": r.local + r.visitante}


def prob_resultado_exacto(
    matriz: np.ndarray, n: int = RESULTADOS_TOP
) -> list[tuple[str, str, float, float]]:
    """Los ``n`` marcadores más probables de la matriz de goles.

    Devuelve ``(clave, etiqueta, probabilidad, suma_del_grupo)`` por marcador.
    El grupo está **truncado** a los ``n`` mejores, así que ``suma_del_grupo``
    es la probabilidad conjunta de esos ``n`` resultados (no 1) para que los
    grupos sigan siendo coherentes en los tests y en el cálculo del margen.
    """
    m = np.asarray(matriz, dtype=float)
    candidatos = [
        (f"score_{x}_{y}", f"{x}-{y}", float(m[x, y]), x, y)
        for x in range(m.shape[0])
        for y in range(m.shape[1])
        if np.isfinite(m[x, y]) and m[x, y] > 0
    ]
    candidatos.sort(key=lambda c: (-c[2], c[3] + c[4], c[3]))
    mejores = candidatos[: max(int(n), 0)]
    suma = sum(c[2] for c in mejores)
    return [(clave, etiqueta, prob, suma) for clave, etiqueta, prob, _, _ in mejores]


def prob_btts(matriz: np.ndarray) -> tuple[float, float]:
    """Ambos marcan: ``P(sí) = 1 − P(x=0) − P(y=0) + P(0,0)``; devuelve (sí, no)."""
    m = np.asarray(matriz, dtype=float)
    cero_local = float(m[0, :].sum())
    cero_visita = float(m[:, 0].sum())
    ambos = 1.0 - cero_local - cero_visita + float(m[0, 0])
    ambos = float(np.clip(ambos, 0.0, 1.0))
    return ambos, 1.0 - ambos


def _es_linea_cuarto(linea: float) -> bool:
    """¿Línea de cuarto (2.25, 9.75…)? ``L·4`` impar."""
    return int(round(float(linea) * 4)) % 2 == 1


def _ou_sobre(valores: np.ndarray, probs: np.ndarray, linea: float) -> tuple[float, float, float]:
    """``(over, under, push)`` con línea entera o semientera sobre valores enteros."""
    l = float(linea)
    if l.is_integer():
        li = int(l)
        return (
            float(probs[valores > li].sum()),
            float(probs[valores < li].sum()),
            float(probs[valores == li].sum()),
        )
    return float(probs[valores > l].sum()), float(probs[valores <= l].sum()), 0.0


def _ou_linea(valores: np.ndarray, probs: np.ndarray, linea: float) -> tuple[float, float, float]:
    """Over/Under de una línea; las líneas de cuarto promedian las dos adyacentes.

    ``2.25`` = media apuesta en ``2.0`` (con su push) y media en ``2.5``:
    over, under y push se promedian por separado — misma técnica que el
    hándicap asiático — de modo que la cuota justa ``(1−p_push)/p`` respeta
    la devolución de la mitad que empuja.
    """
    linea = float(linea)
    if _es_linea_cuarto(linea):
        a = _ou_sobre(valores, probs, linea - 0.25)
        b = _ou_sobre(valores, probs, linea + 0.25)
        return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0)
    return _ou_sobre(valores, probs, linea)


def prob_over_under(matriz: np.ndarray, linea: float) -> OverUnder:
    """Over/Under de goles totales ``x + y`` (entera, semientera o de cuarto)."""
    m = np.asarray(matriz, dtype=float)
    x = np.arange(m.shape[0])
    totales = (x[:, None] + x[None, :]).ravel()
    over, under, push = _ou_linea(totales, m.ravel(), linea)
    return OverUnder(linea=float(linea), over=over, under=under, push=push)


def goles_esperados(matriz: np.ndarray) -> tuple[float, float]:
    """Goles esperados (xG) de local y visitante desde la matriz de marcadores.

    ``xG_local = Σ_x x·P(x) = Σ_{x,y} x·M[x][y]`` y
    ``xG_visita = Σ_{x,y} y·M[x][y]``. Es la media de las marginales de
    goles, calculada con la **misma matriz** que el resto de mercados.
    """
    m = np.asarray(matriz, dtype=float)
    goles_local = np.arange(m.shape[0])[:, None]
    goles_visita = np.arange(m.shape[1])[None, :]
    return float((m * goles_local).sum()), float((m * goles_visita).sum())


def prob_total_equipo(matriz: np.ndarray, linea: float, equipo: str = "local") -> OverUnder:
    """Over/Under de goles de **un solo equipo** (``x`` o ``y``)."""
    m = np.asarray(matriz, dtype=float)
    if equipo == "local":
        marginal = m.sum(axis=1)
    elif equipo == "visitante":
        marginal = m.sum(axis=0)
    else:
        raise ValueError("equipo debe ser 'local' o 'visitante'")
    over, under, push = _ou_linea(np.arange(marginal.size), marginal, linea)
    return OverUnder(float(linea), over, under, push)


def distribucion_diferencia(matriz: np.ndarray) -> np.ndarray:
    """``P(d)`` con ``d = goles_local − goles_visita``, índices de ``−n..n``."""
    m = np.asarray(matriz, dtype=float)
    n = m.shape[0] - 1
    dif = np.zeros(2 * n + 1)
    i, j = np.indices(m.shape)
    np.add.at(dif, (i - j + n).ravel(), m.ravel())
    return dif


def _handicap_simple(dif: np.ndarray, n: int, linea: float) -> tuple[float, float, float]:
    """(ganar, push, perder) del local con línea entera/semientera ``linea``."""
    umbral = -float(linea)
    idx = np.arange(-n, n + 1)
    probs = dif  # dif[k] corresponde a d = k − n
    ganar = float(probs[idx > umbral].sum())
    empuja = float(probs[np.isclose(idx, umbral)].sum()) if float(umbral).is_integer() else 0.0
    perder = float(probs[idx < umbral].sum())
    return ganar, empuja, perder


def prob_handicap(matriz: np.ndarray, linea: float) -> Handicap:
    """Hándicap asiático sobre la diferencia de goles (ver docstring del módulo).

    Líneas de cuarto (−0.25, −0.75, 1.25…) → dos apuestas: se promedian las
    probabilidades de ``linea − 0.25`` y ``linea + 0.25``.
    """
    m = np.asarray(matriz, dtype=float)
    n = m.shape[0] - 1
    dif = distribucion_diferencia(m)
    linea = float(linea)
    es_cuarto = int(round(linea * 4)) % 2 == 1
    lineas = [linea - 0.25, linea + 0.25] if es_cuarto else [linea]
    resultados = [_handicap_simple(dif, n, l) for l in lineas]
    ganar = float(np.mean([r[0] for r in resultados]))
    push = float(np.mean([r[1] for r in resultados]))
    perder = float(np.mean([r[2] for r in resultados]))
    total = ganar + push + perder
    if total > 0:
        ganar, push, perder = ganar / total, push / total, perder / total
    return Handicap(linea=linea, ganar=ganar, push=push, perder=perder)


# --------------------------------------------------------------------------------------
# Conteos (corners, faltas, tarjetas)
# --------------------------------------------------------------------------------------


def convolucion(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distribución de la suma de dos variables independientes: ``P(a+b)``."""
    return np.convolve(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def prob_over_under_conteo(pmf_local: np.ndarray, pmf_visita: np.ndarray, linea: float) -> OverUnder:
    """Over/Under de la suma local+visitante vía convolución de PMFs."""
    total = convolucion(pmf_local, pmf_visita)
    over, under, push = _ou_linea(np.arange(total.size), total, linea)
    return OverUnder(float(linea), over, under, push)


def prob_over_under_equipo(pmf: np.ndarray, linea: float) -> OverUnder:
    """Over/Under del conteo de un solo equipo."""
    over, under, push = _ou_linea(np.arange(pmf.size), pmf, linea)
    return OverUnder(float(linea), over, under, push)


def lineas_alrededor(valor: float) -> tuple[float, ...]:
    """Cinco líneas en ``.5`` centradas en lo esperado (totales por equipo).

    Con ``valor = 13.8`` devuelve ``(11.5, 12.5, 13.5, 14.5, 15.5)``: la
    línea central es la más cercana al valor esperado y todos los valores
    acaban en ``.5`` (sin pushes). Los límites se recortan a ≥ 0.5 y se
    eliminan duplicados (λ muy pequeña).
    """
    v = float(valor)
    if not np.isfinite(v) or v <= 0.0:
        v = 1.0
    central = float(np.floor(v)) + 0.5
    return tuple(sorted({max(0.5, central + d) for d in (-2.0, -1.0, 0.0, 1.0, 2.0)}))


# --------------------------------------------------------------------------------------
# Predicción completa de un partido
# --------------------------------------------------------------------------------------


def predecir_mercados(
    conjunto: ConjuntoModelos,
    local: str,
    visitante: str,
    *,
    arbitro: str | None = None,
    lineas_ou: Sequence[float] = LINEAS_OU_DEFECTO,
    lineas_conteo: dict[str, Sequence[float]] | None = None,
    linea_ah: float | None = None,
    totales_equipo: bool = False,
    incluir: Iterable[str] | None = None,
    contexto: Mapping[str, float] | None = None,
) -> list[MercadoPredicho]:
    """Genera todas las filas de mercados para un partido.

    ``linea_ah`` es la línea del hándicap (si no se indica se usa −0.5).
    ``incluir`` filtra por ``clave`` de selección o por ``categoria``.

    ``contexto`` es ``{modelo_de_conteo: factor}`` (salida de
    ``contexto.ContextoLiga.factores``): cada factor escala la media
    esperada de ese conteo (rivalidad/importancia). Los goles no reciben
    factor. Sin ``contexto`` todo queda como antes.
    """
    if conjunto.goles is None:
        raise ValueError("ConjuntoModelos sin ajustar.")
    matriz = conjunto.goles.matriz(local, visitante)
    lineas_conteo = lineas_conteo or LINEAS_CONTEO_DEFECTO
    filas: list[MercadoPredicho] = []

    # ---------------------------------------------------------------- 1X2 / X / DP
    r = prob_1x2(matriz)
    for etiqueta, clave, prob in (
        ("Local (1)", "1x2_1", r.local),
        ("Empate (X)", "1x2_X", r.empate),
        ("Visitante (2)", "1x2_2", r.visitante),
    ):
        filas.append(MercadoPredicho(etiqueta, clave, "1x2", {"1x2_1": 0, "1x2_X": 1, "1x2_2": 2}[clave], 3, "1X2", prob))
    filas.append(
        MercadoPredicho("Empate (mercado propio)", "dp_X", "1x2", 1, 3, "1X2", r.empate, detalles={"mercado_propio": True})
    )
    dp = prob_doble_oportunidad(matriz)
    for etiqueta, clave, idx in (
        ("Local o Empate (1X)", "dc_1X", 0),
        ("Empate o Visitante (X2)", "dc_X2", 1),
        ("Local o Visitante (12)", "dc_12", 2),
    ):
        filas.append(
            MercadoPredicho(
                etiqueta, clave, "dc", idx, 3, "Doble oportunidad", dp[clave[3:]],
                suma_grupo=2.0,
                detalles={"mercado_propio": True},
            )
        )
    # ------------------------------------------------------------ resultado exacto
    marcadores = prob_resultado_exacto(matriz)
    for i, (clave, etiqueta, prob, suma) in enumerate(marcadores):
        filas.append(
            MercadoPredicho(
                etiqueta, clave, "score", i, len(marcadores),
                "Resultado exacto", prob, suma_grupo=suma,
            )
        )

    btts_si, btts_no = prob_btts(matriz)
    filas.append(MercadoPredicho("Sí", "btts_si", "btts", 0, 2, "Ambos marcan", btts_si))
    filas.append(MercadoPredicho("No", "btts_no", "btts", 1, 2, "Ambos marcan", btts_no))

    # ---------------------------------------------------------------- goles O/U
    for linea in lineas_ou:
        ou = prob_over_under(matriz, linea)
        tag = f"{linea:g}"
        filas.append(MercadoPredicho(f"Over {tag} goles", f"ou_{tag}_over", f"ou_{tag}", 0, 2, "Goles", ou.over, ou.push))
        filas.append(MercadoPredicho(f"Under {tag} goles", f"ou_{tag}_under", f"ou_{tag}", 1, 2, "Goles", ou.under, ou.push))
        if totales_equipo:
            for equipo, prefijo in (("local", "h"), ("visitante", "a")):
                teq = prob_total_equipo(matriz, linea, equipo)
                filas.append(
                    MercadoPredicho(
                        f"Over {tag} goles {'local' if equipo == 'local' else 'visitante'}",
                        f"ou_{tag}_{prefijo}_over",
                        f"ou_{tag}_{prefijo}",
                        0,
                        2,
                        "Goles",
                        teq.over,
                        teq.push,
                    )
                )
                filas.append(
                    MercadoPredicho(
                        f"Under {tag} goles {'local' if equipo == 'local' else 'visitante'}",
                        f"ou_{tag}_{prefijo}_under",
                        f"ou_{tag}_{prefijo}",
                        1,
                        2,
                        "Goles",
                        teq.under,
                        teq.push,
                    )
                )

    # ---------------------------------------------------------------- hándicap
    h = -0.5 if linea_ah is None else float(linea_ah)
    ah = prob_handicap(matriz, h)
    tag = f"{h:g}"
    filas.append(
        MercadoPredicho(
            f"AH {tag} Local", "ah_local", "ah", 0, 2, "Hándicap", ah.ganar, ah.push,
            detalles={"linea": h},
        )
    )
    filas.append(
        MercadoPredicho(
            f"AH {tag} Visitante", "ah_visita", "ah", 1, 2, "Hándicap", ah.perder, ah.push,
            detalles={"linea": h},
        )
    )

    # ---------------------------------------------------------------- conteos
    for nombre, modelo in conjunto.conteos.items():
        if nombre not in lineas_conteo:
            continue
        categoria = {
            "corners": "Corners",
            "faltas": "Faltas",
            "tiros": "Remates",
            "tiros_puerta": "Tiros a puerta",
        }.get(nombre, "Tarjetas")
        # factor de contexto (rivalidad/importancia) sobre la media esperada
        factor_ctx = float(contexto.get(nombre, 1.0)) if contexto else 1.0
        pmf_h, pmf_a = modelo.distribuciones(
            local, visitante, arbitro=arbitro, max_conteo=80, factor=factor_ctx
        )
        etiqueta_base = {
            "corners": "Corners",
            "faltas": "Faltas",
            "tarjetas_amarillas": "Tarjetas amarillas",
            "tarjetas_total": "Tarjetas (rojas x2)",
            "tiros": "Remates",
            "tiros_puerta": "Tiros a puerta",
        }.get(nombre, nombre)
        siempre_equipo = nombre in SIEMPRE_EQUIPO
        for linea in lineas_conteo[nombre]:
            tag = f"{linea:g}"
            ou = prob_over_under_conteo(pmf_h, pmf_a, linea)
            filas.append(
                MercadoPredicho(
                    f"{etiqueta_base} Over {tag}",
                    f"{nombre}_{tag}_over",
                    f"{nombre}_{tag}",
                    0,
                    2,
                    categoria,
                    ou.over,
                    ou.push,
                )
            )
            filas.append(
                MercadoPredicho(
                    f"{etiqueta_base} Under {tag}",
                    f"{nombre}_{tag}_under",
                    f"{nombre}_{tag}",
                    1,
                    2,
                    categoria,
                    ou.under,
                    ou.push,
                )
            )
            if totales_equipo and not siempre_equipo:
                for lado, pmf, prefijo in (("local", pmf_h, "h"), ("visita", pmf_a, "a")):
                    teq = prob_over_under_equipo(pmf, linea)
                    filas.append(
                        MercadoPredicho(
                            f"{etiqueta_base} Over {tag} {lado}",
                            f"{nombre}_{tag}_{prefijo}_over",
                            f"{nombre}_{tag}_{prefijo}",
                            0,
                            2,
                            categoria,
                            teq.over,
                            teq.push,
                        )
                    )
                    filas.append(
                        MercadoPredicho(
                            f"{etiqueta_base} Under {tag} {lado}",
                            f"{nombre}_{tag}_{prefijo}_under",
                            f"{nombre}_{tag}_{prefijo}",
                            1,
                            2,
                            categoria,
                            teq.under,
                            teq.push,
                        )
                    )
        if siempre_equipo:
            # remates / tiros a puerta: local y visitante SIEMPRE, con líneas
            # propias generadas alrededor de lo esperado (λ del modelo)
            for lado, pmf, prefijo in (("local", pmf_h, "h"), ("visita", pmf_a, "a")):
                lam = float(np.sum(np.arange(pmf.size) * pmf))
                for linea in lineas_alrededor(lam):
                    tag = f"{linea:g}"
                    teq = prob_over_under_equipo(pmf, linea)
                    filas.append(
                        MercadoPredicho(
                            f"{etiqueta_base} Over {tag} {lado}",
                            f"{nombre}_{tag}_{prefijo}_over",
                            f"{nombre}_{tag}_{prefijo}",
                            0,
                            2,
                            categoria,
                            teq.over,
                            teq.push,
                        )
                    )
                    filas.append(
                        MercadoPredicho(
                            f"{etiqueta_base} Under {tag} {lado}",
                            f"{nombre}_{tag}_{prefijo}_under",
                            f"{nombre}_{tag}_{prefijo}",
                            1,
                            2,
                            categoria,
                            teq.under,
                            teq.push,
                        )
                    )

    if incluir:
        claves = set(incluir)
        filas = [f for f in filas if f.clave in claves or f.categoria in claves]
    return filas


# --------------------------------------------------------------------------------------
# Auditoría del cálculo de λ (media de liga · fuerzas · λ final)
# --------------------------------------------------------------------------------------

_ETIQUETAS_CONTEO = {
    "corners": "Corners",
    "faltas": "Faltas",
    "tarjetas_amarillas": "Tarjetas amarillas",
    "tarjetas_total": "Tarjetas (rojas x2)",
    "tarjetas_rojas": "Tarjetas rojas",
    "tiros": "Remates",
    "tiros_puerta": "Tiros a puerta",
}


def auditar_lambdas(
    conjunto: ConjuntoModelos,
    local: str,
    visitante: str,
    *,
    arbitro: str | None = None,
    factores: Mapping[str, float] | None = None,
) -> list[dict]:
    """Desglose auditable de λ por mercado: **media de liga · fuerzas · λ final**.

    Cada fila permite seguir la fórmula paso a paso::

        λ_local  = ataque_local · defensa_visita · media_liga_local · factor
        λ_visita = ataque_visita · defensa_local · media_liga_visita · factor

    * **Goles** (Dixon-Coles): media de liga usada como valor inicial de μ/γ,
      λ del modelo y la coherencia ``λ̄ / media_liga`` (``ok``).
    * **Conteos**: medias de liga del modelo, ratios de ataque/defensa de cada
      equipo, factor del árbitro y de contexto, y λ final (``esperadas``).
    """
    filas: list[dict] = []

    goles = conjunto.goles
    if goles is not None and goles.equipos:
        lh, la = goles.lambdas(str(local), str(visitante))
        ml, mv = float(goles.media_liga_local), float(goles.media_liga_visita)
        coh = goles.coherencia or {}
        r_l = float(coh.get("ratio_local", float("nan")))
        r_v = float(coh.get("ratio_visita", float("nan")))
        filas.append(
            {
                "Mercado": "Goles (Dixon-Coles)",
                "Media liga L": ml,
                "Media liga V": mv,
                "Fuerza L": lh / ml if ml > 0 else float("nan"),
                "Fuerza V": la / mv if mv > 0 else float("nan"),
                "Factor": 1.0,
                "λ local": lh,
                "λ visita": la,
                "Notas": (
                    f"media de liga como init de μ/γ · coherencia λ/media "
                    f"{r_l:.2f}/{r_v:.2f} " + ("✓" if coh.get("ok") else "✗")
                ),
            }
        )

    for nombre, modelo in conjunto.conteos.items():
        f = modelo.fuerzas
        if f is None:
            continue
        a_l = f.ataque_local.get(str(local), 1.0)
        d_v = f.defensa_visita.get(str(visitante), 1.0)
        a_v = f.ataque_visita.get(str(visitante), 1.0)
        d_l = f.defensa_local.get(str(local), 1.0)
        factor = 1.0
        notas: list[str] = ["media de liga × ataque × defensa"]
        if arbitro and modelo.factores_arbitro:
            f_ar = modelo.factores_arbitro.get(str(arbitro).strip())
            if f_ar is not None:
                factor *= float(f_ar)
                notas.append(f"árbitro ×{f_ar:.2f}")
        if factores and nombre in factores:
            f_ctx = float(factores[nombre])
            factor *= f_ctx
            if f_ctx != 1.0:
                notas.append(f"contexto ×{f_ctx:.2f}")
        lh, la = modelo.esperadas(
            str(local), str(visitante), arbitro=arbitro, factor=float((factores or {}).get(nombre, 1.0))
        )
        filas.append(
            {
                "Mercado": _ETIQUETAS_CONTEO.get(nombre, nombre),
                "Media liga L": float(f.media_liga_local),
                "Media liga V": float(f.media_liga_visita),
                "Fuerza L": a_l * d_v,
                "Fuerza V": a_v * d_l,
                "Factor": factor,
                "λ local": lh,
                "λ visita": la,
                "Notas": " · ".join(notas),
            }
        )
    return filas


# --------------------------------------------------------------------------------------
# Cuotas de casa presentes en el dataset
# --------------------------------------------------------------------------------------

_FUENTES: dict[str, dict[str, tuple[str, ...]]] = {
    "Avg": {"1x2": ("AvgH", "AvgD", "AvgA"), "ou_2.5": ("AvgOver25", "AvgUnder25"), "ah": ("AvgAHH", "AvgAHA")},
    "B365": {"1x2": ("B365H", "B365D", "B365A"), "ou_2.5": ("B365Over25", "B365Under25"), "ah": ("B365AHH", "B365AHA")},
    "PS": {"1x2": ("PSH", "PSD", "PSA"), "ou_2.5": ("POver25", "PUnder25"), "ah": ("PAHH", "PAHA")},
}


def cuotas_dataset(
    partido: pd.Series | dict,
    fuente: str = "Avg",
    *,
    alternativas: Sequence[str] = ("Avg", "B365", "PS"),
) -> dict[str, tuple[float, ...]]:
    """Cuotas disponibles en football-data para un partido.

    Devuelve ``{grupo: (cuota_1, cuota_2, ...)}`` para ``1x2``, ``ou_2.5`` y
    ``ah`` (según la fuente elegida, con reserva de las otras). Los mercados
    que football-data no cotiza (BTTS, otras líneas, corners…) no aparecen:
    el usuario debe introducirlos a mano.
    """
    orden = [fuente] + [f for f in alternativas if f != fuente]
    grupos: dict[str, tuple[float, ...]] = {}
    for grupo in _FUENTES[orden[0]]:  # "1x2", "ou_2.5", "ah"
        for fuente_intento in orden:
            cols = _FUENTES[fuente_intento][grupo]
            valores: list[float] = []
            for col in cols:
                v = _num(partido, col)
                if v is None:
                    break
                valores.append(v)
            if len(valores) == len(cols) and all(v and v > 0 for v in valores):
                grupos[grupo] = tuple(valores)
                break
    # la línea de hándicap viene en AHh (puede ser negativa)
    linea_ah = _num(partido, "AHh", positivo=False)
    if linea_ah is not None:
        grupos["linea_ah"] = (float(linea_ah),)
    return grupos


def _num(partido: pd.Series | dict, columna: str, *, positivo: bool = True) -> float | None:
    """Lee un valor numérico del partido; ``None`` si falta o no es válido.

    ``positivo=True`` exige cuotas > 0; se desactiva para la línea de
    hándicap (``AHh``), que puede ser negativa.
    """
    try:
        v = partido[columna]
    except (KeyError, IndexError, TypeError):
        return None
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    if positivo and f <= 0:
        return None
    return f


def prob_sin_margen_dataset(
    partido: pd.Series | dict,
    grupo: str,
    metodo: value.MetodoMargen = "proporcional",
    *,
    fuente: str = "Avg",
) -> tuple[float, ...]:
    """Probabilidades sin margen de las cuotas de casa para un grupo."""
    cuotas = cuotas_dataset(partido, fuente).get(grupo)
    if not cuotas:
        return ()
    return tuple(value.quitar_margen(cuotas, metodo)[0])
