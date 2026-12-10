"""Fase 5 — Backtest walk-forward sin fugas de datos futuros.

Protocolo: se recorren las jornadas en orden cronológico y, para cada una, el
modelo se entrena **solo** con partidos cuya fecha es estrictamente anterior
(``fecha_corte_train < fecha``) y se predicen las apuestas de esa jornada.
Nunca se usa información futura.

Métricas:

* **Brier**: ``mean (p − y)²`` (multiclase en 1X2: ``Σ_c (p_c − y_c)²``).
* **Log-loss**: ``−mean log p_correcta``.
* **Calibración**: tabla de bins (prob. predicha vs frecuencia observada) y
  pendiente/intercepto de una regresión logit (``statsmodels``) sobre
  ``logit(p)``.
* **Comparación**: las mismas métricas con las probabilidades sin margen de
  Pinnacle/Avg del dataset.
* **ROI**: stake plano de 1 unidad sólo si ``EV > umbral``; beneficio
  ``(cuota − 1)`` si acierta, ``−1`` si falla.

Los resultados se guardan en CSV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import data as datos
from . import league_stats, markets, value
from .models import DixonColes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CARPETA_RESULTADOS = PROJECT_ROOT / "resultados"


@dataclass
class ConfigBacktest:
    """Ajustes del backtest."""

    xi: float = 0.0018
    umbral_ev: float = 0.03
    fuente_cuotas: str = "PS"
    """Fuente preferida de cuotas (PS = Pinnacle, luego Avg/B365)."""
    metodo_margen: value.MetodoMargen = "proporcional"
    lineas_ou: tuple[float, ...] = (2.5,)
    refit_cada: int = 1
    """Reentrenar el modelo cada N jornadas (1 = todas)."""
    min_historico: int = 60
    """Partidos mínimos de historial antes de empezar a predecir."""
    n_min_temporada: int = 50
    """Partidos mín. de temporada para la media de liga del init (mezcla si menos)."""
    max_jornadas: int | None = None
    """Limita el número de jornadas simuladas (para pruebas rápidas)."""
    ligas: tuple[str, ...] = ()
    temporadas: tuple[str, ...] = ()


@dataclass
class ResultadosBacktest:
    """Salida completa del walk-forward."""

    predicciones: pd.DataFrame
    metricas: pd.DataFrame
    calibracion: pd.DataFrame
    roi: pd.DataFrame
    config: ConfigBacktest

    @property
    def n_predicciones(self) -> int:
        return int(len(self.predicciones))

    @property
    def n_apuestas(self) -> int:
        return int(self.predicciones["apuesta"].sum()) if self.n_predicciones else 0

    @property
    def roi_total(self) -> float:
        if self.n_apuestas == 0:
            return float("nan")
        p = self.predicciones
        return float(p.loc[p["apuesta"], "beneficio"].sum() / self.n_apuestas)

    @property
    def beneficio(self) -> float:
        if self.n_predicciones == 0:
            return 0.0
        p = self.predicciones
        return float(p.loc[p["apuesta"], "beneficio"].sum())

    def guardar(self, carpeta: str | Path = CARPETA_RESULTADOS) -> dict[str, Path]:
        """Escribe los CSV de predicciones, métricas, calibración y ROI."""
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        rutas = {
            "predicciones": carpeta / "predicciones.csv",
            "metricas": carpeta / "metricas.csv",
            "calibracion": carpeta / "calibracion.csv",
            "roi": carpeta / "roi.csv",
        }
        self.predicciones.to_csv(rutas["predicciones"], index=False, encoding="utf-8-sig")
        self.metricas.to_csv(rutas["metricas"], index=False, encoding="utf-8-sig")
        self.calibracion.to_csv(rutas["calibracion"], index=False, encoding="utf-8-sig")
        self.roi.to_csv(rutas["roi"], index=False, encoding="utf-8-sig")
        return rutas


# --------------------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------------------


def brier_multiclase(probabilidades: np.ndarray, verdadero: np.ndarray) -> float:
    """``mean Σ_c (p_ic − y_ic)²`` — Brier multiclase (1X2 con 3 opciones)."""
    p = np.asarray(probabilidades, dtype=float)
    y = np.asarray(verdadero, dtype=float)
    if p.size == 0:
        return float("nan")
    return float(np.mean(np.sum((p - y) ** 2, axis=1)))


def brier_binario(prob: np.ndarray, y: np.ndarray) -> float:
    """``mean (p − y)²`` para mercados binarios (Over/Under)."""
    p = np.asarray(prob, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.size == 0:
        return float("nan")
    return float(np.mean((p - y) ** 2))


def log_loss(prob: np.ndarray, y: np.ndarray) -> float:
    """``−mean [y·log p + (1−y)·log(1−p)]`` con clip en ``[1e-12, 1−1e-12]``."""
    p = np.clip(np.asarray(prob, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=float)
    if p.size == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tabla_calibracion(
    prob: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Bins de probabilidad predicha vs frecuencia observada.

    Devuelve ``bin_inferior, bin_superior, prob_media, frecuencia_real,
    n_predicciones``.
    """
    p = np.asarray(prob, dtype=float)
    y = np.asarray(y, dtype=float)
    validos = np.isfinite(p) & np.isfinite(y)
    p, y = p[validos], y[validos]
    bordes = np.linspace(0.0, 1.0, n_bins + 1)
    filas = []
    for i in range(n_bins):
        lo, hi = bordes[i], bordes[i + 1]
        sel = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        filas.append(
            {
                "bin_inferior": lo,
                "bin_superior": hi,
                "prob_media": float(p[sel].mean()) if sel.any() else np.nan,
                "frecuencia_real": float(y[sel].mean()) if sel.any() else np.nan,
                "n_predicciones": int(sel.sum()),
            }
        )
    return pd.DataFrame(filas)


def pendiente_calibracion(prob: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Regresión logit ``logit(y) = a + b·logit(p)`` (statsmodels).

    ``b ≈ 1`` y ``a ≈ 0`` indican calibración perfecta; ``b < 1`` significa
    predicciones excesivamente extremas.
    """
    out = {"pendiente": float("nan"), "intercepto": float("nan")}
    p = np.asarray(prob, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(p) & np.isfinite(y) & (p > 0) & (p < 1)
    if ok.sum() < 30 or len(np.unique(y[ok])) < 2:
        return out
    try:
        import statsmodels.api as sm

        x = sm.add_constant(np.log(p[ok] / (1 - p[ok])))
        ajuste = sm.Logit(y[ok], x).fit(disp=0, maxiter=100)
        out["pendiente"] = float(ajuste.params[1])
        out["intercepto"] = float(ajuste.params[0])
    except Exception:  # noqa: BLE001 - la calibración no debe tumbar el backtest
        return out
    return out


def curva_roi(predicciones: pd.DataFrame) -> pd.DataFrame:
    """ROI acumulado por jornada de las apuestas simuladas (stake 1)."""
    p = predicciones[predicciones["apuesta"]].copy()
    if p.empty:
        return pd.DataFrame(columns=["fecha", "apuestas", "aciertos", "beneficio_jornada", "beneficio_acum", "roi_acum"])
    p = p.sort_values("fecha")
    p["fecha"] = pd.to_datetime(p["fecha"])
    agr = p.groupby("fecha").agg(
        apuestas=("beneficio", "size"),
        aciertos=("acertada", "sum"),
        beneficio_jornada=("beneficio", "sum"),
    ).reset_index()
    agr["beneficio_acum"] = agr["beneficio_jornada"].cumsum()
    agr["apuestas_acum"] = agr["apuestas"].cumsum()
    agr["roi_acum"] = agr["beneficio_acum"] / agr["apuestas_acum"]
    return agr.drop(columns=["apuestas_acum"])


# --------------------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------------------


def _medias_liga_init(
    entrenamiento: pd.DataFrame,
    predecir: pd.DataFrame,
    cfg: ConfigBacktest,
    jornada: object,
) -> tuple[float, float] | None:
    """Media de goles de la liga para inicializar Dixon-Coles (**sin fugas**).

    Usa :func:`league_stats.get_league_avg` de la temporada del partido con
    ``fecha_corte = jornada``: sólo partidos anteriores a la jornada (los del
    propio entrenamiento) y, si la temporada aún tiene menos de
    ``n_min_temporada`` partidos, se mezcla con la temporada anterior. Si no
    hay columnas de liga/temporada, devuelve ``None`` (el modelo calcula su
    media de la muestra).
    """
    if "Liga" not in entrenamiento.columns or "Temporada" not in entrenamiento.columns:
        return None
    try:
        liga = str(predecir["Liga"].iloc[0]) if "Liga" in predecir.columns and len(predecir) else ""
        temporada = (
            str(predecir["Temporada"].iloc[0]) if "Temporada" in predecir.columns and len(predecir) else ""
        )
        r = league_stats.get_league_avg(
            liga,
            temporada,
            "goles",
            pd.Timestamp(jornada),
            xi=cfg.xi,
            n_min=cfg.n_min_temporada,
            df=entrenamiento,
        )
        if r.valida:
            return (r.media_local, r.media_visitante)
    except (KeyError, ValueError, TypeError):
        return None
    return None


def walk_forward(
    df: pd.DataFrame,
    config: ConfigBacktest | None = None,
    progreso: Callable[[str, float], None] | None = None,
) -> ResultadosBacktest:
    """Ejecuta el backtest jornada a jornada (sin fugas de datos futuros).

    ``progreso(mensaje, fracción)`` permite pintar una barra de progreso.
    """
    cfg = config or ConfigBacktest()
    marco = df.copy()
    marco["Date"] = pd.to_datetime(marco["Date"])
    marco = marco.dropna(subset=["FTHG", "FTAG", "HomeTeam", "AwayTeam"])
    if cfg.ligas:
        marco = marco[marco["Liga"].isin(cfg.ligas)] if "Liga" in marco.columns else marco
    if cfg.temporadas and "Temporada" in marco.columns:
        marco = marco[marco["Temporada"].isin(cfg.temporadas)]
    marco = marco.sort_values("Date").reset_index(drop=True)
    if marco.empty:
        raise ValueError("No hay datos para el backtest con los filtros elegidos.")

    jornadas = sorted(marco["Date"].unique())
    if cfg.max_jornadas:
        jornadas = jornadas[: cfg.max_jornadas]

    modelo: DixonColes | None = None
    theta_previo: tuple[np.ndarray, tuple[str, ...]] | None = None
    filas: list[dict] = []
    n_jornadas_predecidas = 0

    for idx, jornada in enumerate(jornadas, start=1):
        entrenamiento = marco[marco["Date"] < jornada]
        predecir = marco[marco["Date"] == jornada]
        if entrenamiento.empty or len(entrenamiento) < cfg.min_historico or predecir.empty:
            continue
        necesita_ajuste = modelo is None or ((idx - 1) % max(cfg.refit_cada, 1) == 0)
        if necesita_ajuste:
            medias = _medias_liga_init(entrenamiento, predecir, cfg, jornada)
            modelo = DixonColes.desde_datos(entrenamiento, xi=cfg.xi, inicio=theta_previo, medias_liga=medias)
            theta_previo = (modelo.exportar_theta(), tuple(modelo.equipos))
        assert modelo is not None
        n_jornadas_predecidas += 1
        if progreso:
            progreso(f"jornada {pd.Timestamp(jornada).date()}", idx / max(len(jornadas), 1))

        for _, partido in predecir.iterrows():
            filas.extend(
                _predecir_partido(partido, modelo, cfg)
            )

    columnas = [
        "fecha", "liga", "local", "visitante", "mercado", "clave", "seleccion",
        "prob_modelo", "cuota_casa", "prob_casa_novig", "overround", "resultado",
        "acertada", "ev", "apuesta", "beneficio", "fecha_corte_train", "n_train",
    ]
    predicciones = pd.DataFrame(filas, columns=columnas)
    if predicciones.empty:
        return ResultadosBacktest(
            predicciones=pd.DataFrame(columns=columnas),
            metricas=pd.DataFrame(),
            calibracion=pd.DataFrame(),
            roi=pd.DataFrame(),
            config=cfg,
        )
    predicciones["fecha"] = pd.to_datetime(predicciones["fecha"])
    predicciones["fecha_corte_train"] = pd.to_datetime(predicciones["fecha_corte_train"])

    metricas = calcular_metricas(predicciones)
    calibracion = tabla_calibracion(
        predicciones["prob_modelo"].to_numpy(), predicciones["resultado"].to_numpy()
    )
    roi = curva_roi(predicciones)
    return ResultadosBacktest(
        predicciones=predicciones,
        metricas=metricas,
        calibracion=calibracion,
        roi=roi,
        config=cfg,
    )


def _predecir_partido(partido: pd.Series, modelo: DixonColes, cfg: ConfigBacktest) -> list[dict]:
    """Filas de predicción (1X2 + Over/Under) de un partido."""
    local = str(partido["HomeTeam"])
    visitante = str(partido["AwayTeam"])
    fecha = partido["Date"]
    liga = str(partido.get("Liga", ""))
    matriz = modelo.matriz(local, visitante)
    cuotas = markets.cuotas_dataset(
        partido, cfg.fuente_cuotas, alternativas=("PS", "Avg", "B365")
    )
    filas: list[dict] = []

    # ------------------------------------------------------------------ 1X2
    r1x2 = markets.prob_1x2(matriz)
    ftr = str(partido.get("FTR", "") or "")
    if "1x2" in cuotas:
        cuotas_1x2 = cuotas["1x2"]
        novig = value.quitar_margen(cuotas_1x2, cfg.metodo_margen)[0]
        for i, (etiqueta, prob, resultado_sel) in enumerate(
            (
                ("Local", r1x2.local, 1.0 if ftr == "H" else 0.0),
                ("Empate", r1x2.empate, 1.0 if ftr == "D" else 0.0),
                ("Visitante", r1x2.visitante, 1.0 if ftr == "A" else 0.0),
            )
        ):
            filas.append(
                _fila(
                    partido, modelo, cfg, fecha, liga, local, visitante,
                    mercado=f"1X2 {etiqueta}", clave="1x2", seleccion=etiqueta,
                    prob=prob, cuota=cuotas_1x2[i], novig=float(novig[i]),
                    resultado=resultado_sel, grupo_cuotas=cuotas_1x2,
                )
            )

    # ------------------------------------------------------- Over/Under 2.5
    for linea in cfg.lineas_ou:
        grupo = f"ou_{linea:g}"
        if grupo not in cuotas:
            continue
        ou = markets.prob_over_under(matriz, linea)
        total = float(partido["FTHG"]) + float(partido["FTAG"])
        cuotas_ou = cuotas[grupo]
        novig = value.quitar_margen(cuotas_ou, cfg.metodo_margen)[0]
        for i, (etiqueta, prob, resultado_sel) in enumerate(
            (
                ("Over", ou.over, 1.0 if total > linea else 0.0),
                ("Under", ou.under, 1.0 if total <= linea else 0.0),
            )
        ):
            filas.append(
                _fila(
                    partido, modelo, cfg, fecha, liga, local, visitante,
                    mercado=f"Over/Under {linea:g} ({etiqueta})", clave=grupo,
                    seleccion=etiqueta, prob=prob, cuota=cuotas_ou[i],
                    novig=float(novig[i]), resultado=resultado_sel,
                    grupo_cuotas=cuotas_ou,
                )
            )
    return filas


def _fila(
    partido: pd.Series,
    modelo: DixonColes,
    cfg: ConfigBacktest,
    fecha,
    liga: str,
    local: str,
    visitante: str,
    *,
    mercado: str,
    clave: str,
    seleccion: str,
    prob: float,
    cuota: float,
    novig: float,
    resultado: float,
    grupo_cuotas: Sequence[float],
) -> dict:
    """Convierte una selección en fila de resultado con EV, stake y beneficio."""
    esperado = value.ev(prob, cuota)
    apuesta = bool(np.isfinite(esperado) and esperado > cfg.umbral_ev and cuota > 1)
    acertada = bool(resultado == 1.0)
    beneficio = (cuota - 1.0) if acertada else -1.0
    return {
        "fecha": fecha,
        "liga": liga,
        "local": local,
        "visitante": visitante,
        "mercado": mercado,
        "clave": clave,
        "seleccion": seleccion,
        "prob_modelo": prob,
        "cuota_casa": cuota,
        "prob_casa_novig": novig,
        "overround": value.overround(grupo_cuotas),
        "resultado": resultado,
        "acertada": acertada,
        "ev": esperado,
        "apuesta": apuesta,
        "beneficio": beneficio if apuesta else 0.0,
        "fecha_corte_train": modelo.fecha_corte,
        "n_train": modelo.n_partidos,
    }


def calcular_metricas(predicciones: pd.DataFrame) -> pd.DataFrame:
    """Brier / log-loss / calibración del modelo y de las cuotas sin margen.

    Una fila por mercado (``1X2`` multiclase y cada línea de Over/Under),
    más el ROI de las apuestas simuladas con ``EV > umbral``.
    """
    p = predicciones
    filas: list[dict] = []

    # ROI por grupo de mercado
    roi_por_clave: dict[str, dict] = {}
    for clave, g in p.groupby("clave"):
        apuestas = g[g["apuesta"]]
        roi_por_clave[clave] = {
            "apuestas": int(len(apuestas)),
            "aciertos": int(apuestas["acertada"].sum()),
            "beneficio": float(apuestas["beneficio"].sum()),
            "roi": float(apuestas["beneficio"].sum() / len(apuestas)) if len(apuestas) else float("nan"),
        }

    # 1X2 multiclase: una fila por partido con las tres selecciones
    uno = p[p["clave"] == "1x2"]
    if not uno.empty:
        pis, ys, casa = [], [], []
        for _, g in uno.groupby(["fecha", "local", "visitante"], sort=False):
            if len(g) != 3:
                continue
            pis.append(g["prob_modelo"].to_numpy())
            ys.append(g["resultado"].to_numpy())
            casa.append(g["prob_casa_novig"].to_numpy())
        if pis:
            pis_a, ys_a, casa_a = map(np.asarray, (pis, ys, casa))
            filas.append(
                {
                    "clave": "1x2",
                    "mercado": "1X2 (multiclase)",
                    "n": int(len(pis_a) * 3),
                    "brier_modelo": brier_multiclase(pis_a, ys_a),
                    "brier_casa": brier_multiclase(casa_a, ys_a),
                    "log_loss_modelo": _log_loss_multiclase(pis_a, ys_a),
                    "log_loss_casa": _log_loss_multiclase(casa_a, ys_a),
                    "pendiente_calibracion": pendiente_calibracion(
                        uno["prob_modelo"].to_numpy(), uno["resultado"].to_numpy()
                    )["pendiente"],
                }
            )

    # Over/Under binario por línea
    for clave, g in p[p["clave"] != "1x2"].groupby("clave"):
        filas.append(
            {
                "clave": clave,
                "mercado": f"Over/Under {clave.replace('ou_', '')}",
                "n": int(len(g)),
                "brier_modelo": brier_binario(g["prob_modelo"].to_numpy(), g["resultado"].to_numpy()),
                "brier_casa": brier_binario(g["prob_casa_novig"].to_numpy(), g["resultado"].to_numpy()),
                "log_loss_modelo": log_loss(g["prob_modelo"].to_numpy(), g["resultado"].to_numpy()),
                "log_loss_casa": log_loss(g["prob_casa_novig"].to_numpy(), g["resultado"].to_numpy()),
                "pendiente_calibracion": pendiente_calibracion(
                    g["prob_modelo"].to_numpy(), g["resultado"].to_numpy()
                )["pendiente"],
            }
        )

    for fila in filas:
        fila.update(roi_por_clave.get(fila["clave"], {}))
    return pd.DataFrame(filas)


def _log_loss_multiclase(p: np.ndarray, y: np.ndarray) -> float:
    """``−mean log p_correcta`` sobre matrices (n_partidos × 3)."""
    if p.size == 0:
        return float("nan")
    idx = np.argmax(y, axis=1)
    elegidas = p[np.arange(p.shape[0]), idx]
    return float(-np.mean(np.log(np.clip(elegidas, 1e-12, 1.0))))


def ejecutar(
    db: str | Path | None = None,
    config: ConfigBacktest | None = None,
    guardar: bool = True,
    progreso: Callable[[str, float], None] | None = None,
    carpeta: str | Path = CARPETA_RESULTADOS,
) -> ResultadosBacktest:
    """Carga la BD, ejecuta el walk-forward y (opcionalmente) guarda los CSV en ``carpeta``."""
    ruta = Path(db) if db else datos.DB_PATH
    df = datos.leer_partidos(ruta)
    if df.empty:
        raise ValueError(f"No hay partidos en {ruta}. Importa primero un Excel en la pestaña Datos.")
    res = walk_forward(df, config, progreso=progreso)
    if guardar:
        res.guardar(carpeta)
    return res
