"""Backtest walk-forward del Monte Carlo por mercado.

Uso::

    python -m app.mc_backtest --liga E0 --temporada 2024/25 --n-sim 2000

Para cada jornada:

* se entrena :class:`app.montecarlo.ModeloCompeticion` **solo con partidos
  anteriores** a la fecha de la jornada (sin fugas);
* se simulan todos los partidos de la jornada;
* se guardan Brier, log-loss y calibración por mercado/línea;
* en goles y 1X2 se compara además contra las cuotas de cierre de Pinnacle o
  Bet365 cuando el dataset las trae.

La salida se escribe en ``resultados/`` (o la carpeta indicada con
``--salida``): ``detalle.csv``, ``resumen.csv`` y ``calibracion.csv``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from . import backtest as bt
from . import data as datos
from . import montecarlo as mc

DEFAULT_N_SIM_BACKTEST = 2_000
DEFAULT_MIN_TRAIN = 100


@dataclass
class ResultadoBacktestMC:
    """Detalle, resumen y curvas de calibración del walk-forward."""

    detalle: pd.DataFrame
    resumen: pd.DataFrame
    calibracion: pd.DataFrame
    n_jornadas: int = 0
    n_partidos: int = 0
    errores: tuple[str, ...] = ()

    def guardar(self, carpeta: str | Path = "resultados") -> dict[str, Path]:
        """Guarda los tres CSV (UTF-8 con BOM) y devuelve sus rutas."""
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        rutas = {
            "detalle": carpeta / "mc_detalle.csv",
            "resumen": carpeta / "mc_resumen.csv",
            "calibracion": carpeta / "mc_calibracion.csv",
        }
        self.detalle.to_csv(rutas["detalle"], index=False, encoding="utf-8-sig")
        self.resumen.to_csv(rutas["resumen"], index=False, encoding="utf-8-sig")
        self.calibracion.to_csv(rutas["calibracion"], index=False, encoding="utf-8-sig")
        return rutas


def asignar_jornadas(df: pd.DataFrame, dias: int = 4) -> pd.DataFrame:
    """Agrupa fechas separadas por ``dias`` o menos en la misma jornada.

    El umbral debe ser menor que 7 días: las jornadas semanales están separadas
    exactamente por 7 días y, con un umbral de 7, toda la temporada acabaría en
    el mismo grupo.
    """
    out = df.copy()
    if "Date" not in out.columns:
        out["_jornada"] = 1
        return out
    fechas = sorted(pd.to_datetime(out["Date"], errors="coerce").dropna().dt.normalize().unique())
    mapa: dict[pd.Timestamp, int] = {}
    actual = 0
    anterior: pd.Timestamp | None = None
    for fecha in fechas:
        if anterior is None or (pd.Timestamp(fecha) - anterior).days > int(dias):
            actual += 1
        mapa[pd.Timestamp(fecha)] = actual
        anterior = pd.Timestamp(fecha)
    out["_jornada"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize().map(mapa)
    return out


def _cuotas_1x2(partido: pd.Series) -> tuple[float, float, float] | None:
    """Probabilidades sin margen de Pinnacle o Bet365 para 1X2."""
    for cols in (("PSH", "PSD", "PSA"), ("B365H", "B365D", "B365A"), ("AvgH", "AvgD", "AvgA")):
        if not all(c in partido.index for c in cols):
            continue
        try:
            cuotas = [float(partido[c]) for c in cols]
        except (TypeError, ValueError):
            continue
        if not all(np.isfinite(c) and c > 1.0 for c in cuotas):
            continue
        inv = np.array([1.0 / c for c in cuotas], dtype=float)
        if inv.sum() > 0:
            p = inv / inv.sum()
            return float(p[0]), float(p[1]), float(p[2])
    return None


def _cuotas_ou25(partido: pd.Series) -> tuple[float, float] | None:
    """Probabilidades sin margen de Over/Under 2.5 (Pinnacle/Bet365/Avg)."""
    for cols in (
        ("POver25", "PUnder25"),
        ("B365Over25", "B365Under25"),
        ("AvgOver25", "AvgUnder25"),
    ):
        if not all(c in partido.index for c in cols):
            continue
        try:
            over, under = float(partido[cols[0]]), float(partido[cols[1]])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(over) and np.isfinite(under) and over > 1 and under > 1):
            continue
        inv = np.array([1.0 / over, 1.0 / under])
        p = inv / inv.sum()
        return float(p[0]), float(p[1])
    return None


def _metricas_binarias(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return bt.brier_binario(p, y), bt.log_loss(p, y)


def _fila_detalle(
    *,
    jornada: int,
    partido: pd.Series,
    mercado: str,
    linea: float | None,
    seleccion: str,
    prob: float,
    real: float,
    prob_mercado: float | None = None,
) -> dict:
    return {
        "jornada": int(jornada),
        "fecha": pd.Timestamp(partido["Date"]).date().isoformat(),
        "liga": str(partido.get("Liga", "")),
        "local": str(partido.get("HomeTeam", "")),
        "visitante": str(partido.get("AwayTeam", "")),
        "mercado": str(mercado),
        "linea": float(linea) if linea is not None and np.isfinite(linea) else np.nan,
        "seleccion": str(seleccion),
        "prob": float(prob),
        "real": float(real),
        "brier": float((float(prob) - float(real)) ** 2),
        "logloss": float(
            -(
                float(real) * np.log(np.clip(float(prob), 1e-12, 1 - 1e-12))
                + (1.0 - float(real)) * np.log(np.clip(1.0 - float(prob), 1e-12, 1 - 1e-12))
            )
        ),
        "prob_mercado": float(prob_mercado) if prob_mercado is not None else np.nan,
    }


def _resumen(detalle: pd.DataFrame) -> pd.DataFrame:
    if detalle.empty:
        return pd.DataFrame(
            columns=[
                "mercado", "linea", "seleccion", "n", "prob_media",
                "frecuencia_real", "brier", "logloss", "brier_casa",
                "logloss_casa", "n_casa",
            ]
        )
    filas: list[dict] = []
    agrupado = detalle.groupby(["mercado", "linea", "seleccion"], dropna=False, sort=True)
    for (mercado, linea, seleccion), grupo in agrupado:
        p = grupo["prob"].to_numpy(float)
        y = grupo["real"].to_numpy(float)
        brier, logloss = _metricas_binarias(p, y)
        fila = {
            "mercado": mercado,
            "linea": linea,
            "seleccion": seleccion,
            "n": int(len(grupo)),
            "prob_media": float(np.nanmean(p)),
            "frecuencia_real": float(np.nanmean(y)),
            "brier": brier,
            "logloss": logloss,
            "brier_casa": np.nan,
            "logloss_casa": np.nan,
            "n_casa": 0,
        }
        casa = grupo.loc[grupo["prob_mercado"].notna()]
        if not casa.empty:
            pc = casa["prob_mercado"].to_numpy(float)
            yc = casa["real"].to_numpy(float)
            bc, lc = _metricas_binarias(pc, yc)
            fila["brier_casa"] = bc
            fila["logloss_casa"] = lc
            fila["n_casa"] = int(len(casa))
        filas.append(fila)
    return pd.DataFrame(filas).sort_values(["mercado", "linea", "seleccion"]).reset_index(drop=True)


def _calibracion(detalle: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    if detalle.empty:
        return pd.DataFrame()
    piezas: list[pd.DataFrame] = []
    for (mercado, linea, seleccion), grupo in detalle.groupby(
        ["mercado", "linea", "seleccion"], dropna=False, sort=True
    ):
        tabla = bt.tabla_calibracion(
            grupo["prob"].to_numpy(float), grupo["real"].to_numpy(float), n_bins=n_bins
        )
        if tabla.empty:
            continue
        tabla.insert(0, "mercado", mercado)
        tabla.insert(1, "linea", linea)
        tabla.insert(2, "seleccion", seleccion)
        piezas.append(tabla)
    return pd.concat(piezas, ignore_index=True) if piezas else pd.DataFrame()


def backtest_walk_forward(
    df: pd.DataFrame,
    *,
    liga: str | None = None,
    temporada: str | None = None,
    config: mc.ConfigMC | None = None,
    n_sim: int = DEFAULT_N_SIM_BACKTEST,
    min_train: int = DEFAULT_MIN_TRAIN,
    max_jornadas: int | None = None,
    progreso: Callable[[str, float], None] | None = None,
) -> ResultadoBacktestMC:
    """Ejecuta el backtest sin fugas de datos futuros.

    ``n_sim`` se deja más bajo por defecto que en la interfaz para que un
    campeonato completo termine en un tiempo razonable; súbelo a ``20000`` si
    quieres replicar exactamente la simulación de la app.
    """
    if df.empty:
        raise ValueError("No hay partidos para el backtest Monte Carlo.")
    trabajo = df.copy()
    trabajo["Date"] = pd.to_datetime(trabajo.get("Date"), errors="coerce")
    trabajo = trabajo.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
    if "Liga" in trabajo.columns and liga:
        trabajo = trabajo.loc[trabajo["Liga"].astype(str) == str(liga)]
    if "Temporada" in trabajo.columns and temporada:
        trabajo = trabajo.loc[trabajo["Temporada"].astype(str) == str(temporada)]
    if trabajo.empty:
        raise ValueError("No hay partidos para los filtros indicados.")
    trabajo = asignar_jornadas(trabajo).sort_values(["Date", "HomeTeam"]).reset_index(drop=True)

    cfg = config or mc.ConfigMC(n_sim=n_sim)
    if config is None:
        cfg.n_sim = max(100, int(n_sim))

    jornadas = sorted(j for j in trabajo["_jornada"].dropna().unique())

    filas: list[dict] = []
    errores: list[str] = []
    partidos_simulados = 0
    jornadas_procesadas = 0
    for idx, jornada in enumerate(jornadas, start=1):
        if max_jornadas is not None and jornadas_procesadas >= int(max_jornadas):
            break
        partidos = trabajo.loc[trabajo["_jornada"] == jornada].copy()
        if partidos.empty:
            continue
        fecha_corte = pd.Timestamp(partidos["Date"].min())
        entrenamiento = trabajo.loc[trabajo["Date"] < fecha_corte].copy()
        if len(entrenamiento) < int(min_train):
            continue
        jornadas_procesadas += 1
        try:
            modelo = mc.ajustar_competicion(entrenamiento, cfg, fecha_corte=fecha_corte)
        except Exception as exc:  # noqa: BLE001 - una jornada no debe romper todo
            errores.append(f"jornada {jornada}: {exc}")
            continue

        if progreso:
            progreso(
                f"jornada {fecha_corte.date()} ({len(partidos)} partidos)",
                idx / max(len(jornadas), 1),
            )

        for _, partido in partidos.iterrows():
            if pd.isna(partido.get("FTHG")) or pd.isna(partido.get("FTAG")):
                continue
            try:
                res = modelo.simular(
                    str(partido["HomeTeam"]),
                    str(partido["AwayTeam"]),
                    arbitro=(
                        str(partido["Referee"])
                        if "Referee" in partido.index and pd.notna(partido.get("Referee"))
                        else None
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                errores.append(
                    f"{partido.get('HomeTeam')} - {partido.get('AwayTeam')}: {exc}"
                )
                continue
            partidos_simulados += 1

            # 1X2 y goles O/U 2.5 contra el cierre.
            casa_1x2 = _cuotas_1x2(partido)
            casa_ou25 = _cuotas_ou25(partido)
            marcador_local = float(partido["FTHG"])
            marcador_visita = float(partido["FTAG"])
            if res.get("1x2"):
                uno = res["1x2"]
                resultados_1x2 = {
                    "Local": (marcador_local > marcador_visita),
                    "Empate": (marcador_local == marcador_visita),
                    "Visitante": (marcador_local < marcador_visita),
                }
                probs_1x2 = {
                    "Local": uno["local"],
                    "Empate": uno["empate"],
                    "Visitante": uno["visitante"],
                }
                for pos, seleccion in enumerate(("Local", "Empate", "Visitante")):
                    filas.append(
                        _fila_detalle(
                            jornada=int(jornada),
                            partido=partido,
                            mercado="1X2",
                            linea=None,
                            seleccion=seleccion,
                            prob=probs_1x2[seleccion],
                            real=float(resultados_1x2[seleccion]),
                            prob_mercado=casa_1x2[pos] if casa_1x2 else None,
                        )
                    )

            for mercado, spec in mc.MERCADOS.items():
                if mercado == "Ambos marcan":
                    if res.get("btts"):
                        b = res["btts"]
                        real_si = float(marcador_local > 0 and marcador_visita > 0)
                        filas.append(
                            _fila_detalle(
                                jornada=int(jornada), partido=partido, mercado=mercado,
                                linea=None, seleccion="Sí", prob=b["si"], real=real_si,
                            )
                        )
                        filas.append(
                            _fila_detalle(
                                jornada=int(jornada), partido=partido, mercado=mercado,
                                linea=None, seleccion="No", prob=b["no"], real=1.0 - real_si,
                            )
                        )
                    continue
                salida = (res.get("mercados") or {}).get(mercado)
                if not salida:
                    continue
                total_real = (
                    float(partido[spec["h"]]) + float(partido[spec["a"]])
                    if spec["h"] in partido.index and spec["a"] in partido.index
                    and pd.notna(partido.get(spec["h"])) and pd.notna(partido.get(spec["a"]))
                    else np.nan
                )
                if not np.isfinite(total_real):
                    continue
                for linea in spec["lineas"]:
                    probs = salida["lineas"].get(float(linea))
                    if not probs:
                        continue
                    real_over = float(total_real > float(linea))
                    real_under = float(total_real < float(linea))
                    prob_casa = None
                    if mercado == "Goles" and float(linea) == 2.5 and casa_ou25:
                        prob_casa = casa_ou25[0]
                    filas.append(
                        _fila_detalle(
                            jornada=int(jornada), partido=partido, mercado=mercado,
                            linea=float(linea), seleccion="Over",
                            prob=probs["over"], real=real_over, prob_mercado=prob_casa,
                        )
                    )
                    filas.append(
                        _fila_detalle(
                            jornada=int(jornada), partido=partido, mercado=mercado,
                            linea=float(linea), seleccion="Under",
                            prob=probs["under"], real=real_under,
                            prob_mercado=(casa_ou25[1] if mercado == "Goles" and float(linea) == 2.5 and casa_ou25 else None),
                        )
                    )

    detalle = pd.DataFrame(filas)
    if not detalle.empty:
        detalle = detalle.sort_values(
            ["jornada", "fecha", "local", "visitante", "mercado", "linea", "seleccion"]
        ).reset_index(drop=True)
    resumen = _resumen(detalle)
    calibracion = _calibracion(detalle)
    return ResultadoBacktestMC(
        detalle=detalle,
        resumen=resumen,
        calibracion=calibracion,
        n_jornadas=jornadas_procesadas,
        n_partidos=partidos_simulados,
        errores=tuple(errores),
    )


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.mc_backtest",
        description="Backtest walk-forward del Monte Carlo por mercado.",
    )
    p.add_argument("--db", type=Path, default=datos.DB_PATH)
    p.add_argument("--liga", default=None, help="Código de liga, p. ej. E0")
    p.add_argument("--temporada", default=None, help="Temporada, p. ej. 2024/25")
    p.add_argument("--n-sim", type=int, default=DEFAULT_N_SIM_BACKTEST)
    p.add_argument("--min-train", type=int, default=DEFAULT_MIN_TRAIN)
    p.add_argument("--jornadas", type=int, default=None, help="Limita las jornadas")
    p.add_argument("--salida", type=Path, default=Path("resultados"))
    p.add_argument("--semilla", type=int, default=mc.SEMILLA_DEFECTO)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    df = datos.leer_partidos(args.db)
    if df.empty:
        print("La base de datos está vacía.")
        return 1
    config = mc.ConfigMC(
        n_sim=int(args.n_sim),
        semilla=int(args.semilla),
    )
    try:
        res = backtest_walk_forward(
            df,
            liga=args.liga,
            temporada=args.temporada,
            config=config,
            n_sim=int(args.n_sim),
            min_train=int(args.min_train),
            max_jornadas=args.jornadas,
            progreso=lambda msg, frac: print(f"\r[{frac * 100:5.1f} %] {msg}", end="", flush=True),
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    print()
    if res.errores:
        print(f"Avisos: {len(res.errores)} (la primera: {res.errores[0]})")
    print(
        f"Jornadas: {res.n_jornadas} · partidos simulados: {res.n_partidos} · "
        f"filas de detalle: {len(res.detalle)}"
    )
    if not res.resumen.empty:
        print(res.resumen.to_string(index=False))
    rutas = res.guardar(args.salida)
    print("CSV guardados:")
    for nombre, ruta in rutas.items():
        print(f"  {nombre}: {ruta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
