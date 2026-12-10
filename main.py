"""futbol-value — CLI de entrada.

Uso::

    python main.py importar datos/futbol.xlsx     # importa un Excel/CSV a la BD
    python main.py importar-carpeta               # importa todos los CSV de D:\\BASE DATA
    python main.py resumen                        # partidos por liga/temporada
    python main.py backtest --liga E0             # walk-forward + CSV en resultados/
    python main.py app                            # arranca la interfaz Streamlit

Sin subcomandos arranca la interfaz: ``python main.py``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from app import backtest, data  # noqa: E402


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="futbol-value",
        description="Analiza estadísticas de fútbol, predice mercados y detecta valor en cuotas.",
    )
    sub = p.add_subparsers(dest="comando")

    imp = sub.add_parser("importar", help="Importa un Excel/CSV de football-data a la BD")
    imp.add_argument("fichero", type=Path)
    imp.add_argument("--db", type=Path, default=data.DB_PATH)

    carp = sub.add_parser(
        "importar-carpeta",
        help="Importa todos los CSV/Excel de una carpeta (por defecto D:\\BASE DATA)",
    )
    carp.add_argument("carpeta", type=Path, nargs="?", default=data.CARPETA_IMPORTACION)
    carp.add_argument("--db", type=Path, default=data.DB_PATH)
    carp.add_argument("--recursivo", action="store_true", help="Incluye subcarpetas")
    carp.add_argument("--vida-media", type=float, default=None)
    carp.add_argument("--n-min-temporada", type=int, default=50)

    res = sub.add_parser("resumen", help="Muestra partidos por liga y temporada")
    res.add_argument("--db", type=Path, default=data.DB_PATH)

    bt = sub.add_parser("backtest", help="Ejecuta el backtest walk-forward")
    bt.add_argument("--db", type=Path, default=data.DB_PATH)
    bt.add_argument("--liga", action="append", default=[], help="Repetible")
    bt.add_argument("--temporada", action="append", default=[], help="Repetible")
    bt.add_argument(
        "--vida-media",
        type=float,
        default=None,
        help="Vida media del decaimiento en días (por defecto: la de Ajustes "
        "(db/ajustes.json) o 180)",
    )
    bt.add_argument(
        "--xi",
        type=float,
        default=None,
        help="xi por dia directo (legacy); tiene prioridad sobre --vida-media",
    )
    bt.add_argument("--umbral", type=float, default=0.03, help="Umbral EV (0.03 = 3 %%)")
    bt.add_argument("--historial", type=int, default=60, help="Partidos mínimos para empezar")
    bt.add_argument("--jornadas", type=int, default=None, help="Limita jornadas simuladas")
    bt.add_argument("--sin-guardar", action="store_true")

    mc = sub.add_parser(
        "backtest-mc",
        help="Backtest walk-forward del Monte Carlo por mercado (Brier/log-loss)",
    )
    mc.add_argument("--db", type=Path, default=data.DB_PATH)
    mc.add_argument("--liga", default=None, help="Código de liga, p. ej. E0")
    mc.add_argument("--temporada", default=None, help="Temporada, p. ej. 2024/25")
    mc.add_argument("--n-sim", type=int, default=2000, help="Simulaciones por partido")
    mc.add_argument("--min-train", type=int, default=100)
    mc.add_argument("--jornadas", type=int, default=None)
    mc.add_argument("--salida", type=Path, default=Path("resultados"))
    mc.add_argument("--semilla", type=int, default=20261130)

    sub.add_parser("app", help="Arranca la interfaz (streamlit run app/ui.py)")
    return p


def arrancar_app() -> int:
    import subprocess

    cmd = [sys.executable, "-m", "streamlit", "run", str(RAIZ / "app" / "ui.py")]
    return subprocess.call(cmd, cwd=str(RAIZ))


def xi_backtest(args: argparse.Namespace) -> float:
    """ξ del backtest CLI, alineado con la UI (Ajustes).

    Precedencia: ``--xi`` (legacy) > ``--vida-media`` > vida media guardada en
    Ajustes (``db/ajustes.json``) > 180 días (defecto de la interfaz).
    """
    if args.xi is not None:
        return float(args.xi)
    vida = args.vida_media
    if vida is None:
        vida = data.cargar_vida_media()
    if vida is None:
        vida = 180.0
    return (math.log(2.0) / float(vida)) if float(vida) > 0 else 0.0


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)

    if args.comando == "importar":
        res = data.importar(args.fichero, args.db)
        print(res.mensajes)
        return 0

    if args.comando == "importar-carpeta":
        vida = args.vida_media if args.vida_media is not None else data.cargar_vida_media()
        xi = (math.log(2.0) / vida) if vida is not None and vida > 0 else (
            0.0 if vida is not None else None
        )
        res = data.importar_carpeta(
            args.carpeta,
            args.db,
            xi=xi,
            n_min_temporada=args.n_min_temporada,
            recursivo=args.recursivo,
        )
        print(res.mensajes)
        for error in res.errores:
            print(f"  AVISO: {error}")
        return 0

    if args.comando == "resumen":
        resumen = data.resumen(args.db)
        if resumen.empty:
            print("La base de datos está vacía. Ejecuta: python main.py importar <fichero>")
            return 1
        print(resumen.to_string(index=False))
        return 0

    if args.comando == "backtest":
        cfg = backtest.ConfigBacktest(
            xi=xi_backtest(args),
            umbral_ev=args.umbral,
            min_historico=args.historial,
            max_jornadas=args.jornadas,
            ligas=tuple(args.liga),
            temporadas=tuple(args.temporada),
        )

        def progreso(msg: str, frac: float) -> None:
            print(f"\r[{frac * 100:5.1f} %] {msg}", end="", flush=True)

        res = backtest.ejecutar(args.db, cfg, guardar=not args.sin_guardar, progreso=progreso)
        print()
        if res.n_predicciones == 0:
            print("No se generó ninguna predicción (¿historial mínimo demasiado alto?).")
            return 1
        print(f"Predicciones: {res.n_predicciones} · Apuestas: {res.n_apuestas} · "
              f"ROI: {res.roi_total:+.1%} · Beneficio: {res.beneficio:+.2f} u")
        print(res.metricas.to_string(index=False))
        if not args.sin_guardar:
            print("CSV guardados en la carpeta 'resultados/'.")
        return 0

    if args.comando == "backtest-mc":
        from app import mc_backtest

        argv = [
            "--db", str(args.db),
            "--n-sim", str(args.n_sim),
            "--min-train", str(args.min_train),
            "--salida", str(args.salida),
            "--semilla", str(args.semilla),
        ]
        if args.liga:
            argv.extend(["--liga", str(args.liga)])
        if args.temporada:
            argv.extend(["--temporada", str(args.temporada)])
        if args.jornadas is not None:
            argv.extend(["--jornadas", str(args.jornadas)])
        return mc_backtest.main(argv)

    return arrancar_app()


if __name__ == "__main__":
    raise SystemExit(main())
