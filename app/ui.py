"""Fase 6 — Interfaz Streamlit de futbol-value.

Tema oscuro (``#0d1117``), fuente monospace en toda la app, verde ``#3fb950``
para valor positivo y rojo ``#f85149`` para negativo.

Pantallas:

1. **Datos** — importar el Excel de football-data y ver el estado de la BD.
2. **Predicción** — tabla de mercados con cuota justa, cuota casa editable,
   probabilidad sin margen, EV y veredicto (las filas con valor se resaltan en
   verde) + la mejor apuesta del partido.
3. **Backtest** — walk-forward, métricas, calibración y curva de ROI.
4. **Ajustes** — vida media del decaimiento, umbral EV, tipo Kelly
   (clásico/robusto), líneas O/U, blend con el mercado, factor de contexto
   y temporadas.

Ejecución::

    streamlit run app/ui.py
"""

from __future__ import annotations

import html as html_mod
import math
import re
import sys
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from app import backtest as backtest_mod  # noqa: E402
from app import contexto  # noqa: E402
from app import data as datos  # noqa: E402
from app import fixtures as fixtures_mod  # noqa: E402
from app import league_stats  # noqa: E402
from app import markets, value  # noqa: E402
from app import montecarlo as mc_mod  # noqa: E402
from app import odds_api as odds_mod  # noqa: E402
from app.models import ConjuntoModelos  # noqa: E402

VERDE = "#3fb950"
ROJO = "#f85149"
FONDO = "#0d1117"
FONDO_2 = "#161b22"
BORDE = "#30363d"
TEXTO = "#c9d1d9"

st.set_page_config(
    page_title="futbol-value",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ======================================================================================
# CSS / tema
# ======================================================================================


def inyectar_css() -> None:
    """Inyecta el CSS del tema oscuro monospace (complementa config.toml)."""
    st.markdown(
        f"""
<style>
  html, body, [class*="css"], .stApp, .stMarkdown, .stTextInput, .stSelectbox,
  .stNumberInput, .stButton, .stDataFrame, .stTable, div, p, span, li, td, th,
  label, input, button {{
    font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace !important;
  }}
  .stApp {{
    background-color: {FONDO};
    color: {TEXTO};
  }}
  h1, h2, h3, h4 {{ color: {TEXTO}; letter-spacing: 0.5px; }}
  section[data-testid="stSidebar"] {{
    background-color: {FONDO_2};
    border-right: 1px solid {BORDE};
  }}
  div[data-testid="stMetricValue"] {{ color: {VERDE}; }}
  div[data-testid="stMetricDelta"] {{ font-family: inherit !important; }}

  .fv-tabla {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin: 8px 0 18px; }}
  .fv-tabla thead th {{
      background: {FONDO_2}; color: {TEXTO}; text-align: right;
      padding: 7px 10px; border-bottom: 2px solid {BORDE}; font-weight: 600;
      text-transform: uppercase; font-size: 0.74rem; letter-spacing: 1px;
  }}
  .fv-tabla thead th:first-child, .fv-tabla td:first-child {{ text-align: left; }}
  .fv-tabla tbody td {{
      padding: 6px 10px; text-align: right; color: {TEXTO};
      border-bottom: 1px solid {BORDE};
  }}
  .fv-tabla tbody tr:nth-child(even) {{ background: rgba(22, 27, 34, .55); }}
  .fv-tabla tbody tr:hover {{ background: rgba(63, 185, 80, .07); }}
  .fv-valor {{ background: rgba(63, 185, 80, .16) !important; }}
  .fv-valor td {{ color: {VERDE} !important; border-bottom: 1px solid rgba(63,185,80,.35) !important; }}
  .fv-neg {{ color: {ROJO} !important; }}
  .fv-pos {{ color: {VERDE} !important; }}
  .fv-badge {{
      display: inline-block; padding: 2px 8px; border-radius: 3px;
      font-size: .72rem; letter-spacing: 1px; border: 1px solid;
  }}
  .fv-badge-verde {{ color: {VERDE}; border-color: {VERDE}; background: rgba(63,185,80,.12); }}
  .fv-badge-rojo {{ color: {ROJO}; border-color: {ROJO}; background: rgba(248,81,73,.12); }}
  .fv-card {{
      background: {FONDO_2}; border: 1px solid {BORDE}; border-left: 4px solid {VERDE};
      padding: 14px 18px; border-radius: 4px; margin: 6px 0 16px;
  }}
  .fv-card h3 {{ margin: 0 0 6px 0; font-size: .95rem; color: {VERDE}; }}
  .fv-titulo {{ font-size: .75rem; letter-spacing: 2px; color: #8b949e;
                text-transform: uppercase; margin-top: 14px; }}
  .fv-input {{
      background: {FONDO}; color: {TEXTO}; border: 1px solid {BORDE};
      border-radius: 3px; padding: 4px 8px; width: 90px; text-align: right;
  }}
  .stButton > button {{
      background: transparent; color: {TEXTO}; border: 1px solid {BORDE};
      border-radius: 3px; letter-spacing: 1px;
  }}
  .stButton > button:hover {{ border-color: {VERDE}; color: {VERDE}; }}
  [data-testid="stExpander"] summary {{ background: {FONDO_2}; color: {TEXTO}; }}
  [data-testid="stDataFrame"], [data-testid="stDataEditor"] {{
      border: 1px solid {BORDE}; border-radius: 4px;
  }}
</style>
""",
        unsafe_allow_html=True,
    )


# ======================================================================================
# Estado y cachés
# ======================================================================================


def inicializar_estado() -> None:
    """Valores por defecto de la configuración (pantalla Ajustes)."""
    # la vida media persiste en db/ajustes.json: la lee también la CLI (main.py)
    vida_guardada = datos.cargar_vida_media()
    defaults: dict[str, object] = {
        # liga activa (código Div): se elige en la barra lateral y afecta a
        # predicción, backtest y medias; "" = aún sin datos
        "liga": "",
        "carpeta_importacion": str(datos.CARPETA_IMPORTACION),
        # vida media del decaimiento: ξ = ln2 / vida_media (180 d ≈ ξ 0.00385)
        "vida_media_dias": 180.0 if vida_guardada is None else float(vida_guardada),
        "umbral_ev": 0.03,
        "fraccion_kelly": 0.25,
        "tope_stake": 0.05,
        "modo_kelly": "clasico",
        "lineas_ou": [0.5, 1.5, 2.5, 3.5, 4.5],
        "temporadas": [],
        "fuente_cuotas": "Avg",
        "metodo_margen": "proporcional",
        "totales_equipo": False,
        "lineas_corners": "7.5, 8.5, 9.5, 10.5, 11.5",
        "lineas_faltas": "20.5, 22.5, 24.5, 26.5",
        "lineas_tarjetas": "1.5, 2.5, 3.5, 4.5",
        "lineas_remates": "24.5, 25.5, 26.5, 27.5, 28.5",
        "lineas_tiros_puerta": "6.5, 7.5, 8.5, 9.5, 10.5",
        # blend con el mercado: sólo prob. (1X2, O/U 2.5, Hándicap); OFF por defecto
        "blend_activo": False,
        "blend_peso_modelo": 0.7,
        # API key de football-data.org (partidos próximos); "" = sin clave
        "api_key_fd": datos.cargar_api_key_football() or "",
        # API key de The Odds API (cuotas de casas); "" = sin clave
        "api_key_theodds": datos.cargar_api_key_theodds() or "",
        # factor de contexto (rivalidad + importancia) en los conteos
        "contexto_activo": True,
        "contexto_pesos": {k: dict(v) for k, v in contexto.PESOS_CONTEXTO_DEFECTO.items()},
        # medias de liga (league_stats): suavizado de fuerzas k y mínimo de temporada
        "k_suavizado": 5.0,
        "n_min_temporada": 50.0,
        "cuotas_manual": {},
        "resultados_backtest": None,
    }
    # compatibilidad: una sesión con ξ guardado (sin vida media) lo conserva
    if "vida_media_dias" not in st.session_state and "xi" in st.session_state:
        xi_viejo = float(st.session_state["xi"] or 0.0)
        st.session_state["vida_media_dias"] = (math.log(2.0) / xi_viejo) if xi_viejo > 0 else 0.0
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    # último valor escrito en db/ajustes.json (para guardar sólo al cambiar)
    st.session_state.setdefault("_vida_persistida", st.session_state["vida_media_dias"])
    _asegurar_liga()


def ligas_disponibles() -> list[str]:
    """Códigos de liga presentes en la BD (union de todas las temporadas)."""
    resumen = datos.resumen(datos.DB_PATH)
    if resumen.empty:
        return []
    return sorted(str(v) for v in resumen["Liga"].dropna().unique())


def _asegurar_liga() -> str:
    """Fija una liga válida al arrancar (E0 si está; si no, la primera).

    Se llama ANTES de crear el desplegable «Ligas»: Streamlit no permite
    escribir en ``st.session_state`` de un widget ya instanciado en la misma
    ejecución.
    """
    ligas = ligas_disponibles()
    actual = str(st.session_state.get("liga", "") or "")
    if actual not in ligas:
        actual = "E0" if "E0" in ligas else (ligas[0] if ligas else "")
    st.session_state["liga"] = actual
    return actual


def liga_activa() -> str:
    """Código de la liga elegida en el desplegable «Ligas» ('' si no hay datos)."""
    return str(st.session_state.get("liga", "") or "")


def _mtime(ruta: Path) -> float:
    return ruta.stat().st_mtime if ruta.exists() else 0.0


@st.cache_data(show_spinner=False)
def leer_partidos_cache(ruta: str, mtime: float) -> pd.DataFrame:  # pragma: no cover - UI
    """Carga la BD invalidando la caché cuando cambia el fichero."""
    return datos.leer_partidos(ruta)


@st.cache_resource(show_spinner="Ajustando modelos (solo la primera vez)…")
def modelos_cache(
    liga: str,
    temporadas: tuple[str, ...],
    xi: float,
    n_partidos: int,
    fecha_max: str,
    k_suavizado: float = 5.0,
    n_min_temporada: int = 50,
) -> ConjuntoModelos:  # pragma: no cover - UI
    """Ajusta y cachea Dixon-Coles + conteos de una liga (``st.cache_resource``).

    ``k_suavizado`` y ``n_min_temporada`` también forman parte de la clave:
    cambiarlos en Ajustes reajusta los modelos. La fuente de medias
    (``df_medias``) es la liga completa (sin filtrar temporadas) para poder
    mezclar con la temporada anterior cuando falta historial.
    """
    df = datos.leer_partidos(datos.DB_PATH)
    if liga:
        df = df[df["Liga"] == liga]
    if df.empty:
        raise ValueError("No hay partidos con esos filtros.")
    df_medias = df.copy()  # historia completa de la liga (para la mezcla)
    if temporadas:
        df = df[df["Temporada"].isin(temporadas)]
    if df.empty:
        raise ValueError("No hay partidos con esos filtros.")
    return ConjuntoModelos.ajustar(
        df,
        xi=xi,
        liga=liga,
        temporadas=temporadas,
        k_suavizado=k_suavizado,
        n_min_temporada=n_min_temporada,
        df_medias=df_medias,
    )


def lineas_desde_texto(texto: str) -> tuple[float, ...]:
    """Convierte ``"7.5, 8.5"`` en ``(7.5, 8.5)``; ignora lo no numérico."""
    out: list[float] = []
    for trozo in str(texto).replace(";", ",").split(","):
        try:
            out.append(float(trozo.strip()))
        except ValueError:
            continue
    return tuple(out)


def lineas_conteo_configuradas(estado) -> dict[str, tuple[float, ...]]:
    """Líneas de corners/faltas/tarjetas/remates/tiros a puerta de Ajustes."""
    return {
        "corners": lineas_desde_texto(estado.lineas_corners),
        "faltas": lineas_desde_texto(estado.lineas_faltas),
        "tarjetas_amarillas": lineas_desde_texto(estado.lineas_tarjetas),
        "tarjetas_total": lineas_desde_texto(estado.lineas_tarjetas),
        "tiros": lineas_desde_texto(estado.lineas_remates),
        "tiros_puerta": lineas_desde_texto(estado.lineas_tiros_puerta),
    }


class Ajustes:
    """Acceso cómodo a la configuración de sesión (tipado y legible).

    Con ``estado`` (dict) se puede construir fuera de Streamlit — útil en tests.
    """

    def __init__(self, estado: dict | None = None) -> None:
        s: dict = estado if estado is not None else st.session_state  # type: ignore[assignment]
        # decaimiento: la UI guarda la vida media (días) y ξ se deriva de ella
        # (ξ = ln2/vida); con sólo "xi" (tests/sesiones antiguas) se conserva.
        vida = s.get("vida_media_dias")
        if vida is None:
            self.xi = float(s.get("xi", 0.0018))
            self.vida_media = (math.log(2.0) / self.xi) if self.xi > 0 else 0.0
        else:
            self.vida_media = float(vida)
            self.xi = (math.log(2.0) / self.vida_media) if self.vida_media > 0 else 0.0
        self.umbral_ev = float(s["umbral_ev"])
        self.fraccion_kelly = float(s["fraccion_kelly"])
        self.tope_stake = float(s["tope_stake"])
        self.modo_kelly = str(s.get("modo_kelly", "clasico"))
        self.lineas_ou = tuple(float(v) for v in s["lineas_ou"])
        self.temporadas = tuple(s["temporadas"])
        self.fuente_cuotas = str(s["fuente_cuotas"])
        self.metodo_margen = str(s["metodo_margen"])
        self.totales_equipo = bool(s["totales_equipo"])
        self.lineas_corners = str(s.get("lineas_corners", ""))
        self.lineas_faltas = str(s.get("lineas_faltas", ""))
        self.lineas_tarjetas = str(s.get("lineas_tarjetas", ""))
        # remates y tiros a puerta: con defaults reales para que los mercados
        # nuevos aparezcan aunque la sesión no tenga aún estas claves
        self.lineas_remates = str(
            s.get("lineas_remates", "24.5, 25.5, 26.5, 27.5, 28.5")
        )
        self.lineas_tiros_puerta = str(
            s.get("lineas_tiros_puerta", "6.5, 7.5, 8.5, 9.5, 10.5")
        )
        # blend con el mercado (probabilidades; nunca cuota casa ni recomendaciones)
        self.blend_activo = bool(s.get("blend_activo", False))
        self.blend_peso_modelo = float(s.get("blend_peso_modelo", 0.7))
        # factor de contexto (rivalidad/importancia) en los conteos
        self.contexto_activo = bool(s.get("contexto_activo", True))
        pesos = s.get("contexto_pesos") or contexto.PESOS_CONTEXTO_DEFECTO
        self.contexto_pesos = {k: dict(v) for k, v in pesos.items()}
        # medias de liga (league_stats): suavizado de fuerzas y mínimo de temporada
        self.k_suavizado = float(s.get("k_suavizado", 5.0))
        self.n_min_temporada = int(s.get("n_min_temporada", 50))


def prefijo_cuotas(liga: str, local: str, visitante: str) -> str:
    """Clave de sesión para las cuotas manuales de un cruce concreto."""
    return f"{liga}|{local}|{visitante}|"


def filtrar_cuotas_manuales(tabla: dict, prefijo: str) -> dict[str, float]:
    """Sólo las cuotas manuales del partido actual (sin mezclar cruces)."""
    return {k[len(prefijo) :]: v for k, v in tabla.items() if k.startswith(prefijo)}


def _n_efectivo_para(conjunto: ConjuntoModelos, fila: markets.MercadoPredicho) -> float | None:
    """Partidos efectivos (Kish) de la muestra que informa esta fila.

    Lo usa el Kelly robusto para estimar la incertidumbre de la probabilidad:
    los mercados de goles salen de Dixon-Coles y los conteos de su propio
    modelo; ``None`` ⇒ Kelly clásico para esa fila.
    """
    if fila.categoria in ("1X2", "Goles", "Hándicap", "Doble oportunidad"):
        goles = conjunto.goles
        if goles is not None and goles.n_efectivo > 0:
            return float(goles.n_efectivo)
        return None
    coincidencias = [
        nombre
        for nombre, modelo in conjunto.conteos.items()
        if str(fila.grupo).startswith(nombre + "_") and modelo.n_efectivo > 0
    ]
    if not coincidencias:
        return None
    # el nombre más largo gana: "tiros_puerta_…" no debe casar con "tiros_…"
    nombre = max(coincidencias, key=len)
    return float(conjunto.conteos[nombre].n_efectivo)


# ======================================================================================
# Lógica de predicción (funciones puras, testeables)
# ======================================================================================


def _fecha_partido(partido) -> pd.Timestamp | None:
    """Fecha del partido predicho (para recortar el contexto sin fugas)."""
    if partido is None:
        return None
    crudo = partido.get("Date") if hasattr(partido, "get") else None
    if crudo is None:
        return None
    ts = pd.to_datetime(crudo, errors="coerce")
    return pd.Timestamp(ts) if pd.notna(ts) else None


def _contexto_del_partido(conjunto: ConjuntoModelos, partido) -> "contexto.ContextoLiga | None":
    """Contexto de la liga **recortado en la fecha del partido** (sin fugas).

    Sólo se usan partidos anteriores a esa fecha; si el partido no tiene
    fecha, se usa el contexto al corte de la muestra.
    """
    en = getattr(conjunto, "contexto_en", None)
    if callable(en):
        return en(_fecha_partido(partido))
    return getattr(conjunto, "contexto", None)


def _factores_del_partido(
    conjunto: ConjuntoModelos,
    partido,
    local: str,
    visitante: str,
    ajustes: "Ajustes",
) -> dict[str, float] | None:
    """Factores de contexto por modelo de conteo (o ``None`` si están off)."""
    if not ajustes.contexto_activo:
        return None
    ctx = _contexto_del_partido(conjunto, partido)
    if ctx is None:
        return None
    return ctx.factores(local, visitante, ajustes.contexto_pesos)


def construir_tabla(
    conjunto: ConjuntoModelos,
    partido: pd.Series | None,
    local: str,
    visitante: str,
    *,
    arbitro: str | None = None,
    ajustes: Ajustes,
    lineas_conteo: dict[str, Sequence[float]] | None = None,
    cuotas_manual: dict[str, float] | None = None,
    usar_cuotas_dataset: bool = True,
) -> list[dict]:
    """Une probabilidades de modelo, cuotas de casa y cálculo de valor.

    Devuelve una lista de filas con todas las columnas de la tabla de la UI.
    Con ``usar_cuotas_dataset=False`` **no** se usa ninguna cuota del Excel:
    la cuota justa sale del modelo y la cuota de la casa es exclusivamente la
    que escribe el usuario (``cuotas_manual[clave]``). La línea de hándicap del
    dataset sí se conserva porque es una línea, no una cuota.

    Mejoras opcionales (configurables en Ajustes):

    * **Contexto** (``ajustes.contexto_activo``): factores rivalidad/importancia
      sobre las medias de los conteos (tarjetas/faltas/corners; goles intactos).
    * **Blend** (``ajustes.blend_activo``): ``p_valor = w·modelo + (1−w)·mercado``
      para los grupos con cuotas del Excel (1X2, O/U 2.5, Hándicap). Sólo
      afecta a la cuota justa, el EV y el veredicto: ``Prob. modelo`` (que
      ordena el ranking y la recomendación) sigue siendo **100 % modelo**.
    * **Kelly robusto** (``ajustes.modo_kelly``): stake con la probabilidad
      reducida 1 DE según ``n_efectivo`` de la muestra.
    """
    cuotas_manual = cuotas_manual or {}
    linea_ah = None
    grupo_dataset: dict[str, tuple[float, ...]] = {}
    if partido is not None:
        grupo_dataset = markets.cuotas_dataset(partido, ajustes.fuente_cuotas)
        if "linea_ah" in grupo_dataset:
            linea_ah = float(grupo_dataset["linea_ah"][0])

    # factores de contexto (rivalidad + importancia) por modelo de conteo,
    # recortados en la fecha del partido: nunca se usa información futura
    factores_ctx = _factores_del_partido(conjunto, partido, local, visitante, ajustes)

    filas = markets.predecir_mercados(
        conjunto,
        local,
        visitante,
        arbitro=arbitro or None,
        lineas_ou=ajustes.lineas_ou,
        lineas_conteo=lineas_conteo,
        linea_ah=linea_ah,
        totales_equipo=ajustes.totales_equipo,
        contexto=factores_ctx,
    )

    salida: list[dict] = []
    for f in filas:
        dataset = grupo_dataset.get(f.grupo)
        con_dataset = bool(
            usar_cuotas_dataset and dataset and len(dataset) == f.n_opciones
        )
        cuota_base: float | None = (
            float(dataset[f.indice]) if con_dataset and dataset else None
        )
        manual = cuotas_manual.get(f.clave)
        cuota = float(manual) if manual else cuota_base

        # probabilidad sin margen: se usa el conjunto de cuotas del mercado
        prob_libre = float("nan")
        if con_dataset and dataset:
            prob_libre = float(
                value.quitar_margen(dataset, ajustes.metodo_margen, f.suma_grupo)[0][f.indice]
            )
        elif cuota and np.isfinite(cuota) and cuota > 0:
            prob_libre = 1.0 / cuota  # sin el resto del mercado no hay margen que quitar

        # blend (opcional): mezcla modelo + mercado sin margen para el valor
        p_pure = float(f.prob)
        p_valor = p_pure
        mezclada = False
        if ajustes.blend_activo and dataset and len(dataset) == f.n_opciones:
            probs_mercado, _ = value.quitar_margen(dataset, ajustes.metodo_margen, f.suma_grupo)
            pm = float(probs_mercado[f.indice])
            if np.isfinite(pm):
                w = min(max(ajustes.blend_peso_modelo, 0.0), 1.0)
                p_valor = w * p_pure + (1.0 - w) * pm
                mezclada = True

        res = value.evaluar(
            mercado=f.categoria,
            prob_modelo=p_valor,
            cuota_casa=cuota if cuota else float("nan"),
            push=f.push,
            umbral_ev=ajustes.umbral_ev,
            fraccion_kelly=ajustes.fraccion_kelly,
            tope_stake=ajustes.tope_stake,
            cuotas_referencia=list(dataset) if con_dataset and dataset else None,
            indice_seleccion=f.indice,
            metodo_margen=ajustes.metodo_margen,  # type: ignore[arg-type]
            suma_objetivo=f.suma_grupo,
            modo_kelly=ajustes.modo_kelly,  # type: ignore[arg-type]
            n_efectivo=_n_efectivo_para(conjunto, f),
        )
        salida.append(
            {
                "Mercado": f.categoria,
                "Selección": f.mercado,
                "clave": f.clave,
                "grupo": f.grupo,
                "Prob. modelo": p_pure,
                "Prob. mixta": p_valor if mezclada else None,
                "push": f.push,
                "Cuota justa": res.cuota_justa,
                "Cuota casa": res.cuota_casa,
                "Prob. sin margen": res.prob_sin_margen,
                "EV %": res.ev_pct,
                "Kelly %": res.kelly * 100.0,
                "Veredicto": res.veredicto,
                "es_valor": res.es_valor,
                "origen": "manual" if manual else ("dataset" if cuota_base else "—"),
                "n_opciones": f.n_opciones,
            }
        )
    return salida


def tabla_resultados(filas: list[dict]) -> pd.DataFrame:
    """Convierte las filas en el DataFrame que se muestra en pantalla."""
    columnas = [
        "Mercado",
        "Selección",
        "Prob. modelo",
        "Cuota justa",
        "Cuota casa",
        "EV %",
        "Veredicto",
    ]
    if not filas:
        return pd.DataFrame(columns=columnas)
    df = pd.DataFrame(filas)
    df["Mercado"] = df["Mercado"].astype(str)
    return df.loc[:, columnas]


def _fmt_prob(v: float) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v * 100:.1f}%"


def _fmt_cuota(v: float) -> str:
    return "—" if v is None or not np.isfinite(v) or v <= 0 else f"{v:.2f}"


def html_tabla(
    filas: list[dict],
    umbral_ev: float,
    *,
    local: str | None = None,
    visitante: str | None = None,
) -> str:
    """Tabla HTML del ranking: nº de orden y filas con valor resaltadas en verde.

    Si el blend está activo (alguna fila con ``Prob. mixta``) se añade esa
    columna: ``Prob. modelo`` sigue siendo puro (ordena y recomienda) y la
    mezcla sólo alimenta cuota justa/EV. Con ``local``/``visitante`` la
    selección muestra el nombre del equipo en vez de «local»/«visitante».
    """
    con_mixta = any(f.get("Prob. mixta") is not None for f in filas)
    cabeceras = [
        "#",
        "Mercado",
        "Selección",
        "Prob. modelo",
        "Cuota justa",
        "Cuota casa",
        "EV %",
        "Veredicto",
    ]
    if con_mixta:
        cabeceras.insert(4, "Prob. mixta")
    thead = "".join(f"<th>{c}</th>" for c in cabeceras)
    cuerpo: list[str] = []
    for i, f in enumerate(filas, start=1):
        ev = f["EV %"]
        es_valor = bool(f["es_valor"]) or (
            ev is not None and np.isfinite(ev) and ev > umbral_ev * 100
        )
        clase = "fv-valor" if es_valor else ""
        ev_txt = "—" if ev is None or not np.isfinite(ev) else f"{ev:+.1f}%"
        ev_cls = "" if ev is None or not np.isfinite(ev) else ("fv-pos" if ev > 0 else "fv-neg")
        ver = f["Veredicto"]
        badge = (
            '<span class="fv-badge fv-badge-verde">VALOR</span>'
            if ver == "VALOR"
            else ('<span class="fv-badge fv-badge-rojo">SIN VALOR</span>' if ver == "sin valor" else "—")
        )
        mixta_td = f"<td>{_fmt_prob(f.get('Prob. mixta'))}</td>" if con_mixta else ""
        cuerpo.append(
            f'<tr class="{clase}">'
            f"<td>{i}</td>"
            f"<td>{html_mod.escape(str(f['Mercado']))}</td>"
            f"<td>{html_mod.escape(etiqueta_apuesta(f, local, visitante))}</td>"
            f"<td>{_fmt_prob(f['Prob. modelo'])}</td>"
            f"{mixta_td}"
            f"<td>{_fmt_cuota(f['Cuota justa'])}</td>"
            f"<td>{_fmt_cuota(f['Cuota casa'])}</td>"
            f'<td class="{ev_cls}">{ev_txt}</td>'
            f"<td>{badge}</td>"
            "</tr>"
        )
    return f'<table class="fv-tabla"><thead><tr>{thead}</tr></thead><tbody>{"".join(cuerpo)}</tbody></table>'


def html_pronostico(
    filas: list[dict], *, local: str | None = None, visitante: str | None = None
) -> str:
    """Tabla HTML del pronóstico por mercado: sólo probabilidad y cuota justa.

    Con blend activo se muestra además ``Prob. mixta`` (la que usa la cuota
    justa); sin blend es la tabla clásica de cuatro columnas. Con
    ``local``/``visitante`` se ve el equipo real en cada selección.
    """
    con_mixta = any(f.get("Prob. mixta") is not None for f in filas)
    cabeceras = ["Mercado", "Pronóstico", "Prob. modelo", "Cuota justa"]
    if con_mixta:
        cabeceras.insert(3, "Prob. mixta")
    thead = "".join(f"<th>{c}</th>" for c in cabeceras)
    cuerpo: list[str] = []
    for f in filas:
        mixta_td = f"<td>{_fmt_prob(f.get('Prob. mixta'))}</td>" if con_mixta else ""
        cuerpo.append(
            "<tr>"
            f"<td>{html_mod.escape(str(f['Mercado']))}</td>"
            f"<td>{html_mod.escape(etiqueta_apuesta(f, local, visitante))}</td>"
            f"<td>{_fmt_prob(f['Prob. modelo'])}</td>"
            f"{mixta_td}"
            f"<td>{_fmt_cuota(f['Cuota justa'])}</td>"
            "</tr>"
        )
    return f'<table class="fv-tabla"><thead><tr>{thead}</tr></thead><tbody>{"".join(cuerpo)}</tbody></table>'


def mejor_apuesta(filas: list[dict]) -> dict | None:
    """Selección con **mayor probabilidad de ocurrir** (no la de mayor EV).

    La recomendación se basa en la probabilidad del modelo; el EV sólo sirve
    para saber si la cuota que puso el usuario tiene valor.
    """
    validas = [
        f for f in filas if f.get("Prob. modelo") is not None and np.isfinite(f["Prob. modelo"])
    ]
    if not validas:
        return None
    return max(validas, key=lambda f: float(f["Prob. modelo"]))


_RE_LOCAL = re.compile(r"\blocal\b", re.IGNORECASE)
_RE_VISITA = re.compile(r"\b(?:visitante|visita)\b", re.IGNORECASE)


def etiqueta_apuesta(
    fila: dict, local: str | None = None, visitante: str | None = None
) -> str:
    """Selección legible, con el nombre real del equipo cuando toca.

    Los mercados por equipo generan etiquetas como «AH -0.5 Local» o
    «Corners Over 9.5 visita». Sin los nombres del partido no se sabe a qué
    equipo se apuesta; esta función los sustituye:

    - ``AH -0.5 Local`` → ``AH -0.5 Man City``,
    - ``Remates Over 26.5 visita`` → ``Remates Over 26.5 Fulham``,
    - ``Gana Man City`` y ``Over 2.5 goles`` se dejan igual (ya son claros).
    """
    seleccion = str(fila.get("Selección", ""))
    if not local or not visitante:
        return seleccion
    if _RE_LOCAL.search(seleccion):
        return _RE_LOCAL.sub(local, seleccion)
    if _RE_VISITA.search(seleccion):
        return _RE_VISITA.sub(visitante, seleccion)
    return seleccion


def top_probables(filas: list[dict], n: int = 3) -> list[dict]:
    """Se queda con las ``n`` selecciones de mayor probabilidad; descarta el resto.

    Ordena de mayor a menor probabilidad del modelo y devuelve las ``n``
    primeras (``n <= 0`` → lista vacía; ``n`` mayor que el total → todo).
    """
    validas = [
        f for f in filas if f.get("Prob. modelo") is not None and np.isfinite(f["Prob. modelo"])
    ]
    validas.sort(key=lambda f: float(f["Prob. modelo"]), reverse=True)
    return validas[: max(int(n), 0)]


def pronosticos_mercados(
    filas: list[dict],
    *,
    local: str,
    visitante: str,
    n_top: int = 3,
    goles_esperados: tuple[float, float] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Un pronóstico por mercado + el ranking de mejores opciones.

    Para cada mercado toma la opción más probable y la deja sólo con
    probabilidad y cuota justa (``cuota_justa = (1 − p_push)/p``; sin cuotas
    de casa):

    - **Ganador**: gana el local o el visitante, el más probable de los dos.
    - **Empate**: selección ``1x2_X``.
    - **Resultado exacto**: marcador más probable (p. ej. ``1-0``).
    - **Goles**: lado más probable del Over/Under de la línea central (2.5).
    - **Ambos marcan**: «Sí» o «No», el más probable.
    - **Corners / Faltas / Tarjetas**: lado más probable del Over/Under de la
      línea central configurada (9.5 corners, 24.5 faltas, 3.5 tarjetas).
    - **Corners y Faltas, local y visitante**: Over/Under de cada equipo por
      separado, con línea centrada en su media.
    - **Remates / Tiros a puerta**: idem, con su línea central configurada,
      **más** el total de cada equipo por separado (**local** y
      **visitante**), con líneas propias cerca de lo esperado.
    - **Hándicap**: lado más probable de la línea del partido.

    Con ``goles_esperados=(xG_local, xG_visita)`` se añaden dos filas al
    pronóstico (**Goles esperados local/visitante**) con el valor numérico.
    Tienen probabilidad/cuota justa derivadas del xG y pueden entrar en el
    ranking.

    Devuelve ``(pronosticos, top)``: los pronósticos en ese orden y el top
    ``n_top`` ordenado de mayor a menor probabilidad.
    """

    def _mejor(candidatos: list[dict]) -> dict | None:
        validos = [f for f in candidatos if np.isfinite(f["Prob. modelo"])]
        if not validos:
            return None
        return max(validos, key=lambda f: float(f["Prob. modelo"]))

    def _linea_central(categoria: str, familia: str, lado: str | None = None) -> list[dict]:
        """Filas O/U de la línea central de una familia (``ou_2.5``, ``corners_9.5``…).

        Con ``lado`` (``"h"``/``"a"``) selecciona los totales **por equipo**
        (``tiros_13.5_h``); sin él, sólo los totales generales.
        """
        grupos: dict[float, list[dict]] = {}
        for f in filas:
            grupo = str(f.get("grupo", ""))
            if f["Mercado"] != categoria or not grupo.startswith(familia + "_"):
                continue
            resto = grupo[len(familia) + 1 :]
            if lado is not None:
                if not resto.endswith("_" + lado):
                    continue
                resto = resto[: -(len(lado) + 1)]
            try:
                linea = float(resto)
            except ValueError:
                continue  # p. ej. totales por equipo: ou_h_2.5
            grupos.setdefault(linea, []).append(f)
        if not grupos:
            return []
        return grupos[sorted(grupos)[len(grupos) // 2]]

    por_clave = {str(f.get("clave", "")): f for f in filas}
    ganador = _mejor(
        [f for f in (por_clave.get("1x2_1"), por_clave.get("1x2_2")) if f is not None]
    )
    etiqueta_ganador: str | None = None
    if ganador is not None:
        etiqueta_ganador = (
            f"Gana {local}" if ganador["clave"] == "1x2_1" else f"Gana {visitante}"
        )

    candidatos: list[tuple[str, dict | None, str | None]] = [
        ("Ganador", ganador, etiqueta_ganador),
        ("Empate", por_clave.get("1x2_X"), None),
        ("Resultado exacto", _mejor(
            [f for f in filas if f["Mercado"] == "Resultado exacto"]
        ), None),
        ("Goles", _mejor(_linea_central("Goles", "ou")), None),
        ("Ambos marcan", _mejor(
            [f for f in (por_clave.get("btts_si"), por_clave.get("btts_no")) if f is not None]
        ), None),
        ("Goles esperados local", None, None),
        ("Goles esperados visitante", None, None),
        ("Corners", _mejor(_linea_central("Corners", "corners")), None),
        ("Corners local", _mejor(_linea_central("Corners", "corners", "h")), None),
        ("Corners visitante", _mejor(_linea_central("Corners", "corners", "a")), None),
        ("Tarjetas", _mejor(_linea_central("Tarjetas", "tarjetas_amarillas")), None),
        ("Faltas", _mejor(_linea_central("Faltas", "faltas")), None),
        ("Faltas local", _mejor(_linea_central("Faltas", "faltas", "h")), None),
        ("Faltas visitante", _mejor(_linea_central("Faltas", "faltas", "a")), None),
        ("Remates", _mejor(_linea_central("Remates", "tiros")), None),
        ("Remates local", _mejor(_linea_central("Remates", "tiros", "h")), None),
        ("Remates visitante", _mejor(_linea_central("Remates", "tiros", "a")), None),
        ("Tiros a puerta", _mejor(_linea_central("Tiros a puerta", "tiros_puerta")), None),
        ("Tiros a puerta local", _mejor(_linea_central("Tiros a puerta", "tiros_puerta", "h")), None),
        ("Tiros a puerta visitante", _mejor(_linea_central("Tiros a puerta", "tiros_puerta", "a")), None),
        ("Hándicap", _mejor([f for f in filas if f["Mercado"] == "Hándicap"]), None),
    ]

    pronosticos: list[dict] = []
    for nombre, base, extra in candidatos:
        if base is None:
            continue
        fila = dict(base)
        fila["Mercado"] = nombre
        if extra:
            fila["Selección"] = extra
        pronosticos.append(fila)

    if goles_esperados is not None:
        xg_local, xg_visita = (float(goles_esperados[0]), float(goles_esperados[1]))
        for nombre, valor, clave, sufijo in (
            ("Goles esperados local", xg_local, "xg_local", "local"),
            ("Goles esperados visitante", xg_visita, "xg_visitante", "visita"),
        ):
            if not np.isfinite(valor) or valor <= 0:
                continue
            pronosticos.append(
                {
                    "Mercado": nombre,
                    "Selección": f"{valor:.2f} goles {sufijo}",
                    "clave": clave,
                    "Prob. modelo": float(valor),
                    "Cuota justa": float(1.0 / valor),
                    "Cuota casa": float("nan"),
                    "es_info": False,
                }
            )

    top = top_probables(pronosticos, n_top)
    return pronosticos, top


# ======================================================================================
# Pantallas
# ======================================================================================


def pagina_datos() -> None:
    """1. Importar datos y ver su estado."""
    st.title("Datos")
    st.caption(
        "Importa los CSV de football-data.co.uk: cada liga tiene 6-7 temporadas "
        "(6-7 ficheros). Todos los cálculos se hacen por liga, que se elige en la barra lateral."
    )
    aj = Ajustes()
    s = st.session_state

    col1, col2 = st.columns([2, 1], gap="large")
    with col1:
        subido = st.file_uploader("Subir Excel / CSV", type=["xlsx", "xls", "csv"], key="uploader")
        if subido is not None:
            destino = datos.DATA_DIR / Path(subido.name).name
            destino.write_bytes(subido.getbuffer())
            try:
                res = datos.importar(
                    destino, datos.DB_PATH, xi=aj.xi, n_min_temporada=aj.n_min_temporada
                )
                st.success(res.mensajes)
                from app import seguimiento

                seguimiento.calificar_pendientes(datos.DB_PATH)
            except Exception as exc:  # noqa: BLE001 - se muestra el error al usuario
                st.error(f"Error importando {destino.name}: {exc}")

        st.markdown('<div class="fv-titulo">Importar desde la carpeta data/</div>', unsafe_allow_html=True)
        disponibles = sorted(
            [p for p in datos.DATA_DIR.glob("*") if p.suffix.lower() in {".xlsx", ".xls", ".csv"}]
        )
        if disponibles:
            if st.button("⬇️ Importar ficheros de data/", use_container_width=True):
                totales = [
                    datos.importar(p, datos.DB_PATH, xi=aj.xi, n_min_temporada=aj.n_min_temporada)
                    for p in disponibles
                ]
                st.success(" · ".join(r.mensajes for r in totales))
                from app import seguimiento

                seguimiento.calificar_pendientes(datos.DB_PATH)
        else:
            st.info(f"No hay ficheros en {datos.DATA_DIR}. Guarda tu Excel ahí y pulsa importar.")

        st.markdown(
            '<div class="fv-titulo">Importar todas las ligas de una carpeta</div>',
            unsafe_allow_html=True,
        )
        carpeta = st.text_input(
            "Carpeta con los CSV descargados",
            value=str(s.get("carpeta_importacion", datos.CARPETA_IMPORTACION)),
            help="Por defecto D:\\BASE DATA. Se importan todos los CSV/Excel de esa carpeta.",
        )
        s["carpeta_importacion"] = carpeta
        if st.button("⬇️ Importar todas las ligas de la carpeta", use_container_width=True):
            try:
                res_carpeta = datos.importar_carpeta(
                    Path(carpeta),
                    datos.DB_PATH,
                    xi=aj.xi,
                    n_min_temporada=aj.n_min_temporada,
                )
                st.success(res_carpeta.mensajes)
                from app import seguimiento

                seguimiento.calificar_pendientes(datos.DB_PATH)
                for error in res_carpeta.errores:
                    st.warning(error)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Error importando la carpeta: {exc}")

    with col2:
        st.markdown('<div class="fv-titulo">Base de datos</div>', unsafe_allow_html=True)
        ruta = datos.DB_PATH
        if ruta.exists():
            resumen = datos.resumen(ruta)
            if not resumen.empty:
                st.metric("Partidos en BD", int(resumen["Partidos"].sum()))
                st.metric("Ligas", int(resumen["Liga"].nunique()))
                st.metric(
                    "Rango de fechas",
                    f"{str(resumen['Desde'].min())[:10]} → {str(resumen['Hasta'].max())[:10]}",
                )
        else:
            st.warning("Aún no hay base de datos.")

    st.markdown('<div class="fv-titulo">Partidos por liga y temporada</div>', unsafe_allow_html=True)
    resumen = datos.resumen(datos.DB_PATH)
    if resumen.empty:
        st.info("Sin datos: importa un fichero para empezar.")
    else:
        resumen = resumen.rename(columns={"Liga": "Liga", "Partidos": "Partidos"})
        resumen["Liga"] = resumen["Liga"].map(lambda c: datos.etiqueta_liga(str(c)))
        resumen["Desde"] = resumen["Desde"].astype(str).str[:10]
        resumen["Hasta"] = resumen["Hasta"].astype(str).str[:10]
        st.dataframe(resumen, use_container_width=True, hide_index=True)

    # medias de liga guardadas (league_stats.medias_liga): se recalculan al importar
    with st.expander("📊 Medias de liga guardadas (media de liga por mercado)"):
        tabla = league_stats.leer_medias_guardadas(datos.DB_PATH)
        if tabla.empty:
            st.info(
                "Aún no hay medias guardadas: importa un fichero para recalcularlas "
                "(se guardan al importar y se usan para auditar los λ)."
            )
        else:
            mostrar = tabla.copy()
            for c in ("media_local", "media_visitante"):
                mostrar[c] = mostrar[c].astype(float).round(3)
            mostrar = mostrar.rename(
                columns={
                    "liga": "Liga",
                    "temporada": "Temporada",
                    "mercado": "Mercado",
                    "media_local": "Media local",
                    "media_visitante": "Media visita",
                    "n_partidos": "Partidos",
                }
            )
            st.dataframe(mostrar, use_container_width=True, hide_index=True)
            st.caption(
                f"Medias ponderadas con ξ = {aj.xi:.4f}/día · si una temporada tiene menos "
                f"de {aj.n_min_temporada:g} partidos se mezcla con la anterior."
            )


def _datos_filtrados(ajustes: Ajustes) -> pd.DataFrame:
    df = leer_partidos_cache(str(datos.DB_PATH), _mtime(datos.DB_PATH))
    if df.empty:
        return df
    # la liga elegida en la barra lateral acota TODOS los cálculos (predicción
    # y backtest) a sus equipos y temporadas: nunca se mezclan ligas distintas.
    liga = liga_activa()
    if liga and "Liga" in df.columns:
        df = df[df["Liga"] == liga]
    if ajustes.temporadas:
        df = df[df["Temporada"].isin(ajustes.temporadas)]
    return df


def _seccion_proximos(liga: str, df_todo: pd.DataFrame, equipos: Sequence[str]) -> None:
    """Próximos partidos de la liga (football-data.org) con botón «Predecir».

    Descarga al abrirla si los datos tienen más de 12 h, o al pulsar el botón;
    los partidos quedan en la tabla ``proximos`` de ``db/futbol.db``.
    """
    st.markdown(
        '<div class="fv-titulo">Próximos partidos (football-data.org)</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns([3, 2])
    with c1:
        dias = st.selectbox("Días hacia adelante", [7, 14], key="fixtures_dias")
    with c2:
        actualizar = st.button("🔄 Actualizar partidos próximos", use_container_width=True)

    # sólo se reintenta sola una vez por sesión (evita martillear la API en cada
    # repintado si, p. ej., el plan gratuito no incluye esa liga)
    fallo = st.session_state.get("_fixtures_fallo")
    intentar = actualizar or (
        fallo != liga and fixtures_mod.datos_antiguos(datos.DB_PATH, liga)
    )
    try:
        if intentar:
            clave = fixtures_mod.token()
            if clave:
                nuevos = fixtures_mod.obtener_proximos(
                    liga, dias=int(dias), token_=clave, db=datos.DB_PATH
                )
                fixtures_mod.guardar_proximos(nuevos, datos.DB_PATH)
                st.session_state.pop("_fixtures_fallo", None)
                if actualizar:
                    st.success(
                        f"{len(nuevos)} partidos guardados · {datos.etiqueta_liga(liga)}."
                    )
            elif actualizar:
                st.warning(
                    "Falta la API key de football-data.org: guárdala en ⚙️ Ajustes → "
                    "«API key de football-data.org» (o en la variable de entorno "
                    "FOOTBALL_DATA_API_KEY)."
                )
    except fixtures_mod.FixtureError as exc:
        st.session_state["_fixtures_fallo"] = liga
        if actualizar:
            st.error(str(exc))
        else:
            st.caption(f"⚠️ {exc}")

    hoy = date.today().isoformat()
    tabla = fixtures_mod.leer_proximos(datos.DB_PATH, liga=liga, desde=hoy)
    if tabla.empty:
        st.info(
            "Sin partidos próximos para esta liga. Pulsa "
            "«🔄 Actualizar partidos próximos» (necesita la API key de Ajustes)."
        )
        return
    # vuelve a traducir con los alias/reglas actuales: una fila guardada
    # como «sin historial» se arregla aquí mismo, sin volver a descargar
    tabla = fixtures_mod.remapear(tabla, datos.DB_PATH)

    opciones = set(equipos)
    for fila in tabla.itertuples():
        sin = [t for t in str(getattr(fila, "sin_historial", "") or "").split("|") if t]
        faltan = [t for t in (fila.local, fila.visitante) if t not in opciones]
        sugerencias = {
            nombre: fixtures_mod.sugerir_equipo(nombre, liga, equipos) for nombre in sin
        }
        cols = st.columns([1.4, 3.6, 1.2])
        with cols[0]:
            st.caption(
                f"{fila.fecha} · {fila.hora}"
                + (f" · J{j}" if (j := fila.jornada) else "")
            )
        with cols[1]:
            st.write(f"**{fila.local}** vs **{fila.visitante}**")
            if sin:
                if any(sugerencias.values()):
                    st.caption(
                        "⚠️ sin historial: " + ", ".join(sin)
                        + " — pulsa «Vincular» para enlazarlo con un equipo de tus datos."
                    )
                else:
                    st.caption(
                        "⚠️ sin historial: " + ", ".join(sin)
                        + " — añade esos nombres a db/mapeos_equipos.json para poder predecirlos."
                    )
            elif faltan:
                st.caption(
                    "⚠️ no aparece en las temporadas seleccionadas: "
                    + ", ".join(faltan)
                )
        with cols[2]:
            if sin:
                for i, nombre in enumerate(sin):
                    sugerido = sugerencias[nombre]
                    if sugerido and st.button(
                        f"Vincular «{sugerido}»",
                        key=f"vinc_{fila.id}_{i}",
                        use_container_width=True,
                    ):
                        fixtures_mod.vincular_equipo(liga, nombre, sugerido)
                        st.rerun()
            elif faltan:
                st.button(
                    "Predecir", key=f"predecir_{fila.id}", disabled=True,
                    use_container_width=True,
                )
            elif st.button(
                "Predecir", key=f"predecir_{fila.id}", use_container_width=True
            ):
                st.session_state["fixture_pendiente"] = {
                    "local": fila.local,
                    "visitante": fila.visitante,
                    "fecha": fila.fecha,
                    "hora": fila.hora,
                }
                st.rerun()


def _seccion_cuotas_odds(liga: str) -> None:
    """Mejores cuotas de The Odds API para las ligas que el API ofrece.

    Al abrir la pantalla se lee sólo la caché (0 créditos); los créditos se
    gastan únicamente cuando el usuario pulsa «Actualizar cuotas».
    """
    st.markdown(
        '<div class="fv-titulo">💰 Cuotas de casas (The Odds API)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Mejor cuota de cada mercado (1X2, hándicap y goles Over/Under). "
        "Coste: **6 créditos por liga** (3 mercados × 2 regiones); los datos se "
        "guardan 15 minutos en caché para no gastar los 500 créditos mensuales."
    )
    if not odds_mod.origen_clave():
        st.info(
            "Sin API key de The Odds API: pégala en ⚙️ Ajustes o define la variable "
            "de entorno THE_ODDS_API_KEY."
        )
        return
    try:
        disponibles = odds_mod.ligas_disponibles()
    except odds_mod.OddsError as exc:
        st.warning(str(exc))
        return
    if not disponibles:
        st.warning("The Odds API no devuelve ninguna liga de nuestra base de datos.")
        return
    por_defecto = [liga] if liga in disponibles else [sorted(disponibles)[0]]
    seleccionadas = st.multiselect(
        "Ligas para consultar cuotas",
        sorted(disponibles, key=lambda c: datos.etiqueta_liga(c)),
        default=por_defecto,
        format_func=datos.etiqueta_liga,
        help="Sólo aparecen las ligas que ofrece The Odds API (F2 y SC1 se descartan).",
    )
    if not seleccionadas:
        st.caption("Elige al menos una liga para ver cuotas.")
        return
    coste_total = odds_mod.coste() * len(seleccionadas)
    actualizar = st.button(
        f"🔄 Actualizar cuotas ({coste_total} créditos)", use_container_width=True
    )
    try:
        res = odds_mod.obtener_cuotas(
            seleccionadas, fuerza=actualizar, solo_cache=not actualizar
        )
    except odds_mod.OddsError as exc:
        st.warning(str(exc))
        return
    for error in res.get("errores", []):
        st.warning(error)
    creditos = res.get("creditos") or {}
    avisos = []
    if creditos:
        avisos.append(
            f"Créditos restantes: **{creditos.get('restantes', '?')}** "
            f"(usados: {creditos.get('usados', '?')})"
        )
    if res.get("consultadas"):
        avisos.append(
            "Descargadas ahora: "
            + ", ".join(datos.etiqueta_liga(c) for c in res["consultadas"])
        )
    if res.get("obsoletas"):
        avisos.append(
            "Mostrando caché caducada de "
            + ", ".join(datos.etiqueta_liga(c) for c in res["obsoletas"])
        )
    if res.get("descartadas"):
        avisos.append(
            "Sin cuotas (liga no ofrecida): "
            + ", ".join(datos.etiqueta_liga(c) for c in res["descartadas"])
        )
    if avisos:
        st.caption(" · ".join(avisos))

    eventos = sorted(res.get("eventos", []), key=lambda e: (e.get("fecha", ""), e["liga"]))
    if not eventos:
        st.info(
            "No hay cuotas guardadas todavía. Pulsa «Actualizar cuotas» para descargarlas "
            "(la primera consulta sí gasta créditos)."
        )
        return

    def celda(fila: dict | None) -> str:
        return _fmt_cuota((fila or {}).get("cuota"))

    filas = []
    for e in eventos:
        r = e.get("resumen", {})
        ah, goles = r.get("linea_ah"), r.get("linea_goles")
        filas.append(
            {
                "Liga": datos.etiqueta_liga(e["liga"]),
                "Fecha (UTC)": str(e.get("fecha", ""))[:16].replace("T", " "),
                "Partido": f"{e['local']} - {e['visitante']}",
                "1": celda(r.get("1")),
                "X": celda(r.get("X")),
                "2": celda(r.get("2")),
                "Hándicap (L/V)": (
                    f"{ah:+.2f}: {celda(r.get('ah_local'))} / {celda(r.get('ah_visita'))}"
                    if ah is not None else "—"
                ),
                "Over/Under": (
                    f"{goles:g}: O {celda(r.get('over'))} / U {celda(r.get('under'))}"
                    if goles is not None else "—"
                ),
                "Casas": int(e.get("n_casas", 0)),
            }
        )
    st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)

    etiquetas = [
        f"{e['liga']} · {e['local']} - {e['visitante']}" for e in eventos
    ]
    elegida = st.selectbox(
        "Detalle y mercados adicionales de un partido", ["—"] + etiquetas
    )
    if elegida == "—":
        return
    evento = eventos[etiquetas.index(elegida)]
    detalle = pd.DataFrame(
        [
            {
                "Mercado": f["mercado"],
                "Selección": f["seleccion"],
                "Línea": "—" if f.get("linea") is None else f"{f['linea']:g}",
                "Mejor cuota": _fmt_cuota(f.get("cuota")),
                "Casa": f.get("casa", ""),
                "Casas": int(f.get("n_casas", 0)),
            }
            for f in evento.get("mejores", [])
        ]
    )
    st.dataframe(detalle, hide_index=True, use_container_width=True)

    col_pred, col_extra = st.columns([1, 2])
    with col_pred:
        historicos = fixtures_mod.equipos_historicos(evento["liga"])
        local_h, ok_local = fixtures_mod.mapear_equipo(
            evento["local"], evento["liga"], historicos
        )
        visita_h, ok_visita = fixtures_mod.mapear_equipo(
            evento["visitante"], evento["liga"], historicos
        )
        if not (ok_local and ok_visita):
            st.caption("Sin historial: usa «Vincular» en Próximos partidos.")
        elif st.button("🎯 Predecir este partido", use_container_width=True):
            fecha = str(evento.get("fecha", ""))
            st.session_state["liga"] = evento["liga"]
            st.session_state["fixture_pendiente"] = {
                "local": local_h,
                "visitante": visita_h,
                "fecha": fecha[:10],
                "hora": fecha[11:16],
            }
            st.rerun()
    with col_extra:
        if st.button(
            "🧾 Córners / tarjetas / BTTS (4 créditos)", use_container_width=True
        ):
            try:
                extra = odds_mod.obtener_extra(
                    evento["id"], evento["sport_key"], fuerza=True
                )
            except odds_mod.OddsError as exc:
                st.warning(str(exc))
                extra = {"mejores": []}
        else:
            extra = odds_mod.obtener_extra(
                evento["id"], evento["sport_key"], solo_cache=True
            )
        if extra.get("mejores"):
            st.markdown("**Mercados adicionales (mejor cuota)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Mercado": f["mercado"],
                            "Selección": f["seleccion"],
                            "Línea": "—" if f.get("linea") is None else f"{f['linea']:g}",
                            "Mejor cuota": _fmt_cuota(f.get("cuota")),
                            "Casa": f.get("casa", ""),
                            "Casas": int(f.get("n_casas", 0)),
                        }
                        for f in extra["mejores"]
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("Sin mercados adicionales guardados para este partido.")


def pagina_prediccion() -> None:
    """2. Predicción de mercados y detección de valor."""
    st.title("Predicción")
    # se cargan TODAS las ligas para que el desplegable «Ligas» tenga todas las
    # opciones; el filtro a la liga elegida se aplica justo después del widget.
    df_todo = leer_partidos_cache(str(datos.DB_PATH), _mtime(datos.DB_PATH))
    if df_todo.empty:
        st.warning("No hay datos. Ve a la pestaña **Datos** e importa un Excel.")
        return

    ajustes = Ajustes()
    ligas = sorted(df_todo["Liga"].dropna().astype(str).unique())
    # fija un valor válido ANTES del widget (sin pasar 'index': Streamlit avisa
    # si se dan a la vez un valor por defecto y un valor por session_state)
    liga = _asegurar_liga()
    st.caption("Elige la liga, las temporadas y el partido: todos los cálculos usan sólo esa liga.")
    c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
    with c1:
        liga = st.selectbox(
            "Ligas",
            ligas,
            format_func=datos.etiqueta_liga,
            key="liga",
        )
    df_liga = df_todo[df_todo["Liga"] == liga]
    temporadas_disponibles = sorted(df_liga["Temporada"].dropna().unique())
    with c2:
        temporadas = st.multiselect(
            "Temporadas",
            temporadas_disponibles,
            default=list(ajustes.temporadas) or temporadas_disponibles,
        )
    if temporadas:
        df_liga = df_liga[df_liga["Temporada"].isin(temporadas)]
    equipos = sorted(set(df_liga["HomeTeam"]) | set(df_liga["AwayTeam"]))
    if len(equipos) < 2:
        st.info("Faltan datos de esa liga/temporada.")
        return
    # «Predecir» de un partido futuro deja la selección pendiente aquí; se
    # aplica ANTES de crear los desplegables (sólo si el equipo está en opciones)
    pendiente = st.session_state.pop("fixture_pendiente", None)
    if pendiente and pendiente.get("local") in equipos and pendiente.get("visitante") in equipos:
        st.session_state["local_pred"] = pendiente["local"]
        st.session_state["visitante_pred"] = pendiente["visitante"]
    # sanea por si la liga o las temporadas cambiaron y el valor ya no existe
    if st.session_state.get("local_pred") not in equipos:
        st.session_state["local_pred"] = equipos[0]
    with c3:
        local = st.selectbox("Local", equipos, key="local_pred")
    # el visitante nunca puede repetir al local recién elegido (ni salirse de la lista)
    if (
        st.session_state.get("visitante_pred") not in equipos
        or st.session_state["visitante_pred"] == local
    ):
        st.session_state["visitante_pred"] = next(e for e in equipos if e != local)
    with c4:
        opciones_visita = [e for e in equipos if e != local]
        visitante = st.selectbox(
            "Visitante", opciones_visita, key="visitante_pred"
        )

    arbitros = sorted(df_liga["Referee"].dropna().astype(str).unique())
    if arbitros:
        arbitro = st.selectbox("Árbitro (opcional)", [""] + arbitros, index=0) or None
    else:
        # football-data no publica el árbitro en todas las ligas (p. ej. España,
        # Italia, Alemania...). El modelo ya prescinde del factor en ese caso.
        st.caption(
            "ℹ️ Esta liga no trae nombres de árbitros en los CSV: "
            "no se aplica el factor de árbitro (el resto de cálculos son iguales)."
        )
        arbitro = None

    # ------------------------------------------------- partidos próximos (API)
    _seccion_proximos(liga, df_todo, equipos)

    # ------------------------------------------------- cuotas de casas (The Odds API)
    _seccion_cuotas_odds(liga)

    if df_liga.empty or len(equipos) < 2:
        st.info("Faltan datos de esa liga/temporada.")
        return

    # ---------------------------------------------------------------- modelos
    try:
        conjunto = modelos_cache(
            liga,
            tuple(temporadas),
            ajustes.xi,
            int(len(df_liga)),
            str(df_liga["Date"].max()),
            ajustes.k_suavizado,
            ajustes.n_min_temporada,
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"No se pudieron ajustar los modelos: {exc}")
        return

    # fila del dataset con las cuotas de este cruce (la más reciente)
    cruce = df_liga[
        ((df_liga["HomeTeam"] == local) & (df_liga["AwayTeam"] == visitante))
        | ((df_liga["HomeTeam"] == visitante) & (df_liga["AwayTeam"] == local))
    ].sort_values("Date")
    partido = cruce.iloc[-1] if not cruce.empty else None

    st.markdown(
        f'<div class="fv-titulo">{local} vs {visitante}'
        + (f" · última cita {str(partido['Date'])[:10]} ({partido['Temporada']})" if partido is not None else " · sin cuotas en el dataset")
        + "</div>",
        unsafe_allow_html=True,
    )

    n_top = st.selectbox(
        "Top N de las mejores opciones",
        [1, 2, 3, 4, 5, 6],
        index=2,
        help="Cuántas opciones muestra el ranking: de mayor a menor probabilidad.",
    )

    prefijo = prefijo_cuotas(liga, local, visitante)
    manuales = filtrar_cuotas_manuales(st.session_state["cuotas_manual"], prefijo)

    def _construir() -> list[dict]:
        return construir_tabla(
            conjunto,
            partido,
            local,
            visitante,
            arbitro=arbitro,
            ajustes=ajustes,
            lineas_conteo=lineas_conteo_configuradas(ajustes),
            cuotas_manual=manuales,
            usar_cuotas_dataset=False,  # la cuota de la casa la escribe el usuario
        )

    filas = _construir()
    if not filas:
        st.info("No hay mercados disponibles para este partido.")
        return

    xg_local, xg_visitante = markets.goles_esperados(
        conjunto.goles.matriz(local, visitante)
    )
    pronosticos, top = pronosticos_mercados(
        filas, local=local, visitante=visitante, n_top=n_top,
        goles_esperados=(xg_local, xg_visitante),
    )
    if not pronosticos:
        st.info("No se pudieron calcular los pronósticos de los mercados.")
        return

    # Si venimos de «Predecir» en Próximos partidos, guardamos el top 3 para
    # que la pestaña Resultados lo calibre cuando llegue el CSV con el marcador.
    if pendiente and pendiente.get("fecha"):
        from app import seguimiento

        for f in top:
            f["Seleccion_texto"] = etiqueta_apuesta(f, local, visitante)
        guardadas = seguimiento.guardar_top(
            datos.DB_PATH, pendiente["fecha"], liga, local, visitante, top
        )
        if guardadas:
            st.caption(
                f"💾 Guardadas {guardadas} predicciones de este partido en la pestaña «Resultados»."
            )

    st.caption(
        f"⚽ Goles esperados: **{html_mod.escape(local)} {xg_local:.2f}** · "
        f"**{html_mod.escape(visitante)} {xg_visitante:.2f}** "
        f"(total **{xg_local + xg_visitante:.2f}**)."
    )

    marcadores = [f for f in filas if f["Mercado"] == "Resultado exacto"]
    if marcadores:
        st.caption(
            "🔢 Resultado correcto más probable: "
            + ", ".join(
                f"**{f['Selección']}** ({_fmt_prob(f['Prob. modelo'])})"
                for f in marcadores[:3]
            )
        )

    # -------------------------------------------------- 1) pronóstico por mercado
    st.markdown(
        '<div class="fv-titulo">📊 Pronóstico por mercado</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Una predicción por mercado con su probabilidad y su cuota justa — "
        "sólo datos del modelo, sin cuotas de casas. Los **goles esperados** "
        "(xG) se muestran como valor, sin probabilidad ni cuota justa."
    )
    st.markdown(
        html_pronostico(pronosticos, local=local, visitante=visitante),
        unsafe_allow_html=True,
    )
    if ajustes.blend_activo and any(f.get("Prob. mixta") is not None for f in pronosticos):
        st.caption(
            f"Blend activo (peso del modelo {ajustes.blend_peso_modelo:.0%}): la cuota justa "
            "mezcla modelo y mercado; el pronóstico y el orden siguen siendo 100 % modelo."
        )

    # --------------------------------------------------------------- 2) top N
    st.markdown(
        f'<div class="fv-titulo">🏆 Top {n_top} — mejores opciones (de mejor a peor)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Las mejores opciones del pronóstico, ordenadas por probabilidad de ocurrir "
        "(la nº1 es la recomendación)."
    )
    st.markdown("**✏️ Pon la cuota de tu casa (opcional):**")
    cols_in = st.columns(min(3, len(top)))
    for i, f in enumerate(top):
        with cols_in[i % len(cols_in)]:
            clave = f["clave"]
            wkey = f"cuota_{prefijo}{clave}"
            guardada = st.session_state["cuotas_manual"].get(prefijo + clave)
            if wkey not in st.session_state and guardada:
                st.session_state[wkey] = float(guardada)
            valor = st.number_input(
                f"{i + 1}º {f['Mercado']} · {etiqueta_apuesta(f, local, visitante)}",
                min_value=0.0,
                step=0.01,
                format="%.2f",
                key=wkey,
                help="Cuota decimal de tu casa (ej. 2.10); 0 = sin cuota.",
            )
            if valor and valor > 0:
                st.session_state["cuotas_manual"][prefijo + clave] = float(valor)
            else:
                st.session_state["cuotas_manual"].pop(prefijo + clave, None)

    manuales = filtrar_cuotas_manuales(st.session_state["cuotas_manual"], prefijo)
    filas = _construir()
    _, top = pronosticos_mercados(filas, local=local, visitante=visitante, n_top=n_top)

    # ----------------------------------------------------------- recomendación
    mejor = mejor_apuesta(top)
    if mejor is not None:
        tiene_cuota = bool(np.isfinite(mejor["Cuota casa"]) and mejor["Cuota casa"] > 0)
        partes = [
            f"<b>{html_mod.escape(local)}</b> vs <b>{html_mod.escape(visitante)}</b>",
            "apuesta a <b>"
            + html_mod.escape(etiqueta_apuesta(mejor, local, visitante))
            + "</b>",
            f"prob. modelo <b>{_fmt_prob(mejor['Prob. modelo'])}</b>",
            f"cuota justa <b>{_fmt_cuota(mejor['Cuota justa'])}</b>",
        ]
        if tiene_cuota:
            partes.append(f"tu cuota {_fmt_cuota(mejor['Cuota casa'])}")
            partes.append(f"<b>EV {mejor['EV %']:+.1f}%</b>")
            partes.append(
                '<span class="fv-badge fv-badge-verde">VALOR</span>'
                if mejor["es_valor"]
                else '<span class="fv-badge fv-badge-rojo">SIN VALOR</span>'
            )
        st.markdown(
            f'<div class="fv-card"><h3>🎯 MEJOR OPCIÓN (mayor probabilidad)</h3>'
            + " · ".join(partes)
            + "</div>",
            unsafe_allow_html=True,
        )
        if not tiene_cuota:
            st.caption(
                "Escribe la cuota de tu casa en los campos de arriba para comprobar si hay valor."
            )
        elif not any(f["es_valor"] for f in top):
            st.caption(
                f"⚠️ Ninguna de las {len(top)} opciones supera el umbral EV de "
                f"{ajustes.umbral_ev * 100:.0f} %."
            )

    # ---------------------------------------------------------------- ranking
    st.markdown(
        html_tabla(top, ajustes.umbral_ev, local=local, visitante=visitante),
        unsafe_allow_html=True,
    )

    # -------------------------------------------------- auditoría del cálculo
    with st.expander("🧮 Auditoría de λ — media de liga · fuerzas · λ final"):
        st.caption(
            "Desglose paso a paso de cada λ: la media de liga usada (local/visita), "
            "las fuerzas relativas a la media (ataque × defensa) de cada equipo y el "
            f"λ final con sus factores. Suavizado k = {ajustes.k_suavizado:g} · "
            f"temporada mínima {ajustes.n_min_temporada:g} partidos · "
            f"ξ = {ajustes.xi:.4f}/día (vida media {ajustes.vida_media:.0f} días)."
        )
        factores_aud = _factores_del_partido(conjunto, partido, local, visitante, ajustes)
        auditoria = markets.auditar_lambdas(
            conjunto, local, visitante, arbitro=arbitro, factores=factores_aud
        )
        if auditoria:
            st.dataframe(pd.DataFrame(auditoria), use_container_width=True, hide_index=True)
        else:
            st.info("No hay modelos ajustados para auditar.")

    with st.expander("ℹ️ Cómo se leen los datos"):
        lineas_ayuda = [
            "- **Pronóstico por mercado**: para cada mercado, la opción más probable — "
            "Ganador, Empate, Resultado exacto, Goles (Over/Under de la línea central), "
            "Corners, Faltas, Remates y Tiros a puerta (total, local y visitante), "
            "Tarjetas y Hándicap.",
            "- **Prob. modelo**: probabilidad del modelo puro (Dixon-Coles para goles; "
            "Binomial Negativa/Poisson con **ataque y defensa por equipo**, factor del "
            "árbitro y decaimiento de "
            f"{ajustes.vida_media:.0f} días para corners, faltas, tarjetas, remates "
            "y tiros a puerta).",
            "- **Cuota justa**: `1/p`; en mercados con devolución (hándicap entero o "
            "línea entera/de cuarto): `(1 − p_push)/p`. Sale **sólo de tus datos**, "
            "sin usar cuotas de ninguna casa.",
            "- **Top N**: las mejores opciones **ordenadas de mayor a menor probabilidad**; "
            "la nº1 es la recomendación. La tarjeta «Mejor opción» muestra el partido y "
            "la apuesta con el **nombre del equipo** (p. ej. «AH -0.5 Alpha FC»).",
            "- **Cuota casa / EV %**: en el ranking puedes escribir la cuota de tu casa; "
            f"`EV = p × tu_cuota − 1`. Umbral actual: **{ajustes.umbral_ev * 100:.0f} %**; "
            "en verde = hay valor.",
            "- **Kelly**: fracción "
            f"{ajustes.fraccion_kelly * 100:.0f} % del Kelly óptimo, "
            f"tope {ajustes.tope_stake * 100:.0f} % del bankroll"
            + (
                " — modo **robusto**: el stake se reduce 1 DE según los partidos "
                "efectivos de la muestra."
                if ajustes.modo_kelly == "robusto"
                else " — modo clásico."
            ),
        ]
        if ajustes.contexto_activo:
            lineas_ayuda.append(
                "- **Factor de contexto**: tarjetas/faltas/corners multiplicados según el "
                "histórico cara a cara (rivalidad/derbis) y el apuro de tabla (título o "
                "descenso). Los goles no se tocan."
            )
        if ajustes.blend_activo:
            lineas_ayuda.append(
                f"- **Blend** (peso modelo {ajustes.blend_peso_modelo:.0%}): la probabilidad "
                "de valor (cuota justa y EV) mezcla modelo y mercado sin margen en 1X2, "
                "O/U 2.5 y Hándicap. El orden y la recomendación siguen siendo 100 % modelo."
            )
        st.markdown("\n".join(lineas_ayuda))


def pagina_backtest() -> None:
    """3. Backtest walk-forward con métricas y gráficos."""
    st.title("Backtest")
    st.caption(
        "Walk-forward: cada jornada se entrena sólo con partidos anteriores "
        "y se predicen las apuestas con EV > umbral (stake plano 1)."
    )
    df = _datos_filtrados(Ajustes())
    if df.empty:
        st.warning("No hay datos. Importa un Excel en la pestaña Datos.")
        return

    liga = liga_activa()
    st.caption(f"Liga activa: **{datos.etiqueta_liga(liga)}** · cámbiala en Predicción → «Ligas»")
    ajustes = Ajustes()
    c1, c2, c3 = st.columns([2, 2, 3])
    with c1:
        min_historico = st.number_input(
            "Historial mínimo (partidos)", min_value=20, max_value=1000, value=60, step=10
        )
    with c2:
        refit = st.number_input("Reentrenar cada N jornadas", min_value=1, max_value=20, value=1)
    with c3:
        fuente_bt = st.radio("Cuotas de referencia", ["PS", "Avg", "B365"], index=0, horizontal=True)

    if st.button("▶️ Ejecutar backtest", type="primary", use_container_width=True):
        cfg = backtest_mod.ConfigBacktest(
            xi=ajustes.xi,
            umbral_ev=ajustes.umbral_ev,
            fuente_cuotas=fuente_bt,
            metodo_margen=ajustes.metodo_margen,  # type: ignore[arg-type]
            lineas_ou=ajustes.lineas_ou if 2.5 in ajustes.lineas_ou else (2.5,),
            refit_cada=int(refit),
            min_historico=int(min_historico),
            n_min_temporada=ajustes.n_min_temporada,
            temporadas=ajustes.temporadas,
            ligas=(liga,) if liga else (),
        )
        barra = st.progress(0.0, text="Preparando…")

        def _progreso(msg: str, frac: float) -> None:
            barra.progress(min(max(frac, 0.0), 1.0), text=msg)

        try:
            with st.spinner("Entrenando jornada a jornada…"):
                res = backtest_mod.walk_forward(df, cfg, progreso=_progreso)
            st.session_state["resultados_backtest"] = res
            barra.progress(1.0, text="Completado")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Error en el backtest: {exc}")
            return

    res = st.session_state.get("resultados_backtest")
    if res is None:
        st.info("Pulsa **Ejecutar backtest** para generar las métricas.")
        return

    st.markdown('<div class="fv-titulo">Resumen</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Predicciones", res.n_predicciones)
    c2.metric("Apuestas", res.n_apuestas)
    c3.metric("ROI", f"{res.roi_total * 100:+.1f}%" if res.n_apuestas else "—")
    c4.metric("Beneficio", f"{res.beneficio:+.2f} u")
    if not res.metricas.empty and "brier_modelo" in res.metricas:
        brier = res.metricas["brier_modelo"].mean()
        c5.metric("Brier medio", f"{brier:.4f}" if np.isfinite(brier) else "—")

    st.markdown('<div class="fv-titulo">Métricas por mercado</div>', unsafe_allow_html=True)
    m = res.metricas.copy()
    if not m.empty:
        mostrar = m.drop(columns=[c for c in ("clave", "beneficio") if c in m.columns])
        st.dataframe(
            mostrar.style.format(
                {
                    "brier_modelo": "{:.4f}",
                    "brier_casa": "{:.4f}",
                    "log_loss_modelo": "{:.4f}",
                    "log_loss_casa": "{:.4f}",
                    "roi": "{:+.2%}",
                    "pendiente_calibracion": "{:.3f}",
                },
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Brier y log-loss: cuanto más bajos, mejor. `*_casa` usa las probabilidades sin margen "
            "de Pinnacle/Avg como referencia. ROI = beneficio por unidad apostada (sólo EV > umbral)."
        )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown('<div class="fv-titulo">Calibración (prob. predicha vs frecuencia real)</div>', unsafe_allow_html=True)
        cal = res.calibracion.dropna(subset=["prob_media"])
        if cal.empty:
            st.info("Sin datos de calibración.")
        else:
            try:
                import altair as alt

                base = alt.Chart(cal).encode(
                    x=alt.X("prob_media:Q", title="Prob. predicha", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("frecuencia_real:Q", title="Frecuencia real", scale=alt.Scale(domain=[0, 1])),
                )
                linea = alt.Chart(
                    pd.DataFrame({"x": [0, 1], "y": [0, 1]})
                ).mark_line(color=ROJO, strokeDash=[4, 4]).encode(x="x", y="y")
                puntos = base.mark_circle(color=VERDE, size=90)
                st.altair_chart((linea + puntos).properties(height=320), use_container_width=True)
            except Exception:  # noqa: BLE001
                st.line_chart(cal.set_index("bin_inferior")[["prob_media", "frecuencia_real"]])

    with col2:
        st.markdown('<div class="fv-titulo">Curva de ROI acumulado</div>', unsafe_allow_html=True)
        roi = res.roi
        if roi.empty:
            st.info("Sin apuestas con EV > umbral.")
        else:
            try:
                import altair as alt

                graf = (
                    alt.Chart(roi)
                    .mark_line(color=VERDE, size=2)
                    .encode(x="fecha:T", y=alt.Y("roi_acum:Q", title="ROI acumulado", axis=alt.Axis(format="%")))
                    .properties(height=320)
                )
                st.altair_chart(graf, use_container_width=True)
            except Exception:  # noqa: BLE001
                st.line_chart(roi.set_index("fecha")[["roi_acum"]])

    if st.button("💾 Guardar resultados en CSV"):
        rutas = res.guardar()
        st.success(" · ".join(f"{k}: {v}" for k, v in rutas.items()))

    with st.expander("📄 Ver predicciones"):
        mostrar = res.predicciones.copy()
        mostrar["fecha"] = mostrar["fecha"].dt.date.astype(str)
        st.dataframe(mostrar, use_container_width=True, hide_index=True)


def pagina_resultados() -> None:
    """Seguimiento de la jornada pasada: top 3 de cada partido y su resultado."""
    st.title("Resultados")
    st.caption(
        "Sólo la última jornada ya jugada, de todas las ligas. Guardamos el top 3 de cada partido "
        "y lo calificamos al importar el CSV: acierto / fallo / push y ROI con la cuota justa "
        "del modelo (y con la cuota real de football-data cuando existe)."
    )
    from app import seguimiento

    if st.button("🔄 Calcular jornada pasada", use_container_width=True):
        with st.spinner("Calculando el top 3 de la jornada y calibrando resultados…"):
            n_partidos, n_pred = seguimiento.generar_jornada(
                datos.DB_PATH, xi=Ajustes().xi
            )
        st.success(f"{n_partidos} partidos procesados · {n_pred} predicciones guardadas.")
    seguimiento.calificar_pendientes(datos.DB_PATH)

    df = seguimiento.predicciones_calculadas(datos.DB_PATH)
    if df.empty:
        st.info(
            "Todavía no hay resultados calculados. Importa los CSV de la jornada "
            "y pulsa «🔄 Calcular jornada pasada»."
        )
        return

    jornadas = sorted(df["jornada"].astype(str).unique(), reverse=True)
    c1, c2 = st.columns([1, 2])
    with c1:
        jornada_elegida = st.selectbox(
            "Jornada", jornadas, index=0,
            help="Fechas cercanas se agrupan en la misma jornada. La última va primero.",
        )
    ligas = sorted(
        df.loc[df["jornada"] == jornada_elegida, "liga"].dropna().unique()
    )
    with c2:
        ligas_elegidas = st.multiselect(
            "Ligas", ligas, default=ligas, format_func=datos.etiqueta_liga
        )
    jornada = df[
        (df["jornada"] == jornada_elegida)
        & (df["liga"].isin(ligas_elegidas))
    ]
    if jornada.empty:
        st.info("No hay predicciones para esa combinación de jornada y ligas.")
        return

    m = seguimiento.metricas(jornada)
    cols = st.columns(5)
    cols[0].metric("Predicciones", m["predicciones"])
    cols[1].metric("Win rate", _fmt_prob(m["win_rate"]))
    cols[2].metric("ROI justa", f"{m['roi_justa'] * 100:+.1f} %")
    cols[3].metric(
        "ROI cuota real",
        "—" if not np.isfinite(m["roi_csv"]) else f"{m['roi_csv'] * 100:+.1f} %",
    )
    cols[4].metric("Cuota justa media", _fmt_cuota(m["cuota_justa_media"]))
    n_partidos = len(jornada[["liga", "local", "visitante"]].drop_duplicates())
    st.caption(
        f"**{n_partidos} partidos** · aciertos **{m['aciertos']}** · derrotas **{m['derrotas']}** · "
        f"pushes **{m['pushes']}** · stake plano de 1 por predicción (top 3 de cada partido)."
    )

    st.markdown('<div class="fv-titulo">📈 Por mercado</div>', unsafe_allow_html=True)
    tabla = seguimiento.por_mercado(jornada)
    if not tabla.empty:
        # los destacados necesitan muestra mínima: 1 sola predicción no dice nada
        relevantes = tabla[tabla["N"] >= 10]
        if relevantes.empty:
            relevantes = tabla
        mejor, peor = relevantes.iloc[0], relevantes.iloc[-1]
        st.success(
            f"**Se gana más en** {mejor['Mercado']}: ROI justa "
            f"{mejor['ROI justa'] * 100:+.1f} % · win rate {_fmt_prob(mejor['Win rate'])}"
        )
        st.error(
            f"**Se pierde más en** {peor['Mercado']}: ROI justa "
            f"{peor['ROI justa'] * 100:+.1f} % · win rate {_fmt_prob(peor['Win rate'])}"
        )
        st.caption("Destacados calculados con mercados de al menos 10 predicciones.")
        vista = tabla.copy()
        for col in ("Win rate", "ROI justa", "ROI CSV"):
            vista[col] = vista[col].map(
                lambda v: "—" if pd.isna(v) else f"{v * 100:+.1f} %"
            )
        vista["Cuota justa media"] = vista["Cuota justa media"].map(_fmt_cuota)
        st.dataframe(vista, use_container_width=True, hide_index=True)

    st.markdown('<div class="fv-titulo">📋 Partido a partido</div>', unsafe_allow_html=True)
    detalle = jornada.copy()
    detalle["Partido"] = detalle["local"].astype(str) + " vs " + detalle["visitante"].astype(str)
    detalle["Liga"] = detalle["liga"].map(lambda x: datos.etiqueta_liga(str(x)))
    detalle["Top"] = detalle["puesto"].map(lambda v: f"#{int(v)}")
    detalle = detalle.rename(
        columns={
            "mercado": "Mercado", "seleccion": "Selección", "estado": "Resultado",
            "cuota_justa": "Cuota justa", "cuota_csv": "Cuota real",
            "beneficio_justa": "Beneficio (justa)",
        }
    )
    detalle["Cuota justa"] = detalle["Cuota justa"].map(_fmt_cuota)
    detalle["Cuota real"] = detalle["Cuota real"].map(_fmt_cuota)
    detalle["Beneficio (justa)"] = detalle["Beneficio (justa)"].map(
        lambda v: "—" if pd.isna(v) else f"{v:+.2f}"
    )
    detalle = detalle[["Liga", "Partido", "Top", "Mercado", "Selección", "Resultado",
                       "Cuota justa", "Cuota real", "Beneficio (justa)"]]
    st.dataframe(detalle, use_container_width=True, hide_index=True)


def pagina_ajustes() -> None:
    """4. Parámetros del modelo y de la estrategia."""
    st.title("Ajustes")
    s = st.session_state

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="fv-titulo">Modelo</div>', unsafe_allow_html=True)
        vida = st.number_input(
            "Vida media del decaimiento (días)",
            min_value=0.0,
            max_value=3650.0,
            value=float(s.get("vida_media_dias", 180.0)),
            step=30.0,
            format="%.0f",
            help=(
                "Peso = exp(−ln2/día · días): un partido con esa antigüedad pesa la mitad "
                "que uno reciente. 180 ≈ 6 meses (más forma reciente); 385 ≈ 1 temporada; "
                "0 = sin decaimiento. Se guarda en db/ajustes.json: el backtest por "
                "consola (main.py) usa este mismo valor."
            ),
        )
        s["vida_media_dias"] = float(vida)
        if float(vida) != float(s.get("_vida_persistida", float("nan"))):
            datos.guardar_ajustes(float(vida))  # persiste para la CLI (main.py backtest)
            s["_vida_persistida"] = float(vida)
        xi_actual = (math.log(2.0) / vida) if vida > 0 else 0.0
        st.caption(
            f"ξ = {xi_actual:.4f}/día · la mitad de peso a los {vida:.0f} días"
            if vida > 0
            else "Sin decaimiento: todos los partidos pesan igual."
        )

        k_fuerzas = st.number_input(
            "Suavizado de fuerzas (k)",
            min_value=0.0,
            max_value=50.0,
            value=float(s.get("k_suavizado", 5.0)),
            step=1.0,
            format="%.0f",
            help=(
                "Las fuerzas de ataque/defensa se acercan a 1 con pocos partidos: "
                "fuerza = (n × observada + k × 1) / (n + k). k = 5 = 5 partidos de prior."
            ),
        )
        s["k_suavizado"] = float(k_fuerzas)

        min_temp = st.number_input(
            "Partidos mínimos por temporada",
            min_value=10.0,
            max_value=380.0,
            value=float(s.get("n_min_temporada", 50.0)),
            step=10.0,
            format="%.0f",
            help=(
                "Si una temporada tiene menos partidos (inicio de temporada), su media "
                "de liga se mezcla con la de la anterior: (n × actual + 50 × anterior) "
                "/ (n + 50). También se usa en el backtest para inicializar Dixon-Coles."
            ),
        )
        s["n_min_temporada"] = float(min_temp)

        metodo = st.radio(
            "Método para quitar el margen",
            ["proporcional", "shin"],
            index=0 if s["metodo_margen"] == "proporcional" else 1,
            help="Shin modela dinero informado; proporcional normaliza 1/cuota.",
        )
        s["metodo_margen"] = metodo

        totales = st.checkbox("Mostrar totales por equipo", value=bool(s["totales_equipo"]))
        s["totales_equipo"] = totales

    with c2:
        st.markdown('<div class="fv-titulo">Estrategia</div>', unsafe_allow_html=True)
        umbral = st.number_input(
            "Umbral EV para marcar VALOR",
            min_value=0.0,
            max_value=0.5,
            value=float(s["umbral_ev"]),
            step=0.01,
            format="%.2f",
            help="Por defecto 3 %: sólo se marca valor si EV > 3 %.",
        )
        s["umbral_ev"] = float(umbral)
        kelly = st.slider(
            "Fracción Kelly",
            min_value=0.0,
            max_value=1.0,
            value=float(s["fraccion_kelly"]),
            step=0.05,
            help="25 % = quarter Kelly (recomendado).",
        )
        s["fraccion_kelly"] = float(kelly)
        tope = st.number_input(
            "Tope de stake (fracción del bankroll)",
            min_value=0.0,
            max_value=1.0,
            value=float(s["tope_stake"]),
            step=0.01,
            format="%.2f",
        )
        s["tope_stake"] = float(tope)
        modo = st.radio(
            "Tipo de Kelly",
            ["Clásico", "Robusto (−1 DE)"],
            index=0 if str(s.get("modo_kelly", "clasico")) == "clasico" else 1,
            help=(
                "El robusto reduce la probabilidad un error estándar "
                "√(p·(1−p)/n_efectivo) antes del stake: con poca muestra apuesta menos. "
                "Sólo cambia el stake; el EV y el veredicto no se tocan."
            ),
        )
        s["modo_kelly"] = "clasico" if modo.startswith("Clásico") else "robusto"

    st.markdown('<div class="fv-titulo">Mercados</div>', unsafe_allow_html=True)
    lineas = st.multiselect(
        "Líneas de Over/Under de goles",
        [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
        default=[float(v) for v in s["lineas_ou"]],
    )
    s["lineas_ou"] = [float(v) for v in lineas]
    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        s["lineas_corners"] = st.text_input("Líneas corners", value=str(s["lineas_corners"]))
    with cc2:
        s["lineas_faltas"] = st.text_input("Líneas faltas", value=str(s["lineas_faltas"]))
    with cc3:
        s["lineas_tarjetas"] = st.text_input("Líneas tarjetas", value=str(s["lineas_tarjetas"]))
    cd1, cd2 = st.columns(2)
    with cd1:
        s["lineas_remates"] = st.text_input(
            "Líneas remates (totales)",
            value=str(s["lineas_remates"]),
            help=(
                "Over/Under del total de remates de los dos equipos. "
                "Los totales por equipo (local y visitante) se generan solos, "
                "cerca de lo que el modelo espera en cada partido."
            ),
        )
    with cd2:
        s["lineas_tiros_puerta"] = st.text_input(
            "Líneas tiros a puerta (totales)",
            value=str(s["lineas_tiros_puerta"]),
            help=(
                "Over/Under del total de tiros a puerta de los dos equipos. "
                "Los de cada equipo se generan solos, cerca de lo esperado."
            ),
        )

    st.markdown('<div class="fv-titulo">Blend y contexto</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        blend = st.checkbox(
            "Blend con el mercado (1X2, O/U 2.5 y Hándicap)",
            value=bool(s.get("blend_activo", False)),
            help=(
                "Mezcla la probabilidad del modelo con la del mercado sin margen (cuotas del "
                "Excel) para la cuota justa, el EV y el veredicto. El ranking y la "
                "recomendación siguen siendo 100 % modelo y nunca rellena tu cuota de casa. "
                "Los mercados sin cuotas (corners, faltas, tarjetas, remates, tiros a "
                "puerta) no se mezclan."
            ),
        )
        s["blend_activo"] = bool(blend)
        peso_modelo = st.slider(
            "Peso del modelo en el blend",
            min_value=0.0,
            max_value=1.0,
            value=float(s.get("blend_peso_modelo", 0.7)),
            step=0.05,
            help="1 = sólo modelo; 0.7 = 70 % modelo + 30 % mercado (por defecto).",
        )
        s["blend_peso_modelo"] = float(peso_modelo)
    with b2:
        ctx_activo = st.checkbox(
            "Factor de contexto (rivalidad e importancia)",
            value=bool(s.get("contexto_activo", True)),
            help=(
                "Multiplica la media esperada de tarjetas, faltas y corners según el "
                "histórico cara a cara (los derbis salen solos) y la lucha por título o "
                "descenso en la tabla. Los goles no se tocan."
            ),
        )
        s["contexto_activo"] = bool(ctx_activo)
        st.caption(
            "Tarjetas > faltas > corners por defecto; ajusta los pesos debajo."
        )

    with st.expander("Pesos del factor de contexto (intensidad / importancia)"):
        st.caption(
            "factor = (1 + peso_intensidad·(I − 1)) · (1 + peso_importancia·(A − 0.5)); "
            "I = media cara a cara ÷ media de liga (suavizada) y A = apuro de tabla "
            "(0 = mitad de tabla, 1 = título/descenso, 0.5 = neutro). Con 0 el mercado queda intacto."
        )
        pesos_ctx = {
            k: dict(v)
            for k, v in (s.get("contexto_pesos") or contexto.PESOS_CONTEXTO_DEFECTO).items()
        }
        cols_ctx = st.columns(3)
        for i, familia in enumerate(("tarjetas", "faltas", "corners")):
            with cols_ctx[i]:
                st.markdown(f"**{familia.capitalize()}**")
                base = pesos_ctx.get(familia, {})
                p_int = st.number_input(
                    f"Peso intensidad — {familia}",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(base.get("intensidad", 0.0)),
                    step=0.05,
                    format="%.2f",
                )
                p_imp = st.number_input(
                    f"Peso importancia — {familia}",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(base.get("importancia", 0.0)),
                    step=0.05,
                    format="%.2f",
                )
                pesos_ctx[familia] = {"intensidad": float(p_int), "importancia": float(p_imp)}
        s["contexto_pesos"] = pesos_ctx

    st.markdown(
        '<div class="fv-titulo">Partidos próximos (football-data.org)</div>',
        unsafe_allow_html=True,
    )
    cf1, cf2 = st.columns([3, 1])
    with cf1:
        st.text_input(
            "API key de football-data.org",
            key="api_key_fd",
            type="password",
            help=(
                "Regístrate gratis en football-data.org/client/register y copia el "
                "token (empieza por «31a…»). Se guarda en db/ajustes.json; si existe "
                "la variable de entorno FOOTBALL_DATA_API_KEY, esa tiene prioridad."
            ),
        )
    with cf2:
        st.write("")  # separación vertical con el campo
        if st.button("Guardar API key", use_container_width=True):
            datos.guardar_api_key_football(str(s.get("api_key_fd", "")).strip())
            st.success("Guardada")
    origen = fixtures_mod.origen_token()
    if origen:
        st.caption(f"✅ Hay API key ({origen}): los partidos próximos se descargan solos.")
    else:
        st.caption(
            "⚠️ Sin API key todavía: la pantalla Predicción no podrá descargar "
            "los partidos próximos."
        )

    st.markdown(
        '<div class="fv-titulo">Cuotas de casas (The Odds API)</div>',
        unsafe_allow_html=True,
    )
    cf3, cf4 = st.columns([3, 1])
    with cf3:
        st.text_input(
            "API key de The Odds API",
            key="api_key_theodds",
            type="password",
            help=(
                "Se guarda en db/ajustes.json (clave 'api_key_theodds'). La variable "
                "de entorno THE_ODDS_API_KEY tiene prioridad. Plan free: 500 créditos/mes; "
                "6 créditos por liga con 3 mercados y 2 regiones."
            ),
        )
    with cf4:
        st.write("")  # separación vertical con el campo
        if st.button("Guardar API key The Odds", use_container_width=True):
            datos.guardar_api_key_theodds(str(s.get("api_key_theodds", "")).strip())
            st.success("Guardada")
    origen_odds = odds_mod.origen_clave()
    if origen_odds:
        st.caption(
            f"✅ Hay API key de The Odds API ({origen_odds}). Las cuotas se actualizan "
            "sólo al pulsar el botón de la pantalla Predicción."
        )
    else:
        st.caption(
            "⚠️ Sin API key de The Odds API: la sección de cuotas no consultará el API."
        )

    st.markdown('<div class="fv-titulo">Muestra</div>', unsafe_allow_html=True)
    resumen = datos.resumen(datos.DB_PATH)
    if resumen.empty:
        st.info("Sin datos en la BD.")
        return
    liga = liga_activa()
    if liga:
        resumen = resumen[resumen["Liga"] == liga]
    opciones = sorted(resumen["Temporada"].dropna().unique())
    temporadas = st.multiselect(
        "Temporadas a usar",
        opciones,
        default=list(s["temporadas"]) or opciones,
        help="Vacío = todas. Afecta a predicción y backtest.",
    )
    s["temporadas"] = list(temporadas)

    vida_resumen = float(s.get("vida_media_dias", 180.0))
    xi_resumen = (math.log(2.0) / vida_resumen) if vida_resumen > 0 else 0.0
    st.success(
        f"vida media = {vida_resumen:.0f} días (ξ = {xi_resumen:.4f}) · "
        f"umbral EV = {s['umbral_ev'] * 100:.0f} % · "
        f"Kelly = {s['fraccion_kelly'] * 100:.0f} % "
        f"({s.get('modo_kelly', 'clasico')}, tope {s['tope_stake'] * 100:.0f} %) · "
        f"blend = {'ON' if s.get('blend_activo') else 'OFF'} "
        f"(peso modelo {float(s.get('blend_peso_modelo', 0.7)):.0%}) · "
        f"contexto = {'ON' if s.get('contexto_activo') else 'OFF'} · "
        f"O/U = {', '.join(str(v) for v in s['lineas_ou'])} · "
        f"temporadas = {', '.join(s['temporadas']) or 'todas'}"
    )


# ======================================================================================
# Estadística Avanzada
# ======================================================================================


def _asignar_jornadas_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Asigna jornada por fechas cercanas (≤7 días), igual que seguimiento."""
    out = df.copy()
    if out.empty:
        out["jornada"] = pd.Series(dtype=str)
        return out
    fechas = sorted(pd.to_datetime(out["Date"], errors="coerce").dropna().dt.strftime("%Y-%m-%d").unique())
    grupos: list[list[str]] = []
    actual: list[str] = []
    for f in fechas:
        if actual and (date.fromisoformat(f) - date.fromisoformat(actual[-1])).days > 7:
            grupos.append(actual)
            actual = []
        actual.append(f)
    if actual:
        grupos.append(actual)
    mapa: dict[str, str] = {}
    for i, g in enumerate(grupos, 1):
        etiqueta = f"FECHA # {i}"
        for f in g:
            mapa[f] = etiqueta
    out["_fecha_dia"] = pd.to_datetime(out["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["jornada"] = out["_fecha_dia"].map(mapa)
    return out


def pagina_estadistica_avanzada() -> None:
    """Estadísticas avanzadas por liga/temporada: remates por jornada y por equipo."""
    st.title("Estadística Avanzada")

    if datos.resumen(datos.DB_PATH).empty:
        st.warning("No hay datos. Ve a la pestaña **Datos** e importa un CSV.")
        return

    df_all = datos.leer_partidos(datos.DB_PATH)
    ligas = sorted(df_all["Liga"].dropna().astype(str).unique().tolist())
    if not ligas:
        st.warning("No hay ligas disponibles.")
        return

    c1, c2 = st.columns([2, 2])
    liga_def = liga_activa() if liga_activa() in ligas else ligas[0]
    with c1:
        liga = st.selectbox(
            "Liga",
            ligas,
            index=ligas.index(liga_def),
            format_func=datos.etiqueta_liga,
            key="ea_liga",
        )
    temps = sorted(df_all.loc[df_all["Liga"] == liga, "Temporada"].dropna().astype(str).unique().tolist())
    if not temps:
        st.warning("La liga seleccionada no tiene temporadas.")
        return
    with c2:
        temporada = st.selectbox("Temporada", temps, index=len(temps) - 1, key="ea_temporada")

    df = df_all[(df_all["Liga"] == liga) & (df_all["Temporada"] == temporada)].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
    for col in ["HS", "AS", "HST", "AST", "FTHG", "FTAG", "HY", "AY", "HF", "AF", "HC", "AC"]:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    df = df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)

    MERCADOS = {
        "Remates totales": {"h": "HS", "a": "AS", "tipo": "num", "lineas": [20.5, 21.5, 22.5, 23.5, 24.5, 25.5, 26.5, 27.5, 28.5, 29.5], "label_total": "Remates totales"},
        "Remates a puerta": {"h": "HST", "a": "AST", "tipo": "num", "lineas": [6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5], "label_total": "Remates a puerta"},
        "Goles": {"h": "FTHG", "a": "FTAG", "tipo": "num", "lineas": [1.5, 2.5, 3.5, 4.5], "label_total": "Goles"},
        "Tarjetas amarillas": {"h": "HY", "a": "AY", "tipo": "num", "lineas": [2.5, 3.5, 4.5, 5.5, 6.5], "label_total": "Tarjetas amarillas"},
        "Faltas": {"h": "HF", "a": "AF", "tipo": "num", "lineas": [20.5, 22.5, 24.5, 26.5, 28.5, 30.5], "label_total": "Faltas"},
        "Corners": {"h": "HC", "a": "AC", "tipo": "num", "lineas": [7.5, 8.5, 9.5, 10.5, 11.5, 12.5], "label_total": "Corners"},
        "Ambos marcan": {"h": "FTHG", "a": "FTAG", "tipo": "btts", "lineas": [], "label_total": "Ambos marcan"},
    }

    mercado = st.selectbox("Mercado", list(MERCADOS.keys()), key="ea_mercado")
    cfg_m = MERCADOS[mercado]
    col_h, col_a = cfg_m["h"], cfg_m["a"]
    df = df.dropna(subset=[col_h, col_a]).copy()
    if df.empty:
        st.info(f"No hay datos para {mercado} en esa liga y temporada.")
        return
    if cfg_m["tipo"] == "btts":
        df["m_total"] = ((df[col_h] > 0) & (df[col_a] > 0)).astype(int)
        df["m_home"] = (df[col_h] > 0).astype(int)
        df["m_away"] = (df[col_a] > 0).astype(int)
    else:
        df["m_home"] = df[col_h]
        df["m_away"] = df[col_a]
        df["m_total"] = df[col_h] + df[col_a]
    df = df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)

    st.markdown(f'<div class="fv-titulo">Promedio de {cfg_m["label_total"].lower()} de la liga</div>', unsafe_allow_html=True)
    total_partidos_liga = len(df)
    if cfg_m["tipo"] == "btts":
        tasa = df["m_total"].mean() * 100 if total_partidos_liga else 0.0
        c1m, c2m, c3m = st.columns(3)
        c1m.metric("Ambos marcan (Sí) %", f"{tasa:.2f}%")
        c2m.metric("Ambos marcan (No) %", f"{100 - tasa:.2f}%")
        c3m.metric("Partidos analizados", f"{total_partidos_liga}")
    else:
        prom_liga = df["m_total"].mean() if total_partidos_liga else 0.0
        prom_h = df["m_home"].mean() if total_partidos_liga else 0.0
        prom_a = df["m_away"].mean() if total_partidos_liga else 0.0
        c1m, c2m, c3m, c4m = st.columns(4)
        c1m.metric(f"Prom. {cfg_m['label_total'].lower()} / partido", f"{prom_liga:.2f}")
        c2m.metric("Prom. local (hace)", f"{prom_h:.2f}")
        c3m.metric("Prom. visitante (hace)", f"{prom_a:.2f}")
        c4m.metric("Partidos analizados", f"{total_partidos_liga}")

    st.markdown("---")
    st.markdown('<div class="fv-titulo">Estadística por equipo</div>', unsafe_allow_html=True)
    equipos = sorted(pd.unique(df[["HomeTeam", "AwayTeam"]].values.ravel("K")).tolist())
    equipo = st.selectbox("Equipo", equipos, key="ea_equipo")

    loc = df[df["HomeTeam"] == equipo].copy()
    vis = df[df["AwayTeam"] == equipo].copy()

    es_btts = cfg_m["tipo"] == "btts"
    lbl_hecho = "BTTS Sí" if es_btts else "Hechos"
    lbl_rec = "BTTS No" if es_btts else "Recibidos"

    def _bloque(partidos: pd.DataFrame, col_hechos: str, col_recibidos: str, etiqueta: str) -> dict:
        n = len(partidos)
        if es_btts:
            hechos = partidos["m_total"].sum() if n else 0  # BTTS sí
            recibidos = (n - hechos) if n else 0            # BTTS no
            prom_total = (hechos / n * 100) if n else 0.0
            return {
                "Condición": etiqueta,
                "Partidos": n,
                lbl_hecho: int(hechos),
                "Prom. BTTS Sí %": round(prom_total, 2),
                lbl_rec: int(recibidos),
                "Prom. BTTS No %": round(100 - prom_total, 2) if n else 0.0,
            }
        hechos = partidos[col_hechos].sum() if n else 0
        recibidos = partidos[col_recibidos].sum() if n else 0
        return {
            "Condición": etiqueta,
            "Partidos": n,
            lbl_hecho: int(hechos),
            "Prom. hechos": round(hechos / n, 2) if n else 0.0,
            lbl_rec: int(recibidos),
            "Prom. recibidos": round(recibidos / n, 2) if n else 0.0,
            "Prom. total partido": round((hechos + recibidos) / n, 2) if n else 0.0,
        }

    b_loc = _bloque(loc, "m_home", "m_away", "Local")
    b_vis = _bloque(vis, "m_away", "m_home", "Visitante")
    tot_n = len(loc) + len(vis)
    if es_btts:
        tot_si = int(loc["m_total"].sum() + vis["m_total"].sum()) if tot_n else 0
        tot_no = tot_n - tot_si
        b_tot = {
            "Condición": "Total", "Partidos": tot_n, lbl_hecho: tot_si,
            "Prom. BTTS Sí %": round(tot_si / tot_n * 100, 2) if tot_n else 0.0,
            lbl_rec: tot_no, "Prom. BTTS No %": round(tot_no / tot_n * 100, 2) if tot_n else 0.0,
        }
    else:
        tot_hechos = int(loc["m_home"].sum() + vis["m_away"].sum()) if tot_n else 0
        tot_rec = int(loc["m_away"].sum() + vis["m_home"].sum()) if tot_n else 0
        b_tot = {
            "Condición": "Total", "Partidos": tot_n, lbl_hecho: tot_hechos,
            "Prom. hechos": round(tot_hechos / tot_n, 2) if tot_n else 0.0,
            lbl_rec: tot_rec, "Prom. recibidos": round(tot_rec / tot_n, 2) if tot_n else 0.0,
            "Prom. total partido": round((tot_hechos + tot_rec) / tot_n, 2) if tot_n else 0.0,
        }
    st.dataframe(pd.DataFrame([b_loc, b_vis, b_tot]), use_container_width=True, hide_index=True)

    st.markdown(f'<div class="fv-titulo">Detalle por partido del equipo ({cfg_m["label_total"].lower()})</div>', unsafe_allow_html=True)

    def _fila_detalle(partidos: pd.DataFrame, col_hechos: str, col_recibidos: str, etiqueta: str, n_cols: int) -> dict:
        p = partidos.sort_values("Date").reset_index(drop=True)
        n = len(p)
        fila = {"Condición": etiqueta}
        for i in range(1, n_cols + 1):
            if i <= n:
                val = p.loc[i - 1, "m_total"]
                fila[f"P{i}"] = "Sí" if (es_btts and int(val) == 1) else ("No" if es_btts else int(val))
            else:
                fila[f"P{i}"] = ""
        if es_btts:
            si = int(p["m_total"].sum()) if n else 0
            no = n - si
            fila[lbl_hecho] = si
            fila["Prom. BTTS Sí %"] = round(si / n * 100, 2) if n else 0.0
            fila[lbl_rec] = no
            fila["Prom. BTTS No %"] = round(no / n * 100, 2) if n else 0.0
        else:
            hechos = p[col_hechos].sum() if n else 0
            recibidos = p[col_recibidos].sum() if n else 0
            fila[lbl_hecho] = int(hechos)
            fila["Prom. hechos"] = round(hechos / n, 2) if n else 0.0
            fila[lbl_rec] = int(recibidos)
            fila["Prom. recibidos"] = round(recibidos / n, 2) if n else 0.0
            fila["Prom. total partido"] = round((hechos + recibidos) / n, 2) if n else 0.0
        return fila

    n_cols_det = max(len(loc), len(vis), 1)
    d_loc = _fila_detalle(loc, "m_home", "m_away", "Local", n_cols_det)
    d_vis = _fila_detalle(vis, "m_away", "m_home", "Visitante", n_cols_det)
    d_tot = {"Condición": "Total"}
    for i in range(1, n_cols_det + 1):
        d_tot[f"P{i}"] = ""
    if es_btts:
        tot_si = int(loc["m_total"].sum() + vis["m_total"].sum()) if tot_n else 0
        tot_no = tot_n - tot_si
        d_tot[lbl_hecho] = tot_si
        d_tot["Prom. BTTS Sí %"] = round(tot_si / tot_n * 100, 2) if tot_n else 0.0
        d_tot[lbl_rec] = tot_no
        d_tot["Prom. BTTS No %"] = round(tot_no / tot_n * 100, 2) if tot_n else 0.0
    else:
        tot_hechos = int(loc["m_home"].sum() + vis["m_away"].sum()) if tot_n else 0
        tot_rec = int(loc["m_away"].sum() + vis["m_home"].sum()) if tot_n else 0
        d_tot[lbl_hecho] = tot_hechos
        d_tot["Prom. hechos"] = round(tot_hechos / tot_n, 2) if tot_n else 0.0
        d_tot[lbl_rec] = tot_rec
        d_tot["Prom. recibidos"] = round(tot_rec / tot_n, 2) if tot_n else 0.0
        d_tot["Prom. total partido"] = round((tot_hechos + tot_rec) / tot_n, 2) if tot_n else 0.0
    st.dataframe(pd.DataFrame([d_loc, d_vis, d_tot]), use_container_width=True, hide_index=True)

    st.markdown(f'<div class="fv-titulo">Ranking por mercado: {mercado}</div>', unsafe_allow_html=True)
    rank_rows = []
    for eq in equipos:
        ldf = df[df["HomeTeam"] == eq]
        vdf = df[df["AwayTeam"] == eq]
        n = len(ldf) + len(vdf)
        if n == 0:
            continue
        if es_btts:
            hacen = int(ldf["m_total"].sum() + vdf["m_total"].sum())
            reciben = n - hacen
            rank_rows.append({
                "Equipo": eq, "Partidos": n,
                "Hacen (BTTS Sí)": hacen, "Prom. hacen %": round(hacen / n * 100, 2),
                "Reciben (BTTS No)": reciben, "Prom. reciben %": round(reciben / n * 100, 2),
            })
        else:
            hacen = int(ldf["m_home"].sum() + vdf["m_away"].sum())
            reciben = int(ldf["m_away"].sum() + vdf["m_home"].sum())
            rank_rows.append({
                "Equipo": eq, "Partidos": n,
                "Hacen": hacen, "Prom. hacen": round(hacen / n, 2),
                "Reciben": reciben, "Prom. reciben": round(reciben / n, 2),
            })
    rdf = pd.DataFrame(rank_rows)
    if not rdf.empty:
        col_r1, col_r2 = st.columns(2)
        if es_btts:
            top_h = rdf.sort_values(["Prom. hacen %", "Hacen"], ascending=[False, False]).reset_index(drop=True)
            top_r = rdf.sort_values(["Prom. reciben %", "Reciben"], ascending=[False, False]).reset_index(drop=True)
            top_h.insert(0, "#", range(1, len(top_h) + 1))
            top_r.insert(0, "#", range(1, len(top_r) + 1))
            with col_r1:
                st.markdown("**Más hacen (BTTS Sí)**")
                st.dataframe(top_h[["#", "Equipo", "Partidos", "Hacen (BTTS Sí)", "Prom. hacen %"]], use_container_width=True, hide_index=True)
            with col_r2:
                st.markdown("**Más reciben (BTTS No)**")
                st.dataframe(top_r[["#", "Equipo", "Partidos", "Reciben (BTTS No)", "Prom. reciben %"]], use_container_width=True, hide_index=True)
        else:
            top_h = rdf.sort_values(["Prom. hacen", "Hacen"], ascending=[False, False]).reset_index(drop=True)
            top_r = rdf.sort_values(["Prom. reciben", "Reciben"], ascending=[False, False]).reset_index(drop=True)
            top_h.insert(0, "#", range(1, len(top_h) + 1))
            top_r.insert(0, "#", range(1, len(top_r) + 1))
            with col_r1:
                st.markdown("**Más hacen**")
                st.dataframe(top_h[["#", "Equipo", "Partidos", "Hacen", "Prom. hacen"]], use_container_width=True, hide_index=True)
            with col_r2:
                st.markdown("**Más reciben**")
                st.dataframe(top_r[["#", "Equipo", "Partidos", "Reciben", "Prom. reciben"]], use_container_width=True, hide_index=True)

    st.markdown(f'<div class="fv-titulo">Probabilidad liga Over/Under: {cfg_m["label_total"].lower()}</div>', unsafe_allow_html=True)
    if es_btts:
        st.info("El mercado Ambos marcan es Sí/No; usa el ranking y promedios de arriba.")
    else:
        lineas = cfg_m["lineas"]
        total_partidos = len(df)
        probs = []
        for ln in lineas:
            over = int((df["m_total"] > ln).sum())
            under = total_partidos - over
            probs.append({
                "Línea": ln,
                "Más de (Over)": over,
                "Over %": round(over / total_partidos * 100, 2) if total_partidos else 0.0,
                "Menos de (Under)": under,
                "Under %": round(under / total_partidos * 100, 2) if total_partidos else 0.0,
            })
        st.dataframe(pd.DataFrame(probs), use_container_width=True, hide_index=True)
        st.caption(
            f"Calculado sobre {total_partidos} partidos de {datos.etiqueta_liga(liga)} · {temporada} · Mercado: {mercado}."
        )


# ======================================================================================
# Monte Carlo
# ======================================================================================


def pagina_monte_carlo() -> None:
    """Simulación Monte Carlo conjunta con un modelo propio por mercado."""
    st.title("Monte Carlo")

    if datos.resumen(datos.DB_PATH).empty:
        st.warning("No hay datos. Ve a la pestaña **Datos** e importa un CSV.")
        return

    df_all = datos.leer_partidos(datos.DB_PATH)
    ligas = sorted(df_all["Liga"].dropna().astype(str).unique().tolist())
    if not ligas:
        st.warning("No hay ligas disponibles.")
        return

    c1, c2, c3 = st.columns([2, 2, 2])
    liga_def = liga_activa() if liga_activa() in ligas else ligas[0]
    with c1:
        liga = st.selectbox(
            "Liga", ligas, index=ligas.index(liga_def),
            format_func=datos.etiqueta_liga, key="mc_liga",
        )
    temps = sorted(
        df_all.loc[df_all["Liga"] == liga, "Temporada"]
        .dropna().astype(str).unique().tolist()
    )
    with c2:
        temporada = st.selectbox(
            "Temporada", temps, index=len(temps) - 1 if temps else 0, key="mc_temp"
        )
    with c3:
        mercado = st.selectbox(
            "Mercado", list(mc_mod.MERCADOS.keys()), key="mc_mercado"
        )

    df = df_all[
        (df_all["Liga"] == liga) & (df_all["Temporada"] == temporada)
    ].copy()
    if df.empty:
        st.info("No hay datos para esa liga/temporada.")
        return
    df["Date"] = pd.to_datetime(df.get("Date"), errors="coerce")

    equipos = sorted(
        pd.unique(df[["HomeTeam", "AwayTeam"]].values.ravel("K")).tolist()
    )
    if not equipos:
        st.info("No hay equipos para esa liga/temporada.")
        return

    e1, e2, e3, e4 = st.columns([2, 2, 1, 1.5])
    with e1:
        local = st.selectbox("Equipo local", equipos, key="mc_local")
    away_opts = [e for e in equipos if e != local] or equipos
    with e2:
        visitante = st.selectbox("Equipo visitante", away_opts, key="mc_visitante")
    with e3:
        n_sim = int(
            st.number_input(
                "Simulaciones",
                min_value=1000,
                max_value=100000,
                value=mc_mod.N_SIM_DEFECTO,
                step=1000,
                key="mc_n",
                help="El modelo usa 20.000 simulaciones por defecto (semilla fija).",
            )
        )
    arbitros = sorted(
        df.loc[df["Referee"].notna(), "Referee"].astype(str).unique().tolist()
    ) if "Referee" in df.columns else []
    with e4:
        arbitro_sel = st.selectbox(
            "Árbitro (opcional)", ["(sin árbitro)"] + arbitros,
            key="mc_arbitro",
            help="Si lo eliges, se aplica su factor de faltas/amarillas.",
        )
    arbitro = None if arbitro_sel == "(sin árbitro)" else arbitro_sel
    if local == visitante:
        st.warning("Elige dos equipos distintos.")
        return

    # La firma identifica la simulación. No incluye el mercado: cambiar de
    # mercado reutiliza la misma simulación conjunta (y así conserva la
    # correlación entre mercados).
    fecha_max = df["Date"].max()
    firma = (
        f"{liga}|{temporada}|{local}|{visitante}|{n_sim}|{arbitro}|"
        f"{len(df)}|{fecha_max}"
    )

    if st.button("Simular partido", type="primary", key="mc_run"):
        with st.spinner("Simulando todos los mercados..."):
            try:
                cfg = mc_mod.ConfigMC(
                    n_sim=n_sim, semilla=mc_mod.SEMILLA_DEFECTO
                )
                resultado = mc_mod.simular_partido(
                    df, local, visitante, config=cfg, arbitro=arbitro
                )
                st.session_state["mc_resultado"] = {
                    "firma": firma,
                    "resultado": resultado,
                }
            except Exception as exc:  # pragma: no cover - mensaje para el usuario
                st.session_state.pop("mc_resultado", None)
                st.error(f"No se pudo simular el partido: {exc}")
                return

    guardado = st.session_state.get("mc_resultado")
    if not guardado or guardado.get("firma") != firma:
        st.info("Configura los filtros y pulsa **Simular partido**.")
        return

    resultado = guardado["resultado"]
    simulaciones = resultado.get("simulaciones") or {}
    btts = resultado.get("btts") or {}
    sim_mercado = simulaciones.get(mercado)
    if mercado == "Ambos marcan":
        sim_mercado = simulaciones.get("Goles")

    st.markdown(
        '<div class="fv-titulo">Resultado de simulación</div>',
        unsafe_allow_html=True,
    )
    r1, r2, r3, r4 = st.columns(4)
    if sim_mercado:
        r1.metric(f"Prom. {local}", f"{float(np.mean(sim_mercado['local'])):.2f}")
        r2.metric(f"Prom. {visitante}", f"{float(np.mean(sim_mercado['visita'])):.2f}")
        r3.metric("Prom. total", f"{float(np.mean(sim_mercado['total'])):.2f}")
        if mercado == "Ambos marcan":
            r4.metric("Ambos marcan Sí", f"{btts.get('si', 0.0) * 100:.2f}%")
        else:
            r4.metric("Mediana total", f"{int(np.median(sim_mercado['total']))}")
    else:
        r1.metric(f"Prom. {local}", "—")
        r2.metric(f"Prom. {visitante}", "—")
        r3.metric("Prom. total", "—")
        r4.metric("Ambos marcan Sí", f"{btts.get('si', 0.0) * 100:.2f}%")

    tasas = resultado.get("tasas")
    if isinstance(tasas, pd.DataFrame) and not tasas.empty:
        st.markdown(
            '<div class="fv-titulo">Tasas esperadas por mercado (antes del sorteo Gamma)</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            tasas.round(3), use_container_width=True, hide_index=True
        )

    def _ev(p_pct: float, cuota: float | None) -> float:
        """EV % de una probabilidad (en %) con la cuota de casa indicada."""
        if cuota is None or not np.isfinite(cuota) or cuota <= 0:
            return float("nan")
        return (float(cuota) * float(p_pct) / 100.0 - 1.0) * 100.0

    def _ev_txt(ev: float) -> str:
        if not np.isfinite(ev):
            return "—"
        return f"{ev:+.1f} %" + (" ✅" if ev > 0 else "")

    if mercado == "Ambos marcan":
        st.markdown(
            '<div class="fv-titulo">Cuota de tu casa por selección (manual)</div>',
            unsafe_allow_html=True,
        )
        c_si, c_no = st.columns(2)
        q_si = c_si.number_input(
            "Cuota casa Ambos marcan Sí", min_value=0.0, max_value=1000.0,
            value=None, step=0.01, format="%.2f", key=f"mc_btts_si_{firma}",
        )
        q_no = c_no.number_input(
            "Cuota casa Ambos marcan No", min_value=0.0, max_value=1000.0,
            value=None, step=0.01, format="%.2f", key=f"mc_btts_no_{firma}",
        )
        filas_btts = []
        for nombre, clave, q in (
            ("Ambos marcan Sí", "si", q_si),
            ("Ambos marcan No", "no", q_no),
        ):
            p_pct = float(btts.get(clave, 0.0)) * 100.0
            justa = 1.0 / (p_pct / 100.0) if p_pct > 0 else float("inf")
            ev = _ev(p_pct, q)
            filas_btts.append({
                "Resultado": nombre,
                "Probabilidad %": round(p_pct, 2),
                "Cuota justa": _fmt_cuota(justa),
                "Cuota casa": _fmt_cuota(q) if q else "—",
                "EV %": _ev_txt(ev),
                "Veredicto": (
                    "VALOR" if np.isfinite(ev) and ev > 0 else
                    ("sin valor" if np.isfinite(ev) else "—")
                ),
            })
        st.dataframe(
            pd.DataFrame(filas_btts), use_container_width=True, hide_index=True
        )
    else:
        datos_mercado = (resultado.get("mercados") or {}).get(mercado)
        if not datos_mercado:
            st.warning("Ese mercado no tiene datos suficientes para esta liga/temporada.")
            return
        lineas = datos_mercado.get("lineas") or {}
        st.markdown(
            '<div class="fv-titulo">Probabilidades Over/Under (simuladas)</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Estas líneas son del **total del partido**. Las de cada equipo están "
            "más abajo, en «Mercado por equipo». Escribe la cuota de tu casa "
            "**en cada línea** (Over y Under por separado). El EV se calcula con "
            "la cuota justa de esa misma línea."
        )
        encabezado = st.columns([0.8, 1.0, 1.0, 1.2, 1.3, 1.0, 1.0, 1.2, 1.3])
        for col, texto in zip(
            encabezado,
            ["Línea", "Over %", "Over justa", "Cuota Over", "EV Over",
             "Under %", "Under justa", "Cuota Under", "EV Under"],
        ):
            col.markdown(f"**{texto}**")

        for ln in mc_mod.MERCADOS[mercado]["lineas"]:
            probs = lineas.get(float(ln))
            if probs is None:
                continue
            over = float(probs["over"]) * 100.0
            under = float(probs["under"]) * 100.0
            j_over = float(probs["cuota_over"])
            j_under = float(probs["cuota_under"])

            fila = st.columns([0.8, 1.0, 1.0, 1.2, 1.3, 1.0, 1.0, 1.2, 1.3])
            fila[0].markdown(f"**{ln:g}**")
            fila[1].markdown(f"{over:.2f} %")
            fila[2].markdown(_fmt_cuota(j_over))
            q_over = fila[3].number_input(
                f"Cuota Over {ln:g}", min_value=0.0, max_value=1000.0,
                value=None, step=0.01, format="%.2f",
                key=f"mc_qo_{firma}_{ln}", label_visibility="collapsed",
            )
            fila[4].markdown(_ev_txt(_ev(over, q_over)))
            fila[5].markdown(f"{under:.2f} %")
            fila[6].markdown(_fmt_cuota(j_under))
            q_under = fila[7].number_input(
                f"Cuota Under {ln:g}", min_value=0.0, max_value=1000.0,
                value=None, step=0.01, format="%.2f",
                key=f"mc_qu_{firma}_{ln}", label_visibility="collapsed",
            )
            fila[8].markdown(_ev_txt(_ev(under, q_under)))

        st.caption(
            "Cuota justa = 1/p · EV % = (cuota casa × p − 1) × 100. "
            "✅ = la cuota de tu casa paga más de lo que vale la probabilidad simulada."
        )

        total_sim = np.asarray(sim_mercado["total"], dtype=int) if sim_mercado else np.array([])
        if total_sim.size:
            dist = pd.Series(total_sim).value_counts().sort_index()
            dist_df = pd.DataFrame({
                "Total": dist.index.astype(int),
                "Frecuencia": dist.values,
            })
            dist_df["Prob %"] = (
                dist_df["Frecuencia"] / max(int(resultado.get("n_sim", 1)), 1) * 100
            ).round(2)
            st.markdown(
                '<div class="fv-titulo">Distribución del total simulado</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                dist_df.head(30), use_container_width=True, hide_index=True
            )

    def _equipos_simulados(nombre: str) -> dict[str, dict[float, dict]]:
        """Recalcula local/visitante desde la simulación guardada.

        Así funciona también con simulaciones creadas antes de añadir el
        desglose por equipo, sin obligar a repetir el sorteo.
        """
        sim = simulaciones.get(nombre)
        lineas = mc_mod.LINEAS_EQUIPO.get(nombre)
        if not sim or not lineas:
            return {}
        return {
            "local": {
                float(ln): mc_mod.prob_linea(sim["local"], float(ln))
                for ln in lineas
            },
            "visita": {
                float(ln): mc_mod.prob_linea(sim["visita"], float(ln))
                for ln in lineas
            },
        }

    mercados_equipo = {
        nombre: _equipos_simulados(nombre)
        for nombre in mc_mod.LINEAS_EQUIPO
        if nombre in simulaciones
    }
    mercados_equipo = {
        nombre: equipos for nombre, equipos in mercados_equipo.items() if equipos
    }
    if mercados_equipo:
        st.markdown(
            '<div class="fv-titulo">Mercado por equipo · Over/Under</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Probabilidad de que **cada equipo** supere la línea en el mercado elegido. "
            "Para corners elige **Corners**; para goles, **Goles**. "
            "Escribe la cuota de tu casa en cada lado; el EV compara esa cuota con "
            "la cuota justa simulada."
        )
        opciones_equipo = list(mercados_equipo)
        indice_equipo = (
            opciones_equipo.index("Corners") if "Corners" in opciones_equipo else 0
        )
        equipo_mercado = st.selectbox(
            "Mercado por equipo",
            opciones_equipo,
            index=indice_equipo,
            key=f"mc_mercado_equipo_{firma}",
            help=(
                "Corners usa las líneas 2.5–9.5. Si eliges Goles, las líneas "
                "son goles del equipo, no corners."
            ),
        )
        equipos_equipo = mercados_equipo[equipo_mercado]
        lineas_equipo = mc_mod.LINEAS_EQUIPO.get(
            equipo_mercado,
            tuple(sorted(next(iter(equipos_equipo.values())).keys())),
        )
        clave_mercado = str(equipo_mercado).replace(" ", "_")

        for etiqueta, clave in (
            (f"{local} (local)", "local"),
            (f"{visitante} (visitante)", "visita"),
        ):
            probs_equipo = equipos_equipo.get(clave) or {}
            if not probs_equipo:
                continue
            st.markdown(f"**{etiqueta}** · {equipo_mercado}")
            encabezado_eq = st.columns([0.8, 1.0, 1.0, 1.2, 1.3, 1.0, 1.0, 1.2, 1.3])
            for col, texto in zip(
                encabezado_eq,
                ["Línea", "Over %", "Over justa", "Cuota Over", "EV Over",
                 "Under %", "Under justa", "Cuota Under", "EV Under"],
            ):
                col.markdown(f"**{texto}**")

            for ln in lineas_equipo:
                probs = probs_equipo.get(float(ln))
                if probs is None:
                    continue
                over = float(probs["over"]) * 100.0
                under = float(probs["under"]) * 100.0
                j_over = float(probs["cuota_over"])
                j_under = float(probs["cuota_under"])

                fila = st.columns([0.8, 1.0, 1.0, 1.2, 1.3, 1.0, 1.0, 1.2, 1.3])
                fila[0].markdown(f"**{ln:g}**")
                fila[1].markdown(f"{over:.2f} %")
                fila[2].markdown(_fmt_cuota(j_over))
                q_over = fila[3].number_input(
                    f"Cuota {etiqueta} {equipo_mercado} Over {ln:g}",
                    min_value=0.0,
                    max_value=1000.0,
                    value=None,
                    step=0.01,
                    format="%.2f",
                    key=f"mc_eq_{clave_mercado}_{clave}_{firma}_{ln}_over",
                    label_visibility="collapsed",
                )
                fila[4].markdown(_ev_txt(_ev(over, q_over)))
                fila[5].markdown(f"{under:.2f} %")
                fila[6].markdown(_fmt_cuota(j_under))
                q_under = fila[7].number_input(
                    f"Cuota {etiqueta} {equipo_mercado} Under {ln:g}",
                    min_value=0.0,
                    max_value=1000.0,
                    value=None,
                    step=0.01,
                    format="%.2f",
                    key=f"mc_eq_{clave_mercado}_{clave}_{firma}_{ln}_under",
                    label_visibility="collapsed",
                )
                fila[8].markdown(_ev_txt(_ev(under, q_under)))

        st.caption(
            "Cuota justa = 1/p · EV % = (cuota casa × p − 1) × 100. "
            "✅ = hay valor con la cuota introducida."
        )

    tabla = mc_mod.resultado_a_dataframe(resultado)
    st.download_button(
        "Descargar CSV de la simulación",
        data=tabla.to_csv(index=False).encode("utf-8-sig"),
        file_name=(
            f"montecarlo_{str(local).replace(' ', '_')}_"
            f"{str(visitante).replace(' ', '_')}.csv"
        ),
        mime="text/csv",
    )

    with st.expander("Modelo por mercado (detalle)"):
        st.write(
            f"**rho Dixon-Coles:** {float(resultado.get('rho', 0.0)):.4f} · "
            f"**semilla:** {int(resultado.get('semilla', mc_mod.SEMILLA_DEFECTO))} · "
            f"**iteraciones:** {int(resultado.get('n_sim', n_sim)):,}"
        )
        st.write(
            "El factor de árbitro se aplica a faltas y amarillas; los ratios de "
            "remates a puerta se estiman con shrinkage sobre los remates totales. "
            "La dispersión de cada binomial negativa se estima por momentos."
        )

    st.caption(
        f"Monte Carlo conjunto ({int(resultado.get('n_sim', n_sim)):,} iteraciones, "
        f"semilla fija {int(resultado.get('semilla', mc_mod.SEMILLA_DEFECTO))}) · "
        f"{datos.etiqueta_liga(liga)} · {temporada}. "
        "Cada mercado tiene su modelo: Dixon-Coles para goles, binomial negativa "
        "para conteos y binomial para remates a puerta. El factor latente de ritmo "
        "mantiene la correlación entre mercados."
    )


# ======================================================================================
# Ranking ligas
# ======================================================================================


def pagina_ranking_ligas() -> None:
    """Ranking de ligas por probabilidad de mercados en la temporada actual."""
    st.title("Ranking ligas")

    if datos.resumen(datos.DB_PATH).empty:
        st.warning("No hay datos. Ve a la pestaña **Datos** e importa un CSV.")
        return

    df_all = datos.leer_partidos(datos.DB_PATH)
    if df_all.empty:
        st.warning("No hay partidos en la BD.")
        return

    # Última temporada disponible en cada liga (temporada actual de la BD).
    ultima_temp = (
        df_all.dropna(subset=["Liga", "Temporada"])
        .groupby("Liga", sort=False)["Temporada"]
        .max()
        .astype(str)
        .to_dict()
    )
    ligas = sorted(ultima_temp)
    if not ligas:
        st.warning("No hay ligas con temporada asignada.")
        return

    c1, c2, c3 = st.columns([2, 2, 1.4])
    with c1:
        mercados = [
            "Over 1.5 goles totales", "Over 2.5 goles totales", "Over 3.5 goles totales",
            "Under 1.5 goles totales", "Under 2.5 goles totales", "Under 3.5 goles totales",
            "Under 4.5 goles totales",
        ]
        mercado = st.selectbox("Mercado", mercados, key="rl_mercado")
    with c2:
        minimo = int(st.number_input("Mínimo de partidos por liga", min_value=1, max_value=500, value=10, step=1, key="rl_min"))
    with c3:
        cuota_casa_rl = st.number_input(
            "Cuota casa (opcional)", min_value=1.01, max_value=1000.0,
            value=None, format="%.2f", key="rl_cuota_casa",
            help="Se aplica a todos los equipos para comparar con su cuota justa.",
        )

    def _cmp_cuotas(pct: float) -> dict:
        """Cuota justa y EV de una probabilidad ya en %, comparada con la casa."""
        p = float(pct) / 100.0
        justa = 1.0 / p if p > 0 else float("inf")
        ev = (float(cuota_casa_rl) * p - 1.0) * 100.0 if cuota_casa_rl else float("nan")
        return {
            "Cuota justa": _fmt_cuota(justa),
            "Cuota casa": _fmt_cuota(cuota_casa_rl) if cuota_casa_rl else "—",
            "EV %": "—" if not np.isfinite(ev) else f"{ev:+.1f} %",
        }

    # Interpretamos el filtro: "Over X goles totales" / "Under X goles totales".
    lado, linea = mercado.split()[0], float(mercado.split()[1])
    columnas = ["FTHG", "FTAG"]
    filas = []
    for liga in ligas:
        temp = ultima_temp[liga]
        d = df_all[(df_all["Liga"] == liga) & (df_all["Temporada"] == temp)].copy()
        if d.empty:
            continue
        for col in columnas:
            d[col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=columnas)
        if len(d) < minimo:
            continue
        total = d["FTHG"] + d["FTAG"]
        if lado.lower() == "over":
            cumplen = int((total > linea).sum())
        else:
            cumplen = int((total < linea).sum())
        filas.append({
            "Liga": datos.etiqueta_liga(str(liga)),
            "Temporada": temp,
            "Partidos": len(d),
            "Se cumple": cumplen,
            "Probabilidad %": round(cumplen / len(d) * 100, 2),
        })

    st.markdown('<div class="fv-titulo">Ranking de ligas — temporada actual</div>', unsafe_allow_html=True)
    st.caption(
        f"Mercado: **{mercado}** · Mínimo de partidos: {minimo} · "
        + (f"Cuota casa de referencia: **{cuota_casa_rl:.2f}**." if cuota_casa_rl else "Escribe una cuota casa para ver EV.")
    )
    if not filas:
        st.info("No hay ligas con suficientes partidos en su última temporada para ese filtro.")
        return

    rk = pd.DataFrame(filas).sort_values(["Probabilidad %", "Se cumple"], ascending=[False, False]).reset_index(drop=True)
    rk.insert(0, "#", range(1, len(rk) + 1))
    st.dataframe(rk, use_container_width=True, hide_index=True)

    if len(rk) >= 2:
        c1, c2 = st.columns(2)
        c1.metric("Mejor liga", f"{rk.iloc[0]['Liga']}", f"{rk.iloc[0]['Probabilidad %']:.2f}%")
        c2.metric("Peor liga", f"{rk.iloc[-1]['Liga']}", f"{rk.iloc[-1]['Probabilidad %']:.2f}%")

    # Comparativa rápida de los dos mercados que pidió el usuario.
    st.markdown('<div class="fv-titulo">Comparativa Over 1.5 / Under 4.5</div>', unsafe_allow_html=True)
    cmp_rows = []
    for liga in ligas:
        temp = ultima_temp[liga]
        d = df_all[(df_all["Liga"] == liga) & (df_all["Temporada"] == temp)].copy()
        d["FTHG"] = pd.to_numeric(d.get("FTHG"), errors="coerce")
        d["FTAG"] = pd.to_numeric(d.get("FTAG"), errors="coerce")
        d = d.dropna(subset=["FTHG", "FTAG"])
        if len(d) < minimo:
            continue
        total = d["FTHG"] + d["FTAG"]
        cmp_rows.append({
            "Liga": datos.etiqueta_liga(str(liga)),
            "Partidos": len(d),
            "Over 1.5 %": round((total > 1.5).mean() * 100, 2),
            "Under 4.5 %": round((total < 4.5).mean() * 100, 2),
        })
    if cmp_rows:
        cmp = pd.DataFrame(cmp_rows).sort_values("Over 1.5 %", ascending=False).reset_index(drop=True)
        st.dataframe(cmp, use_container_width=True, hide_index=True)

    # Un mejor equipo por liga para cada mercado principal.
    def _ranking_equipos_por_mercado(tipo: str, linea_obj: float) -> None:
        filas_eq: list[dict] = []
        for liga in ligas:
            temp = ultima_temp[liga]
            d = df_all[(df_all["Liga"] == liga) & (df_all["Temporada"] == temp)].copy()
            d["FTHG"] = pd.to_numeric(d.get("FTHG"), errors="coerce")
            d["FTAG"] = pd.to_numeric(d.get("FTAG"), errors="coerce")
            d = d.dropna(subset=["FTHG", "FTAG"])
            if d.empty:
                continue
            d["total_goles"] = d["FTHG"] + d["FTAG"]
            if tipo == "over":
                d["cumple"] = (d["total_goles"] > linea_obj).astype(int)
            else:
                d["cumple"] = (d["total_goles"] < linea_obj).astype(int)
            equipos: dict[str, dict] = {}
            for _, r in d.iterrows():
                for eq in (str(r["HomeTeam"]), str(r["AwayTeam"])):
                    acc = equipos.setdefault(eq, {"n": 0, "ok": 0})
                    acc["n"] += 1
                    acc["ok"] += int(r["cumple"])
            candidatos = [
                (eq, acc["n"], acc["ok"], acc["ok"] / acc["n"] * 100)
                for eq, acc in equipos.items() if acc["n"] >= minimo
            ]
            if not candidatos:
                candidatos = [
                    (eq, acc["n"], acc["ok"], acc["ok"] / acc["n"] * 100)
                    for eq, acc in equipos.items()
                ]
            if not candidatos:
                continue
            eq, n, ok, pct = max(candidatos, key=lambda x: (x[3], x[2]))
            filas_eq.append({
                "Liga": datos.etiqueta_liga(str(liga)),
                "Equipo": eq,
                "Partidos": n,
                "Se cumple": ok,
                "Probabilidad %": round(pct, 2),
                **_cmp_cuotas(pct),
            })
        if not filas_eq:
            st.info(f"No hay equipos con datos para el ranking de {tipo} {linea_obj:g}.")
            return
        tab = pd.DataFrame(filas_eq).sort_values(["Probabilidad %", "Se cumple"], ascending=[False, False]).reset_index(drop=True)
        tab.insert(0, "#", range(1, len(tab) + 1))
        st.dataframe(tab, use_container_width=True, hide_index=True)

        # Detalle: todos los equipos de cada liga con su probabilidad, para
        # poder comprobar de dónde sale el mejor.
        detalle: list[dict] = []
        for liga in ligas:
            temp = ultima_temp[liga]
            d = df_all[(df_all["Liga"] == liga) & (df_all["Temporada"] == temp)].copy()
            d["FTHG"] = pd.to_numeric(d.get("FTHG"), errors="coerce")
            d["FTAG"] = pd.to_numeric(d.get("FTAG"), errors="coerce")
            d = d.dropna(subset=["FTHG", "FTAG"])
            if d.empty:
                continue
            d["total_goles"] = d["FTHG"] + d["FTAG"]
            d["cumple"] = (
                (d["total_goles"] > linea_obj) if tipo == "over"
                else (d["total_goles"] < linea_obj)
            ).astype(int)
            equipos: dict[str, dict] = {}
            for _, r in d.iterrows():
                for eq in (str(r["HomeTeam"]), str(r["AwayTeam"])):
                    acc = equipos.setdefault(eq, {"n": 0, "ok": 0})
                    acc["n"] += 1
                    acc["ok"] += int(r["cumple"])
            for eq, acc in sorted(equipos.items()):
                pct_eq = acc["ok"] / acc["n"] * 100 if acc["n"] else 0.0
                detalle.append({
                    "Liga": datos.etiqueta_liga(str(liga)),
                    "Equipo": eq,
                    "Partidos": acc["n"],
                    "Se cumple": acc["ok"],
                    "Probabilidad %": round(pct_eq, 2),
                    **_cmp_cuotas(pct_eq),
                })
        if detalle:
            det = pd.DataFrame(detalle).sort_values(
                ["Liga", "Probabilidad %", "Se cumple"], ascending=[True, False, False]
            ).reset_index(drop=True)
            with st.expander(f"Ver todos los equipos — {tipo} {linea_obj:g}"):
                st.dataframe(det, use_container_width=True, hide_index=True)

    st.markdown('<div class="fv-titulo">Ranking: mejor equipo de cada liga — Over 1.5 goles</div>', unsafe_allow_html=True)
    _ranking_equipos_por_mercado("over", 1.5)
    st.markdown('<div class="fv-titulo">Ranking: mejor equipo de cada liga — Under 4.5 goles</div>', unsafe_allow_html=True)
    _ranking_equipos_por_mercado("under", 4.5)


# ======================================================================================
# Main
# ======================================================================================


def main() -> None:
    inyectar_css()
    inicializar_estado()

    with st.sidebar:
        st.markdown("## ⚽ futbol-value")
        st.caption("Cuotas justas · valor · Kelly")
        pagina = st.radio(
            "Navegación",
            ["📊 Datos", "🎯 Predicción", "📋 Resultados", "🔬 Estadística Avanzada", "🎲 Monte Carlo", "🏆 Ranking ligas", "📈 Backtest", "⚙️ Ajustes"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        a = Ajustes()
        st.markdown(
            f'<div class="fv-titulo">Estado</div><div style="font-size:.8rem;line-height:1.7">'
            f"liga: <b>{datos.etiqueta_liga(liga_activa()) if liga_activa() else '—'}</b><br>"
            f"ξ: <b>{a.xi:.4f}</b><br>umbral EV: <b>{a.umbral_ev * 100:.0f} %</b><br>"
            f"Kelly: <b>{a.fraccion_kelly * 100:.0f} %</b><br>"
            f"O/U: <b>{', '.join(str(v) for v in a.lineas_ou)}</b><br>"
            f"temporadas: <b>{', '.join(a.temporadas) or 'todas'}</b></div>",
            unsafe_allow_html=True,
        )

    if pagina.startswith("📊"):
        pagina_datos()
    elif pagina.startswith("🎯"):
        pagina_prediccion()
    elif pagina.startswith("📋"):
        pagina_resultados()
    elif pagina.startswith("🔬"):
        pagina_estadistica_avanzada()
    elif pagina.startswith("🎲"):
        pagina_monte_carlo()
    elif pagina.startswith("🏆"):
        pagina_ranking_ligas()
    elif pagina.startswith("📈"):
        pagina_backtest()
    else:
        pagina_ajustes()


if __name__ == "__main__":  # pragma: no cover
    main()
