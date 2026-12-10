# ⚽ futbol-value

Analiza estadísticas de fútbol, **predice mercados**, calcula **cuotas justas** y las
compara con las de la casa para **detectar valor**.

- **Modelos**: Dixon‑Coles (goles, con **ventaja local**, corrección de marcadores
  bajos y decaimiento temporal) y Binomial Negativa / Poisson (corners, faltas,
  tarjetas, **remates y tiros a puerta**, con **ataque/defensa por equipo** y
  factor de árbitro).
- **Mercados**: 1X2, doble oportunidad, X, Over/Under por líneas (totales y por
  equipo, incluidas **líneas de cuarto** con push), BTTS, hándicap asiático (enteras,
  medias y de cuarto con push), totales de corners, faltas y tarjetas, y
  **remates y tiros a puerta** — total, **local** y **visitante** (los totales
  por equipo generan sus líneas solos, cerca de lo esperado).
- **Valor**: cuota justa (con devolución), margen de la casa (proporcional o Shin),
  EV, Kelly (**clásico o robusto** −1 DE) y umbral de valor configurable.
- **Contexto** *(opcional, activo por defecto)*: factor rivalidad (derbis por
  histórico cara a cara) e importancia (título/descenso) sobre tarjetas, faltas y
  corners — con pesos configurables; los goles no se tocan.
- **Medias de liga** (`app/league_stats.py`): medias separadas de local y
  visitante por **(liga, temporada, mercado)** — goles, corners, faltas, tarjetas
  amarillas y rojas, tiros y tiros a puerta — ponderadas con el mismo ξ que los
  modelos. Si una temporada tiene **menos de 50 partidos** su media se mezcla con
  la de la anterior `(n·actual + 50·anterior)/(n + 50)`. Se guardan en SQLite
  (tabla `medias_liga`, **recalculada al importar**) y **sin fugas de datos**:
  con `fecha_corte` sólo se usan partidos anteriores (backtest incluido). De ahí
  salen todas las λ: `λ = media_liga · ataque · defensa · factor`.
- **Blend** *(opcional, desactivado por defecto)*: mezcla modelo + mercado sin
  margen en 1X2, O/U 2.5 y Hándicap sólo para la probabilidad de valor; las
  recomendaciones siguen siendo 100 % modelo.
- **Backtest**: walk‑forward sin fugas de datos futuros, Brier, log‑loss, calibración,
  comparación contra Pinnacle/Avg y ROI con stake plano.
- **Monte Carlo por mercado** (`app/montecarlo.py`): simulación conjunta con
  **20.000 iteraciones** y semilla fija. Cada mercado tiene su modelo —
  Dixon‑Coles para goles, binomial negativa para remates/corners/faltas/
  amarillas y binomial sobre remates totales para remates a puerta. Pesos
  exponenciales de **vida media 60 días**, *shrinkage* `k=5`, incertidumbre
  Gamma por mercado y factor latente de ritmo para que los mercados no sean
  independientes.
- **Seguimiento de resultados**: guarda el **top 3** de cada partido y, al importar
  el marcador, calcula win rate, ROI (cuota justa y cuota real) y qué mercados
  ganan y pierden más en la **última jornada**, de todas las ligas.
- **Multi-liga**: 19 ligas de football-data (6-7 temporadas cada una), con
  modelos, medias, auditoría y backtest **independientes por liga**; se elige en
  el desplegable **«Ligas»** de la pantalla Predicción. La importación por carpeta
  (`D:\BASE DATA` por defecto) lee
  todos los CSV de una vez y deduplica.
- **Interfaz**: Streamlit con tema oscuro monospace.

---

## 1. Instalación

Requisitos: **Python 3.11+**.

```bash
cd futbol-value
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Importar los datos de football-data (multi-liga)

Los CSV descargados de [football-data.co.uk](https://www.football-data.co.uk/)
ya están en `D:\BASE DATA`: **115 ficheros, 19 ligas, 6-7 temporadas por liga**
(nombre `E0.csv` = temporada actual; `E0 (1).csv`, `E0 (2).csv`… = temporadas
anteriores). Cada CSV lleva la columna `Div` con el código de liga, así que no
hay que renombrar nada; también se reconoce el BOM UTF-8 de esos ficheros y,
si falta `Div`, se deduce del nombre (`B1 (3)` → `B1`,
`premier league 2021 2022` → `E0`).

**Importar todo de una vez** (recomendado):

```bash
python main.py importar-carpeta                     # D:\BASE DATA por defecto
python main.py importar-carpeta "D:\BASE DATA"      # igual, explícito
python main.py resumen                              # partidos por liga/temporada
```

O en la interfaz: pestaña **Datos** → campo *Carpeta con los CSV descargados*
(por defecto `D:\BASE DATA`) → **«⬇️ Importar todas las ligas de la carpeta»**.
También puedes subir un fichero suelto con *Subir Excel/CSV* o importar desde
`data/` con su botón.

Un fichero suelto:

```bash
python main.py importar data/tu_fichero.xlsx
```

La base SQLite (`db/futbol.db`) se genera sola. **Reimportar nunca duplica
partidos**: la clave única es `fecha + local + visitante`. La importación por
carpeta recalcula `medias_liga` **una sola vez** al final (rápido incluso con
36.000 partidos). Si algún fichero está roto se informa y los demás se importan.

**Ligas disponibles** (código `Div`): `B1` Bélgica, `D1`/`D2` Alemania,
`E0`/`E1`/`E2`/`E3` Inglaterra, `F1`/`F2` Francia, `G1` Grecia, `I1`/`I2` Italia,
`N1` Países Bajos, `P1` Portugal, `SC0`/`SC1` Escocia, `SP1`/`SP2` España,
`T1` Turquía.

> Tras importar datos nuevos, **cierra y vuelve a abrir Streamlit**: los modelos
> están en `st.cache_resource` y la app debe recargar la BD.

## 3. Ejecutar la aplicación

```bash
streamlit run app/ui.py
# o, equivalentemente
python main.py app
```

Se abre en <http://localhost:8501>. Pantallas:

| Pantalla | Qué hace |
|---|---|
| **📊 Datos** | Importar **todas las ligas de `D:\BASE DATA`** con un botón (o subir un fichero), nº de partidos y rango de fechas por liga, y **medias de liga guardadas** (`medias_liga`: media local/visita por mercado y temporada). |
| **🎯 Predicción** | Controles en este orden: **Ligas · Temporadas · Local · Visitante**, y debajo el árbitro. La liga elegida se aplica también al backtest y a las medias. **Pronóstico por mercado** (Ganador, Empate, **Resultado exacto**, Goles, Corners y Faltas — total, local y visitante —, Tarjetas, Remates y Tiros a puerta — total, local y visitante — y Hándicap) con sólo **probabilidad y cuota justa**; el marcador más probable y los **goles esperados (xG) de local y visitante** se muestran arriba y como dos filas al final del pronóstico (sin cuota justa, no entran en el ranking). La tarjeta de la mejor opción y el ranking muestran el **nombre del equipo** («AH -0.5 Man City», «Faltas Over 11.5 Fulham»), para que sepas a quién apostar. Hay un **Top N de mejores opciones** ordenado de mejor a peor por probabilidad. En el ranking escribes la **cuota de tu casa** ✏️ para ver EV y veredicto en verde. Un desplegable **«Auditoría de λ»** muestra por mercado la **media de liga usada** (local/visita), las **fuerzas** de cada equipo, el factor (árbitro/contexto) y el **λ final**. |
| **📋 Resultados** | Seguimiento de la **última jornada ya jugada** (todas las ligas): guarda el top 3 de cada partido al pulsar «Predecir» (o al calcular la jornada), lo califica al importar el CSV y muestra win rate, ROI con cuota justa / cuota real, cuota justa media, balance por mercado y detalle partido a partido. Botón **«🔄 Calcular jornada pasada»**. |
| **📈 Backtest** | Ejecuta el walk‑forward **sólo de la liga activa**, muestra métricas, gráfico de calibración y curva de ROI; guarda los CSV. |
| **🎲 Monte Carlo** | Simula el partido completo con todos los mercados (20.000 iteraciones, semilla fija). Muestra tasas esperadas, probabilidades Over/Under por línea, **desglose por equipo (local y visitante) de corners, goles, remates, tiros a puerta, faltas y tarjetas**, BTTS coherente con los goles, **cuota justa** y campos manuales de **cuota de casa por cada línea** para calcular EV. Incluye descarga CSV. |
| **⚙️ Ajustes** | Vida media del decaimiento (180 días por defecto), **suavizado de fuerzas (k = 5)**, **partidos mínimos por temporada (50)**, umbral EV, fracción Kelly y tipo (clásico/robusto), líneas O/U, líneas de corners/faltas/tarjetas, remates y tiros a puerta, **blend con el mercado**, **pesos del factor de contexto** y temporadas. |

**Cuotas manuales**: en la pantalla Predicción **no se usan las cuotas del Excel**.
La cuota justa la calcula el modelo con tus datos y tú escribes en los campos ✏️ la
cuota de tu casa (0 = sin cuota); EV y veredicto se recalculan al instante. El
**backtest** sí sigue usando las cuotas históricas del Excel para medir el ROI.

## 4. Backtest desde la línea de comandos

```bash
python main.py backtest --liga E0 --umbral 0.03 --historial 60
python main.py backtest --liga SP1 --liga I1     # repetible: varias ligas
```

Elige el código `Div` de la liga que quieras analizar (lista en el apartado 2).
Sin `--liga` se usan todas las presentes en la BD.

El decaimiento usa la **vida media configurada en Ajustes** (`db/ajustes.json`;
180 días por defecto), igual que la interfaz. `--vida-media 385` o
`--xi 0.0018` la sobreescriben sólo para esa corrida.

Escribe `resultados/predicciones.csv`, `metricas.csv`, `calibracion.csv` y `roi.csv`.

### 4.1. Backtest del Monte Carlo por mercado

```bash
python main.py backtest-mc --liga E0 --temporada 2024/25 --n-sim 2000
# o directamente:
python -m app.mc_backtest --liga E0 --temporada 2024/25 --n-sim 2000
```

El script entrena **sólo con partidos anteriores a cada jornada** y simula los
partidos de esa jornada. Por defecto usa 2.000 iteraciones para que un
campeonato completo termine rápido; con `--n-sim 20000` replica la simulación
de la app. Guarda en `resultados/`:

- `mc_detalle.csv`: una fila por partido/mercado/línea/selección.
- `mc_resumen.csv`: Brier, log-loss, probabilidad media y frecuencia real.
- `mc_calibracion.csv`: curva de calibración por tramos.

En 1X2 y en Goles Over/Under 2.5 añade la comparación contra las cuotas de
cierre de Pinnacle/Bet365/Avg cuando existen en el dataset.

## 5. Partidos próximos (football-data.org)

En la pantalla **🎯 Predicción**, la sección *«Próximos partidos
(football-data.org)»* descarga los partidos con hora (`SCHEDULED`/`TIMED`) de los
próximos **7 o 14 días** y te deja predecirlos con un botón **«Predecir»**:

1. Consigue una API key gratis en
   [football-data.org/client/register](https://www.football-data.org/client/register).
2. Pégala en **⚙️ Ajustes → «API key de football-data.org» → «Guardar API key»**
   (se guarda en `db/ajustes.json`; si existe la variable de entorno
   `FOOTBALL_DATA_API_KEY`, esa tiene prioridad).
3. Vuelve a **🎯 Predicción** y pulsa **«🔄 Actualizar partidos próximos»**.
   Si los partidos guardados tienen más de 12 h, la app también los refresca al
   abrirla.

Detalles:

- **Guardado**: tabla `proximos` en `db/futbol.db` (`INSERT OR REPLACE` por id:
  re-descargar no duplica partidos).
- **Mapeo de nombres**: la API los escribe distinto que los CSV
  (`Manchester City FC` → `Man City`). `app/fixtures.py` resuelve en 3 pasos:
  alias de `db/mapeos_equipos.json` (**ya viene precargado** con los casos
  duros de Premier, LaLiga y Serie A), comparación **por palabras**
  descartando títulos y prefijos (`Chelsea FC` = `Chelsea`, `SS Lazio` =
  `Lazio`, `Bologna FC 1909` = `Bologna`, `man` es prefijo de `manchester`,
  pero `valladolid` ≠ `vallecano`) y, si encajan dos equipos o ninguno,
  **no se adivina**: el partido queda «sin historial» y la UI ofrece un botón
  **«Vincular»** con el mejor candidato — un clic y guarda el alias, sin
  tocar ficheros. El botón «Predecir» sigue desactivado mientras un equipo
  no tenga historial: el modelo nunca corre con un nombre que no conoce
  (evita fuerzas 1.0 silenciosas). Las filas ya guardadas se vuelven a
  traducir al abrir la pantalla (no hace falta volver a descargar).
- **Ligas de esta primera fase**: `E0` (Premier), `E1`, `SP1` (LaLiga), `SP2`,
  `I1`, `D1`/`D2`, `F1`/`F2`, `P1`, `N1` y `SC0`. El plan gratuito no incluye
  todas: si la API contesta `403`, la app lo dice en la propia pantalla.
- **Límite**: 10 peticiones/min; por eso sólo se descarga cuando toca (cada
  12 h o a mano) y un fallo no se reintenta solo dentro de la misma sesión.
- Errores traducidos al castellano: `401` (API key no válida), `403` (plan o
  liga no incluida), `429` (límite de peticiones) y falta de conexión.

## 6. Cuotas de casas (The Odds API)

La pantalla **🎯 Predicción**, justo debajo de *Próximos partidos*, incluye la
sección **«💰 Cuotas de casas (The Odds API)»**. Consulta
`https://api.the-odds-api.com/v4` y muestra la **mejor cuota por mercado** entre
todas las casas disponibles:

| Mercado API | Qué se muestra |
|---|---|
| `h2h` | Mejor 1 / X / 2 |
| `spreads` | Hándicap con mejor cuota local y visitante (línea unificada a perspectiva local) |
| `totals` | Línea de goles Over/Under con mejor cuota Over y Under |
| `alternate_totals_corners`, `btts`, `double_chance` | Botón por partido «🧾 Córners / tarjetas / BTTS»; tarjetas se pide pero queda vacío si ninguna casa lo ofrece |

1. Pega la clave en **⚙️ Ajustes → «API key de The Odds API» → «Guardar API key
   The Odds»** (se guarda en `db/ajustes.json` como `api_key_theodds`; la variable
   de entorno `THE_ODDS_API_KEY` tiene prioridad). **No está escrita en el código**.
2. En Predicción elige las ligas (por defecto la activa) y pulsa **«🔄 Actualizar
   cuotas (N créditos)»**.
3. Selecciona un partido para ver el desglose por casa, los mercados extra y, si
   los equipos tienen historial, **«🎯 Predecir este partido»** (rellena
   Local/Visitante igual que el botón de football-data).

Detalles:

- **Ligas**: se consulta `/v4/sports` y se cruzan las 19 ligas de la BD con las
  sport keys activas del API. Hoy entran **17**; `F2` (Ligue 2) y `SC1` (Scottish
  Championship) **no las ofrece el API y se descartan solas**.
- **Parámetros**: `regions=eu,uk`, `markets=h2h,spreads,totals` y
  `oddsFormat=decimal` — el endpoint del enunciado funciona tal cual.
- **Créditos**: el coste es `mercados × regiones` = **6 por liga** (los mercados
  extra del botón son 4 con `regions=uk`). Las respuestas se guardan en
  `db/odds_cache.json` durante **15 min**: abrir o repintar la pantalla gasta
  **0 créditos**; sólo el botón «Actualizar» consulta al API. La cabecera
  `x-requests-remaining` se muestra en pantalla (plan free: 500/mes).
- **Errores traducidos**: clave inválida o plan (401/403), límite de peticiones
  (429), mercado no disponible (422) y falta de conexión. Si una liga falla, se
  avisa y se siguen mostrando las demás.

## 7. Seguimiento de resultados (jornada pasada)

La pestaña **📋 Resultados** guarda en la tabla `predicciones` de `db/futbol.db`
el **top 3** de cada partido y lo califica cuando llega el resultado:

1. Al pulsar **«Predecir»** en un partido próximo se guardan sus 3 mejores
   selecciones (mercado, selección con nombre de equipo, probabilidad y cuota
   justa del modelo).
2. Para jornadas ya jugadas sin predicción guardada, el botón **«🔄 Calcular
   jornada pasada»** genera el top 3 con modelos entrenados **sólo con partidos
   anteriores a esa jornada** (mismo criterio walk-forward que el backtest).
   Fechas con menos de 7 días de diferencia se agrupan en la misma jornada.
3. Al importar los CSV se marcan **ganador / perdedor / push** y se calcula el
   beneficio con la **cuota justa** (`(1−p_push)/p`), con la **cuota real** de
   football-data (Pinnacle/Avg/B365, cuando existe) y con la **cuota que hayas
   escrito** en el ranking, si la hay.

El informe muestra, para la última jornada y ligas seleccionadas: nº de
predicciones, win rate, ROI justo, ROI con cuota real, cuota justa media, los
mercados con mejor y peor ROI (mínimo 10 predicciones para los destacados) y el
detalle de cada partido. El stake es plano: 1 unidad por predicción.

## 8. Tests

```bash
pytest
```

Cubre: normalización de la matriz de marcadores, suma 1 en 1X2, coherencia de
BTTS y Over/Under, hándicap con push, cuota justa `1/p`, quita‑margen (proporcional
y Shin), Kelly, ROI y **ausencia de fugas de datos futuros** en el backtest
(incluida una prueba que altera los partidos futuros y verifica que las
predicciones pasadas no cambian), además de una prueba de humo de la interfaz
(`streamlit.testing.v1.AppTest`).

`tests/test_fixtures.py` cubre los partidos próximos **sin tocar la red**:
mapeo de nombres (alias, automático y sin historial), parseo de la API,
tabla `proximos` (dedupe y cortes por fecha), antigüedad de 12 h, precedencia
de la API key (entorno > Ajustes) y la traducción de los errores HTTP.

`tests/test_odds_api.py` cubre The Odds API **sin tocar la red**: precedencia de
la clave (entorno > Ajustes), coste `mercados × regiones`, ligas descartadas
cuando el API no las ofrece (`F2`/`SC1`), mejor cuota por casa, unificación del
hándicap, caché con 0 créditos al repintar, mercados extra y traducción del 401.

`tests/test_league_stats.py` añade, para las medias de liga: valores iguales a
la media ponderada a mano por mercado, **corte `fecha_corte` sin fugas** (BD y
DataFrame), mezcla exacta con la temporada anterior (`n < 50`), tabla
`medias_liga` con las columnas correctas recalculada al importar, fuerzas = 1 ⇒
λ = media de liga, **Σλ ≈ media total**, coherencia de Dixon‑Coles con su media,
init del backtest sin fugas y la tabla de auditoría de λ.

## 9. Estructura

```
futbol-value/
├── data/                 # aquí colocas el Excel/CSV de football-data
├── db/futbol.db          # SQLite generado (19 ligas; todas las temporadas)
├── db/mapeos_equipos.json# alias de nombres API → histórico (partidos próximos)
├── db/ajustes.json       # claves API y ajustes (THE_ODDS_API_KEY manda)
├── db/odds_cache.json    # cuotas de The Odds API (TTL 15 min, 0 créditos al repintar)
├── db/futbol_pre_multiliga.db.bak  # copia anterior a la carga multi-liga
├── resultados/           # CSV del backtest
├── app/
│   ├── data.py           # carga, limpieza e ingesta (deduplica por fecha+equipos)
│   ├── fixtures.py       # partidos próximos (API) · mapeo de equipos · tabla `proximos`
│   ├── odds_api.py       # The Odds API · 17 ligas · mejores cuotas · caché/créditos
│   ├── league_stats.py   # medias de liga por mercado · mezcla de temporadas · fuerzas
│   ├── ratings.py        # fuerzas ataque/defensa con decaimiento exp(−ξ·días)
│   ├── models.py         # Dixon-Coles + Poisson/Binomial Negativa (+ n_efectivo)
│   ├── contexto.py       # rivalidad cara a cara e importancia de tabla (#3)
│   ├── markets.py        # probabilidades por mercado (fórmulas documentadas)
│   ├── value.py          # cuota justa, margen (Shin), EV, Kelly clásico/robusto
│   ├── backtest.py       # walk-forward, métricas y ROI
│   ├── montecarlo.py     # Monte Carlo conjunto: un modelo por mercado
│   ├── mc_backtest.py    # walk-forward Brier/log-loss/calibración del Monte Carlo
│   ├── seguimiento.py    # tabla `predicciones` · top 3 · calibración · informe
│   └── ui.py             # interfaz Streamlit (tema oscuro monospace)
├── .streamlit/config.toml# tema: #0d1117 / #c9d1d9 / #3fb950 / #f85149
├── tests/                # pytest
├── main.py               # CLI: importar · importar-carpeta · resumen · backtest · backtest-mc · app
└── requirements.txt
```

## 10. Fórmulas principales

| Concepto | Fórmula |
|---|---|
| Dixon‑Coles | `λ_loc = exp(μ + γ + α_loc + β_vis)` con `γ` = ventaja local, `τ(0,0)=τ(1,1)=1−λ_l λ_v ρ`, `τ(0,1)=1+λ_l ρ`, `τ(1,0)=1+λ_v ρ` |
| Decaimiento | `w_j = exp(−ln2/vida · días)`; la UI usa **vida media = 180 días** por defecto (ξ ≈ 0.00385/día) |
| Media de liga | `media = Σ(w_j·v_j)/Σ w_j` (mismo ξ), **separada local/visita** por (liga, temporada, mercado) en `league_stats` |
| Mezcla de temporada | si `n < 50` partidos: `media = (n·actual + 50·anterior)/(n + 50)`; se guarda en la tabla SQLite `medias_liga` (se recalcula al importar) |
| Fuerzas | `ataque_loc = media(anota en casa)/media_liga_loc`, `defensa_loc = media(cede en casa)/media_liga_vis`, … suavizadas con `(n·r̂ + k)/(n + k)`, `k = 5` |
| λ de conteos | `λ_loc = media_liga_loc · ataque_loc · defensa_vis · factor_árb · factor_contexto` (idem visita); contexto sólo en corners/faltas/tarjetas, **sin contexto** en remates y tiros a puerta |
| Coherencia DC | tras ajustar: `λ̄ ponderado / media de liga ≈ 1` (verificado en la auditoría) |
| Binomial Negativa | `μ = media_liga · ataque_propio · debilidad_rival`, `Var = μ + μ²/r`, `r̂ = Σμ² / Σ[(y−μ)²−μ]` |
| Over/Under | `P(over L) = Σ_{x+y>L} P(x,y)`; con `L` entero aparece `push = P(x+y=L)`; **líneas de cuarto** (2.25…) → media de `L±0.25`; los totales **por equipo** de remates/tiros a puerta usan líneas `.5` solas, centradas en λ (`floor(λ)+0.5` ± {0,1,2}) |
| Contexto | `factor = (1 + w_int·(I−1)) · (1 + w_imp·(A−0.5))`; `I` = cara a cara ÷ media de liga, `A` = apuro de tabla (tarjetas > faltas > corners) |
| Blend | `p = w·modelo + (1−w)·mercado_sin_margen` (sólo 1X2, O/U 2.5 y Hándicap; desactivado por defecto) |
| BTTS | `P(sí) = 1 − P(x=0) − P(y=0) + P(0,0)`; en Monte Carlo sale de la **misma simulación de goles**, no de una fórmula aparte |
| Monte Carlo · tasas | `tasa_final = (n·tasa_equipo + k·tasa_liga)/(n+k)`, `k=5`; `λ_loc = media_loc · ataque_loc · defensa_vis · Γ · ritmo` |
| Monte Carlo · Gamma | `Γ ~ Gamma(forma, escala=1/forma)` por mercado e iteración (media 1); `ritmo ~ LogNormal` común para goles/remates/corners |
| Monte Carlo · conteos | Binomial Negativa con media `λ` y `Var = λ + λ²/r`; `r` por momentos (`Var > media`), si no Poisson. Remates a puerta: `Binomial(remates_total, ratio_con_shrinkage)` |
| Hándicap | gana si `d + h > 0`, push si `d + h = 0`; líneas de cuarto → media de `h±0.25` |
| Cuota justa | `1/p`; con push: `(1 − p_push)/p` |
| Margen | `E = Σ 1/oᵢ`; proporcional `pᵢ=(1/oᵢ)/E`; Shin `pᵢ=(1/oᵢ−z)/(1−zE)`, `z=(E−1)/(n−E)` |
| EV / Kelly | `EV = p·o − 1`; `f = k·EV/(o−1)` con `k = 25 %` y tope de stake; **robusto**: `p → p − √(p(1−p)/n_efectivo)` antes del Kelly |

## 11. Notas

- **Sin fugas**: cada jornada del backtest se entrena sólo con partidos anteriores
  (`fecha_corte_train < fecha`), y los modelos se reajustan con arranque en caliente
  para que sea rápido. El **factor de contexto** también se recorta en la fecha
  del partido: sólo usa partidos anteriores a ese día (nunca resultados futuros).
  Las **medias de liga** de inicializar Dixon‑Coles salen de `get_league_avg(…,
  fecha_corte = jornada)`: sólo partidos anteriores a la jornada.
- **Auditoría de λ**: en Predicción, el desplegable *«Auditoría de λ»* permite
  seguir cada cálculo: `λ = media de liga · ataque · defensa · factor` (o
  `exp(μ+γ+α+β)` en goles) con la coherencia `λ̄/media ≈ 1` comprobada.
- Los modelos se cachean con `st.cache_resource` **por liga, temporadas y
  parámetros**: al cambiar de liga en el desplegable «Ligas» se ajusta el modelo de
  esa liga (la primera vez lleva unos segundos; después es instantáneo).
- Cada liga tiene sus propias fuerzas, medias (`medias_liga`) y árbitros: los
  equipos y las medias de una liga nunca se mezclan con los de otra.
- **Árbitros**: de estos CSV de football-data, sólo `E0/E1/E2/E3` (Inglaterra) y
  `SC0/SC1` (Escocia) traen la columna `Referee` (100 % de los partidos). Las
  otras 13 ligas no la publican: en ellas no se muestra el desplegable
  «Árbitro» y el modelo omite ese factor. No es un error de importación.
- Probabilidad sin margen: usa **Avg**, **B365** o **PS** (Pinnacle) con el método
  que elijas en *Ajustes*.
