"""Seguimiento de resultados: guardado, calibración y métricas de la jornada."""

from __future__ import annotations

import pandas as pd
import pytest

from app import data, seguimiento


@pytest.fixture()
def db(tmp_path, df_sintetico):
    """BD temporal con los partidos sintéticos ya importados."""
    ruta_csv = tmp_path / "E0.csv"
    df_sintetico.to_csv(ruta_csv, index=False, encoding="utf-8-sig")
    db_path = tmp_path / "futbol.db"
    data.importar(ruta_csv, db_path, xi=0.0018, n_min_temporada=50)
    return db_path


PARTIDO = {
    "FTHG": 2, "FTAG": 1, "FTR": "H", "AHh": -0.5,
    "HC": 6, "AC": 4, "HF": 10, "AF": 12,
    "HY": 2, "AY": 1, "HR": 0, "AR": 0,
    "HS": 12, "AS": 10, "HST": 6, "AST": 4,
    "PSH": 2.0, "PSD": 3.2, "PSA": 3.8,
}


@pytest.mark.parametrize(
    ("clave", "esperado"),
    [
        ("1x2_1", "ganador"),
        ("1x2_2", "perdedor"),
        ("score_2_1", "ganador"),
        ("score_1_1", "perdedor"),
        ("btts_si", "ganador"),
        ("btts_no", "perdedor"),
        ("ou_2.5_over", "ganador"),
        ("ou_3.0_over", "push"),
        ("ou_2.25_over", "ganador"),
        ("ah_local", "ganador"),
        ("ah_visita", "perdedor"),
        ("corners_9.5_over", "ganador"),
        ("corners_10.5_over", "perdedor"),
        ("corners_6.5_h_over", "perdedor"),
        ("faltas_21.5_under", "perdedor"),
        ("tarjetas_total_3.5_over", "perdedor"),
        ("tiros_21.5_over", "ganador"),
        ("tiros_puerta_9.5_h_under", "ganador"),
    ],
)
def test_estado_seleccion(clave, esperado):
    assert seguimiento.estado_seleccion(clave, PARTIDO) == esperado


def test_guardar_y_calificar_top3(db):
    with data.conectar(db) as conn:
        partido = pd.read_sql_query(
            "SELECT * FROM partidos WHERE FTR='H' LIMIT 1", conn
        ).iloc[0]
    fecha = str(partido["Date"])[:10]
    top = [
        {"Mercado": "1X2", "Selección": "Gana local", "Seleccion_texto": "Gana local",
         "clave": "1x2_1", "Prob. modelo": 0.50, "Cuota justa": 2.0},
        {"Mercado": "1X2", "Selección": "Gana visita", "Seleccion_texto": "Gana visita",
         "clave": "1x2_2", "Prob. modelo": 0.20, "Cuota justa": 5.0},
        {"Mercado": "Resultado exacto", "Selección": "2-1", "Seleccion_texto": "2-1",
         "clave": "score_2_1", "Prob. modelo": 0.11, "Cuota justa": 9.09},
    ]
    assert seguimiento.guardar_top(
        db, fecha, "E0", str(partido["HomeTeam"]), str(partido["AwayTeam"]), top
    ) == 3
    # guardar dos veces no duplica filas
    seguimiento.guardar_top(
        db, fecha, "E0", str(partido["HomeTeam"]), str(partido["AwayTeam"]), top
    )
    assert seguimiento.calificar_pendientes(db) == 3
    assert seguimiento.calificar_pendientes(db) == 0

    df = seguimiento.predicciones_calculadas(db)
    assert len(df) == 3
    assert list(df["puesto"]) == [1, 2, 3]
    estados = dict(zip(df["clave"], df["estado"]))
    esperado_score = (
        "ganador" if (int(partido["FTHG"]), int(partido["FTAG"])) == (2, 1) else "perdedor"
    )
    assert estados == {"1x2_1": "ganador", "1x2_2": "perdedor", "score_2_1": esperado_score}
    # el estado de la primera fila depende del partido elegido (FTR=H)
    assert df.loc[df["clave"] == "1x2_1", "beneficio_justa"].iloc[0] == pytest.approx(1.0)
    assert df.loc[df["clave"] == "1x2_2", "beneficio_justa"].iloc[0] == pytest.approx(-1.0)
    # la cuota real del CSV existe para 1X2, no para el marcador exacto
    assert pd.notna(df.loc[df["clave"] == "1x2_1", "cuota_csv"].iloc[0])
    assert pd.isna(df.loc[df["clave"] == "score_2_1", "cuota_csv"].iloc[0])


def test_metricas_y_balance_por_mercado():
    df = pd.DataFrame(
        {
            "Mercado": ["Ganador", "Ganador", "Faltas local", "Corners"],
            "estado": ["ganador", "perdedor", "ganador", "push"],
            "cuota_justa": [2.0, 2.0, 2.5, 2.0],
            "beneficio_justa": [1.0, -1.0, 1.5, 0.0],
            "beneficio_csv": [0.8, -1.0, float("nan"), 0.0],
            "beneficio_usuario": [float("nan")] * 4,
        }
    )
    m = seguimiento.metricas(df)
    assert m["predicciones"] == 4
    assert m["aciertos"] == 2 and m["derrotas"] == 1 and m["pushes"] == 1
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["roi_justa"] == pytest.approx(1.5 / 4)
    assert m["cuota_justa_media"] == pytest.approx(2.125)

    # la BD guarda la columna en minúsculas: debe funcionar igual
    assert seguimiento.por_mercado(df.rename(columns={"Mercado": "mercado"})).equals(
        seguimiento.por_mercado(df)
    )
    tabla = seguimiento.por_mercado(df)
    assert list(tabla.columns[:3]) == ["Mercado", "N", "Aciertos"]
    # el mercado con mejor ROI va primero; el peor, al final
    assert tabla.iloc[0]["Mercado"] == "Faltas local"
    assert tabla.iloc[-1]["Mercado"] == "Corners"


def test_jornada_pendiente_no_salta_partidos_de_la_misma_fecha(db):
    with data.conectar(db) as conn:
        partidos = pd.read_sql_query("SELECT * FROM partidos", conn)
    fecha, grupo = next(
        (f, g) for f, g in partidos.groupby(partidos["Date"].astype(str).str[:10]) if len(g) > 1
    )
    ya_guardado, pendiente = grupo.iloc[0], grupo.iloc[1]
    seguimiento_top = [
        {"Mercado": "1X2", "Selección": "Gana local", "clave": "1x2_1",
         "Prob. modelo": 0.5, "Cuota justa": 2.0}
    ]
    seguimiento.guardar_top(
        db, fecha, str(ya_guardado["Liga"]),
        str(ya_guardado["HomeTeam"]), str(ya_guardado["AwayTeam"]), seguimiento_top,
    )
    pend = seguimiento.jornada_pendiente(db)
    claves = set(
        zip(pend["Date"].astype(str).str[:10], pend["HomeTeam"], pend["AwayTeam"])
    )
    assert (fecha, str(ya_guardado["HomeTeam"]), str(ya_guardado["AwayTeam"])) not in claves
    assert (fecha, str(pendiente["HomeTeam"]), str(pendiente["AwayTeam"])) in claves


def test_asignar_jornadas_agrupa_fechas_cercanas():
    df = pd.DataFrame(
        {
            "fecha_partido": [
                "2026-11-20", "2026-11-21", "2026-11-23", "2026-12-05",
            ]
        }
    )
    out = seguimiento.asignar_jornadas(df)
    assert list(out["jornada"]) == [
        "2026-11-20 → 2026-11-23",
        "2026-11-20 → 2026-11-23",
        "2026-11-20 → 2026-11-23",
        "2026-12-05",
    ]


def test_generar_jornada_guarda_y_califica(db):
    partidos, guardadas = seguimiento.generar_jornada(db, dias=7)
    assert partidos >= 1
    assert guardadas == partidos * 3
    df = seguimiento.predicciones_calculadas(db)
    assert not df.empty
    assert df["estado"].isin(["ganador", "perdedor", "push"]).all()
    assert set(df["puesto"]) == {1, 2, 3}
    # no se generan predicciones nuevas si no hay jornada nueva
    assert seguimiento.generar_jornada(db, dias=7) == (0, 0)
