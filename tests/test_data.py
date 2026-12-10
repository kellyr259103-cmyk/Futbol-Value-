"""Fase 1 — tests de carga, limpieza e ingesta de datos."""

from __future__ import annotations

import pandas as pd
import pytest

from app import data


def test_excel_multihoja_une_ligas_y_temporadas(excel_sintetico):
    df = data.cargar_dataset(excel_sintetico)
    assert set(df["Liga"].unique()) == {"E0", "I1"}
    assert df["Temporada"].notna().all()
    assert df["Temporada"].str.match(r"^\d{4}/\d{2}$").all()
    assert len(df) == 40 + 112
    # fechas parseadas correctamente
    assert (df["Date"] >= pd.Timestamp("2024-01-01")).all()


def test_parseo_fechas_formatos_variados():
    s = pd.Series(["10/08/2024", "10/08/24", "2024-08-11", "12/08/24"])
    out = data.parsear_fechas(s)
    assert out.notna().all()
    assert list(out.dt.day) == [10, 10, 11, 12]
    assert list(out.dt.month) == [8, 8, 8, 8]


def test_calculo_temporada():
    fechas = pd.to_datetime(["2024-08-10", "2025-01-15", "2025-06-01"])
    assert list(data.calcular_temporada(fechas)) == ["2024/25", "2024/25", "2024/25"]


def test_columnas_ausentes_no_rompen(df_sintetico):
    """Un CSV sin cuotas ni estadísticas debe limpiarse igualmente."""
    minimas = df_sintetico[["Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
    limpio = data.limpiar(minimas, liga="E0", hoja="E0")
    assert len(limpio) == len(minimas)
    for col in ("B365H", "HC", "AvgOver25", "PAHH"):
        assert col in limpio.columns
        assert limpio[col].isna().all()


def test_se_eliminan_filas_sin_goles(df_sintetico):
    roto = df_sintetico.copy()
    roto.loc[roto.index[:3], "FTHG"] = None
    limpio = data.limpiar(roto, liga="E0", hoja="E0")
    assert len(limpio) == len(roto) - 3
    assert limpio["FTHG"].notna().all() and limpio["FTAG"].notna().all()


def test_normaliza_nombres_equipos(df_sintetico):
    roto = df_sintetico.copy()
    roto.loc[roto.index[:5], "HomeTeam"] = "  ALPHA   fc "
    limpio = data.limpiar(roto, liga="E0", hoja="E0")
    variantes = limpio["HomeTeam"].str.lower().str.replace(r"\s+", "", regex=True).unique()
    assert "alphafc" in variantes
    assert not any(v.startswith(" ") for v in limpio["HomeTeam"])


def test_importar_sin_duplicados(excel_sintetico, db_tmp):
    r1 = data.importar(excel_sintetico, db_tmp)
    assert r1.leidos == 152
    assert r1.nuevos == 152
    assert r1.duplicados == 0

    r2 = data.importar(excel_sintetico, db_tmp)
    assert r2.nuevos == 0
    assert r2.duplicados == r2.leidos
    assert r2.total == 152

    df = data.leer_partidos(db_tmp)
    assert len(df) == 152
    claves = df[["Date", "HomeTeam", "AwayTeam"]].astype(str)
    assert not claves.duplicated().any()


def test_importar_fichero_parcial_no_duplica(excel_sintetico, db_tmp, tmp_path):
    data.importar(excel_sintetico, db_tmp)
    parcial = pd.read_excel(excel_sintetico, sheet_name="I1")
    ruta_parcial = tmp_path / "parcial.xlsx"
    parcial.to_excel(ruta_parcial, index=False)
    res = data.importar(ruta_parcial, db_tmp)
    assert res.nuevos == 0
    assert data.leer_partidos(db_tmp).shape[0] == 152


def test_resumen_por_liga(excel_sintetico, db_tmp):
    data.importar(excel_sintetico, db_tmp)
    res = data.resumen(db_tmp)
    assert set(res["Liga"]) == {"E0", "I1"}
    assert res["Partidos"].sum() == 152
    assert {"Desde", "Hasta"}.issubset(res.columns)


def test_ftr_derivado_si_falta(df_sintetico):
    roto = df_sintetico.drop(columns=["FTR"]).head(10)
    limpio = data.limpiar(roto, liga="E0", hoja="E0")
    esperado = [
        "H" if a > b else ("A" if a < b else "D")
        for a, b in zip(limpio["FTHG"], limpio["FTAG"])
    ]
    assert list(limpio["FTR"]) == esperado


def test_csv_se_lee(excel_sintetico, tmp_path):
    df = data.cargar_dataset(excel_sintetico)
    ruta_csv = tmp_path / "liga.csv"
    df.head(20).drop(columns=["Liga", "Temporada", "Hoja"]).to_csv(ruta_csv, index=False)
    leido = data.cargar_dataset(ruta_csv)
    assert len(leido) == 20
    assert leido["Liga"].notna().all()
