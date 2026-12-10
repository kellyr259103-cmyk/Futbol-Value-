"""Multi-liga: BOM en CSV, códigos Div, importación masiva y selección en la UI."""

from __future__ import annotations

from pathlib import Path

import main
from app import data, league_stats


def _csv(df, ruta: Path, *, bom: bool = True) -> Path:
    df.to_csv(ruta, index=False, encoding="utf-8-sig" if bom else "utf-8")
    return ruta


def test_canon_key_ignora_bom():
    assert data._canon_key("\ufeffDiv") == "DIV"
    assert data._canon_key("B365>2.5") == "B365OVER25"


def test_codigo_liga_desde_nombre():
    assert data.codigo_liga_desde_nombre("B1 (3)") == "B1"
    assert data.codigo_liga_desde_nombre("SP2 (5)") == "SP2"
    assert data.codigo_liga_desde_nombre("premier league 2021 2022") == "E0"
    assert data.codigo_liga_desde_nombre("otro fichero") is None
    assert data.etiqueta_liga("E0").startswith("E0 · ")
    assert data.etiqueta_liga("ZZ") == "ZZ"


def test_cargar_csv_con_bom_detecta_div(df_sintetico, tmp_path):
    ruta = _csv(df_sintetico.head(20), tmp_path / "SP1 (2).csv")
    limpio = data.cargar_dataset(ruta)
    assert set(limpio["Liga"].unique()) == {"E0"}  # viene en la columna Div
    assert limpio["HomeTeam"].notna().all()


def test_cargar_csv_sin_div_usa_nombre_de_fichero(df_sintetico, tmp_path):
    crudo = df_sintetico.head(20).drop(columns=["Div"])
    assert set(data.cargar_dataset(_csv(crudo, tmp_path / "B1 (3).csv"))["Liga"]) == {"B1"}
    assert set(
        data.cargar_dataset(_csv(crudo, tmp_path / "premier league 2021 2022.csv"))["Liga"]
    ) == {"E0"}


def test_importar_carpeta_multi_liga(df_sintetico, db_tmp, tmp_path, monkeypatch):
    SEL = tmp_path / "base"
    SEL.mkdir()
    e0 = df_sintetico.head(40).copy()
    sp1 = df_sintetico.head(30).copy()
    sp1["Div"] = "SP1"
    sp1["HomeTeam"] = "IT-" + sp1["HomeTeam"].astype(str)
    sp1["AwayTeam"] = "IT-" + sp1["AwayTeam"].astype(str)
    _csv(e0, SEL / "E0.csv")
    _csv(sp1, SEL / "SP1.csv")

    llamadas: list[int] = []
    original = league_stats.recalcular_medias

    def espia(*args, **kwargs):
        llamadas.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(league_stats, "recalcular_medias", espia)

    res = data.importar_carpeta(SEL, db_tmp, xi=0.0038)
    assert res.ficheros == 2
    assert res.nuevos == 70
    assert res.duplicados == 0
    assert res.ligas == ("E0", "SP1")
    assert len(llamadas) == 1  # una sola recalculación de medias para toda la carpeta

    resumen = data.resumen(db_tmp)
    assert set(resumen["Liga"]) == {"E0", "SP1"}
    medias = league_stats.leer_medias_guardadas(db_tmp)
    assert set(medias["liga"]) == {"E0", "SP1"}

    # reimportar no duplica nada
    otra = data.importar_carpeta(SEL, db_tmp, xi=0.0038)
    assert otra.nuevos == 0
    assert otra.duplicados == 70
    assert otra.total == 70


def test_importar_carpeta_ignora_ficheros_ajenos_y_no_existe(tmp_path, db_tmp):
    (tmp_path / "notas.txt").write_text("no es un partido", encoding="utf-8")
    res = data.importar_carpeta(tmp_path, db_tmp)
    assert res.ficheros == 0 and res.leidos == 0
    try:
        data.importar_carpeta(tmp_path / "no-existe", db_tmp)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("debe avisar si la carpeta no existe")


def test_cli_importar_carpeta(df_sintetico, db_tmp, tmp_path, capsys):
    SEL = tmp_path / "base"
    SEL.mkdir()
    _csv(df_sintetico.head(20), SEL / "E0.csv")
    codigo = main.main(
        [
            "importar-carpeta", str(SEL), "--db", str(db_tmp),
            "--vida-media", "180", "--n-min-temporada", "50",
        ]
    )
    assert codigo == 0
    assert "ligas" in capsys.readouterr().out
    assert data.resumen(db_tmp)["Partidos"].sum() == 20
