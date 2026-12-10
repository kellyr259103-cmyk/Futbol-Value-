"""Tests de la CLI (main.py): el backtest usa la vida media de Ajustes."""

from __future__ import annotations

import numpy as np
import pytest

import main
from app import data


@pytest.fixture()
def ajustes_json(tmp_path, monkeypatch):
    """Apunta el JSON de Ajustes a una carpeta temporal de este test."""
    ruta = tmp_path / "ajustes.json"
    monkeypatch.setattr(data, "AJUSTES_PATH", ruta)
    return ruta


def _args(*extra) -> "main.argparse.Namespace":
    return main.construir_parser().parse_args(["backtest", "--liga", "E0", *extra])


def test_xi_backtest_por_defecto(ajustes_json):
    """Sin db/ajustes.json → 180 días (el mismo defecto que la interfaz)."""
    assert not ajustes_json.exists()
    assert main.xi_backtest(_args()) == pytest.approx(np.log(2.0) / 180.0)


def test_xi_backtest_lee_ajustes(ajustes_json):
    """Respeta la vida media guardada desde la pantalla Ajustes."""
    data.guardar_ajustes(385.0)
    assert main.xi_backtest(_args()) == pytest.approx(np.log(2.0) / 385.0)
    # el fichero es legible y con la clave esperada
    assert data.cargar_vida_media() == pytest.approx(385.0)


def test_xi_backtest_flags(ajustes_json):
    data.guardar_ajustes(385.0)
    # --vida-media manda sobre el archivo
    assert main.xi_backtest(_args("--vida-media", "90")) == pytest.approx(np.log(2.0) / 90.0)
    # --xi (legacy) manda sobre todo
    assert main.xi_backtest(_args("--xi", "0.0018")) == pytest.approx(0.0018)
    # vida 0 = sin decaimiento (ξ = 0)
    assert main.xi_backtest(_args("--vida-media", "0")) == 0.0


def test_cargar_vida_media_invalido(ajustes_json, monkeypatch):
    """JSON ausente, corrupto o con valores inválidos → None (no revienta)."""
    assert data.cargar_vida_media() is None
    ajustes_json.write_text("no es json", encoding="utf-8")
    assert data.cargar_vida_media() is None
    ajustes_json.write_text('{"vida_media_dias": -5}', encoding="utf-8")
    assert data.cargar_vida_media() is None
    ajustes_json.write_text('{"vida_media_dias": "abc"}', encoding="utf-8")
    assert data.cargar_vida_media() is None


def test_help_de_la_cli_no_revienta(capsys):
    """``--help`` debe imprimirse en consola Windows (cp1252: nada de ξ ni % sin escapar)."""
    with pytest.raises(SystemExit) as exc:
        main.construir_parser().parse_args(["backtest", "--help"])
    assert exc.value.code == 0
    salida = capsys.readouterr().out
    assert "--vida-media" in salida and "--xi" in salida
    salida.encode("cp1252")  # si falla, la consola Windows se rompe al pedir ayuda
