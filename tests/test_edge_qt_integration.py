"""
Testes de integração Qt da CL-14: filtro 2D f-k e redução edge DAS na GUI.

Executar com:
    QT_QPA_PLATFORM=offscreen pytest tests/test_edge_qt_integration.py -v
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from alakoro.gui.main_window import AlakoroMainWindow  # noqa: E402
from alakoro.gui.pipeline_editor import PipelineEditor  # noqa: E402
from alakoro.gui.workers.processing_worker import ProcessingWorker  # noqa: E402
from alakoro.io.alakoro_spool import AlakoroPatch  # noqa: E402

N_T, N_C = 256, 32
DT_S = 0.001
DX_M = 1.0

NOS_LEGADOS = {
    "demean": {},
    "detrend": {},
    "taper": {"alpha": 0.05},
    "butterworth_lowpass": {"cutoff_hz": 100.0},
    "butterworth_highpass": {"cutoff_hz": 10.0},
    "butterworth_bandpass": {"low_hz": 10.0, "high_hz": 100.0},
    "median_filter_1d": {"window_size": 5},
    "svd_denoise": {"n_components": 5},
    "sta_lta": {"n_sta": 10, "n_lta": 50},
    "hilbert_envelope": {},
    "psd": {},
    "thermal_gradient": {},
    "geothermal_baseline_correction": {},
    "thermal_anomaly_detection": {},
    "spatial_median_filter": {"window_size": 5},
    "dts_pipeline": {},
}


def _kwargs_reducao() -> dict:
    """Parâmetros válidos de redução edge para o patch de 0,256 s (Nyquist 500 Hz)."""
    return {
        "bands_hz": [[0.0, 20.0], [20.0, 100.0]],
        "decimation_factor": 4,
        "window_s": 0.1,
        "hop_s": 0.05,
        "sta_lta_window_s": [0.01, 0.05],
        "sta_lta_threshold": 3.0,
    }


@pytest.fixture
def patch_sintetico() -> AlakoroPatch:
    """Patch DAS (256, 32) com dt=1 ms, dx=1 m, ruído fraco e pulso coerente."""
    rng = np.random.default_rng(7)
    dados = rng.normal(0.0, 0.05, size=(N_T, N_C))
    t = np.arange(N_T) * DT_S
    pulso = np.exp(-0.5 * ((t - 0.12) / 0.004) ** 2) * np.sin(2.0 * np.pi * 40.0 * t)
    dados += 5.0 * pulso[:, None]
    return AlakoroPatch.from_array(dados, modality="das", dt_s=DT_S, dx_m=DX_M, well_id="POCO-CL14")


@pytest.fixture(autouse=True)
def limpar_cache_worker():
    """Limpa o cache estático do worker antes e depois de cada teste."""
    ProcessingWorker._cache.clear()
    yield
    ProcessingWorker._cache.clear()


def test_available_nodes_inclui_edge_e_preserva_legados(qtbot):
    nos = PipelineEditor.AVAILABLE_NODES

    for acao, kwargs in NOS_LEGADOS.items():
        assert nos[acao] == kwargs

    assert nos["fk_filter"] == {
        "v_min": 100.0,
        "v_max": 1500.0,
        "direction": "both",
        "velocity_taper_ms": 50.0,
    }
    assert nos["das_reduction"] == {
        "decimation_factor": 10,
        "window_s": 2.0,
        "hop_s": 1.0,
        "sta_lta_threshold": 3.0,
    }

    editor = PipelineEditor()
    qtbot.addWidget(editor)
    itens_combo = [editor.node_combo.itemText(i) for i in range(editor.node_combo.count())]
    assert "fk_filter" in itens_combo
    assert "das_reduction" in itens_combo

    editor.node_combo.setCurrentText("fk_filter")
    editor._add_node()
    editor.node_combo.setCurrentText("das_reduction")
    editor._add_node()

    pipeline = editor.get_pipeline()
    assert [etapa["action"] for etapa in pipeline] == ["fk_filter", "das_reduction"]
    assert pipeline[0]["kwargs"]["v_min"] == 100.0
    assert pipeline[1]["kwargs"]["decimation_factor"] == 10


def test_worker_fk_filter_preserva_shape_e_metadados(qtbot, patch_sintetico):
    kwargs = {"v_min": 100.0, "v_max": 1500.0, "direction": "both", "velocity_taper_ms": 50.0}
    worker = ProcessingWorker(patch_sintetico, "fk_filter", kwargs)

    with qtbot.waitSignal(worker.finished, timeout=10000) as bloqueador:
        worker.run()

    resultado = bloqueador.args[0]
    assert isinstance(resultado, AlakoroPatch)
    assert resultado.shape == (N_T, N_C)
    assert resultado.modality == patch_sintetico.modality
    assert resultado.well_id == patch_sintetico.well_id
    assert resultado.attrs.time_step == patch_sintetico.attrs.time_step
    assert resultado.attrs.distance_step == patch_sintetico.attrs.distance_step
    assert np.array_equal(resultado.coords.get_array("time"), patch_sintetico.coords.get_array("time"))
    assert np.array_equal(resultado.coords.get_array("distance"), patch_sintetico.coords.get_array("distance"))
    assert np.all(np.isfinite(resultado.data))
    assert not np.allclose(resultado.data, patch_sintetico.data)


def test_worker_dip_velocity_filter_disponivel(qtbot, patch_sintetico):
    worker = ProcessingWorker(patch_sintetico, "dip_velocity_filter", {"v_min": 50.0})

    with qtbot.waitSignal(worker.finished, timeout=10000) as bloqueador:
        worker.run()

    resultado = bloqueador.args[0]
    assert isinstance(resultado, AlakoroPatch)
    assert resultado.shape == (N_T, N_C)
    assert resultado.modality == "das"


def test_worker_das_reduction_retorna_dict_completo(qtbot, patch_sintetico):
    kwargs = _kwargs_reducao()
    worker = ProcessingWorker(patch_sintetico, "das_reduction", kwargs)

    with qtbot.waitSignal(worker.finished, timeout=10000) as bloqueador:
        worker.run()

    resultado = bloqueador.args[0]
    assert isinstance(resultado, dict)
    for chave in ("energy_cube", "band_centers_hz", "quicklook", "events", "quality_flags", "metadata"):
        assert chave in resultado

    cubo = resultado["energy_cube"]
    assert isinstance(cubo, np.ndarray)
    assert cubo.ndim == 3
    assert cubo.shape[0] == 2
    assert cubo.shape[2] == N_C

    quicklook = resultado["quicklook"]
    assert isinstance(quicklook, AlakoroPatch)
    assert quicklook.shape == (N_T // 4, N_C)
    assert quicklook.attrs.sampling_rate_hz == pytest.approx(250.0)

    metadata = resultado["metadata"]
    assert metadata["original_shape"] == (N_T, N_C)
    assert metadata["reduction_factor_total"] > 1.0
    assert len(resultado["events"]) > 0
    assert kwargs == _kwargs_reducao()


def test_worker_das_reduction_quicklook_only(qtbot, patch_sintetico):
    kwargs = {**_kwargs_reducao(), "return_quicklook_only": True}
    kwargs_original = copy.deepcopy(kwargs)
    worker = ProcessingWorker(patch_sintetico, "das_reduction", kwargs)

    with qtbot.waitSignal(worker.finished, timeout=10000) as bloqueador:
        worker.run()

    resultado = bloqueador.args[0]
    assert isinstance(resultado, AlakoroPatch)
    assert resultado.shape == (N_T // 4, N_C)
    assert resultado.well_id == patch_sintetico.well_id
    assert kwargs == kwargs_original


def test_worker_cache_com_listas_e_dicts(qtbot, patch_sintetico):
    kwargs1 = _kwargs_reducao()
    kwargs2 = dict(reversed(list(_kwargs_reducao().items())))
    kwargs3 = {**_kwargs_reducao(), "bands_hz": [[0.0, 30.0], [30.0, 100.0]]}

    worker1 = ProcessingWorker(patch_sintetico, "das_reduction", kwargs1)
    worker2 = ProcessingWorker(patch_sintetico, "das_reduction", kwargs2)
    worker3 = ProcessingWorker(patch_sintetico, "das_reduction", kwargs3)

    assert worker1._cache_key() == worker2._cache_key()
    assert worker1._cache_key() != worker3._cache_key()

    with qtbot.waitSignal(worker1.finished, timeout=10000) as bloqueador1:
        worker1.run()

    mensagens = []
    worker2.progress.connect(mensagens.append)
    with qtbot.waitSignal(worker2.finished, timeout=10000) as bloqueador2:
        worker2.run()

    assert bloqueador2.args[0] is bloqueador1.args[0]
    assert any("cache" in msg.lower() for msg in mensagens)


def test_main_window_exibe_reducao_e_preserva_undo_redo(qtbot, patch_sintetico):
    janela = AlakoroMainWindow()
    qtbot.addWidget(janela)
    assert janela._last_reduction is None

    janela._set_patch(patch_sintetico)
    dados_originais = janela._display_data.copy()
    janela._push_history()

    worker_intermediario = ProcessingWorker(patch_sintetico, "demean", {})
    janela._on_worker_finished(worker_intermediario._process())
    dados_intermediarios = janela._display_data.copy()

    janela._push_history()
    worker = ProcessingWorker(janela._patch, "das_reduction", _kwargs_reducao())
    with qtbot.waitSignal(worker.finished, timeout=10000) as bloqueador:
        worker.run()
    reducao = bloqueador.args[0]

    janela._on_worker_finished(reducao)

    quicklook = reducao["quicklook"]
    fator = reducao["metadata"]["reduction_factor_total"]
    n_eventos = len(reducao["events"])

    assert janela._last_reduction is reducao
    assert janela._patch is quicklook
    assert janela._display_data.shape == quicklook.shape
    assert janela.heatmap._data.shape == quicklook.shape
    assert janela.profile._data.shape == quicklook.shape
    assert janela.serialization_panel.export_btn.isEnabled()

    mensagem = janela.status.currentMessage()
    assert "Redução edge: fator" in mensagem
    assert f"{fator:.1f}×" in mensagem
    assert f"{n_eventos} eventos" in mensagem

    assert janela._undo_action.isEnabled()
    janela._undo()
    assert janela._history_index == 0
    assert janela._patch is not quicklook
    assert np.allclose(janela._display_data, dados_originais)

    assert janela._redo_action.isEnabled()
    janela._redo()
    assert janela._history_index == 1
    assert np.allclose(janela._display_data, dados_intermediarios)


def test_main_window_preserva_comportamento_de_outros_dicts(qtbot, patch_sintetico):
    janela = AlakoroMainWindow()
    qtbot.addWidget(janela)
    janela._set_patch(patch_sintetico)
    janela._last_reduction = {"marcador": "anterior"}

    janela._on_worker_finished({"resultado_generico": 123})
    assert janela.status.currentMessage() == "Processamento concluído (resultado dict)"
    assert janela._last_reduction == {"marcador": "anterior"}
    assert janela._patch is patch_sintetico

    dados_dts = np.full((N_T, N_C), 25.0)
    janela._on_worker_finished(
        {
            "temperature_corrected": dados_dts,
            "thermal_gradient": np.zeros((2, N_C)),
            "anomalies": np.zeros((N_T, N_C), dtype=bool),
        }
    )
    assert janela._display_data is dados_dts
    assert janela._patch is patch_sintetico
    assert janela._last_reduction == {"marcador": "anterior"}
    assert janela.status.currentMessage().startswith("DTS pipeline:")
