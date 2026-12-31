"""
Alakoro FiberSense — Testes headless da GUI de Análise de Fraturamento (CL-09)

Executa com `QT_QPA_PLATFORM=offscreen` e widgets Qt reais (`pytest-qt`),
sem mocks de widget: construção da janela, atualização dos dois `HeatmapView`
e da `QListWidget`, criação/isolamento/limpeza de overlays, validação de
entradas e integração real com `fracture_signature_detection` e
`SignatureGenerator.generate_frac_interference`.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QListWidget  # noqa: E402

from alakoro.gui.flow_analysis import JanelaAnaliseFluxo  # noqa: E402
from alakoro.gui.fracture_analysis import (  # noqa: E402
    COR_OVERLAY_STRAIN,
    COR_OVERLAY_TAXA,
    JanelaAnaliseFraturamento,
    construir_mascara_deteccao,
)
from alakoro.gui.viewers.heatmap_view import HeatmapView  # noqa: E402
from alakoro.processing import compute_strain_rate, fracture_signature_detection  # noqa: E402
from alakoro.simulation import AcquisitionConfig, SignatureGenerator, WellGeometry  # noqa: E402


def _dados_sinteticos(n_t: int = 80, n_z: int = 40, dt_s: float = 0.5):
    t = np.arange(n_t, dtype=np.float64) * dt_s
    strain = (0.5 * t)[:, None] * np.ones((1, n_z))
    strain += np.exp(-0.5 * ((np.arange(n_z)[None, :] - 10.0) / 2.0) ** 2) * np.minimum(t[:, None], 12.0)
    strain_rate = compute_strain_rate(strain, dt_s=dt_s, smoothing=0)
    return strain, strain_rate


def _relatorio_sintetico():
    return {
        "patterns": [
            {
                "pattern": "heart_shape",
                "confidence": 0.92,
                "depth_md": 20.0,
                "time_s": 10.0,
                "width_m": 16.0,
                "height_m": 16.0,
                "top_md": 12.0,
                "bottom_md": 28.0,
            },
            {
                "pattern": "convergence_band",
                "confidence": 0.85,
                "depth_md": 20.0,
                "time_s": 12.0,
                "width_m": 4.0,
                "height_m": 3.0,
                "top_md": 18.0,
                "bottom_md": 22.0,
            },
        ],
        "metadata": {"dt_s": 0.5, "dx_m": 2.0, "gauge_length_m": 5.0},
    }


def test_janela_constroi_com_dois_viewers_e_lista(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    janela.show()

    assert janela.isVisible()
    assert "Fraturamento" in janela.windowTitle()
    assert isinstance(janela.viewer_strain, HeatmapView)
    assert isinstance(janela.viewer_strain_rate, HeatmapView)
    assert isinstance(janela.lista_resultados, QListWidget)
    assert "não reconstituem" in janela.lbl_legenda.text()


def test_atualizar_popula_viewers_lista_e_overlays(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    strain, taxa = _dados_sinteticos()
    rel = _relatorio_sintetico()

    janela.atualizar(strain, taxa, rel)

    assert janela.viewer_strain._data.shape == (80, 40)
    assert janela.viewer_strain_rate._data.shape == (80, 40)
    np.testing.assert_array_equal(janela.viewer_strain._data, strain)
    np.testing.assert_array_equal(janela.viewer_strain_rate._data, taxa)

    assert janela.lista_resultados.count() == 2
    texto0 = janela.lista_resultados.item(0).text()
    assert "heart_shape" in texto0
    assert "z=20.0 m" in texto0
    assert "t=10.00 s" in texto0
    assert "larg=16.0 m" in texto0
    assert "alt=16.0 m" in texto0
    assert "conf=0.92" in texto0

    # Máscaras suaves em [0, 1] com shape (n_times, n_channels) e localização
    # convertida por dt_s=0,5 s e dx_m=2,0 m (t=12 s → 24; z=20 m → canal 10).
    assert set(janela.mascaras_por_padrao) == {"heart_shape", "convergence_band"}
    for mascara in janela.mascaras_por_padrao.values():
        assert mascara.shape == (80, 40)
        assert np.all((mascara >= 0.0) & (mascara <= 1.0))

    banda = janela.mascaras_por_padrao["convergence_band"]
    assert banda[24, 10] > 0.90
    assert banda[24, 9] > 0.90 and banda[24, 11] > 0.90
    assert banda[24, 30] < 0.05

    # Overlays aplicados com cores RGB distintas para strain (âmbar) e taxa (ciano).
    img_strain = janela.viewer_strain.overlay_item.image
    img_taxa = janela.viewer_strain_rate.overlay_item.image
    assert img_strain is not None and img_taxa is not None
    assert img_strain.shape == (40, 80, 4)
    assert tuple(int(v) for v in img_strain[10, 24, :3]) == COR_OVERLAY_STRAIN[:3]
    assert tuple(int(v) for v in img_taxa[10, 24, :3]) == COR_OVERLAY_TAXA[:3]
    assert COR_OVERLAY_STRAIN[:3] != COR_OVERLAY_TAXA[:3]


def test_inf_e_nan_nos_dados_nao_quebram_atualizacao(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    strain, taxa = _dados_sinteticos()
    strain[5, 3] = np.inf
    strain[7, 4] = np.nan
    original = strain.copy()

    janela.atualizar(strain, taxa, _relatorio_sintetico())
    assert np.isnan(janela.viewer_strain._data[5, 3])
    assert np.isnan(janela.viewer_strain._data[7, 4])
    assert np.isinf(strain[5, 3]) and np.isinf(original[5, 3])
    assert janela.viewer_strain.overlay_item.image is not None


def test_relatorio_vazio_limpa_overlays_sem_apagar_dados(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    strain, taxa = _dados_sinteticos()
    janela.atualizar(strain, taxa, _relatorio_sintetico())
    assert janela.viewer_strain.overlay_item.image is not None
    assert janela.viewer_strain_rate.overlay_item.image is not None

    janela.atualizar(strain, taxa, {"patterns": [], "metadata": {"dt_s": 0.5, "dx_m": 2.0}})

    assert janela.lista_resultados.count() == 0
    assert janela.mascaras_por_padrao == {}
    assert janela.viewer_strain.overlay_item.image is None
    assert janela.viewer_strain_rate.overlay_item.image is None
    # Dados carregados permanecem intactos após limpar overlays.
    assert janela.viewer_strain._data is not None
    assert janela.viewer_strain_rate._data is not None
    np.testing.assert_array_equal(janela.viewer_strain._data, strain)
    np.testing.assert_array_equal(janela.viewer_strain_rate._data, taxa)


def test_limpar_overlays_preserva_dados_e_lista(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    strain, taxa = _dados_sinteticos()
    janela.atualizar(strain, taxa, _relatorio_sintetico())

    janela.limpar_overlays()
    assert janela.viewer_strain.overlay_item.image is None
    assert janela.viewer_strain_rate.overlay_item.image is None
    assert janela.lista_resultados.count() == 2
    np.testing.assert_array_equal(janela.viewer_strain._data, strain)
    np.testing.assert_array_equal(janela.viewer_strain_rate._data, taxa)


def test_selecao_na_lista_isola_padrao_e_toggle_restaura_uniao(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    strain, taxa = _dados_sinteticos()
    janela.atualizar(strain, taxa, _relatorio_sintetico())

    item0 = janela.lista_resultados.item(0)
    janela.lista_resultados.setCurrentItem(item0)
    janela.lista_resultados.itemClicked.emit(item0)

    # Alpha do overlay passa a refletir apenas a máscara do padrão selecionado.
    alpha_esperado = (janela.mascaras_por_padrao["heart_shape"].T * COR_OVERLAY_STRAIN[3]).astype(np.uint8)
    np.testing.assert_array_equal(janela.viewer_strain.overlay_item.image[..., 3], alpha_esperado)

    # Novo clique no mesmo item limpa a seleção e restaura a união dos realces.
    janela.lista_resultados.itemClicked.emit(item0)
    uniao = np.maximum.reduce(list(janela.mascaras_por_padrao.values()))
    alpha_uniao = (uniao.T * COR_OVERLAY_STRAIN[3]).astype(np.uint8)
    np.testing.assert_array_equal(janela.viewer_strain.overlay_item.image[..., 3], alpha_uniao)


@pytest.mark.parametrize(
    "strain_ruim,taxa_ruim,rel_ruim,exc",
    [
        (np.zeros(10), np.zeros(10), {"patterns": []}, ValueError),
        (np.zeros((2, 3, 4)), np.zeros((2, 3, 4)), {"patterns": []}, ValueError),
        (np.zeros((0, 10)), np.zeros((0, 10)), {"patterns": []}, ValueError),
        (np.zeros((10, 0)), np.zeros((10, 0)), {"patterns": []}, ValueError),
        (np.zeros((80, 40)), np.zeros((80, 39)), {"patterns": []}, ValueError),
        (np.zeros((80, 40)), np.zeros((80, 40)), {}, ValueError),
        (np.zeros((80, 40)), np.zeros((80, 40)), {"patterns": "heart_shape"}, ValueError),
        (np.zeros((80, 40)), np.zeros((80, 40)), {"patterns": [1]}, ValueError),
        (np.zeros((80, 40)), np.zeros((80, 40)), [], TypeError),
    ],
)
def test_entradas_invalidas_rejeitadas(qtbot, strain_ruim, taxa_ruim, rel_ruim, exc):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    with pytest.raises(exc):
        janela.atualizar(strain_ruim, taxa_ruim, rel_ruim)


def test_construtor_de_mascara_lida_com_coordenadas_fora_ou_ausentes():
    det_sem_topo = {"pattern": "desconhecido", "depth_md": None, "time_s": float("nan")}
    mascara = construir_mascara_deteccao(det_sem_topo, 30, 20, dt_s=0.5, dx_m=1.0)
    assert mascara.shape == (30, 20)
    assert np.all(np.isfinite(mascara))
    assert 0.0 <= mascara.max() <= 1.0


def test_atualizar_assinatura_valida_entradas(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)
    with pytest.raises(TypeError):
        janela.atualizar_assinatura([1, 2, 3])
    with pytest.raises(ValueError, match="strain"):
        janela.atualizar_assinatura({"dts": np.zeros((10, 10))})


def test_integracao_real_com_detector_em_array_pequeno(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)

    n_t, n_z, dt_s = 120, 60, 0.1
    rate = np.zeros((n_t, n_z), dtype=np.float64)
    rate[20:110, 28:33] = 0.25  # banda de 5 m centrada no canal 30
    strain = np.cumsum(rate, axis=0) * dt_s + np.random.default_rng(3).normal(0.0, 0.0005, rate.shape)
    taxa = compute_strain_rate(strain, dt_s=dt_s, smoothing=0)

    rel = fracture_signature_detection(strain, strain_rate=taxa, dt_s=dt_s, dx_m=1.0, gauge_length_m=5.0)
    janela.atualizar(strain, taxa, rel)

    textos = [janela.lista_resultados.item(i).text() for i in range(janela.lista_resultados.count())]
    assert any("convergence_band" in txt for txt in textos)
    banda = janela.mascaras_por_padrao["convergence_band"]
    linha_meio = banda[n_t // 2]
    # O perfil da banda é chapéu-chato sobre os canais 28–32 (empate no topo).
    assert int(np.argmax(linha_meio)) in range(28, 33)
    assert linha_meio[28:33].min() > 0.90
    assert linha_meio[40] < 0.05
    assert janela.viewer_strain.overlay_item.image is not None
    assert janela.viewer_strain_rate.overlay_item.image is not None


def test_integracao_ponta_a_ponta_com_generate_frac_interference(qtbot):
    janela = JanelaAnaliseFraturamento()
    qtbot.addWidget(janela)

    gen = SignatureGenerator(
        WellGeometry(depth_top=1200.0, depth_bottom=1400.0, n_channels=101),
        AcquisitionConfig(trace_interval_s=0.5, duration_s=120.0, gauge_length_m=5.0),
        seed=42,
    )
    sig = gen.generate_frac_interference()
    rel = janela.atualizar_assinatura(sig)

    esperados = set(sig["ground_truth"]["expected_patterns"])
    assert set(janela.mascaras_por_padrao.keys()) == esperados
    assert janela.lista_resultados.count() == len(esperados) == 5
    assert janela.viewer_strain._data.shape == sig["strain"].shape
    assert janela.viewer_strain_rate._data.shape == sig["strain_rate"].shape
    assert janela.viewer_strain.overlay_item.image is not None
    assert janela.viewer_strain_rate.overlay_item.image is not None

    # Vértice do heart: hit_time_s = 56 s (índice 112 com dt=0,5 s) e canal 50.
    heart = janela.mascaras_por_padrao["heart_shape"]
    t_hit = int(round(sig["ground_truth"]["hit_time_s"] / sig["metadata"]["dt_s"]))
    c_hit = int(sig["ground_truth"]["hit_channel"])
    assert heart[t_hit, c_hit] > 0.80
    assert rel["by_pattern"]["heart_shape"]


def test_exportacao_em_alakoro_gui_preserva_exports_existentes():
    import alakoro.gui as gui

    assert gui.JanelaAnaliseFraturamento is JanelaAnaliseFraturamento
    assert "JanelaAnaliseFraturamento" in gui.__all__
    assert "main_fracture_analysis" in gui.__all__
    assert gui.JanelaAnaliseFluxo is JanelaAnaliseFluxo
    for nome in ("AlakoroMainWindow", "JanelaAnaliseFluxo", "main"):
        assert nome in gui.__all__
        assert hasattr(gui, nome)
