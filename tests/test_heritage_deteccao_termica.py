"""
Alakoro FiberSense — Testes da etapa 2 do heritage planning: detecção clássica
de fissuras (blackhat + Otsu + Zhang-Suen, sem OpenCV), termografia 16-bit,
mapa de criticidade SHM e carregamento de ortofotos.

Todos os casos são sintéticos (arrays NumPy; PNGs 16-bit gravados em
tmp_path via Pillow) — nenhum arquivo de imagem externo é necessário.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from alakoro.heritage.criticidade import PesosCriticidade, combina_criticidade
from alakoro.heritage.deteccao import detecta_fissuras, limiar_otsu
from alakoro.heritage.io_ortofoto import HAS_GDAL, carrega_ortofoto
from alakoro.heritage.termografia import carrega_termal, mapa_anomalia_termal

GSD_1MM = 0.001  # [m/pixel]


def _imagem_com_risco_diagonal(tamanho=200, inicio=30, fim=170, largura=1):
    """Imagem clara (0.85) com risco escuro (0.2) de 1 px na diagonal + ruído."""
    rng = np.random.default_rng(0)
    imagem = np.clip(0.85 + 0.02 * rng.standard_normal((tamanho, tamanho)), 0.0, 1.0)
    linhas = np.linspace(inicio, fim - 1, fim - inicio).astype(int)
    meio = largura // 2
    for r, c in zip(linhas, linhas):
        imagem[r - meio: r - meio + largura, c] = 0.2
    return imagem, linhas


def _dist_angular_mod_pi(a, b):
    d = np.abs(a - b) % np.pi
    return np.minimum(d, np.pi - d)


class TestLimiarOtsu:
    def test_bimodal_trivial_separa_os_modos(self):
        valores = np.concatenate([np.full(1000, 0.2), np.full(1000, 0.8)])
        limiar = limiar_otsu(valores)
        assert 0.2 < limiar < 0.8
        assert np.all((valores > limiar) == (valores > 0.5))

    def test_distribuicao_constante_gera_limiar_acima_dos_valores(self):
        assert limiar_otsu(np.full(50, 0.5)) > 0.5

    def test_sem_amostras_finitas_rejeitado(self):
        with pytest.raises(ValueError, match="finita"):
            limiar_otsu(np.full(10, np.nan))


class TestDeteccaoFissuras:
    def test_mascara_cobre_risco_diagonal_e_comprimento_esperado(self):
        imagem, linhas = _imagem_com_risco_diagonal()
        res = detecta_fissuras(imagem, GSD_1MM)

        # A máscara cobre o risco: fração de amostras com vizinhança ativa.
        cobertura = np.mean(
            [res["mascara"][max(r - 1, 0): r + 2, max(c - 1, 0): c + 2].any()
             for r, c in zip(linhas, linhas)]
        )
        assert cobertura >= 0.90, f"máscara cobriu apenas {cobertura:.0%} do risco"

        esperado_m = (len(linhas) - 1) * np.sqrt(2.0) * GSD_1MM
        assert res["comprimento_total_m"] == pytest.approx(esperado_m, rel=0.15)
        assert res["comprimento_total_m"] > 0.0
        # Círculo inscrito superestima fissuras estreitas (documentado): a
        # máscara suavizada tem ~3-5 px de largura → ordem de poucos mm.
        assert 0.0 < res["largura_media_m"] < 0.006

    def test_sem_correcao_diagonal_subestima_comprimento(self):
        imagem, linhas = _imagem_com_risco_diagonal()
        com = detecta_fissuras(imagem, GSD_1MM, corrige_diagonal=True)
        sem = detecta_fissuras(imagem, GSD_1MM, corrige_diagonal=False)
        assert sem["comprimento_total_m"] < com["comprimento_total_m"]
        esperado_passos = (len(linhas) - 1) * GSD_1MM
        assert sem["comprimento_total_m"] == pytest.approx(esperado_passos, rel=0.15)

    def test_orientacao_da_tangente_coesa_com_a_diagonal(self):
        imagem, _ = _imagem_com_risco_diagonal()
        res = detecta_fissuras(imagem, GSD_1MM)
        orient = res["orientacao_rad"][res["esqueleto"]]
        orient = orient[np.isfinite(orient)]
        assert orient.size > 0
        desvios = _dist_angular_mod_pi(orient, np.pi / 4.0)
        assert np.median(desvios) < np.radians(15.0), (
            f"tangente mediana desviou {np.degrees(np.median(desvios)):.1f}° da diagonal"
        )
        # Contrato de densidade: [0,1], máximo ~1 sobre a fissura.
        assert np.all(res["densidade"] >= 0.0) and np.all(res["densidade"] <= 1.0)
        assert res["densidade"].max() > 0.8
        # Orientação é NaN fora do esqueleto.
        assert np.all(np.isnan(res["orientacao_rad"][~res["esqueleto"]]))

    def test_fissura_horizontal_e_vertical_sao_detectadas(self):
        imagem = np.full((120, 120), 0.85)
        imagem[40, 30:90] = 0.2   # horizontal
        imagem[60:100, 80] = 0.2  # vertical
        res = detecta_fissuras(imagem, GSD_1MM)
        assert res["mascara"][40, 60] and res["mascara"][80, 80]
        ori_h = res["orientacao_rad"][40, 60]
        ori_v = res["orientacao_rad"][80, 80]
        assert _dist_angular_mod_pi(ori_h, 0.0) < np.radians(15.0)
        assert _dist_angular_mod_pi(ori_v, np.pi / 2.0) < np.radians(15.0)

    def test_blackhat_nao_dispara_em_gradiente_suave_de_fundo(self):
        gradiente = np.linspace(0.3, 0.9, 200 * 200).reshape(200, 200)
        res = detecta_fissuras(gradiente, GSD_1MM)
        assert res["mascara"].mean() < 0.001, (
            f"gradiente suave gerou {res['mascara'].mean():.2%} de máscara"
        )
        assert res["comprimento_total_m"] == 0.0

    def test_imagem_sem_fissuras_mascara_quase_vazia_sem_excecao(self):
        rng = np.random.default_rng(1)
        textura = np.clip(0.7 + 0.03 * rng.standard_normal((150, 150)), 0.0, 1.0)
        res = detecta_fissuras(textura, GSD_1MM)
        assert res["mascara"].mean() < 0.001
        assert np.all(np.isfinite(res["densidade"]))

    def test_ruido_esparsinho_isolado_e_removido_por_area_minima(self):
        imagem = np.full((100, 100), 0.85)
        rng = np.random.default_rng(2)
        for _ in range(5):  # manchas escuras de 1 px
            imagem[rng.integers(5, 95), rng.integers(5, 95)] = 0.1
        # A suavização espalha cada mancha num blob de ~5 px (~5 mm²); o
        # filtro de área com 25 mm² remove, mas preserva a fissura longa.
        res = detecta_fissuras(imagem, GSD_1MM, area_min_mm2=25.0)
        assert res["mascara"].sum() == 0
        com_fissura, _ = _imagem_com_risco_diagonal()
        res_f = detecta_fissuras(com_fissura, GSD_1MM, area_min_mm2=25.0)
        assert res_f["mascara"].sum() > 0

    @pytest.mark.parametrize(
        "imagem,gsd",
        [
            (np.zeros((5, 5, 3)), GSD_1MM),          # 3D
            (np.zeros((0, 5)), GSD_1MM),             # vazio
            (np.full((5, 5), 1.5), GSD_1MM),         # fora de [0,1]
            (np.full((5, 5), np.nan), GSD_1MM),      # NaN (CL-01)
            (np.zeros((5, 5)), 0.0),                 # GSD inválido
            (np.zeros((5, 5)), -0.001),              # GSD negativo
        ],
    )
    def test_entradas_invalidas_rejeitadas(self, imagem, gsd):
        with pytest.raises(ValueError):
            detecta_fissuras(imagem, gsd)


class TestTermografia:
    def _cena_fria(self, forma=(120, 120), bolha=(45, 75), delta_c=-2.0):
        cena = np.full(forma, 20.0)
        r0, r1 = bolha
        cena[r0:r1, r0:r1] = 20.0 + delta_c
        return cena

    def test_mancha_fria_gera_anomalia_alta(self):
        cena = self._cena_fria()
        anomalia = mapa_anomalia_termal(cena)
        assert anomalia[50:70, 50:70].mean() > 0.5
        assert anomalia[:40, :40].mean() < 0.1
        assert np.all(anomalia >= 0.0) and np.all(anomalia <= 1.0)

    def test_nan_na_entrada_propaga_nan_e_nao_contamina_vizinhanca(self):
        cena = self._cena_fria()
        cena[10:20, 10:20] = np.nan
        anomalia = mapa_anomalia_termal(cena)
        assert np.all(np.isnan(anomalia[10:20, 10:20]))
        assert np.all(np.isfinite(anomalia[50:70, 50:70]))
        assert anomalia[50:70, 50:70].mean() > 0.5

    def test_cena_uniforme_tem_anomalia_nula(self):
        anomalia = mapa_anomalia_termal(np.full((30, 30), 22.5))
        assert np.all(anomalia == 0.0)
        assert not np.any(np.isnan(anomalia))  # sem NaN, sem exceção

    def test_bolha_pequena_em_fachada_quase_uniforme_nao_e_apagada(self, tmp_path):
        # Regressão: campo com >95% dos pixels na mediana zera o P95 dos
        # desvios; o fallback antigo (escala = percentil = 0) apagava até
        # anomalias fortes. Agora o fallback é o desvio máximo [°C].
        cena = np.full((1200, 1600), 20.0)
        rr, cc = np.mgrid[0:1200, 0:1600]
        cena[(rr - 500) ** 2 + (cc - 450) ** 2 < 60 ** 2] = 17.5  # bolha fria ~0,6% dos px
        anomalia = mapa_anomalia_termal(cena)
        mascara_bolha = (rr - 500) ** 2 + (cc - 450) ** 2 < 30 ** 2
        assert anomalia[mascara_bolha].min() >= 0.9
        assert anomalia.max() == pytest.approx(1.0)
        assert anomalia[100:200, 100:200].mean() < 0.05  # fundo ~0
        assert not np.any(np.isnan(anomalia))

    def test_bolha_pequena_atravessando_arquivo_16bit(self, tmp_path):
        # Mesma regressão via o caminho completo repro (carrega_termal 16-bit).
        cena = np.full((1200, 1600), 20.0)
        rr, cc = np.mgrid[0:1200, 0:1600]
        cena[(rr - 500) ** 2 + (cc - 450) ** 2 < 60 ** 2] = 17.5
        dn = np.clip((cena + 40.0) / 0.01, 0, 65535).astype(np.uint16)
        caminho = tmp_path / "fachada.png"
        Image.fromarray(dn).save(caminho)
        temperatura = carrega_termal(caminho, escala_c_por_dn=0.01, offset_c=-40.0)
        anomalia = mapa_anomalia_termal(temperatura)
        assert anomalia[(rr - 500) ** 2 + (cc - 450) ** 2 < 30 ** 2].min() >= 0.9

    def test_carrega_termal_16bit_png_aplica_escala_e_offset(self, tmp_path):
        dn = np.full((32, 32), 29315, dtype=np.uint16)  # 29315 DN × 0.01 − 273.15 = 20 °C
        dn[8:16, 8:16] = 29115
        caminho = tmp_path / "termal.png"
        Image.fromarray(dn).save(caminho)
        temperatura = carrega_termal(caminho, escala_c_por_dn=0.01, offset_c=-273.15)
        assert temperatura[0, 0] == pytest.approx(20.0)
        assert temperatura[10, 10] == pytest.approx(18.0)

    def test_carrega_termal_8bit_rejeitado_com_mensagem_pt(self, tmp_path):
        caminho = tmp_path / "termal_8bit.png"
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(caminho)
        with pytest.raises(ValueError, match="16-bit"):
            carrega_termal(caminho)

    def test_carrega_termal_rgb_rejeitado(self, tmp_path):
        caminho = tmp_path / "termal_rgb.png"
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8), mode="RGB").save(caminho)
        with pytest.raises(ValueError, match="16-bit"):
            carrega_termal(caminho)


class TestCriticidade:
    def _densidade_com_blocos(self):
        densidade = np.zeros((60, 60))
        orientacao = np.zeros((60, 60))
        densidade[10:20, 10:50] = 1.0
        orientacao[10:20, 10:50] = np.pi / 4.0  # bloco diagonal (45°)
        densidade[30:40, 10:50] = 1.0           # bloco horizontal (0°)
        return densidade, orientacao

    def test_fissura_diagonal_pesa_mais_que_horizontal(self):
        densidade, orientacao = self._densidade_com_blocos()
        pesos = PesosCriticidade(peso_fissura=0.5, peso_termal=0.0, peso_regiao=0.0)
        crit = combina_criticidade(
            densidade=densidade, orientacao_rad=orientacao, pesos=pesos
        )
        assert crit[10:20, 10:50].mean() == pytest.approx(0.75, abs=1e-9)
        assert crit[30:40, 10:50].mean() == pytest.approx(0.5, abs=1e-9)
        assert crit[10:20, 10:50].mean() > crit[30:40, 10:50].mean()

    def test_regras_sobrescrevem_fator_diagonal(self):
        densidade, orientacao = self._densidade_com_blocos()
        crit = combina_criticidade(
            densidade=densidade, orientacao_rad=orientacao,
            pesos=PesosCriticidade(peso_fissura=0.5, peso_termal=0.0, peso_regiao=0.0),
            regras={"fator_diagonal": 2.0},
        )
        assert crit[10:20, 10:50].mean() == pytest.approx(1.0, abs=1e-9)

    def test_anomalia_termal_eleva_criticidade_nas_zonas_de_anomalia(self):
        densidade, orientacao = self._densidade_com_blocos()
        anomalia = np.zeros((60, 60))
        anomalia[30:40, 10:50] = 1.0  # anomalia só sob o bloco horizontal
        pesos = PesosCriticidade(peso_fissura=0.5, peso_termal=0.3, peso_regiao=0.0)
        crit = combina_criticidade(
            densidade=densidade, orientacao_rad=orientacao,
            anomalia_termal=anomalia, pesos=pesos,
        )
        assert crit[30:40, 10:50].mean() == pytest.approx(0.8, abs=1e-9)
        assert crit[10:20, 10:50].mean() == pytest.approx(0.75, abs=1e-9)

    def test_shapes_diferentes_sao_reamostradas_sem_erro(self):
        densidade = np.zeros((60, 60))
        anomalia_baixa_res = np.ones((15, 15))
        regioes_prioritarias = np.zeros((120, 120))
        regioes_prioritarias[100:110, 100:110] = 1.0
        crit = combina_criticidade(
            densidade=densidade,
            anomalia_termal=anomalia_baixa_res,
            regioes_prioritarias=regioes_prioritarias,
        )
        assert crit.shape == (60, 60)
        assert np.all(crit >= 0.0) and np.all(crit <= 1.0)
        assert crit.mean() == pytest.approx(0.2, abs=0.05)  # peso_termal × anomalia 1

    def test_nan_da_anomalia_e_da_orientacao_tratados_como_ausencia(self):
        densidade = np.full((20, 20), 0.5)
        orientacao = np.full((20, 20), np.pi / 4.0)
        orientacao[0, 0] = np.nan
        anomalia = np.zeros((20, 20))
        anomalia[0, 0] = np.nan
        crit = combina_criticidade(
            densidade=densidade, orientacao_rad=orientacao, anomalia_termal=anomalia
        )
        assert np.all(np.isfinite(crit))
        assert crit[0, 0] < 1.0  # fator de orientação neutro no NaN

    def test_regioes_prioritarias_somam_peso(self):
        regioes = np.zeros((30, 30))
        regioes[5:10, 5:10] = 1.0
        pesos = PesosCriticidade(peso_fissura=0.0, peso_termal=0.0, peso_regiao=0.4)
        crit = combina_criticidade(regioes_prioritarias=regioes, pesos=pesos)
        assert crit[5:10, 5:10].mean() == pytest.approx(0.4, abs=1e-9)
        assert crit[15:25, 15:25].mean() == pytest.approx(0.0, abs=1e-9)

    def test_resultado_clipado_em_0_1(self):
        densidade = np.ones((10, 10))
        pesos = PesosCriticidade(peso_fissura=0.7, peso_termal=0.5, peso_regiao=0.4)
        crit = combina_criticidade(densidade=densidade, pesos=pesos)
        assert np.all(crit <= 1.0)

    def test_orientacao_sem_densidade_rejeitada(self):
        with pytest.raises(ValueError, match="densidade"):
            combina_criticidade(orientacao_rad=np.zeros((10, 10)))

    def test_sem_nenhum_mapa_rejeitado(self):
        with pytest.raises(ValueError, match="mapa"):
            combina_criticidade()

    def test_fator_diagonal_menor_que_1_rejeitado(self):
        densidade = np.zeros((10, 10))
        with pytest.raises(ValueError, match="fator_diagonal"):
            combina_criticidade(
                densidade=densidade, regras={"fator_diagonal": 0.5}
            )

    def test_pesos_calibraveis_via_aplica_calibracao(self):
        from alakoro.processing.calibration import aplica_calibracao

        pesos = PesosCriticidade()
        aplicados = aplica_calibracao(
            pesos, {"thresholds": {"peso_termal": 0.5, "fator_diagonal": 1.8}}
        )
        assert aplicados["peso_termal"] == 0.5
        assert pesos.peso_termal == 0.5
        assert pesos.fator_diagonal == 1.8
        assert pesos.peso_fissura == 0.7  # inalterado


class TestCargaOrtofoto:
    def test_png_8bit_cinza_para_float_normalizado(self, tmp_path):
        gradiente = np.tile(np.linspace(0, 255, 48, dtype=np.uint8), (24, 1))
        caminho = tmp_path / "orto.png"
        Image.fromarray(gradiente).save(caminho)
        res = carrega_ortofoto(caminho, gsd_m_px=0.02)
        assert res["imagem"].shape == (24, 48)
        assert res["imagem"].min() == pytest.approx(0.0)
        assert res["imagem"].max() == pytest.approx(1.0)
        assert res["gsd_m_px"] == 0.02
        assert res["crs"] is None or isinstance(res["crs"], str)

    def test_rgb_vai_para_luminancia_rec601(self, tmp_path):
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        rgb[..., 1] = 255  # verde puro → luminância 0.587
        caminho = tmp_path / "orto_rgb.png"
        Image.fromarray(rgb, mode="RGB").save(caminho)
        res = carrega_ortofoto(caminho, gsd_m_px=0.01)
        assert res["imagem"][5, 5] == pytest.approx(0.587, abs=1e-3)

    def test_png_16bit_normalizado(self, tmp_path):
        caminho = tmp_path / "orto16.png"
        Image.fromarray(np.full((20, 20), 65535 // 2, dtype=np.uint16)).save(caminho)
        res = carrega_ortofoto(caminho, gsd_m_px=0.005)
        assert res["imagem"][10, 10] == pytest.approx(0.5, abs=1e-3)

    def test_gsd_obrigatorio_quando_nao_derivavel(self, tmp_path):
        caminho = tmp_path / "orto.png"
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(caminho)
        if HAS_GDAL:
            pytest.skip("GDAL disponível: GeoTIFF derivaria o GSD (cenário não se aplica)")
        with pytest.raises(ValueError, match="gsd_m_px"):
            carrega_ortofoto(caminho)

    def test_gsd_explicito_e_zero_ou_negativo_rejeitado(self, tmp_path):
        caminho = tmp_path / "orto.png"
        Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(caminho)
        res = carrega_ortofoto(caminho, gsd_m_px=0.5)
        assert res["gsd_m_px"] == 0.5
        with pytest.raises(ValueError):
            carrega_ortofoto(caminho, gsd_m_px=0.0)

    def test_arquivo_inexistente_rejeitado(self, tmp_path):
        with pytest.raises(ValueError, match="não encontrado"):
            carrega_ortofoto(tmp_path / "ausente.png", gsd_m_px=0.01)

    def test_has_gdal_e_booleano(self):
        assert isinstance(HAS_GDAL, bool)
