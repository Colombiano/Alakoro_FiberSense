"""
Alakoro FiberSense — Testes integrados do cenário de igreja colonial mista (MSE).

Cobre o catálogo higrotérmico (`materials.py`), a geometria por trechos de
material, o simulador (`cenario_igreja_colonial_mista`, `resposta_das_realista`)
e os cenários/calibrações em Lua (`examples/mse_igreja_colonial_mista.lua` e
`examples/calibracao_mse_madeira.lua`).
"""

from pathlib import Path

import numpy as np
import pytest

from alakoro.mse import (
    CATALOGO_MATERIAIS,
    ConfigAquisicaoMSE,
    GeometriaEstrutura,
    GeradorAssinaturasMSE,
    MotorInferenciaMSE,
    TipoAssinaturaMSE,
    TrechoExposicao,
    aplica_cenario,
    calcular_strain_higroscopico,
    carrega_cenario_lua,
    configura_motor,
    constroi_aquisicao,
    constroi_geometria,
    constroi_motor,
    decompoe_deformacao_dss,
    resolver_material,
)
from alakoro.mse.materials import beta_higro_ue_rh, cte_por_orientacao, difusividade_por_orientacao
from alakoro.ontology import PropagacaoFissuraEvento, RecalqueEvento

RAIZ = Path(__file__).resolve().parents[1]


class TestCatalogoEMateriais:
    def test_aliases_e_propriedades_ortotropicas(self):
        assert resolver_material("madeira").nome == "madeira_conifera"
        assert resolver_material("ipê").nome == "madeira_tropical"
        assert resolver_material("maçaranduba").nome == "madeira_tropical"
        assert resolver_material(None).nome == "tijolo"

        tropical = resolver_material("madeira_tropical")
        assert difusividade_por_orientacao(tropical, "longitudinal") > difusividade_por_orientacao(
            tropical, "transversal"
        )
        assert cte_por_orientacao(tropical, "transversal") > 10.0 * cte_por_orientacao(tropical, "longitudinal")
        assert beta_higro_ue_rh(tropical, "transversal") == pytest.approx(464.0)
        assert beta_higro_ue_rh(tropical, "longitudinal") == pytest.approx(8.0)
        assert beta_higro_ue_rh(resolver_material("tijolo"), "transversal") == 0.0

    def test_catalogo_tem_alvenaria_e_madeiras(self):
        assert set(CATALOGO_MATERIAIS) == {
            "tijolo",
            "pedra",
            "argamassa",
            "concreto",
            "madeira_conifera",
            "madeira_tropical",
        }

    def test_material_desconhecido_rejeitado(self):
        with pytest.raises(ValueError, match="material desconhecido"):
            resolver_material("aço")

    def test_geometria_resolve_material_e_orientacao_por_trecho(self):
        geom = GeometriaEstrutura(
            comprimento_fibra_m=30.0,
            trechos=[
                TrechoExposicao(0.0, 10.0, 1.0, material="pedra"),
                TrechoExposicao(10.0, 30.0, 0.3, material="madeira_conifera", orientacao="tangencial"),
            ],
        )
        pos = np.array([5.0, 15.0, 25.0, 35.0])
        assert geom.material_em(pos) == ["pedra", "madeira_conifera", "madeira_conifera", "tijolo"]
        assert geom.orientacao_em(pos) == ["longitudinal", "tangencial", "tangencial", "longitudinal"]

    def test_decomposicao_standalone_sem_ur_preserva_sinal(self):
        rng = np.random.default_rng(0)
        dss = rng.normal(10.0, 2.0, (120, 30))
        dts = 20.0 + np.sin(np.linspace(0, 2 * np.pi, 120))[:, None] * np.ones((1, 30))
        dec = decompoe_deformacao_dss(dss, dts=dts)
        np.testing.assert_allclose(dec.higroscopico_ue, 0.0)
        np.testing.assert_allclose(dec.mecanico_ue + dec.termico_cabo_ue, dss)

    def test_strain_higroscopico_valida_entrada(self):
        with pytest.raises(ValueError):
            calcular_strain_higroscopico(np.zeros((10, 2)), 60.0, 3600.0, 10.0)


class TestSimuladorMisto:
    def test_difusao_madeira_tem_menor_penetracao_diaria_que_tijolo(self):
        acq = ConfigAquisicaoMSE(n_posicoes=40, duracao_s=86400.0)
        geom = GeometriaEstrutura(comprimento_fibra_m=40.0, profundidade_posicoes=np.full(40, 0.08))
        gerador = GeradorAssinaturasMSE(geom, acq, seed=1)
        tijolo = gerador.difusao_termica_parede(material="tijolo")
        madeira = gerador.difusao_termica_parede(material="madeira_tropical")
        assert madeira["parameters"]["delta_penetracao_diario_m"] < tijolo["parameters"]["delta_penetracao_diario_m"]
        assert np.std(madeira["dts"]) < np.std(tijolo["dts"])

    def test_fissura_dss_com_ur_gera_componente_higroscopico(self):
        acq = ConfigAquisicaoMSE(n_posicoes=40, duracao_s=86400.0)
        gerador = GeradorAssinaturasMSE(GeometriaEstrutura(comprimento_fibra_m=40.0), acq, seed=2)
        ur = 65.0 + 10.0 * np.sin(2.0 * np.pi * np.arange(acq.n_amostras_dss) / acq.n_amostras_dss)
        res = gerador.fissura_dss(20.0, material="madeira_conifera", orientacao="tangencial", ur_pct=ur)
        params = res["parameters"]
        assert params["material"] == "madeira_conifera"
        assert params["coef_expansao_termica"] == pytest.approx(33.0e-6)
        assert np.max(np.abs(params["higro_1d_ue"])) > 500.0

    def test_resposta_das_realista_atenua_dinamica_e_preserva_degrau(self):
        acq = ConfigAquisicaoMSE(n_posicoes=80, passo_espacial_m=0.5, fs_das_hz=1000.0)
        gerador = GeradorAssinaturasMSE(GeometriaEstrutura(comprimento_fibra_m=40.0), acq, seed=3)
        bruto = gerador.emissao_acustica_fissura(20.0, n_eventos=4, duracao_janela_s=5.0)
        filtrado = gerador.emissao_acustica_fissura(
            20.0,
            n_eventos=4,
            duracao_janela_s=5.0,
            resposta_das_realista=True,
            comprimento_gauge_das_m=4.0,
        )
        # Mesma seed/sequência de RNG: degrau estático permanece positivo e dinâmica é suavizada.
        assert np.mean(filtrado["das"][-200:, 40]) > 0.0
        assert np.std(np.diff(filtrado["das"][:, 40])) < np.std(np.diff(bruto["das"][:, 40]))


class TestCenarioIgrejaColonialMista:
    def test_cenario_misto_detecta_fissuras_na_alvenaria_e_na_madeira(self):
        geom = GeometriaEstrutura(
            comprimento_fibra_m=100.0,
            trechos=[
                TrechoExposicao(0.0, 35.0, 0.9, material="tijolo"),
                TrechoExposicao(35.0, 100.0, 0.3, material="madeira_tropical"),
            ],
        )
        acq = ConfigAquisicaoMSE(n_posicoes=200, passo_espacial_m=0.5, duracao_s=86400.0)
        gerador = GeradorAssinaturasMSE(geom, acq, seed=7)
        res = gerador.cenario_igreja_colonial_mista(
            posicao_fissura_alvenaria_m=15.0,
            posicao_fissura_madeira_m=65.0,
            abertura_alvenaria_mm=0.5,
            abertura_madeira_mm=0.35,
            duracao_janela_das_s=10.0,
        )
        assert res["signature_type"] is TipoAssinaturaMSE.CENARIO_IGREJA_COLONIAL_MISTA
        motor = MotorInferenciaMSE(geometria=geom, acq=acq)
        motor.JANELA_ESPACIAL_AE_M = 2.0
        eventos = motor.inferir(
            dts=res["dts"],
            dss=res["dss"],
            das=res["das"],
            fs_das_hz=acq.fs_das_hz,
            ur_pct=res["parameters"]["ur_pct"],
        )
        fissuras = [e for e in eventos if isinstance(e, PropagacaoFissuraEvento)]
        posicoes = sorted(e.posicao_fissura_m for e in fissuras)
        assert any(abs(p - 15.0) < 2.5 for p in posicoes), f"Fissuras detectadas: {posicoes}"
        assert any(abs(p - 65.0) < 2.5 for p in posicoes), f"Fissuras detectadas: {posicoes}"
        # Nenhum recalque espúrio na nave de madeira sadia (x > 75 m).
        assert not [e for e in eventos if isinstance(e, RecalqueEvento) and e.posicao_m > 75.0]


class TestLuaIgrejaColonialMista:
    def test_cenario_lua_misto_ponta_a_ponta(self):
        pytest.importorskip("lupa")
        cenario = carrega_cenario_lua(caminho=str(RAIZ / "examples" / "mse_igreja_colonial_mista.lua"))
        geom = constroi_geometria(cenario["geometria"])
        acq = constroi_aquisicao(cenario["aquisicao"])
        assert geom.material_em(np.array([5.0, 50.0, 90.0])) == ["pedra", "madeira_tropical", "madeira_conifera"]

        gerador = GeradorAssinaturasMSE(geom, acq, seed=7)
        res = aplica_cenario(gerador, cenario)
        motor = constroi_motor(cenario, geometria=geom, acq=acq)
        assert motor.JANELA_ESPACIAL_AE_M == 1.5
        assert motor.FAIXA_MODAL_HZ == (0.2, 35.0)
        assert motor.JANELA_MODAL_M == (0.0, 15.0)

        eventos = motor.inferir(
            dts=res["dts"],
            dss=res["dss"],
            das=res["das"],
            ur_pct=res["parameters"]["ur_pct"],
        )
        fissuras = [e for e in eventos if isinstance(e, PropagacaoFissuraEvento)]
        posicoes = [e.posicao_fissura_m for e in fissuras]
        assert any(abs(p - 22.0) < 2.5 for p in posicoes), f"Fissuras: {posicoes}"
        assert any(abs(p - 60.0) < 2.5 for p in posicoes), f"Fissuras: {posicoes}"

    def test_calibracao_lua_madeira_aplica_limiares(self):
        pytest.importorskip("lupa")
        from alakoro.processing.calibration import carrega_calibracao_lua

        cal = carrega_calibracao_lua(str(RAIZ / "examples" / "calibracao_mse_madeira.lua"))
        motor = MotorInferenciaMSE()
        aplicados = configura_motor(motor, cal)
        assert motor.JANELA_ESPACIAL_AE_M == 1.5
        assert motor.FAIXA_MODAL_HZ == (0.2, 35.0)
        assert motor.JANELA_MODAL_M is None  # 0 no Lua desativa a janela espacial
        assert motor.SNR_MIN_PICO_MODAL_DB == 12.0
        assert "JANELA_ESPACIAL_AE_M" in aplicados
