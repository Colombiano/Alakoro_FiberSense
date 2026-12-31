"""
Alakoro FiberSense — Testes da integração heritage → MSE: conversão da rota
planejada (polilinha [m]) em `GeometriaEstrutura` (trechos por material e
orientação, exposição ponderada pela criticidade) e geração do cenário Lua
consumido por `alakoro.mse.cenarios.carrega_cenario_lua` (roundtrip via lupa).

Inclui ainda um teste de ponta a ponta da etapa 2: ortofoto sintética com
fissura → criticidade → rota do núcleo C++20 → geometria MSE → cenário Lua.
"""

from __future__ import annotations

import numpy as np
import pytest

from alakoro.heritage.mse_integracao import gera_cenario_lua, rota_para_geometria

GSD = 0.05  # [m/pixel] dos mapas sintéticos


def _polilinha_em_l():
    """L de vértices (0,0) → (3,0) → (3,4) [m]; comprimento real = 7 m."""
    return np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])


def _mapa_material_misto():
    """Metade esquerda 'tijolo', metade direita 'pedra' (corte em x = 2 m)."""
    mapa = np.full((200, 200), "tijolo", dtype="<U8")
    mapa[:, int(2.0 / GSD) :] = "pedra"  # noqa: E203
    return mapa


class TestRotaParaGeometria:
    def test_polilinha_em_l_comprimento_e_soma_dos_trechos(self):
        geometria = rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=_mapa_material_misto(),
            gsd_m_px=GSD,
            passo_m=0.5,
        )
        assert geometria.comprimento_fibra_m == pytest.approx(7.0, rel=0.01)
        soma = sum(t.fim_m - t.inicio_m for t in geometria.trechos)
        assert soma == pytest.approx(geometria.comprimento_fibra_m, rel=0.01)
        assert geometria.trechos[0].inicio_m == pytest.approx(0.0)
        assert geometria.trechos[-1].fim_m == pytest.approx(7.0, rel=0.01)

    def test_mudanca_de_material_gera_dois_trechos(self):
        geometria = rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=_mapa_material_misto(),
            gsd_m_px=GSD,
            passo_m=0.5,
        )
        assert len(geometria.trechos) == 2
        t0, t1 = geometria.trechos
        # Segmento 1 (0→3,0) com meio em x=1.5 m → tijolo; horizontal → longitudinal.
        assert (t0.inicio_m, t0.fim_m) == (pytest.approx(0.0), pytest.approx(3.0))
        assert t0.material == "tijolo"
        assert t0.orientacao == "longitudinal"
        # Segmento 2 (3,0→3,4) com meio em x=3 m → pedra; vertical → transversal.
        assert (t1.inicio_m, t1.fim_m) == (pytest.approx(3.0), pytest.approx(7.0))
        assert t1.material == "pedra"
        assert t1.orientacao == "transversal"

    def test_classificacao_de_orientacao_por_octante(self):
        casos = [
            ((0.0, 0.0), (2.0, 0.0), "longitudinal"),  # 0°
            ((0.0, 0.0), (0.0, 2.0), "transversal"),  # 90°
            ((0.0, 0.0), (2.0, 2.0), "diagonal"),  # 45°
            ((0.0, 0.0), (2.0, 0.9), "diagonal"),  # ~24°
            ((0.0, 0.0), (-2.0, 0.1), "longitudinal"),  # ~177° → 3°
        ]
        for p0, p1, esperado in casos:
            (trecho,) = rota_para_geometria(
                np.array([p0, p1]),
                mapa_material=None,
                gsd_m_px=GSD,
                passo_m=0.5,
            ).trechos
            assert trecho.orientacao == esperado, f"{p0}->{p1}: {trecho.orientacao}"

    def test_criticidade_elevada_aumenta_a_exposicao_do_trecho(self):
        criticidade = np.zeros((200, 200))
        # Alta criticidade cobrindo só o braço vertical (x em [3, 4) m); o
        # braço horizontal (x < 3 m, amostras até 2,875 m) fica zerado.
        criticidade[:, int(3.0 / GSD) : int(4.0 / GSD)] = 0.8  # noqa: E203
        geometria = rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=_mapa_material_misto(),
            gsd_m_px=GSD,
            passo_m=0.25,
            mapa_criticidade=criticidade,
        )
        t0, t1 = geometria.trechos
        assert t0.exposicao == pytest.approx(1.0, abs=1e-9)  # sem criticidade
        assert t1.exposicao == pytest.approx(1.0 + 0.8, abs=0.1)  # zona crítica
        assert t1.exposicao > 1.0

    def test_ganho_de_exposicao_escala_a_contribuicao(self):
        criticidade = np.ones((200, 200)) * 0.5
        suave = rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=None,
            gsd_m_px=GSD,
            passo_m=0.5,
            mapa_criticidade=criticidade,
            ganho_exposicao=1.0,
        )
        forte = rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=None,
            gsd_m_px=GSD,
            passo_m=0.5,
            mapa_criticidade=criticidade,
            ganho_exposicao=2.0,
        )
        assert suave.trechos[0].exposicao == pytest.approx(1.5, abs=1e-9)
        assert forte.trechos[0].exposicao == pytest.approx(2.0, abs=1e-9)

    def test_sem_mapa_de_material_usa_material_padrao(self):
        geometria = rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=None,
            gsd_m_px=GSD,
            passo_m=0.5,
            material_padrao="madeira_tropical",
        )
        assert all(t.material == "madeira_tropical" for t in geometria.trechos)

    def test_sem_mapas_tem_exposicao_unitica(self):
        geometria = rota_para_geometria(_polilinha_em_l(), mapa_material=None, gsd_m_px=GSD, passo_m=0.5)
        assert all(t.exposicao == pytest.approx(1.0) for t in geometria.trechos)
        assert all(t.material is None for t in geometria.trechos)

    def test_profundidade_posicoes_e_preenchida(self):
        profundidade = np.linspace(0.01, 0.05, 70)
        geometria = rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=None,
            gsd_m_px=GSD,
            passo_m=0.5,
            profundidade_posicoes=profundidade,
        )
        assert geometria.profundidade_posicoes is not None
        assert np.allclose(geometria.profundidade_posicoes, profundidade)

    def test_muitos_segmentos_mesmo_material_e_agrupados(self):
        pontos = np.array([[float(i), 0.0] for i in range(11)])  # 10 colinear
        geometria = rota_para_geometria(
            pontos,
            mapa_material=None,
            gsd_m_px=GSD,
            passo_m=0.5,
            material_padrao="tijolo",
        )
        assert len(geometria.trechos) == 1
        assert geometria.comprimento_fibra_m == pytest.approx(10.0)
        assert geometria.trechos[0].fim_m == pytest.approx(10.0)

    @pytest.mark.parametrize(
        "pontos,gsd,passo",
        [
            (np.array([[0.0, 0.0]]), GSD, 0.5),  # ponto único
            (np.zeros((4, 3)), GSD, 0.5),  # 3 colunas
            (np.array([[0.0, 0.0], [np.nan, 1.0]]), GSD, 0.5),  # NaN (CL-01)
            (_polilinha_em_l(), 0.0, 0.5),  # GSD inválido
            (_polilinha_em_l(), GSD, -0.5),  # passo inválido
        ],
    )
    def test_entradas_invalidas_rejeitadas(self, pontos, gsd, passo):
        with pytest.raises(ValueError):
            rota_para_geometria(pontos, gsd_m_px=gsd, passo_m=passo)

    def test_mapa_3d_rejeitado(self):
        with pytest.raises(ValueError, match="2D"):
            rota_para_geometria(
                _polilinha_em_l(),
                mapa_material=np.zeros((10, 10, 2)),
                gsd_m_px=GSD,
                passo_m=0.5,
            )


class TestGeraCenarioLua:
    def _geometria(self, com_profundidade=True):
        profundidade = np.linspace(0.01, 0.03, 28) if com_profundidade else None
        return rota_para_geometria(
            _polilinha_em_l(),
            mapa_material=_mapa_material_misto(),
            gsd_m_px=GSD,
            passo_m=0.5,
            profundidade_posicoes=profundidade,
        )

    def test_roundtrip_lua_geometria_identica(self):
        pytest.importorskip("lupa")
        from alakoro.mse.cenarios import carrega_cenario_lua, constroi_geometria

        geometria = self._geometria()
        codigo = gera_cenario_lua(geometria, aquisicao={"n_posicoes": 28})
        cenario = carrega_cenario_lua(lua=codigo)
        assert set(cenario) >= {"geometria", "aquisicao", "material", "fissuras", "gerador"}

        reconstruida = constroi_geometria(cenario["geometria"])
        assert reconstruida.comprimento_fibra_m == pytest.approx(geometria.comprimento_fibra_m)
        assert len(reconstruida.trechos) == len(geometria.trechos)
        for esperado, obtido in zip(geometria.trechos, reconstruida.trechos):
            assert obtido.inicio_m == pytest.approx(esperado.inicio_m)
            assert obtido.fim_m == pytest.approx(esperado.fim_m)
            assert obtido.exposicao == pytest.approx(esperado.exposicao)
            assert obtido.material == esperado.material
            assert obtido.orientacao == esperado.orientacao
        assert np.allclose(reconstruida.profundidade_posicoes, geometria.profundidade_posicoes)
        assert cenario["aquisicao"]["n_posicoes"] == 28

    def test_aquisicao_default_e_blocos_opcionais(self):
        pytest.importorskip("lupa")
        from alakoro.mse.cenarios import carrega_cenario_lua

        codigo = gera_cenario_lua(self._geometria(com_profundidade=False))
        cenario = carrega_cenario_lua(lua=codigo)
        assert cenario["aquisicao"]["passo_espacial_m"] == pytest.approx(0.25)
        assert cenario["aquisicao"]["duracao_s"] == pytest.approx(86400.0)
        # tabela Lua vazia converte em lista vazia via tabela_para_dict
        assert len(cenario["material"]) == 0
        assert len(cenario["fissuras"]) == 0
        assert cenario["gerador"]["tipo"] == "cenario_fissura_multimodal"
        assert "profundidade_posicoes" not in cenario["geometria"]

    def test_materiais_fissuras_e_gerador_customizados(self):
        pytest.importorskip("lupa")
        from alakoro.mse.cenarios import carrega_cenario_lua

        codigo = gera_cenario_lua(
            self._geometria(com_profundidade=False),
            aquisicao={"n_posicoes": 28, "fs_das_hz": 2000.0},
            materiais={"coef_expansao_termica": 5.6e-6},
            fissuras=[{"posicao_m": 2.0, "abertura_mm": 0.5}],
            gerador={"tipo": "cenario_igreja_colonial_mista", "posicao_fissura_alvenaria_m": 2.0},
        )
        cenario = carrega_cenario_lua(lua=codigo)
        assert cenario["material"]["coef_expansao_termica"] == pytest.approx(5.6e-6)
        assert cenario["fissuras"][0]["posicao_m"] == pytest.approx(2.0)
        assert cenario["fissuras"][0]["abertura_mm"] == pytest.approx(0.5)
        assert cenario["gerador"]["tipo"] == "cenario_igreja_colonial_mista"
        assert cenario["aquisicao"]["fs_das_hz"] == pytest.approx(2000.0)

    def test_script_lua_termina_com_return(self):
        codigo = gera_cenario_lua(self._geometria(com_profundidade=False))
        assert codigo.rstrip().endswith("}")
        assert "return {" in codigo


class TestPipelineEtapa2PontaAPonta:
    def test_ortofoto_com_fissura_ate_cenario_mse(self):
        pytest.importorskip("lupa")
        from alakoro.heritage.criticidade import combina_criticidade
        from alakoro.heritage.deteccao import detecta_fissuras
        from alakoro.heritage.planejamento import (
            ConfigPlanejamentoHeranca,
            planejar_instalacao,
        )
        from alakoro.mse.cenarios import carrega_cenario_lua, constroi_geometria

        # Ortofoto 40×60 sintética com fissura vertical na coluna 40.
        rng = np.random.default_rng(3)
        imagem = np.clip(0.85 + 0.02 * rng.standard_normal((40, 60)), 0.0, 1.0)
        imagem[5:36, 40] = 0.2
        gsd_m_px = 0.01
        deteccao = detecta_fissuras(imagem, gsd_m_px)
        assert deteccao["mascara"][20, 40]

        # Criticidade = densidade (fissura dominante); rota C++20 sobre ela.
        criticidade = combina_criticidade(densidade=deteccao["densidade"], orientacao_rad=deteccao["orientacao_rad"])
        resposta = planejar_instalacao(
            criticidade,
            origem=(20, 2),
            destino=(20, 57),
            config=ConfigPlanejamentoHeranca(passo_m=gsd_m_px, peso_criticidade=0.9, comprimento_max_m=10.0),
        )

        # Rota [m] → GeometriaEstrutura → cenário Lua → de volta.
        pontos_m = resposta["pontos_m"]
        comprimento_mapa_m = pontos_m.shape[0] * gsd_m_px
        mapa = np.full(
            (int(comprimento_mapa_m / gsd_m_px) + 2, int(comprimento_mapa_m / gsd_m_px) + 2),
            "tijolo",
            dtype="<U8",
        )
        geometria = rota_para_geometria(
            pontos_m,
            mapa_material=mapa,
            gsd_m_px=gsd_m_px,
            passo_m=0.05,
            mapa_criticidade=criticidade,
        )
        assert geometria.comprimento_fibra_m == pytest.approx(resposta["comprimento_m"], rel=0.01)
        assert geometria.trechos[0].inicio_m == pytest.approx(0.0)
        assert geometria.trechos[-1].fim_m == pytest.approx(geometria.comprimento_fibra_m, rel=0.01)

        codigo = gera_cenario_lua(geometria)
        cenario = carrega_cenario_lua(lua=codigo)
        reconstruida = constroi_geometria(cenario["geometria"])
        assert len(reconstruida.trechos) == len(geometria.trechos)
        assert reconstruida.comprimento_fibra_m == pytest.approx(geometria.comprimento_fibra_m)
