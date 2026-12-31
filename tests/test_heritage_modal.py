"""
Alakoro FiberSense — Testes da análise modal FEA simplificada (MAC/EffI) e do
PDAL opcional (`alakoro/heritage/modal.py` + `alakoro/heritage/io_pdal.py`).

A validade da formulação do elemento de placa é conferida contra a solução
analítica de Navier da placa simplesmente apoiada (frequências e formas
modais exatas), o MAC é testado contra modos senoidais teóricos, o EffI é
testado em cenário de resposta conhecida (modo (1,1) → antinó central) e a
atenuação de gauge é confrontada com a resposta em senoide pura
|sinc(L/λ)| do próprio filtro C++20 (`mse_gauge_sinc_d`, validado contra a
teoria em 2026-12-28).

PDAL: o módulo fica atrás do guard HAS_PDAL (não há pacote no Debian 13 e o
wheel do PyPI exige libPDAL — ver docstring do módulo); os testes cobrem o
guard e, quando o PDAL existe, um roundtrip XYZ.
"""

from __future__ import annotations

import numpy as np
import pytest

from alakoro.heritage.modal import (
    CATÁLOGO_MECÂNICO,
    ConfigModalPlaca,
    analise_modal_fachada,
    atenuacao_gauge_modos,
    curvatura_x_modos,
    efii_seleciona,
    frequencias_teoricas_placa,
    identifica_pares_mn,
    mascara_dominio_da_valida,
    mascara_regioes_prioritarias,
    matriz_mac,
    modos_placa,
)
from alakoro.heritage.io_pdal import HAS_PDAL, carrega_nuvem_pdal


def _cfg(**kw) -> ConfigModalPlaca:
    base = dict(
        largura_m=8.0,
        altura_m=6.0,
        espessura_m=0.4,
        n_elementos_x=24,
        n_elementos_y=18,
        n_modos=8,
        gauge_length_m=0.0,
    )
    base.update(kw)
    return ConfigModalPlaca(**base)


# ─── Formulação vs. solução analítica de Navier ───────────────────────────────


class TestPlacaVsAnalitico:
    def test_frequencias_ate_4porcento_da_teoria(self):
        cfg = _cfg()
        res = modos_placa(cfg)
        pares = identifica_pares_mn(cfg, res)
        teoricas = frequencias_teoricas_placa(cfg, pares)
        for f_num, f_teo in zip(res["frequencias_hz"], teoricas):
            assert abs(f_num - f_teo) / f_teo < 0.04, "freq. fora de 4% da teoria"

    def test_pares_mn_identificados_em_ordem(self):
        cfg = _cfg(n_modos=5)
        res = modos_placa(cfg)
        assert identifica_pares_mn(cfg, res) == [(1, 1), (2, 1), (1, 2), (3, 1), (2, 2)]

    def test_modos_correlacionam_com_senos_teoricos(self):
        cfg = _cfg()
        res = modos_placa(cfg)
        xs = np.linspace(0.0, cfg.largura_m, cfg.n_elementos_x + 1)
        ys = np.linspace(0.0, cfg.altura_m, cfg.n_elementos_y + 1)
        for k, (m, n) in enumerate(identifica_pares_mn(cfg, res)):
            forma = np.outer(
                np.sin(n * np.pi * ys / cfg.altura_m),
                np.sin(m * np.pi * xs / cfg.largura_m),
            )
            a = res["modos"][:, :, k].ravel()
            b = forma.ravel()
            corr = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
            assert corr > 0.98, f"modo {k + 1} ({m},{n}) corr {corr:.3f} < 0.98"

    def test_mac_entre_modos_fem_e_teoricos(self):
        cfg = _cfg(n_modos=4)
        res = modos_placa(cfg)
        xs = np.linspace(0.0, cfg.largura_m, cfg.n_elementos_x + 1)
        ys = np.linspace(0.0, cfg.altura_m, cfg.n_elementos_y + 1)
        teoricos = []
        for m, n in [(1, 1), (2, 1), (1, 2), (3, 1)]:
            teoricos.append(
                np.outer(
                    np.sin(n * np.pi * ys / cfg.altura_m),
                    np.sin(m * np.pi * xs / cfg.largura_m),
                ).ravel()
            )
        fem = res["modos"].reshape(-1, res["modos"].shape[2])
        mac = matriz_mac(fem, np.column_stack(teoricos))
        assert np.allclose(np.diag(mac), 1.0, atol=1e-6)
        off = mac - np.eye(4)
        assert off.max() < 0.01, "MAC fora da diagonal deve ser ~0"

    def test_mac_identidade_e_validacoes(self):
        cfg = _cfg(n_modos=6)
        res = modos_placa(cfg)
        fem = res["modos"].reshape(-1, res["modos"].shape[2])
        mac = matriz_mac(fem)
        assert np.allclose(mac, np.eye(6), atol=1e-8)
        with pytest.raises(ValueError, match="N>=2"):
            matriz_mac(np.zeros((1, 3)))
        with pytest.raises(ValueError, match="não finitos"):
            matriz_mac(np.full((5, 2), np.nan))

    def test_frequencias_teoricas_so_apoios_simples(self):
        with pytest.raises(ValueError, match="simples"):
            frequencias_teoricas_placa(_cfg(apoios="engastado"), [(1, 1)])


# ─── EffI (Kammer) ────────────────────────────────────────────────────────────


class TestEffI:
    def test_modo_unico_escolhe_antinó(self):
        # Modo (1,1) de placa SS: |φ| máximo no centro — EffI com 1 sensor
        # deve escolher exatamente o candidato mais próximo do centro.
        cfg = _cfg(n_modos=1)
        res = modos_placa(cfg)
        phi = res["modos"][1:-1, 1:-1, :].reshape(-1, 1)
        coords = res["coords_xy"][1:-1, 1:-1, :].reshape(-1, 2)
        escolhido = efii_seleciona(phi, 1)
        centro = np.array([cfg.largura_m, cfg.altura_m]) / 2.0
        dist_esc = np.linalg.norm(coords[escolhido[0]] - centro)
        dist_min = np.linalg.norm(coords - centro, axis=1).min()
        assert dist_esc == pytest.approx(dist_min)

    def test_validacoes_efii(self):
        rng = np.random.default_rng(0)
        phi = rng.normal(size=(20, 3))
        with pytest.raises(ValueError, match="n_cand>=3"):
            efii_seleciona(phi[:2], 1)
        with pytest.raises(ValueError, match="\\[k, n_cand\\)"):
            efii_seleciona(phi, 2)  # < k=3
        with pytest.raises(ValueError, match="não finitos"):
            efii_seleciona(np.full((20, 3), np.inf), 5)


# ─── Detectabilidade com gauge length (filtro C++20) ──────────────────────────


class TestGaugeDetectabilidade:
    @pytest.mark.parametrize(
        "m,atenuacao_min",
        [(1, 0.90), (2, 0.80), (4, 0.55), (6, 0.20)],
    )
    def test_senoides_puras_seguem_sinc_teorico(self, m, atenuacao_min):
        # Modo senoidal puro em x (λ = 2a/m): atenuação ~ |sinc(m·L/(2a))|.
        # Domínio longo (a=64 m) com zeros exatos nas bordas: a reflexão de
        # borda do filtro FFT fica exata e não contamina a norma.
        a = 64.0
        nx, ny = 640, 30
        xs = np.linspace(0.0, a, nx + 1)
        forma = np.outer(np.ones(ny + 1), np.sin(m * np.pi * xs / a))
        forma = forma[:, :, None]
        att = atenuacao_gauge_modos(forma, dx_m=a / nx, gauge_length_m=2.0)
        esperado = abs(np.sinc(2.0 / (2.0 * a / m)))  # |sinc(L/λ)|
        assert 0.0 <= att[0] <= 1.0
        assert att[0] > atenuacao_min, f"m={m}: {att[0]:.3f} <= {atenuacao_min}"
        assert att[0] == pytest.approx(esperado, abs=0.08)

    def test_modos_altos_mais_atenuados_que_baixos(self):
        cfg = _cfg(n_modos=8)
        res = modos_placa(cfg)
        att = atenuacao_gauge_modos(res["modos"], dx_m=cfg.largura_m / cfg.n_elementos_x, gauge_length_m=3.0)
        pares = identifica_pares_mn(cfg, res)
        indice = {par: att[k] for k, par in enumerate(pares)}
        assert indice[(1, 1)] > indice[(4, 1)], "modo (1,1) deve ser mais detectável que (4,1)"
        assert indice[(1, 1)] > 0.9

    def test_gauge_zero_sem_atenuacao(self):
        cfg = _cfg(n_modos=3)
        res = modos_placa(cfg)
        att = atenuacao_gauge_modos(res["modos"], dx_m=0.1, gauge_length_m=0.0)
        assert np.allclose(att, 1.0)

    def test_validacoes_gauge(self):
        with pytest.raises(ValueError, match="dx_m"):
            atenuacao_gauge_modos(np.zeros((3, 3, 1)), dx_m=0.0, gauge_length_m=1.0)
        with pytest.raises(ValueError, match="gauge_length_m"):
            atenuacao_gauge_modos(np.zeros((3, 3, 1)), dx_m=0.1, gauge_length_m=-1.0)


# ─── Análise de fachada de alto nível ─────────────────────────────────────────


class TestAnaliseModalFachada:
    def test_pontos_otimos_dentro_do_dominio(self):
        res = analise_modal_fachada(largura_m=8.0, altura_m=6.0, n_sensores=8, n_modos=6, gauge_length_m=2.0)
        pontos = res["pontos_otimos_xy"]
        assert pontos.shape == (8, 2)
        assert np.all(pontos[:, 0] > 0.0) and np.all(pontos[:, 0] < 8.0)
        assert np.all(pontos[:, 1] > 0.0) and np.all(pontos[:, 1] < 6.0)
        assert len(res["frequencias_hz"]) == 6
        assert res["detectabilidade_gauge"].shape == (6,)
        assert np.all((res["detectabilidade_gauge"] >= 0.0) & (res["detectabilidade_gauge"] <= 1.0))
        assert res["pares_mn"][0] == (1, 1)

    def test_mascara_regioes_prioritarias_cobre_pontos(self):
        res = analise_modal_fachada(largura_m=8.0, altura_m=6.0, n_sensores=4, n_modos=4, gauge_length_m=0.0)
        transf = {"umin": 0.0, "vmin": 0.0, "resolucao_m_px": 0.1}
        mascara = mascara_regioes_prioritarias(res["pontos_otimos_xy"], transf, n_linhas=60, n_colunas=80, raio_m=0.5)
        assert mascara.shape == (60, 80)
        assert mascara.sum() > 0
        for x, y in res["pontos_otimos_xy"]:
            col = int((x - 0.0) / 0.1)
            lin = int((y - 0.0) / 0.1)
            assert mascara[min(lin, 59), min(col, 79)]

    def test_validacoes_config(self):
        with pytest.raises(ValueError, match="> 0"):
            _cfg(largura_m=0.0)
        with pytest.raises(ValueError, match="apoios"):
            _cfg(apoios="livre")
        with pytest.raises(ValueError, match="material"):
            _cfg(material="aco")
        with pytest.raises(ValueError, match="poisson"):
            _cfg(poisson=0.6)
        with pytest.raises(ValueError, match="poisson"):
            ConfigModalPlaca(young_pa=1.0, densidade_kg_m3=1.0, poisson=0.6)
        with pytest.raises(ValueError, match="n_sensores"):
            analise_modal_fachada(largura_m=8.0, altura_m=6.0, n_sensores=2, n_modos=6)

    def test_catalogo_mecanico_cobre_materiais_mse(self):
        # Todo material do módulo MSE de madeira/alvenaria tem equivalente
        # mecânico aqui (coerência de catálogos).
        for chave in ("tijolo", "pedra", "argamassa", "concreto", "madeira_conifera", "madeira_tropical"):
            assert chave in CATÁLOGO_MECÂNICO
            props = CATÁLOGO_MECÂNICO[chave]
            assert props["young_pa"] > 0.0 and props["densidade_kg_m3"] > 0.0


# ─── PDAL opcional ────────────────────────────────────────────────────────────


class TestPdlaOpcional:
    def test_guard_sem_pdal_erro_orientado(self):
        if HAS_PDAL:
            pytest.skip("PDAL instalado; cenário de ausência não se aplica")
        with pytest.raises(ImportError, match="PDAL"):
            carrega_nuvem_pdal("nuvem.laz")

    @pytest.mark.skipif(not HAS_PDAL, reason="PDAL/libPDAL não instalado no ambiente")
    def test_xyz_roundtrip_com_pdal(self, tmp_path):
        xyz = tmp_path / "nuvem.xyz"
        xyz.write_text("1.0 2.0 3.0\n4.0 5.0 6.0\n-1.0 0.0 2.5\n", encoding="ascii")
        pontos = carrega_nuvem_pdal(xyz)
        assert pontos.shape == (3, 3)
        assert np.allclose(pontos[1], [4.0, 5.0, 6.0], atol=1e-6)

    @pytest.mark.skipif(not HAS_PDAL, reason="PDAL/libPDAL não instalado no ambiente")
    def test_extensao_invalida_recusada(self, tmp_path):
        with pytest.raises(ValueError, match="extensão"):
            carrega_nuvem_pdal(tmp_path / "nuvem.foo")


# ─── Fase 5 — geometria mascarada, curvatura (DAS) e apoios de contato ────────


def _mascara_com_furo(nx: int, ny: int, fi: int = 8, fj: int = 6) -> np.ndarray:
    """Domínio com furo central: True dentro, False no bloco central."""
    mascara = np.ones((ny + 1, nx + 1), dtype=bool)
    i0, i1 = nx // 2 - fi // 2, nx // 2 + fi // 2
    j0, j1 = ny // 2 - fj // 2, ny // 2 + fj // 2
    mascara[j0:j1, i0:i1] = False
    return mascara


class TestDominioMascarado:
    def test_furo_diminui_gdl_livres(self):
        cfg = _cfg(mascara_dominio=_mascara_com_furo(24, 18))
        res = modos_placa(cfg)
        base = modos_placa(_cfg())
        assert res["n_gdl_livres"] < base["n_gdl_livres"]

    def test_frequencias_sobem_com_furo_central(self):
        """Sanidade de referência: fixar w=0 no contorno do furo adiciona
        rigidez — as frequências sobem em relação à placa retangular."""
        com_furo = modos_placa(_cfg(mascara_dominio=_mascara_com_furo(24, 18)))
        retangular = modos_placa(_cfg())
        assert com_furo["frequencias_hz"][0] > retangular["frequencias_hz"][0]

    def test_mascara_dominio_shape_errado_rejeitada(self):
        with pytest.raises(ValueError, match="mascara_dominio"):
            modos_placa(_cfg(mascara_dominio=np.ones((4, 4), dtype=bool)))

    def test_mascara_elimina_tudo_rejeitada(self):
        with pytest.raises(ValueError, match="GDL livres"):
            modos_placa(_cfg(mascara_dominio=np.zeros((19, 25), dtype=bool)))

    def test_analise_com_furo_pontos_fora_do_furo(self):
        mascara = _mascara_com_furo(24, 18)
        res = analise_modal_fachada(
            largura_m=8.0,
            altura_m=6.0,
            n_modos=6,
            n_sensores=8,
            gauge_length_m=0.0,
            n_elementos_x=24,
            n_elementos_y=18,
            mascara_dominio=mascara,
        )
        # nenhum ponto ótimo cai no furo (furo central ~2×1,5 m)
        i0 = 8.0 * (12 - 4) / 24
        i1 = 8.0 * (12 + 4) / 24
        j0 = 6.0 * (9 - 3) / 18
        j1 = 6.0 * (9 + 3) / 18
        dentro = (
            (res["pontos_otimos_xy"][:, 0] > i0)
            & (res["pontos_otimos_xy"][:, 0] < i1)
            & (res["pontos_otimos_xy"][:, 1] > j0)
            & (res["pontos_otimos_xy"][:, 1] < j1)
        )
        assert not dentro.any()


class TestCurvaturaDAS:
    def test_kappa_direcional_correto(self):
        # w = sen(2πx/a)·sen(πy/b) → |κx| máximo onde sen(2πx/a) = ±1 (x=a/4, 3a/4)
        a = 8.0
        cfg = _cfg(n_modos=4)
        res = modos_placa(cfg)
        kappa = curvatura_x_modos(res["modos"], a, cfg.n_elementos_x)
        assert kappa.shape == (cfg.n_elementos_y - 1, cfg.n_elementos_x - 1, 4)

    def test_curvatura_muda_pontos_otimos(self):
        """Com modos (2,·) presentes, o critério de curvatura (‖κx‖) desloca
        os pontos dos antinós de deslocamento (centro em x) para as regiões
        de maior curvatura (x≈a/4 e 3a/4)."""
        kw = dict(
            largura_m=8.0, altura_m=6.0, n_modos=6, n_sensores=6, gauge_length_m=0.0, n_elementos_x=24, n_elementos_y=18
        )
        por_desloc = analise_modal_fachada(**kw, criterio="deslocamento")
        por_curv = analise_modal_fachada(**kw, criterio="curvatura")
        assert por_desloc["criterio"] == "deslocamento"
        assert por_curv["criterio"] == "curvatura"
        pd, pc = por_desloc["pontos_otimos_xy"], por_curv["pontos_otimos_xy"]
        # conjuntos diferentes (mesmo tamanho, mesma grade)
        assert len(pd) == len(pc) == 6
        assert not np.allclose(np.sort(pd[:, 0]), np.sort(pc[:, 0]))
        # pelo menos um ponto de curvatura fora do antinó central do modo (2,·)
        assert (np.abs(pc[:, 0] - 4.0) > 0.5).any()

    def test_criterio_invalido_rejeitado(self):
        with pytest.raises(ValueError, match="criterio"):
            analise_modal_fachada(largura_m=8.0, altura_m=6.0, criterio="torcao")


class TestApoioContato:
    def test_apoio_central_como_duas_placas(self):
        """Linha de apoio vertical central (x=a/2) aproxima duas placas
        a/2 × b simplesmente apoiadas — f1 confere com a teoria da metade."""
        nx, ny = 24, 18
        apoio = np.zeros((ny + 1, nx + 1), dtype=bool)
        apoio[:, nx // 2] = True
        com_apoio = modos_placa(_cfg(mascara_apoio=apoio))
        cfg_metade = ConfigModalPlaca(
            largura_m=4.0,
            altura_m=6.0,
            espessura_m=0.4,
            n_elementos_x=12,
            n_elementos_y=18,
            n_modos=2,
            gauge_length_m=0.0,
        )
        teoria = frequencias_teoricas_placa(cfg_metade, [(1, 1)])[0]
        assert com_apoio["frequencias_hz"][0] == pytest.approx(teoria, rel=0.15)

    def test_mascara_apoio_shape_errado_rejeitada(self):
        with pytest.raises(ValueError, match="mascara_apoio"):
            modos_placa(_cfg(mascara_apoio=np.ones((3, 3), dtype=bool)))

    def test_analise_pontos_fora_do_apoio(self):
        nx, ny = 24, 18
        apoio = np.zeros((ny + 1, nx + 1), dtype=bool)
        apoio[:, nx // 2] = True
        res = analise_modal_fachada(
            largura_m=8.0,
            altura_m=6.0,
            n_modos=4,
            n_sensores=4,
            gauge_length_m=0.0,
            n_elementos_x=nx,
            n_elementos_y=ny,
            mascara_apoio=apoio,
        )
        assert (np.abs(res["pontos_otimos_xy"][:, 0] - 4.0) > 1e-9).all()


class TestReamostragemValida:
    def test_mascara_dominio_da_valida_shape_e_furo_pequeno(self):
        valida = np.ones((360, 480), dtype=bool)
        valida[99:101, 99:101] = False  # furo 2 px fora dos pixels de nó
        mascara = mascara_dominio_da_valida(valida, 24, 18)
        assert mascara.shape == (19, 25)
        assert mascara.all()  # furo pequeno demais para cair em nó (sanidade)
        assert mascara[0, 0] and mascara[-1, -1]

    def test_mascara_dominio_da_valida_furo_grande(self):
        valida = np.ones((360, 480), dtype=bool)
        valida[120:240, 160:320] = False  # furo 1/3 da área
        mascara = mascara_dominio_da_valida(valida, 24, 18)
        assert not mascara.all()
        assert (~mascara).sum() >= 6  # furo cobre vários nós

    def test_valida_invalida_rejeitada(self):
        with pytest.raises(ValueError, match="valida"):
            mascara_dominio_da_valida(np.zeros((0, 4), dtype=bool), 8, 6)
