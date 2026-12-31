"""
Testes da inversão térmica DTS (Fase 7, achado F-01) e da integração ao
DTSThermalProcessor. Cenário de sanidade: poço sintético com 3 intervalos
perfurados (30/45/60 m), malha z0=10 m, n_z=101, dz=0.5 m, α=1e-6 m²/s,
dt=60 s, 120 passos, observações nos passos [30, 60, 90, 119].
"""

from pathlib import Path

import numpy as np
import pytest

from alakoro.processing import dts_inversion
from alakoro.processing.dts_inversion import (
    aplica_operador_g,
    carrega_config_inversao,
    curva_l,
    inversao_tikhonov,
    invert_thermal_flow_profile,
    modelo_direto_1d,
    monta_operador_g,
)
from alakoro.processing.dts_processor import DTSThermalProcessor

CAMINHO_LUA = Path(__file__).resolve().parent.parent / "examples" / "inversao_dts.lua"

# Cenário de sanidade compartilhado pelos testes
Z0_M = 10.0
N_Z = 101
DZ_M = 0.5
ALPHA = 1e-6
DT_S = 60.0
N_PASSOS = 120
OBS = [30, 60, 90, 119]
CENTROS = [30.0, 45.0, 60.0]
MEIAS = [1.0, 1.0, 1.0]
M_VERDADE = np.array([1.0, 0.4, 0.7])


def _G():
    return monta_operador_g(Z0_M, N_Z, DZ_M, ALPHA, DT_S, N_PASSOS, CENTROS, MEIAS, OBS)


def _d():
    return aplica_operador_g(_G(), M_VERDADE)


def _kwargs_inversao():
    return dict(
        z0_m=Z0_M,
        n_z=N_Z,
        dz_m=DZ_M,
        alpha_m2_s=ALPHA,
        dt_s=DT_S,
        n_passos=N_PASSOS,
        intervalos=list(zip(CENTROS, MEIAS)),
        indices_observacao=OBS,
    )


class TestModeloDireto:
    def test_shape_e_energia_nao_negativa(self):
        T = modelo_direto_1d(
            Z0_M,
            N_Z,
            DZ_M,
            ALPHA,
            DT_S,
            N_PASSOS,
            CENTROS,
            MEIAS,
            M_VERDADE,
            OBS,
        )
        assert T.shape == (len(OBS), N_Z)
        assert np.all(np.isfinite(T))
        # fontes positivas -> temperaturas não-negativas (máximo princípio)
        assert np.all(T >= 0.0)

    def test_neumann_sem_fonte_permance_zero(self):
        # Sem força (s=0) e CI nula, o perfil permanece 0 em todos os passos:
        # não há fluxo através das fronteiras (Neumann homogêneo).
        T = modelo_direto_1d(
            Z0_M,
            N_Z,
            DZ_M,
            ALPHA,
            DT_S,
            N_PASSOS,
            CENTROS,
            MEIAS,
            np.zeros(3),
            OBS,
        )
        assert T.shape == (len(OBS), N_Z)
        assert np.all(T == 0.0)

    def test_pico_temperatura_perto_da_fonte(self):
        T = modelo_direto_1d(Z0_M, N_Z, DZ_M, ALPHA, DT_S, N_PASSOS, [45.0], [1.0], [1.0], [119])
        profundidades = Z0_M + np.arange(N_Z) * DZ_M
        idx_fonte = int(np.argmin(np.abs(profundidades - 45.0)))
        idx_pico = int(np.argmax(T[-1]))
        assert abs(idx_pico - idx_fonte) <= 2


class TestMontaOperadorEAplica:
    def test_shape_e_linearidade(self):
        G = _G()
        assert G.shape == (len(OBS) * N_Z, len(CENTROS))
        m1 = np.array([1.0, 0.0, 0.0])
        m2 = np.array([0.0, 0.5, 0.0])
        d1 = aplica_operador_g(G, m1)
        d2 = aplica_operador_g(G, m2)
        # linearidade: G·(m1 + m2) = G·m1 + G·m2
        assert np.allclose(aplica_operador_g(G, m1 + m2), d1 + d2)
        # a coluna j é a resposta à fonte unitária j (igual ao forward model)
        T_unit = modelo_direto_1d(Z0_M, N_Z, DZ_M, ALPHA, DT_S, N_PASSOS, CENTROS, MEIAS, m1, OBS)
        assert np.allclose(d1, T_unit.reshape(-1))

    def test_aplica_valida_shapes(self):
        G = _G()
        with pytest.raises(ValueError, match="n_fontes"):
            aplica_operador_g(G, np.array([1.0, 2.0]))


class TestInversaoSemRuido:
    def test_erro_relativo_menor_1_porcento(self):
        d = _d()
        resultado = invert_thermal_flow_profile(d, **_kwargs_inversao())
        m_hat = resultado["forcas"]
        assert m_hat.shape == M_VERDADE.shape
        erro = np.linalg.norm(m_hat - M_VERDADE) / np.linalg.norm(M_VERDADE)
        assert erro < 0.01

    def test_residuo_desprezivel(self):
        # sem ruído e λ pequeno, as equações normais reproduzem d exatamente
        d = _d()
        m_hat = inversao_tikhonov(_G(), d, 1e-6)
        residuo = np.linalg.norm(_G() @ m_hat - d)
        assert residuo / np.linalg.norm(d) < 1e-6

    def test_chaves_do_resultado(self):
        d = _d()
        resultado = invert_thermal_flow_profile(d, **_kwargs_inversao())
        for chave in (
            "forcas",
            "lambda_otimo",
            "indice_lambda_otimo",
            "lambdas",
            "rho",
            "eta",
            "curvaturas",
            "G",
            "metadados",
        ):
            assert chave in resultado
        assert 0 <= resultado["indice_lambda_otimo"] < resultado["lambdas"].size
        assert resultado["lambdas"].size == 40
        assert resultado["metadados"]["backend"] in ("cpp", "numpy")


class TestInversaoComRuido:
    def test_sinais_e_erro_menor_5_porcento(self):
        d = _d()
        rng = np.random.default_rng(42)
        sigma = 0.01 * float(np.max(np.abs(d)))
        d_ruido = d + sigma * rng.standard_normal(d.size)
        resultado = invert_thermal_flow_profile(d_ruido, **_kwargs_inversao())
        m_hat = resultado["forcas"]
        assert np.all(np.sign(m_hat) == np.sign(M_VERDADE))
        erro = np.linalg.norm(m_hat - M_VERDADE) / np.linalg.norm(M_VERDADE)
        assert erro < 0.05

    def test_lambda_otimo_dentro_da_faixa(self):
        d = _d()
        rng = np.random.default_rng(7)
        sigma = 0.01 * float(np.max(np.abs(d)))
        d_ruido = d + sigma * rng.standard_normal(d.size)
        kwargs = _kwargs_inversao()
        kwargs["faixa_lambda"] = (1e-4, 1e2)
        resultado = invert_thermal_flow_profile(d_ruido, **kwargs)
        assert np.isfinite(resultado["lambda_otimo"])
        assert 1e-4 <= resultado["lambda_otimo"] <= 1e2
        assert resultado["lambdas"][resultado["indice_lambda_otimo"]] == pytest.approx(resultado["lambda_otimo"])

    def test_rho_nao_decresce_eta_nao_cresce(self):
        # Convenção clássica da curva L (Hansen 1992): ρ = ‖Gmλ−d‖₂ piora
        # (não-decresce) e η = ‖Lmλ‖₂ não-cresce quando λ aumenta. Sem ruído
        # a monotonicidade é estrita ao longo de toda a grade.
        d = _d()
        G = _G()
        lambdas = np.logspace(-8, 4, 40)
        saida = curva_l(G, d, lambdas)
        assert saida["lambdas"].shape == (40,)
        assert saida["rho"].shape == (40,)
        assert saida["eta"].shape == (40,)
        assert saida["curvaturas"].shape == (40,)
        assert np.all(np.diff(saida["rho"]) >= 0.0)
        assert np.all(np.diff(saida["eta"]) <= 0.0)
        # extremos da curvatura são zero e o índice ótimo é interior
        assert saida["curvaturas"][0] == 0.0
        assert saida["curvaturas"][-1] == 0.0
        assert 0 < saida["indice_otimo"] < 39
        assert saida["curvaturas"][saida["indice_otimo"]] == pytest.approx(np.max(saida["curvaturas"]))

    def test_curva_l_com_ruido_lambda_otimo_finito_e_na_faixa(self):
        d = _d()
        G = _G()
        rng = np.random.default_rng(11)
        sigma = 0.01 * float(np.max(np.abs(d)))
        d_ruido = d + sigma * rng.standard_normal(d.size)
        lambdas = np.logspace(-4, 2, 40)
        saida = curva_l(G, d_ruido, lambdas)
        indice = saida["indice_otimo"]
        assert np.isfinite(saida["lambdas"][indice])
        assert 1e-4 <= saida["lambdas"][indice] <= 1e2
        assert saida["curvaturas"][indice] == pytest.approx(np.max(saida["curvaturas"]))


class TestParidadeCppNumpy:
    def test_mesmo_resultado_com_fallback_numpy(self, monkeypatch):
        d = _d()
        kwargs = _kwargs_inversao()
        esperado = invert_thermal_flow_profile(d, **kwargs)["forcas"]
        monkeypatch.setattr(dts_inversion, "_CPP_INVERSAO_DISPONIVEL", False)
        obtido = invert_thermal_flow_profile(d, **kwargs)["forcas"]
        assert np.allclose(obtido, esperado, atol=1e-8)

    def test_forward_model_fallback_numpy(self, monkeypatch):
        monkeypatch.setattr(dts_inversion, "_CPP_INVERSAO_DISPONIVEL", False)
        T_cpp = modelo_direto_1d(Z0_M, N_Z, DZ_M, ALPHA, DT_S, N_PASSOS, CENTROS, MEIAS, M_VERDADE, OBS)
        monkeypatch.setattr(dts_inversion, "_CPP_INVERSAO_DISPONIVEL", True)
        T_np = modelo_direto_1d(Z0_M, N_Z, DZ_M, ALPHA, DT_S, N_PASSOS, CENTROS, MEIAS, M_VERDADE, OBS)
        assert np.allclose(T_np, T_cpp, atol=1e-10)

    def test_monta_g_fallback_numpy(self, monkeypatch):
        G_cpp = _G()
        monkeypatch.setattr(dts_inversion, "_CPP_INVERSAO_DISPONIVEL", False)
        G_np = monta_operador_g(Z0_M, N_Z, DZ_M, ALPHA, DT_S, N_PASSOS, CENTROS, MEIAS, OBS)
        assert np.allclose(G_np, G_cpp, atol=1e-10)

    def test_curva_l_fallback_numpy(self, monkeypatch):
        d = _d()
        G = _G()
        lambdas = np.logspace(-4, 2, 12)
        esperado = curva_l(G, d, lambdas)
        monkeypatch.setattr(dts_inversion, "_CPP_INVERSAO_DISPONIVEL", False)
        obtido = curva_l(G, d, lambdas)
        assert np.allclose(obtido["rho"], esperado["rho"], atol=1e-8)
        assert np.allclose(obtido["eta"], esperado["eta"], atol=1e-8)
        assert obtido["indice_otimo"] == esperado["indice_otimo"]


class TestDiffOrders:
    @pytest.mark.parametrize("ordem", [0, 1, 2])
    def test_diff_orders_0_1_2_rodando(self, ordem):
        d = _d()
        kwargs = _kwargs_inversao()
        kwargs["diff_order"] = ordem
        kwargs["n_lambdas"] = 10
        resultado = invert_thermal_flow_profile(d, **kwargs)
        assert resultado["forcas"].shape == (3,)
        assert resultado["metadados"]["diff_order"] == ordem

    @pytest.mark.parametrize("ordem", [0, 1, 2])
    def test_tikhonov_direto_diff_orders(self, ordem):
        d = _d()
        m = inversao_tikhonov(_G(), d, 1e-3, diff_order=ordem)
        assert m.shape == (3,)
        assert np.all(np.isfinite(m))


class TestValidacoes:
    def test_dz_nao_positivo(self):
        with pytest.raises(ValueError, match="dz_m"):
            modelo_direto_1d(
                Z0_M,
                N_Z,
                0.0,
                ALPHA,
                DT_S,
                N_PASSOS,
                CENTROS,
                MEIAS,
                M_VERDADE,
                OBS,
            )

    def test_alpha_nao_positivo(self):
        with pytest.raises(ValueError, match="alpha_m2_s"):
            modelo_direto_1d(
                Z0_M,
                N_Z,
                DZ_M,
                -1e-6,
                DT_S,
                N_PASSOS,
                CENTROS,
                MEIAS,
                M_VERDADE,
                OBS,
            )

    def test_observacao_fora_do_range(self):
        with pytest.raises(ValueError, match="indices_observacao"):
            modelo_direto_1d(
                Z0_M,
                N_Z,
                DZ_M,
                ALPHA,
                DT_S,
                N_PASSOS,
                CENTROS,
                MEIAS,
                M_VERDADE,
                [30, 60, 90, 120],
            )

    def test_intervalos_vazios(self):
        d = _d()
        kwargs = _kwargs_inversao()
        kwargs["intervalos"] = []
        with pytest.raises(ValueError, match="intervalos"):
            invert_thermal_flow_profile(d, **kwargs)

    def test_forcas_com_nan(self):
        forcas_nan = np.array([1.0, np.nan, 0.7])
        with pytest.raises(ValueError, match="forcas"):
            modelo_direto_1d(
                Z0_M,
                N_Z,
                DZ_M,
                ALPHA,
                DT_S,
                N_PASSOS,
                CENTROS,
                MEIAS,
                forcas_nan,
                OBS,
            )

    def test_lambdas_nao_crescentes(self):
        d = _d()
        with pytest.raises(ValueError, match="crescente"):
            curva_l(_G(), d, [1.0, 0.5, 0.1])

    def test_diff_order_invalido(self):
        d = _d()
        with pytest.raises(ValueError, match="diff_order"):
            inversao_tikhonov(_G(), d, 1e-3, diff_order=3)

    def test_lambda_negativo(self):
        d = _d()
        with pytest.raises(ValueError, match="lambda"):
            inversao_tikhonov(_G(), d, -1.0)

    def test_fontes_shapes_diferentes(self):
        with pytest.raises(ValueError, match="mesmo tamanho"):
            modelo_direto_1d(
                Z0_M,
                N_Z,
                DZ_M,
                ALPHA,
                DT_S,
                N_PASSOS,
                CENTROS,
                [1.0, 1.0],
                M_VERDADE,
                OBS,
            )

    def test_parametros_obrigatorios_ausentes(self):
        d = _d()
        kwargs = _kwargs_inversao()
        del kwargs["alpha_m2_s"]
        with pytest.raises(ValueError, match="alpha_m2_s"):
            invert_thermal_flow_profile(d, **kwargs)


class TestCarregaConfigLua:
    def test_carrega_exemplo(self):
        lupa = pytest.importorskip("lupa")  # noqa: F841
        cfg = carrega_config_inversao(str(CAMINHO_LUA))
        assert cfg["z0_m"] == pytest.approx(10.0)
        assert cfg["n_z"] == 101
        assert cfg["dz_m"] == pytest.approx(0.5)
        assert cfg["alpha_m2_s"] == pytest.approx(1e-6)
        assert cfg["dt_s"] == pytest.approx(60.0)
        assert cfg["n_passos"] == 120
        assert cfg["indices_observacao"] == [30, 60, 90, 119]
        assert len(cfg["intervalos"]) == 3
        assert cfg["intervalos"][0]["centro_m"] == pytest.approx(30.0)
        assert cfg["intervalos"][0]["meia_largura_m"] == pytest.approx(1.0)
        assert cfg["diff_order"] == 1
        assert cfg["faixa_lambda"] == pytest.approx([1e-4, 1e2])
        assert cfg["n_lambdas"] == 40

    def test_cfg_alimenta_inversao(self):
        pytest.importorskip("lupa")
        cfg = carrega_config_inversao(str(CAMINHO_LUA))
        d = _d()
        resultado = invert_thermal_flow_profile(d, cfg=cfg)
        erro = np.linalg.norm(resultado["forcas"] - M_VERDADE) / np.linalg.norm(M_VERDADE)
        assert erro < 0.01

    def test_caminho_inexistente_erro_pt(self):
        pytest.importorskip("lupa")
        with pytest.raises((FileNotFoundError, OSError)):
            carrega_config_inversao("caminho/que/nao/existe.lua")


def _dados_sinteticos_integracao():
    """Dados (n_t=4, n_z=101) com baseline geotérmico + resposta do modelo."""
    n_t, n_z = 4, 101
    fontes = [(30.0, 1.0), (45.0, 1.0), (60.0, 1.0)]
    forcas = np.array([1.0, 0.5, 0.2])
    T = modelo_direto_1d(
        0.0,
        n_z,
        0.5,
        1e-6,
        60.0,
        n_t,
        [f[0] for f in fontes],
        [f[1] for f in fontes],
        forcas,
        [0, 1, 2, 3],
    )
    depth = np.arange(n_z, dtype=np.float64) * 0.5
    baseline = 20.0 + 0.03 * depth[np.newaxis, :]
    rng = np.random.default_rng(5)
    return baseline + T + 0.01 * rng.standard_normal((n_t, n_z))


class TestIntegracaoDTSThermalProcessor:
    def test_inverter_true_anexa_flow_profile(self):
        dados = _dados_sinteticos_integracao()
        proc = DTSThermalProcessor(
            depth_step_m=0.5,
            surface_temp=20.0,
            geothermal_gradient=0.03,
            inverter=True,
            inversion_intervalos=[(30.0, 1.0), (45.0, 1.0), (60.0, 1.0)],
            inversion_cfg={"alpha_m2_s": 1e-6, "dt_s": 60.0},
        )
        saida = proc.process(dados)
        assert "flow_profile" in saida
        fp = saida["flow_profile"]
        assert fp["forcas"].shape == (3,)
        assert np.all(np.isfinite(fp["forcas"]))
        assert np.isfinite(fp["lambda_otimo"])
        assert saida["metadata"]["inversion_enabled"] is True

    def test_default_sem_flow_profile_regressao(self):
        dados = _dados_sinteticos_integracao()
        proc = DTSThermalProcessor(depth_step_m=0.5)
        saida = proc.process(dados)
        assert "flow_profile" not in saida
        assert saida["metadata"]["inversion_enabled"] is False

    def test_inverter_sem_intervalos_levanta_erro_pt(self):
        dados = _dados_sinteticos_integracao()
        proc = DTSThermalProcessor(
            depth_step_m=0.5,
            inverter=True,
            inversion_cfg={"alpha_m2_s": 1e-6, "dt_s": 60.0},
        )
        with pytest.raises(ValueError, match="intervalos"):
            proc.process(dados)

    def test_inverter_intervalos_via_cfg(self):
        dados = _dados_sinteticos_integracao()
        proc = DTSThermalProcessor(
            depth_step_m=0.5,
            inverter=True,
            inversion_cfg={
                "alpha_m2_s": 1e-6,
                "dt_s": 60.0,
                "intervalos": [(30.0, 1.0), (45.0, 1.0), (60.0, 1.0)],
            },
        )
        saida = proc.process(dados)
        assert saida["flow_profile"]["forcas"].shape == (3,)
        assert saida["metadata"]["inversion_enabled"] is True

    def test_nan_sanitizado_antes_de_inverter(self):
        # CL-01: NaN de entrada é interpolado ao longo do tempo por
        # sanitize_nonfinite(policy="interpolate") dentro de _inverte_fluxo
        # (o preprocess() do pipeline já rejeita NaN antes, então o teste
        # exercita o método de inversão diretamente).
        dados = _dados_sinteticos_integracao()
        dados[1, 10] = np.nan
        proc = DTSThermalProcessor(
            depth_step_m=0.5,
            inverter=True,
            inversion_intervalos=[(30.0, 1.0), (45.0, 1.0), (60.0, 1.0)],
            inversion_cfg={"alpha_m2_s": 1e-6, "dt_s": 60.0},
        )
        fp = proc._inverte_fluxo(dados)
        assert fp["forcas"].shape == (3,)
        assert np.all(np.isfinite(fp["forcas"]))
