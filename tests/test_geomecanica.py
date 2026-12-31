"""
Testes da camada Python de geomecânica KGD (Fase 8, fratura hidráulica):
fechamento de Sneddon, vértices de regime (expoentes 2/3 e 4/5), guards
CL-01, fallback NumPy (paridade com o núcleo C++20), configuração Lua e o
gerador sintético `generate_hydraulic_fracture_kgd`.

Parâmetros de referência: E = 20 GPa, ν = 0.20, K_IC = 1.5 MPa·m^0.5,
μ = 0.002 Pa·s, Q = 0.05 m³/s (total), H = 30 m, t = 1800 s, 600 passos,
n_x = 128.
"""

from pathlib import Path

import numpy as np
import pytest

from alakoro.processing import geomecanica
from alakoro.processing.geomecanica import (
    abertura_sneddon,
    carrega_config_geomecanica,
    comprimento_kgd_analitico,
    modulo_plano_deformacao,
    propaga_fratura_kgd,
    valida_kgd,
)
from alakoro.simulation import (
    AcquisitionConfig,
    EventSignatureType,
    SignatureGenerator,
    WellGeometry,
)

CAMINHO_LUA = Path(__file__).resolve().parent.parent / "examples" / "calibracao_geomecanica.lua"

E_PA = 20.0e9
POISSON = 0.20
K1C = 1.5e6
MU = 0.002
VAZAO = 0.05
ALTURA = 30.0
T_TOTAL = 1800.0
N_PASSOS = 600
N_X = 128


def _kwargs_propagacao(**extra):
    base = dict(
        e_pascal=E_PA,
        poisson=POISSON,
        k1c_pam_sqrt=K1C,
        viscosidade_pa_s=MU,
        vazao_m3_s=VAZAO,
        altura_m=ALTURA,
        tempo_total_s=T_TOTAL,
        n_passos=N_PASSOS,
        n_x=N_X,
    )
    base.update(extra)
    return base


class TestModuloPlanoDeformacao:
    def test_formula_e_valor(self):
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        assert e_linha == pytest.approx(E_PA / (1.0 - POISSON**2), rel=1e-15)

    def test_validacoes(self):
        with pytest.raises(ValueError, match="e_pascal"):
            modulo_plano_deformacao(-1.0, POISSON)
        with pytest.raises(ValueError, match="poisson"):
            modulo_plano_deformacao(E_PA, 0.5)
        with pytest.raises(ValueError, match="poisson"):
            modulo_plano_deformacao(E_PA, -0.1)
        with pytest.raises(ValueError, match="poisson"):
            modulo_plano_deformacao(E_PA, float("nan"))


class TestAberturaSneddon:
    def test_w_max_e_fechada(self):
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        p_bar = 3.0e6
        L = 150.0
        w_max = abertura_sneddon(0.0, p_bar, L, e_linha)
        assert w_max == pytest.approx(4.0 * p_bar * L / e_linha, abs=1e-12)
        # Abertura nula no bico (fratura fechada em |x| = L).
        assert abertura_sneddon(L, p_bar, L, e_linha) == pytest.approx(0.0, abs=1e-12)
        assert abertura_sneddon(-L, p_bar, L, e_linha) == pytest.approx(0.0, abs=1e-12)

    def test_ki_recupera_k1c(self):
        # p̄ = K_IC/√(πL) deve devolver K_I = p̄·√(πL) = K_IC ao inverter por w_max.
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        L = 200.0
        p_bar = K1C / np.sqrt(np.pi * L)
        w_max = abertura_sneddon(0.0, p_bar, L, e_linha)
        p_bar_rec = w_max * e_linha / (4.0 * L)
        ki_rec = p_bar_rec * np.sqrt(np.pi * L)
        assert abs(ki_rec - K1C) / K1C < 1.0e-3

    def test_pressao_nula_e_validacoes(self):
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        assert abertura_sneddon(0.0, 0.0, 150.0, e_linha) == 0.0
        with pytest.raises(ValueError, match="meio_comprimento"):
            abertura_sneddon(0.0, 1.0e6, 0.0, e_linha)
        with pytest.raises(ValueError, match="meio_comprimento"):
            abertura_sneddon(0.0, 1.0e6, -10.0, e_linha)
        with pytest.raises(ValueError, match="e_linha"):
            abertura_sneddon(0.0, 1.0e6, 150.0, -1.0)
        with pytest.raises(ValueError, match=r"\|x_m\|"):
            abertura_sneddon(160.0, 1.0e6, 150.0, e_linha)
        with pytest.raises(ValueError, match="p_net_pa"):
            abertura_sneddon(0.0, -1.0, 150.0, e_linha)


class TestComprimentoAnalitico:
    def test_formula_e_valor(self):
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        L = comprimento_kgd_analitico(e_linha, K1C, MU, VAZAO, ALTURA, T_TOTAL)
        arg = (VAZAO / 2.0) * e_linha * T_TOTAL / (2.0 * np.sqrt(np.pi) * ALTURA * K1C)
        assert L == pytest.approx(arg ** (2.0 / 3.0), rel=1e-12)
        assert 100.0 < L < 1000.0

    def test_escala_t_2_3(self):
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        L1 = comprimento_kgd_analitico(e_linha, K1C, MU, VAZAO, ALTURA, 100.0)
        L8 = comprimento_kgd_analitico(e_linha, K1C, MU, VAZAO, ALTURA, 800.0)
        assert L8 / L1 == pytest.approx(8.0 ** (2.0 / 3.0), rel=1e-12)

    def test_validacoes(self):
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        with pytest.raises(ValueError, match="k1c"):
            comprimento_kgd_analitico(e_linha, 0.0, MU, VAZAO, ALTURA, T_TOTAL)
        with pytest.raises(ValueError, match="t_s"):
            comprimento_kgd_analitico(e_linha, K1C, MU, VAZAO, ALTURA, 0.0)
        with pytest.raises(ValueError, match="vazao"):
            comprimento_kgd_analitico(e_linha, K1C, MU, -1.0, ALTURA, T_TOTAL)


class TestPropagaFraturaKgd:
    def test_regime_tenacidade_expoente_e_fechamentos(self):
        resultado = propaga_fratura_kgd(**_kwargs_propagacao())
        metricas = valida_kgd(resultado, _kwargs_propagacao())
        assert metricas["expoente_loglog"] == pytest.approx(2.0 / 3.0, abs=1.0e-2)
        assert metricas["r2_loglog"] > 0.999
        assert metricas["erro_volume"] < 0.01
        assert metricas["erro_tenacidade"] < 0.001

    def test_regime_tenacidade_comprimento_final_vs_analitico(self):
        resultado = propaga_fratura_kgd(**_kwargs_propagacao())
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        L_ref = comprimento_kgd_analitico(e_linha, K1C, MU, VAZAO, ALTURA, T_TOTAL)
        L_final = float(resultado["comprimento_m"][-1])
        assert abs(L_final - L_ref) / L_ref < 0.02

    def test_regime_viscosidade_expoente(self):
        resultado = propaga_fratura_kgd(**_kwargs_propagacao(regime="viscosidade"))
        metricas = valida_kgd(resultado, _kwargs_propagacao(), regime="viscosidade")
        assert metricas["expoente_loglog"] == pytest.approx(4.0 / 5.0, abs=1.0e-2)
        assert metricas["r2_loglog"] > 0.999
        assert np.isnan(metricas["erro_tenacidade"])

    def test_determinismo(self):
        r1 = propaga_fratura_kgd(**_kwargs_propagacao())
        r2 = propaga_fratura_kgd(**_kwargs_propagacao())
        for chave in (
            "tempos_s",
            "comprimento_m",
            "abertura_max_m",
            "pressao_net_pa",
            "perfil_x_m",
            "perfil_abertura_m",
        ):
            np.testing.assert_array_equal(r1[chave], r2[chave])

    def test_estrutura_do_resultado(self):
        resultado = propaga_fratura_kgd(**_kwargs_propagacao())
        assert resultado["tempos_s"].shape == (N_PASSOS,)
        assert resultado["comprimento_m"].shape == (N_PASSOS,)
        assert resultado["perfil_x_m"].shape == (N_X,)
        assert resultado["perfil_abertura_m"].shape == (N_X,)
        assert resultado["n_passos_efetivos"] == N_PASSOS
        assert resultado["e_linha_pa"] == pytest.approx(E_PA / (1.0 - POISSON**2), rel=1e-12)
        metadados = resultado["metadados"]
        assert metadados["regime"] == "tenacidade"
        assert metadados["leakoff"] == "nenhum"
        assert metadados["backend"] in ("cpp", "numpy")

    def test_leakoff_carter_executa(self):
        resultado = propaga_fratura_kgd(**_kwargs_propagacao(leakoff="carter", leakoff_m_s_sqrt=1.0e-6))
        assert resultado["comprimento_m"][-1] > 0.0
        metricas = valida_kgd(resultado, _kwargs_propagacao(leakoff_m_s_sqrt=1.0e-6), leakoff="carter")
        assert np.isfinite(metricas["erro_volume"])

    def test_parametros_ausentes(self):
        with pytest.raises(ValueError, match="ausentes"):
            propaga_fratura_kgd(e_pascal=E_PA, poisson=POISSON)

    def test_guards(self):
        with pytest.raises(ValueError, match="n_passos"):
            propaga_fratura_kgd(**_kwargs_propagacao(n_passos=10))
        with pytest.raises(ValueError, match="n_x"):
            propaga_fratura_kgd(**_kwargs_propagacao(n_x=32))
        with pytest.raises(ValueError, match="viscosidade"):
            propaga_fratura_kgd(**_kwargs_propagacao(viscosidade_pa_s=0.0))
        with pytest.raises(ValueError, match="vazao"):
            propaga_fratura_kgd(**_kwargs_propagacao(vazao_m3_s=-0.05))
        with pytest.raises(ValueError, match="poisson"):
            propaga_fratura_kgd(**_kwargs_propagacao(poisson=0.5))
        with pytest.raises(ValueError, match="regime"):
            propaga_fratura_kgd(**_kwargs_propagacao(regime="elastico"))
        with pytest.raises(ValueError, match="leakoff"):
            propaga_fratura_kgd(**_kwargs_propagacao(leakoff="sqrt"))


class TestFallbackNumpy:
    @pytest.mark.parametrize("regime", ["tenacidade", "viscosidade"])
    def test_paridade_cpp_numpy(self, monkeypatch, regime):
        # Força o fallback NumPy e compara contra o backend C++ passo a passo.
        monkeypatch.setattr(geomecanica, "_CPP_GEOMEC_DISPONIVEL", False)
        r_np = propaga_fratura_kgd(**_kwargs_propagacao(regime=regime))
        monkeypatch.undo()
        r_cpp = propaga_fratura_kgd(**_kwargs_propagacao(regime=regime))
        assert r_np["metadados"]["backend"] == "numpy"
        assert r_cpp["metadados"]["backend"] == "cpp"
        # Mesma malha temporal e espacial; comprimento com paridade ~1 ulp
        # (diferenças de libm em std::pow vs np.power na lei de potência).
        np.testing.assert_array_equal(r_cpp["tempos_s"], r_np["tempos_s"])
        np.testing.assert_allclose(r_cpp["comprimento_m"], r_np["comprimento_m"], rtol=1e-12, atol=1e-12)
        for chave in ("abertura_max_m", "pressao_net_pa", "perfil_x_m", "perfil_abertura_m"):
            np.testing.assert_allclose(r_cpp[chave], r_np[chave], rtol=1e-12, atol=1e-15)
        assert r_cpp["e_linha_pa"] == pytest.approx(r_np["e_linha_pa"], rel=1e-15)
        assert r_cpp["w_max_analitico_m"] == pytest.approx(r_np["w_max_analitico_m"], rel=1e-12)
        assert r_cpp["p_net_analitico_pa"] == pytest.approx(r_np["p_net_analitico_pa"], rel=1e-12)

    def test_valida_kgd_fallback(self, monkeypatch):
        monkeypatch.setattr(geomecanica, "_CPP_GEOMEC_DISPONIVEL", False)
        resultado = propaga_fratura_kgd(**_kwargs_propagacao())
        metricas = valida_kgd(resultado, _kwargs_propagacao())
        assert metricas["expoente_loglog"] == pytest.approx(2.0 / 3.0, abs=1.0e-2)
        assert metricas["r2_loglog"] > 0.999

    def test_abertura_sneddon_fallback(self, monkeypatch):
        monkeypatch.setattr(geomecanica, "_CPP_GEOMEC_DISPONIVEL", False)
        e_linha = modulo_plano_deformacao(E_PA, POISSON)
        w = abertura_sneddon(50.0, 3.0e6, 150.0, e_linha)
        esperado = (4.0 * 3.0e6 / e_linha) * np.sqrt(150.0**2 - 50.0**2)
        assert w == pytest.approx(esperado, rel=1e-15)


class TestConfigLua:
    def test_carrega_config_e_cfg_only(self):
        pytest.importorskip("lupa")
        cfg = carrega_config_geomecanica(str(CAMINHO_LUA))
        for chave in (
            "e_pascal",
            "poisson",
            "k1c_pam_sqrt",
            "altura_m",
            "viscosidade_pa_s",
            "vazao_m3_s",
            "regime",
            "leakoff",
            "tempo_total_s",
            "n_passos",
            "n_x",
        ):
            assert chave in cfg, f"cfg não contém {chave}"
        assert isinstance(cfg["regime"], str) and cfg["regime"] == "tenacidade"
        assert isinstance(cfg["leakoff"], str) and cfg["leakoff"] == "nenhum"
        assert "validacao" in cfg

        resultado = propaga_fratura_kgd(cfg=cfg)
        assert resultado["metadados"]["backend"] == "cpp"
        assert resultado["n_passos_efetivos"] == int(cfg["n_passos"])

    def test_cfg_kwargs_vencem(self):
        pytest.importorskip("lupa")
        cfg = carrega_config_geomecanica(str(CAMINHO_LUA))
        resultado = propaga_fratura_kgd(cfg=cfg, regime="viscosidade", tempo_total_s=900.0)
        assert resultado["metadados"]["regime"] == "viscosidade"
        assert resultado["metadados"]["tempo_total_s"] == 900.0
        assert resultado["tempos_s"][-1] == pytest.approx(900.0)


class TestGeradorKgd:
    def _gerador(self, seed=42):
        well = WellGeometry(depth_top=0.0, depth_bottom=3000.0, n_channels=1500, channel_spacing=1.0)
        acq = AcquisitionConfig(duration_s=600.0, trace_interval_s=10.0)
        return SignatureGenerator(well, acq, seed=seed)

    def test_deterministico_shape_e_parameters(self):
        s1 = self._gerador(seed=7).generate_hydraulic_fracture_kgd()
        s2 = self._gerador(seed=7).generate_hydraulic_fracture_kgd()
        assert s1["signature_type"] is EventSignatureType.HYDRAULIC_FRACTURE_KGD
        assert s1["dts"].shape == s1["das"].shape == (60, 1500)
        np.testing.assert_array_equal(s1["dts"], s2["dts"])
        np.testing.assert_array_equal(s1["das"], s2["das"])

        params = s1["parameters"]
        for chave in ("frac_half_length_m", "frac_net_pressure_pa", "regime"):
            assert chave in params, f"parameters não contém {chave}"
        L = np.asarray(params["frac_half_length_m"], dtype=np.float64)
        assert L.shape == (60,)
        assert np.all(np.diff(L) >= 0.0), "frac_half_length_m deve ser crescente"
        assert L[-1] > 0.0
        assert np.all(np.isfinite(np.asarray(params["frac_net_pressure_pa"])))

    def test_seeds_diferentes_diferem(self):
        s1 = self._gerador(seed=1).generate_hydraulic_fracture_kgd()
        s2 = self._gerador(seed=2).generate_hydraulic_fracture_kgd()
        assert not np.array_equal(s1["das"], s2["das"])

    def test_regime_viscosidade_gera(self):
        s = self._gerador().generate_hydraulic_fracture_kgd(regime="viscosidade")
        assert s["parameters"]["regime"] == "viscosidade"
        L = np.asarray(s["parameters"]["frac_half_length_m"])
        assert np.all(np.diff(L) >= 0.0)

    def test_enum_contem_membro(self):
        assert EventSignatureType.HYDRAULIC_FRACTURE_KGD.value[0] == "hydraulic_fracture_kgd"

    def test_snr_invalido(self):
        with pytest.raises(ValueError, match="snr_db"):
            self._gerador().generate_hydraulic_fracture_kgd(snr_db=-1.0)
