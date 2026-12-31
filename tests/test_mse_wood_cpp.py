"""
Alakoro FiberSense — Testes do núcleo C++20 higrotérmico de madeira (MSE).

Cobre os traits ortotrópicos (`MadeiraConifera` e `MadeiraTropicalDensa`),
a onda higroscópica (`mse_hygro_strain_d`), o filtro espacial de gauge length
(`mse_gauge_sinc_d`) e o STA/LTA por janela espacial local (`mse_sta_lta_espacial_d`).
"""

import math

import numpy as np
import pytest

from alakoro_core import (
    MaterialAlvenaria,
    mse_gauge_sinc_d,
    mse_hygro_strain_d,
    mse_material_hygro_traits_d,
    mse_material_traits_d,
    mse_sta_lta_espacial_d,
)


class TestTraitsMadeiraCpp:
    def test_valores_inteiros_da_alvenaria_preservados(self):
        assert int(MaterialAlvenaria.Tijolo) == 0
        assert int(MaterialAlvenaria.Pedra) == 1
        assert int(MaterialAlvenaria.Argamassa) == 2
        assert int(MaterialAlvenaria.Concreto) == 3
        assert int(MaterialAlvenaria.MadeiraConifera) == 4
        assert int(MaterialAlvenaria.MadeiraTropicalDensa) == 5

    @pytest.mark.parametrize(
        "material, alpha_perp, alpha_par, cte_long, cte_transv, beta_long, beta_transv, delta_dia",
        [
            ("madeira", 1.6e-7, 2.9e-7, 3.8e-6, 33.0e-6, 50.0, 2000.0, 0.0663),
            ("madeira_conifera", 1.6e-7, 2.9e-7, 3.8e-6, 33.0e-6, 50.0, 2000.0, 0.0663),
            ("madeira_tropical", 1.4e-7, 2.5e-7, 3.8e-6, 46.0e-6, 50.0, 2900.0, 0.0621),
        ],
    )
    def test_traits_higrotermicos_madeira(
        self, material, alpha_perp, alpha_par, cte_long, cte_transv, beta_long, beta_transv, delta_dia
    ):
        d = mse_material_hygro_traits_d(material)
        assert d["is_ortotropico"] is True
        assert d["difusividade_m2_s"] == pytest.approx(alpha_perp)
        assert d["difusividade_transversal_m2_s"] == pytest.approx(alpha_perp)
        assert d["difusividade_longitudinal_m2_s"] == pytest.approx(alpha_par)
        assert d["coef_dilatacao_1_c"] == pytest.approx(cte_long)
        assert d["coef_dilatacao_transv_1_c"] == pytest.approx(cte_transv)
        assert d["coef_higro_long_ue_pct_uc"] == pytest.approx(beta_long)
        assert d["coef_higro_transv_ue_pct_uc"] == pytest.approx(beta_transv)
        assert d["penetracao_diaria_transv_m"] == pytest.approx(delta_dia, abs=5e-4)
        assert d["penetracao_diaria_long_m"] > d["penetracao_diaria_transv_m"]
        assert len(mse_material_traits_d(material)) == 4

    def test_alvenaria_permanece_isotropica_sem_higroexpansao(self):
        for mat in ("tijolo", "pedra", "argamassa", "concreto"):
            d = mse_material_hygro_traits_d(mat)
            assert d["is_ortotropico"] is False
            assert d["coef_higro_long_ue_pct_uc"] == 0.0
            assert d["coef_higro_transv_ue_pct_uc"] == 0.0
            assert d["difusividade_transversal_m2_s"] == d["difusividade_m2_s"]
            assert d["difusividade_longitudinal_m2_s"] == d["difusividade_m2_s"]

    def test_material_desconhecido_rejeitado(self):
        with pytest.raises(ValueError, match="unknown material"):
            mse_material_hygro_traits_d("aco")


class TestOndaHigroscopicaCpp:
    def test_equilibrio_instantaneo(self):
        ur = np.array([50.0, 60.0, 70.0, 60.0])
        eps = mse_hygro_strain_d(ur, dt_s=60.0, tau_s=0.0, beta_ue_rh=10.0, ur_referencia_pct=50.0)
        np.testing.assert_allclose(eps, [0.0, 100.0, 200.0, 100.0])

    def test_atraso_de_primeira_ordem_e_continuidade_apos_nan(self):
        ur = np.array([60.0, 80.0, np.nan, np.inf, 80.0])
        dt, tau, beta = 3600.0, 3600.0, 10.0
        eps = mse_hygro_strain_d(ur, dt, tau, beta)
        peso = 1.0 - math.exp(-1.0)
        assert eps[0] == pytest.approx(0.0)
        assert eps[1] == pytest.approx(beta * 20.0 * peso)
        assert math.isnan(eps[2]) and math.isnan(eps[3])
        # O estado do filtro não avança nem se corrompe durante a lacuna NaN/Inf.
        esperado_4 = beta * (20.0 * peso + (20.0 - 20.0 * peso) * peso)
        assert eps[4] == pytest.approx(esperado_4)

    def test_referencia_padrao_e_a_primeira_ur_finita(self):
        eps = mse_hygro_strain_d(np.array([np.nan, 65.0, 65.0]), 60.0, 0.0, 5.0)
        assert math.isnan(eps[0])
        np.testing.assert_allclose(eps[1:], [0.0, 0.0])

    @pytest.mark.parametrize(
        "ur, dt, tau, beta, ref",
        [
            (np.array([]), 1.0, 1.0, 1.0, np.nan),
            (np.zeros((3, 2)), 1.0, 1.0, 1.0, np.nan),
            (np.array([50.0]), 0.0, 1.0, 1.0, np.nan),
            (np.array([50.0]), -1.0, 1.0, 1.0, np.nan),
            (np.array([50.0]), np.nan, 1.0, 1.0, np.nan),
            (np.array([50.0]), 1.0, -1.0, 1.0, np.nan),
            (np.array([50.0]), 1.0, 1.0, -1.0, np.nan),
            (np.array([50.0]), 1.0, 1.0, 1.0, np.inf),
        ],
    )
    def test_validacao_de_argumentos(self, ur, dt, tau, beta, ref):
        with pytest.raises(ValueError):
            mse_hygro_strain_d(ur, dt, tau, beta, ref)


class TestFiltroGaugeSincCpp:
    def test_nulo_em_multiplo_inteiro_e_conservacao_de_area(self):
        n_z = 128
        dx = 0.25
        gauge = 4.0  # Lg / (2*dx) = 8 -> nulo exato em (-1)^z; Lg / (8*dx) = 2 -> passa baixa
        z = np.arange(n_z) * dx
        dc = np.full((2, n_z), 7.5)
        nyquist_espacial = np.where(np.arange(n_z) % 2 == 0, 1.0, -1.0)[None, :].repeat(2, axis=0)
        onda_baixa = np.cos(2.0 * np.pi * (z - 16.0) / (gauge * 8.0))[None, :].repeat(2, axis=0)
        pulso_local = np.exp(-0.5 * ((z - 16.0) / 0.5) ** 2)[None, :].repeat(2, axis=0)

        filtrado_dc = mse_gauge_sinc_d(dc, dx, gauge)
        np.testing.assert_allclose(filtrado_dc, 7.5, atol=1e-9)

        filtrado_nulo = mse_gauge_sinc_d(nyquist_espacial, dx, gauge)
        np.testing.assert_allclose(filtrado_nulo, 0.0, atol=1e-9)

        filtrado_baixa = mse_gauge_sinc_d(onda_baixa, dx, gauge)
        assert np.max(np.abs(filtrado_baixa)) > 0.90

        # H(0) = 1: o filtro alarga o pulso localizado sem alterar sua integral espacial.
        filtrado_pulso = mse_gauge_sinc_d(pulso_local, dx, gauge)
        assert np.max(filtrado_pulso) < np.max(pulso_local)
        np.testing.assert_allclose(filtrado_pulso.sum(), pulso_local.sum(), rtol=1e-6)

    def test_gauge_subamostral_e_identidade(self):
        sinal = np.arange(40, dtype=float).reshape(4, 10)
        np.testing.assert_allclose(mse_gauge_sinc_d(sinal, 1.0, 0.5), sinal)
        com_nan = sinal.copy()
        com_nan[1, 3] = np.nan
        filtrado = mse_gauge_sinc_d(com_nan, 0.5, 5.0)
        assert np.all(np.isfinite(filtrado))

    @pytest.mark.parametrize("dx, gauge", [(0.0, 1.0), (-1.0, 1.0), (1.0, -0.1), (np.inf, 1.0)])
    def test_validacao(self, dx, gauge):
        with pytest.raises(ValueError):
            mse_gauge_sinc_d(np.zeros((8, 8)), dx, gauge)
        with pytest.raises(ValueError):
            mse_gauge_sinc_d(np.zeros(8), 1.0, 1.0)


class TestStaLtaEspacialCpp:
    def test_janela_local_detecta_evento_diluido_na_media_global(self):
        n_t, n_z = 2000, 100
        env = np.full((n_t, n_z), 1.0)
        env[800:820, 40:43] = 30.0  # evento localizado em apenas 3 canais
        razao_local = mse_sta_lta_espacial_d(env, janela_canais=3, n_sta=20, n_lta=400)
        razao_global = mse_sta_lta_espacial_d(env, janela_canais=n_z, n_sta=20, n_lta=400)
        assert np.max(razao_local) > 10.0
        assert np.max(razao_global) < 3.0  # abaixo do LIMIAR_STA_LTA padrão do motor (3.0)
        assert int(np.unravel_index(np.argmax(razao_local), razao_local.shape)[1]) in (40, 41, 42)

    def test_janela_global_reproduz_media_simples_no_centro(self):
        rng = np.random.default_rng(3)
        env = np.abs(rng.normal(1.0, 0.1, (300, 12)))
        razao = mse_sta_lta_espacial_d(env, janela_canais=12, n_sta=10, n_lta=50)
        media = env.mean(axis=1)
        acum = np.concatenate(([0.0], np.cumsum(media)))
        sta = (acum[10:] - acum[: len(media) - 9]) / 10
        lta = (acum[50:] - acum[: len(media) - 49]) / 50
        esperado = sta[: len(media) - 49] / lta[: len(media) - 49]
        # No canal central (índice 5 ou 6) a janela de 12 canais cobre exatamente [0, 12).
        np.testing.assert_allclose(razao[10 : 10 + len(esperado), 6], esperado)  # noqa: E203

    def test_validacao(self):
        env = np.ones((100, 10))
        with pytest.raises(ValueError):
            mse_sta_lta_espacial_d(env, 0, 5, 20)
        with pytest.raises(ValueError):
            mse_sta_lta_espacial_d(env, 4, 20, 10)
        with pytest.raises(ValueError):
            mse_sta_lta_espacial_d(np.ones(10), 2, 2, 5)
