"""
Alakoro FiberSense — Testes do filtro espacial de gauge (CL-10: SP:B-03 / ST:B-03).

Cobre `WellGeometry.dx_m`, os novos parâmetros retrocompatíveis de
`AcquisitionConfig`, a aplicação do filtro passa-baixa (`boxcar` e `gaussian`)
antes do ruído em `SignatureGenerator._finalize`, a preservação de `strain` e
`strain_rate` em `FRAC_INTERFERENCE` e os checks aditivos de resolução espacial
em `SignatureValidator`.
"""

import numpy as np
import pytest

from alakoro.simulation import (
    AcquisitionConfig,
    EventSignatureType,
    SignatureGenerator,
    WellGeometry,
)
from alakoro.validation import SignatureValidator


def _perfil_rms_espacial(das: np.ndarray) -> np.ndarray:
    """Perfil espacial RMS ao longo do tempo (módulo da resposta DAS por canal)."""
    return np.sqrt(np.mean(np.asarray(das, dtype=np.float64) ** 2, axis=0))


def _largura_fwhm_m(perfil: np.ndarray, dx_m: float) -> float:
    """Largura espacial a meia-altura (FWHM) do perfil em metros."""
    return float(np.count_nonzero(perfil >= 0.5 * np.max(perfil)) * dx_m)


def _largura_equivalente_m(perfil: np.ndarray, dx_m: float) -> float:
    """Largura equivalente (área / pico) do perfil espacial em metros."""
    return float(np.sum(np.abs(perfil)) / np.max(np.abs(perfil)) * dx_m)


def _gerar_sem_ruido_das(well: WellGeometry, acq: AcquisitionConfig, seed: int = 42) -> SignatureGenerator:
    """Gerador determinístico com ruído DAS nulo (mantém o consumo de RNG)."""
    gen = SignatureGenerator(well, acq, seed=seed)
    gen.SNR_DAS = np.inf
    return gen


class TestWellGeometryDxM:
    @pytest.mark.parametrize(
        "depth_top,depth_bottom,n_channels,dx_esperado",
        [
            (0.0, 200.0, 201, 1.0),
            (100.0, 300.0, 200, 200.0 / 199.0),
            (1200.0, 1400.0, 51, 4.0),
            (-50.0, 50.0, 101, 1.0),
        ],
    )
    def test_dx_m_grades_pares_e_impares(self, depth_top, depth_bottom, n_channels, dx_esperado):
        well = WellGeometry(
            depth_top=depth_top,
            depth_bottom=depth_bottom,
            n_channels=n_channels,
        )
        assert isinstance(well.dx_m, float)
        assert well.dx_m == pytest.approx(dx_esperado)
        np.testing.assert_allclose(np.diff(well.depth_array), well.dx_m, rtol=1e-12, atol=1e-12)
        assert well.channel_spacing == 1.0

    def test_dx_m_canal_unico_usa_channel_spacing(self):
        well = WellGeometry(depth_top=500.0, depth_bottom=500.0, n_channels=1, channel_spacing=2.5)
        assert well.dx_m == pytest.approx(2.5)
        assert well.depth_array.shape == (1,)
        assert well.channel_spacing == 2.5

    def test_defaults_de_aquisicao_preservam_comportamento_legado(self):
        acq = AcquisitionConfig()
        assert acq.apply_gauge_filter is False
        assert acq.gauge_filter_kind == "boxcar"
        assert acq.gauge_sigma_ratio == pytest.approx(0.5)


class TestFiltroEspacialGauge:
    @pytest.fixture
    def well(self):
        return WellGeometry(depth_top=0.0, depth_bottom=200.0, n_channels=201)

    @pytest.mark.parametrize("kind", ["boxcar", "gaussian"])
    def test_evento_estreito_cement_channeling_atenua_pico_e_alarga(self, well, kind):
        acq_off = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=False)
        acq_on = AcquisitionConfig(
            gauge_length_m=10.0,
            apply_gauge_filter=True,
            gauge_filter_kind=kind,
        )
        sig_off = SignatureGenerator(well, acq_off, seed=42).generate_cement_channeling(
            channel_depths=[100.0], channel_widths=[4.0]
        )
        sig_on = SignatureGenerator(well, acq_on, seed=42).generate_cement_channeling(
            channel_depths=[100.0], channel_widths=[4.0]
        )

        pico_off = float(np.max(np.abs(sig_off["das"])))
        pico_on = float(np.max(np.abs(sig_on["das"])))
        assert pico_on < 0.5 * pico_off

        perfil_off = _perfil_rms_espacial(sig_off["das"])
        perfil_on = _perfil_rms_espacial(sig_on["das"])
        assert _largura_fwhm_m(perfil_on, well.dx_m) > _largura_fwhm_m(perfil_off, well.dx_m)
        assert _largura_equivalente_m(perfil_on, well.dx_m) > _largura_equivalente_m(perfil_off, well.dx_m)

        params = sig_on["parameters"]
        assert params["gauge_length_m"] == pytest.approx(10.0)
        assert params["gauge_filter_applied"] is True
        assert params["gauge_filter_kind"] == kind
        assert params["channel_depths_m"] == [100.0]
        assert "gauge_filter_applied" not in sig_off["parameters"]

    @pytest.mark.parametrize("kind", ["boxcar", "gaussian"])
    def test_evento_estreito_valve_chatter_atenua_pico_e_alarga(self, well, kind):
        acq_off = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=False)
        acq_on = AcquisitionConfig(
            gauge_length_m=10.0,
            apply_gauge_filter=True,
            gauge_filter_kind=kind,
        )
        # 0,3 Hz evita o alias exato de 0,5 Hz em traces de 2 s (DAS nulo).
        sig_off = SignatureGenerator(well, acq_off, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )
        sig_on = SignatureGenerator(well, acq_on, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )

        pico_off = float(np.max(np.abs(sig_off["das"])))
        pico_on = float(np.max(np.abs(sig_on["das"])))
        assert pico_on < 0.90 * pico_off
        assert np.array_equal(sig_on["dts"], sig_off["dts"])

        fwhm_off = _largura_fwhm_m(_perfil_rms_espacial(sig_off["das"]), well.dx_m)
        fwhm_on = _largura_fwhm_m(_perfil_rms_espacial(sig_on["das"]), well.dx_m)
        assert fwhm_on > fwhm_off

        # Sinal limpo: boxcar de 10 m atenua o pico, gaussiano (sigma=5 m) atenua mais ainda.
        limpo_off = _gerar_sem_ruido_das(well, acq_off).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )["das"]
        limpo_on = _gerar_sem_ruido_das(well, acq_on).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )["das"]
        razao_limpa = np.max(np.abs(limpo_on)) / np.max(np.abs(limpo_off))
        assert razao_limpa < (0.90 if kind == "boxcar" else 0.75)

    @pytest.mark.parametrize("kind", ["boxcar", "gaussian"])
    def test_evento_largo_warm_back_preserva_pico(self, kind):
        # `generate_warm_back` centra o DAS em 1500 m com sigma espacial de 200 m.
        well_largo = WellGeometry(depth_top=1000.0, depth_bottom=2000.0, n_channels=1001)
        acq_off = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=False)
        acq_on = AcquisitionConfig(
            gauge_length_m=10.0,
            apply_gauge_filter=True,
            gauge_filter_kind=kind,
        )
        sig_off = SignatureGenerator(well_largo, acq_off, seed=42).generate_warm_back(
            injection_depths=[1500.0]
        )
        sig_on = SignatureGenerator(well_largo, acq_on, seed=42).generate_warm_back(
            injection_depths=[1500.0]
        )

        pico_off = float(np.max(np.abs(sig_off["das"])))
        pico_on = float(np.max(np.abs(sig_on["das"])))
        assert pico_on > 0.85 * pico_off

        limpo_off = _gerar_sem_ruido_das(well_largo, acq_off).generate_warm_back(
            injection_depths=[1500.0]
        )["das"]
        limpo_on = _gerar_sem_ruido_das(well_largo, acq_on).generate_warm_back(
            injection_depths=[1500.0]
        )["das"]
        assert np.max(np.abs(limpo_on)) > 0.99 * np.max(np.abs(limpo_off))

    @pytest.mark.parametrize("kind", ["boxcar", "gaussian"])
    def test_filtro_aplicado_antes_do_ruido_preserva_variancia_snr_das(self, well, kind):
        acq_on = AcquisitionConfig(
            gauge_length_m=10.0,
            apply_gauge_filter=True,
            gauge_filter_kind=kind,
        )
        sig_on = SignatureGenerator(well, acq_on, seed=42).generate_cement_channeling(
            channel_depths=[100.0], channel_widths=[4.0]
        )
        das_limpo_filtrado = _gerar_sem_ruido_das(well, acq_on).generate_cement_channeling(
            channel_depths=[100.0], channel_widths=[4.0]
        )["das"]

        potencia_sinal = float(np.mean(das_limpo_filtrado ** 2))
        variancia_esperada = potencia_sinal / (10.0 ** (SignatureGenerator.SNR_DAS / 10.0))

        # Canais 0..49 estão longe do canal de cimento (100 m): DAS limpo é zero.
        ruido_fundo = sig_on["das"][:, :50]
        assert np.all(das_limpo_filtrado[:, :50] == 0.0)
        variancia_medida = float(np.var(ruido_fundo))
        assert variancia_medida == pytest.approx(variancia_esperada, rel=0.05)

        # Se o ruído fosse adicionado antes do filtro, sua variância seria
        # dividida pela largura efetiva (~10 para boxcar, ~8,86 para gaussian).
        largura_efetiva = 10.0 if kind == "boxcar" else 2.0 * np.sqrt(np.pi) * 5.0
        variancia_se_suavizado = variancia_esperada / largura_efetiva
        assert variancia_medida > 5.0 * variancia_se_suavizado

    def test_das_nulo_nao_ativa_filtro_nem_adiciona_metadados(self, well):
        acq = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=True)
        gen = SignatureGenerator(well, acq, seed=42)
        das_zeros = np.zeros((gen.n_t, gen.n_z))
        assert gen._apply_spatial_gauge(das_zeros) is das_zeros

        params_originais = {"evento": "sem_das"}
        sig = gen._finalize(np.ones_like(das_zeros), das_zeros, EventSignatureType.WARM_BACK, params_originais)
        assert sig["parameters"] == {"evento": "sem_das"}
        assert np.array_equal(sig["das"], das_zeros)

    def test_gauge_sub_amostral_retorna_das_sem_copia(self, well):
        acq = AcquisitionConfig(gauge_length_m=0.5, apply_gauge_filter=True)
        gen = SignatureGenerator(well, acq, seed=42)
        das = np.ones((gen.n_t, gen.n_z))
        assert gen._apply_spatial_gauge(das) is das


class TestRetrocompatibilidadeLegada:
    def test_apply_gauge_filter_false_e_bit_a_bit_identico_ao_legado(self):
        well = WellGeometry(depth_top=0.0, depth_bottom=200.0, n_channels=201)
        acq_default = AcquisitionConfig(gauge_length_m=10.0)
        acq_explicito = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=False)

        sig_default = SignatureGenerator(well, acq_default, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )
        sig_explicito = SignatureGenerator(well, acq_explicito, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )

        np.testing.assert_array_equal(sig_default["dts"], sig_explicito["dts"])
        np.testing.assert_array_equal(sig_default["das"], sig_explicito["das"])
        assert sig_default["parameters"] == sig_explicito["parameters"]
        assert "gauge_filter_applied" not in sig_default["parameters"]
        assert "gauge_filter_kind" not in sig_default["parameters"]

        # Reproduz exatamente a sequência legada de _finalize (DTS -> DAS sem filtro).
        dts_limpo = _gerar_sem_ruido_das(well, acq_default).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )["dts"]
        das_limpo = _gerar_sem_ruido_das(well, acq_default).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )["das"]
        rng = np.random.default_rng(42)
        pot_dts = float(np.mean(dts_limpo ** 2))
        _ = rng.normal(0.0, np.sqrt(pot_dts / (10.0 ** (SignatureGenerator.SNR_DTS / 10.0))), dts_limpo.shape)
        pot_das = float(np.mean(das_limpo ** 2))
        ruido_das = rng.normal(
            0.0,
            np.sqrt(pot_das / (10.0 ** (SignatureGenerator.SNR_DAS / 10.0))),
            das_limpo.shape,
        )
        np.testing.assert_array_equal(sig_default["das"], das_limpo + ruido_das)


class TestFracInterferenceComGauge:
    @staticmethod
    def _cenario(apply_gauge_filter: bool, kind: str = "boxcar"):
        well = WellGeometry(depth_top=1200.0, depth_bottom=1400.0, n_channels=201)
        acq = AcquisitionConfig(
            sampling_rate_hz=1000.0,
            trace_interval_s=0.5,
            duration_s=120.0,
            gauge_length_m=10.0,
            apply_gauge_filter=apply_gauge_filter,
            gauge_filter_kind=kind,
        )
        gen = SignatureGenerator(well, acq, seed=42)
        return well, acq, gen.generate_frac_interference()

    @pytest.mark.parametrize("kind", ["boxcar", "gaussian"])
    def test_strain_e_strain_rate_identicos_com_filtro_ativado(self, kind):
        _, _, sig_off = self._cenario(apply_gauge_filter=False)
        _, _, sig_on = self._cenario(apply_gauge_filter=True, kind=kind)

        assert sig_on["signature_type"] == EventSignatureType.FRAC_INTERFERENCE
        np.testing.assert_array_equal(sig_on["strain"], sig_off["strain"])
        np.testing.assert_array_equal(sig_on["strain_rate"], sig_off["strain_rate"])
        np.testing.assert_array_equal(sig_on["dts"], sig_off["dts"])
        assert not np.array_equal(sig_on["das"], sig_off["das"])
        assert sig_on["parameters"]["gauge_filter_applied"] is True
        assert sig_on["parameters"]["gauge_filter_kind"] == kind
        assert sig_on["metadata"]["gauge_length_m"] == pytest.approx(10.0)
        assert sig_on["ground_truth"] == sig_off["ground_truth"]

    def test_validacao_19_checks_sem_filtro_e_21_com_filtro(self):
        well, acq_off, sig_off = self._cenario(apply_gauge_filter=False)
        res_off = SignatureValidator(well, acq_off).validate_signature(sig_off)
        assert res_off["failed"] == 0, [t["message"] for t in res_off["tests"] if not t["passed"]]
        assert res_off["passed"] == res_off["total"] == 19
        assert not any("gauge/" in t["message"] for t in res_off["tests"])

        _, acq_on, sig_on = self._cenario(apply_gauge_filter=True)
        res_on = SignatureValidator(well, acq_on).validate_signature(sig_on)
        assert res_on["failed"] == 0, [t["message"] for t in res_on["tests"] if not t["passed"]]
        assert res_on["passed"] == res_on["total"] == 21
        checks_gauge = [t for t in res_on["tests"] if "gauge/" in t["message"]]
        assert len(checks_gauge) == 2
        assert all(t["passed"] for t in checks_gauge)

    def test_configuracao_de_11_checks_preservada_sem_filtro_e_13_com_filtro(self):
        well = WellGeometry(depth_top=1200.0, depth_bottom=1400.0, n_channels=201)
        flags_reduzidas = {
            "include_heart": False,
            "include_break_line": False,
            "include_shutin_reversal": False,
        }
        acq_off = AcquisitionConfig(trace_interval_s=0.5, duration_s=120.0, gauge_length_m=10.0)
        sig_off = SignatureGenerator(well, acq_off, seed=42).generate_frac_interference(**flags_reduzidas)
        res_off = SignatureValidator(well, acq_off).validate_signature(sig_off)
        assert res_off["failed"] == 0
        assert res_off["passed"] == res_off["total"] == 11

        acq_on = AcquisitionConfig(
            trace_interval_s=0.5,
            duration_s=120.0,
            gauge_length_m=10.0,
            apply_gauge_filter=True,
        )
        sig_on = SignatureGenerator(well, acq_on, seed=42).generate_frac_interference(**flags_reduzidas)
        res_on = SignatureValidator(well, acq_on).validate_signature(sig_on)
        assert res_on["failed"] == 0
        assert res_on["passed"] == res_on["total"] == 13


class TestValidadorGaugeResolution:
    @pytest.fixture
    def well(self):
        return WellGeometry(depth_top=0.0, depth_bottom=200.0, n_channels=201)

    @pytest.mark.parametrize("kind", ["boxcar", "gaussian"])
    def test_validate_signature_aprova_checks_de_gauge_quando_filtro_ativo(self, well, kind):
        acq = AcquisitionConfig(
            gauge_length_m=10.0,
            apply_gauge_filter=True,
            gauge_filter_kind=kind,
        )
        well_largo = WellGeometry(depth_top=1000.0, depth_bottom=2000.0, n_channels=1001)
        sig_largo = SignatureGenerator(well_largo, acq, seed=42).generate_warm_back(
            injection_depths=[1500.0]
        )
        res_largo = SignatureValidator(well_largo, acq).validate_signature(sig_largo)
        assert res_largo["failed"] == 0, [t["message"] for t in res_largo["tests"] if not t["passed"]]
        assert res_largo["passed"] == res_largo["total"] == 8
        checks_largo = [t for t in res_largo["tests"] if "gauge/" in t["message"]]
        assert len(checks_largo) == 2
        assert all(t["passed"] for t in checks_largo)

        sig = SignatureGenerator(well, acq, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )
        res = SignatureValidator(well, acq).validate_signature(sig)
        checks_gauge = [t for t in res["tests"] if "gauge/" in t["message"]]
        assert len(checks_gauge) == 2
        assert all(t["passed"] for t in checks_gauge)

    def test_check_manual_em_sinal_sem_filtro_e_informativo(self, well):
        acq = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=False)
        # Cement channeling tem DAS incoerente por canal (alta fração acima de k_gauge).
        sig = SignatureGenerator(well, acq, seed=42).generate_cement_channeling(
            channel_depths=[100.0], channel_widths=[4.0]
        )
        val = SignatureValidator(well, acq)

        res_sem = val.validate_signature(sig)
        assert not any("gauge/" in t["message"] for t in res_sem["tests"])

        res_diag = val.validate_signature(sig, check_gauge_resolution=True)
        assert res_diag["total"] == res_sem["total"] + 2
        assert res_diag["failed"] == res_sem["failed"]
        checks_gauge = [t for t in res_diag["tests"] if "gauge/" in t["message"]]
        assert len(checks_gauge) == 2
        assert all(t["passed"] for t in checks_gauge)
        assert "informativo" in checks_gauge[1]["message"]

        diretos = val._check_gauge_resolution(sig)
        assert isinstance(diretos, list) and len(diretos) == 2
        assert all(isinstance(c, dict) and c["passed"] and "message" in c for c in diretos)

    def test_falha_quando_marcado_como_filtrado_mas_ha_energia_alta(self, well):
        acq = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=False)
        sig = SignatureGenerator(well, acq, seed=42).generate_cement_channeling(
            channel_depths=[100.0], channel_widths=[4.0]
        )
        sig["parameters"]["gauge_filter_applied"] = True
        sig["parameters"]["gauge_filter_kind"] = "boxcar"

        res = SignatureValidator(well, acq).validate_signature(sig)
        falhas_gauge = [t for t in res["tests"] if "gauge/resolução" in t["message"] and not t["passed"]]
        assert len(falhas_gauge) == 1
        assert "gauge_filter_applied=True" in falhas_gauge[0]["message"]

    def test_gauge_sub_amostral_aprova_com_nota(self, well):
        acq = AcquisitionConfig(gauge_length_m=0.5, apply_gauge_filter=True)
        sig = SignatureGenerator(well, acq, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )
        checks = SignatureValidator(well, acq)._check_gauge_resolution(sig)
        assert len(checks) == 2
        assert all(c["passed"] for c in checks)
        assert "gauge sub-amostral" in checks[1]["message"]

    @pytest.mark.parametrize("gauge_invalido", [0.0, -3.0, np.nan, np.inf])
    def test_parametros_invalidos_no_validador_reprovam_check_1(self, well, gauge_invalido):
        acq = AcquisitionConfig(gauge_length_m=10.0)
        sig = SignatureGenerator(well, acq, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )
        sig["parameters"]["gauge_length_m"] = gauge_invalido
        res = SignatureValidator(well, acq).validate_signature(sig, check_gauge_resolution=True)
        falhas = [t for t in res["tests"] if "gauge/parâmetros" in t["message"] and not t["passed"]]
        assert len(falhas) == 1


class TestValidacaoParametrosGauge:
    @pytest.fixture
    def well(self):
        return WellGeometry(depth_top=0.0, depth_bottom=200.0, n_channels=201)

    @pytest.mark.parametrize("gauge_invalido", [0.0, -5.0, np.nan, np.inf])
    def test_gauge_length_invalido_levanta_value_error(self, well, gauge_invalido):
        acq = AcquisitionConfig(gauge_length_m=gauge_invalido, apply_gauge_filter=True)
        gen = SignatureGenerator(well, acq, seed=42)
        with pytest.raises(ValueError, match="gauge_length_m"):
            gen.generate_valve_chatter(valve_depth=100.0, chatter_frequency_hz=0.3)

    def test_gauge_filter_kind_invalido_levanta_value_error(self, well):
        acq = AcquisitionConfig(
            gauge_length_m=10.0,
            apply_gauge_filter=True,
            gauge_filter_kind="triangular",
        )
        gen = SignatureGenerator(well, acq, seed=42)
        with pytest.raises(ValueError, match="gauge_filter_kind"):
            gen.generate_valve_chatter(valve_depth=100.0, chatter_frequency_hz=0.3)

    @pytest.mark.parametrize("sigma_ratio", [0.0, -0.5, np.nan, np.inf])
    def test_gauge_sigma_ratio_invalido_no_gaussian_levanta_value_error(self, well, sigma_ratio):
        acq = AcquisitionConfig(
            gauge_length_m=10.0,
            apply_gauge_filter=True,
            gauge_filter_kind="gaussian",
            gauge_sigma_ratio=sigma_ratio,
        )
        gen = SignatureGenerator(well, acq, seed=42)
        with pytest.raises(ValueError, match="gauge_sigma_ratio"):
            gen.generate_valve_chatter(valve_depth=100.0, chatter_frequency_hz=0.3)

    def test_dx_m_nulo_levanta_value_error_quando_filtro_ativo(self):
        well_degenerada = WellGeometry(depth_top=100.0, depth_bottom=100.0, n_channels=11)
        acq = AcquisitionConfig(gauge_length_m=10.0, apply_gauge_filter=True)
        gen = SignatureGenerator(well_degenerada, acq, seed=42)
        with pytest.raises(ValueError, match="dx_m"):
            gen.generate_valve_chatter(valve_depth=100.0, chatter_frequency_hz=0.3)

    def test_filtro_desativado_ignora_gauge_length_invalido(self, well):
        acq = AcquisitionConfig(gauge_length_m=-1.0, apply_gauge_filter=False)
        sig = SignatureGenerator(well, acq, seed=42).generate_valve_chatter(
            valve_depth=100.0, chatter_frequency_hz=0.3
        )
        assert np.all(np.isfinite(sig["das"]))
        assert "gauge_filter_applied" not in sig["parameters"]
