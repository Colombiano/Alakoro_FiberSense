"""
Testes da CL-15 (I-03): contrato de docstrings NumPy em português com unidades
físicas, shapes, ranges e limitações em `simulation`, `validation` e `ml`.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from alakoro.ml import api as ml_api
from alakoro.ml import features as ml_features
from alakoro.ml import models as ml_models
from alakoro.processing import dts_inversion
from alakoro.simulation import (
    AcquisitionConfig,
    EventSignatureType,
    SignatureGenerator,
    SurveyPhaseType,
    WellGeometry,
)
from alakoro.validation.signature_validator import SignatureValidator

SECOES_NUMPY = (
    "Parameters",
    "Returns",
    "Raises",
    "Atributos",
    "Attributes",
    "Notas",
    "Notes",
    "Referências",
    "References",
    "Ver também",
    "See Also",
)
UNIDADES = ("°C", "Hz", "m", " s", "dB", "µε", "m/s", "amostra")


def _doc(obj) -> str:
    texto = inspect.getdoc(obj) or ""
    assert texto.strip(), f"{obj!r} está sem docstring"
    return texto


def _tem_secao(texto: str, secao: str) -> bool:
    return f"\n{secao}\n" in f"\n{texto}" and any(
        linha.strip("-") == "" and len(linha.strip()) >= 3 for linha in texto.splitlines()
    )


def _validar_numpy(obj, nome: str, *, parametros: bool = True, retorno: bool = False, unidade: bool = True) -> str:
    texto = _doc(obj)
    if unidade:
        assert any(u in texto for u in UNIDADES), f"{nome}: docstring sem unidade física explícita"
    if parametros:
        assert _tem_secao(texto, "Parameters"), f"{nome}: falta seção NumPy 'Parameters'"
    if retorno:
        assert _tem_secao(texto, "Returns"), f"{nome}: falta seção NumPy 'Returns'"
    return texto


class TestDocstringsSimulation:
    def test_enums_e_dataclasses(self):
        for cls in (SurveyPhaseType, EventSignatureType, WellGeometry, AcquisitionConfig):
            _validar_numpy(cls, cls.__name__, parametros=False)
        _validar_numpy(WellGeometry.depth_array.fget, "WellGeometry.depth_array", parametros=False, retorno=True)
        _validar_numpy(WellGeometry.dx_m.fget, "WellGeometry.dx_m", parametros=False, retorno=True)
        _validar_numpy(
            AcquisitionConfig.n_time_samples.fget, "AcquisitionConfig.n_time_samples", parametros=False, retorno=True
        )

    def test_acquisition_config_documenta_todos_os_campos(self):
        texto = _doc(AcquisitionConfig)
        for campo in dataclasses.fields(AcquisitionConfig):
            assert campo.name in texto, f"AcquisitionConfig não documenta '{campo.name}'"
        assert "trace_interval_s" in texto and "Hz" in texto

    def test_signature_generator_e_constantes(self):
        texto = _validar_numpy(SignatureGenerator, "SignatureGenerator", parametros=False)
        _validar_numpy(SignatureGenerator.__init__, "SignatureGenerator.__init__", retorno=False)
        for const in ("T_GRADIENT", "T_SURFACE", "SNR_DTS", "SNR_DAS"):
            assert const in texto
        assert str(SignatureGenerator.T_GRADIENT) in texto
        assert str(SignatureGenerator.SNR_DTS) in texto
        assert str(SignatureGenerator.SNR_DAS) in texto

    def test_todos_os_19_geradores_documentados(self):
        geradores = [m for m in dir(SignatureGenerator) if m.startswith("generate_")]
        assert len(geradores) == 19
        for nome in geradores:
            texto = _validar_numpy(getattr(SignatureGenerator, nome), nome, parametros=True, retorno=True)
            assert "°C" in texto, f"{nome}: deve documentar temperatura em °C"
            assert "parameters" in texto


class TestDocstringsValidator:
    def test_api_publica(self):
        _validar_numpy(SignatureValidator, "SignatureValidator", parametros=False)
        _validar_numpy(SignatureValidator.__init__, "SignatureValidator.__init__")
        _validar_numpy(SignatureValidator.validate_signature, "validate_signature", parametros=True, retorno=True)
        texto = _validar_numpy(
            SignatureValidator.run_full_validation, "run_full_validation", parametros=True, retorno=True
        )
        assert "90" in texto

    def test_checks_com_faixas_e_unidades(self):
        esperados = {
            "_check_signal_to_noise": "dB",
            "_check_thermal_gradient": "°C/m",
            "_check_lfdas_output": "s",
            "_check_frequency_content": "Hz",
            "_check_transient_presence": None,
            "_check_event_onset": None,
            "_check_thermal_anomalies_cpp": None,
            "_check_geothermal_baseline_cpp": "°C",
            "_check_channel_coherence": None,
        }
        for nome, unidade in esperados.items():
            texto = _doc(getattr(SignatureValidator, nome))
            assert len(texto) >= 40, f"{nome}: docstring muito curta"
            if unidade:
                assert unidade in texto, f"{nome}: falta unidade '{unidade}'"

    def test_constantes_de_classe_coerentes(self):
        assert SignatureValidator.MIN_SNR_DB == 0.5
        assert SignatureValidator.LOC_TOLERANCE_M == 150.0


class TestDocstringsML:
    def test_features_extractors(self):
        _validar_numpy(ml_features.DASFeatureExtractor, "DASFeatureExtractor", parametros=False)
        _validar_numpy(ml_features.DASFeatureExtractor.__init__, "DASFeatureExtractor.__init__")
        _validar_numpy(ml_features.DASFeatureExtractor.__call__, "DASFeatureExtractor.__call__", retorno=True)
        _validar_numpy(ml_features.DTSFeatureExtractor, "DTSFeatureExtractor", parametros=False)
        _validar_numpy(ml_features.DTSFeatureExtractor.__init__, "DTSFeatureExtractor.__init__")
        _validar_numpy(ml_features.DTSFeatureExtractor.__call__, "DTSFeatureExtractor.__call__", retorno=True)
        _validar_numpy(ml_features.DTSFeatureExtractor.delta_T_over_xf, "delta_T_over_xf", retorno=True)
        _validar_numpy(ml_features.extract_features_batch, "extract_features_batch", retorno=True)

    def test_limitacoes_metrologicas_documentadas(self):
        das_spec = _doc(ml_features.DASFeatureExtractor._spectral_features)
        dts_spec = _doc(ml_features.DTSFeatureExtractor._spectral_features)
        assert "1.0" in das_spec and "Hz" in das_spec
        assert "1.0" in dts_spec and "Hz" in dts_spec
        assert "0" in _doc(ml_features.DASFeatureExtractor._wavelet_features)
        assert "amostra" in _doc(ml_features.DASFeatureExtractor._das_features)
        assert "3.0" in _doc(ml_features.DTSFeatureExtractor._anomaly_features)

    def test_models(self):
        for cls, init, fwd in (
            (ml_models.EventCNN, ml_models.EventCNN.__init__, ml_models.EventCNN.forward),
            (ml_models.UNet2D, ml_models.UNet2D.__init__, ml_models.UNet2D.forward),
            (ml_models.FlowRegressor, ml_models.FlowRegressor.__init__, ml_models.FlowRegressor.forward),
        ):
            _validar_numpy(cls, cls.__name__, parametros=False)
            _validar_numpy(init, f"{cls.__name__}.__init__", unidade=False)
            _validar_numpy(fwd, f"{cls.__name__}.forward", retorno=True)
        assert "8" in _doc(ml_models.EventCNN)
        assert "8" in _doc(ml_models.UNet2D)

    def test_flow_regressor_limiares_e_unidades(self):
        texto = _validar_numpy(ml_models.FlowRegressor, "FlowRegressor", parametros=False)
        assert ml_models.FlowRegressor.banda_discriminacao_hz == (15.0, 100.0)
        assert "15.0" in texto and "100.0" in texto and "Hz" in texto
        assert "m/s" in _doc(ml_models.FlowRegressor.physical_inference)
        assert "treinamento" in _doc(ml_models.FlowRegressor.forward)

    def test_api_publica_ml(self):
        for func in (
            ml_api.predict_event,
            ml_api.predict_segmentation,
            ml_api.predict_flow,
            ml_api.load_model_for_inference,
        ):
            _validar_numpy(func, func.__name__, parametros=True, retorno=True, unidade=False)
        assert "0.5" in _doc(ml_api.predict_event)
        assert "m" in _doc(ml_api.predict_flow)


class TestDocstringsProcessing:
    def test_modulo_dts_inversion_documentado(self):
        texto = inspect.getdoc(dts_inversion) or ""
        assert texto.strip(), "alakoro.processing.dts_inversion está sem docstring de módulo"
        assert "DTS" in texto and "°C" in texto

    def test_api_publica_dts_inversion(self):
        funcoes = (
            dts_inversion.modelo_direto_1d,
            dts_inversion.monta_operador_g,
            dts_inversion.aplica_operador_g,
            dts_inversion.inversao_tikhonov,
            dts_inversion.curva_l,
            dts_inversion.invert_thermal_flow_profile,
            dts_inversion.carrega_config_inversao,
        )
        for func in funcoes:
            nome = f"dts_inversion.{func.__name__}"
            texto = _validar_numpy(func, nome, parametros=True, retorno=True)
            assert "°C" in texto, f"{nome}: deve documentar temperatura em °C"
            assert "m" in texto, f"{nome}: deve documentar comprimentos em m"

    def test_unidades_fisicas_dts_inversion(self):
        texto = _doc(dts_inversion.modelo_direto_1d)
        assert "m²/s" in texto and "s" in texto and "°C" in texto
        # seções NumPy com sublinhado válido (Sphinx Napoleon)
        for secao in ("Parameters", "Returns", "Raises"):
            assert f"\n{secao}\n" in f"\n{texto}"
            linhas = texto.splitlines()
            for i, linha in enumerate(linhas[:-1]):
                if linha.strip() == secao:
                    assert linhas[i + 1].strip() == "-" * len(secao)


class TestFormatacaoNapoleon:
    @pytest.mark.parametrize(
        "modulo",
        [ml_features, ml_models, ml_api],
    )
    def test_sublinhados_de_secao_validos(self, modulo):
        """Sphinx Napoleon exige sublinhado de '-' com o mesmo tamanho do título."""
        for _, obj in inspect.getmembers(modulo):
            if inspect.isfunction(obj) or inspect.isclass(obj):
                alvos = [obj]
                if inspect.isclass(obj) and obj.__module__ == modulo.__name__:
                    alvos += [getattr(obj, m) for m in vars(obj) if callable(getattr(obj, m))]
                for alvo in alvos:
                    texto = inspect.getdoc(alvo)
                    if not texto:
                        continue
                    linhas = texto.splitlines()
                    for i, linha in enumerate(linhas[:-1]):
                        if linha.strip() in SECOES_NUMPY:
                            sub = linhas[i + 1].strip()
                            assert sub == "-" * len(
                                linha.strip()
                            ), f"{modulo.__name__}.{alvo.__qualname__}: sublinhado inválido em '{linha.strip()}'"
