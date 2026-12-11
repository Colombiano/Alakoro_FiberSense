"""
Alakoro FiberSense — Processadores Avançados

Wrappers Python de conveniência para processadores C++20:
  - Filtros Butterworth (lowpass, highpass, bandpass)
  - FFT / magnitude spectrum / PSD
  - CWT wavelet (Morlet, Ricker)
  - Detecção de eventos (STA/LTA, Hilbert, Teager-Kaiser)
  - Denoising (median 1D/2D, SVD, wavelet thresholding)
  - Tempo-frequência (espectrograma, correlação cruzada, coerência)
  - Filtros adaptativos (LMS, RLS, gauge-length compensation)
  - Decomposições (EMD, EEMD, NMF)
  - Processadores térmicos para DTS (gradiente, baseline geotérmico,
    anomalias, mediana espacial)

Todas as funções que recebem AlakoroPatch respeitam a modalidade
(DAS/DTS/DSS) e roteiam para a implementação C++ correspondente.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from alakoro_core import (
    DASData,
    DTSData,
    DSSData,
    butterworth_bandpass_d_das as _bw_bandpass_das,
    butterworth_bandpass_d_dts as _bw_bandpass_dts,
    butterworth_highpass_d_das as _bw_highpass_das,
    butterworth_highpass_d_dts as _bw_highpass_dts,
    butterworth_lowpass_d_das as _bw_lowpass_das,
    butterworth_lowpass_d_dts as _bw_lowpass_dts,
    coherence_d_das as _coherence_das,
    coherence_d_dts as _coherence_dts,
    cross_correlation_d_das as _xcorr_das,
    cross_correlation_d_dts as _xcorr_dts,
    cwt_d_das as _cwt_das,
    cwt_d_dts as _cwt_dts,
    eemd_d_das as _eemd_das,
    eemd_d_dts as _eemd_dts,
    emd_d_das as _emd_das,
    emd_d_dts as _emd_dts,
    fk_filter_d_das as _fk_das,
    fk_filter_d_dts as _fk_dts,
    gauge_length_compensation_d_das as _glc_das,
    gauge_length_compensation_d_dts as _glc_dts,
    geothermal_baseline_correction_d as _geothermal_baseline_d,
    hilbert_envelope_d_das as _hilbert_das,
    hilbert_envelope_d_dts as _hilbert_dts,
    lms_filter_d_das as _lms_das,
    lms_filter_d_dts as _lms_dts,
    magnitude_spectrum_d_das as _mag_spec_das,
    magnitude_spectrum_d_dts as _mag_spec_dts,
    median_filter_1d_d_das as _median1d_das,
    median_filter_1d_d_dts as _median1d_dts,
    median_filter_2d_d_das as _median2d_das,
    median_filter_2d_d_dts as _median2d_dts,
    nmf_d_das as _nmf_das,
    nmf_d_dts as _nmf_dts,
    psd_d_das as _psd_das,
    psd_d_dts as _psd_dts,
    rls_filter_d_das as _rls_das,
    rls_filter_d_dts as _rls_dts,
    spatial_median_filter_d as _spatial_median_d,
    spectrogram_d_das as _spectrogram_das,
    spectrogram_d_dts as _spectrogram_dts,
    sta_lta_d_das as _sta_lta_das,
    sta_lta_d_dts as _sta_lta_dts,
    svd_denoise_d_das as _svd_das,
    svd_denoise_d_dts as _svd_dts,
    teager_kaiser_d_das as _teager_das,
    teager_kaiser_d_dts as _teager_dts,
    thermal_anomaly_detection_d as _thermal_anomaly_d,
    thermal_gradient_d as _thermal_gradient_d,
    wavelet_denoise_d_das as _wdn_das,
    wavelet_denoise_d_dts as _wdn_dts,
)

from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.processing.quality import (
    POLITICAS_NAN,
    inspect_channel_validity,
    resumir_quality_flags,
    sanitize_nonfinite,
)

# Tipos de dados C++ expostos para cada modalidade.
SensingData = Union[DASData, DTSData, DSSData]

# DSS ainda não tem processadores avançados dedicados; usamos DAS como fallback.
_PROCESSOR_MAP = {
    "das": {
        "butterworth_lowpass": _bw_lowpass_das,
        "butterworth_highpass": _bw_highpass_das,
        "butterworth_bandpass": _bw_bandpass_das,
        "magnitude_spectrum": _mag_spec_das,
        "psd": _psd_das,
        "cwt": _cwt_das,
        "sta_lta": _sta_lta_das,
        "hilbert_envelope": _hilbert_das,
        "teager_kaiser": _teager_das,
        "median_filter_1d": _median1d_das,
        "median_filter_2d": _median2d_das,
        "svd_denoise": _svd_das,
        "wavelet_denoise": _wdn_das,
        "spectrogram": _spectrogram_das,
        "cross_correlation": _xcorr_das,
        "coherence": _coherence_das,
        "gauge_length_compensation": _glc_das,
        "fk_filter": _fk_das,
        "lms_filter": _lms_das,
        "rls_filter": _rls_das,
        "emd": _emd_das,
        "eemd": _eemd_das,
        "nmf": _nmf_das,
    },
    "dts": {
        "butterworth_lowpass": _bw_lowpass_dts,
        "butterworth_highpass": _bw_highpass_dts,
        "butterworth_bandpass": _bw_bandpass_dts,
        "magnitude_spectrum": _mag_spec_dts,
        "psd": _psd_dts,
        "cwt": _cwt_dts,
        "sta_lta": _sta_lta_dts,
        "hilbert_envelope": _hilbert_dts,
        "teager_kaiser": _teager_dts,
        "median_filter_1d": _median1d_dts,
        "median_filter_2d": _median2d_dts,
        "svd_denoise": _svd_dts,
        "wavelet_denoise": _wdn_dts,
        "spectrogram": _spectrogram_dts,
        "cross_correlation": _xcorr_dts,
        "coherence": _coherence_dts,
        "gauge_length_compensation": _glc_dts,
        "fk_filter": _fk_dts,
        "lms_filter": _lms_dts,
        "rls_filter": _rls_dts,
        "emd": _emd_dts,
        "eemd": _eemd_dts,
        "nmf": _nmf_dts,
    },
    "dss": {
        # fallback para DAS — processadores avançados de DSS serão adicionados
        # em iteração futura, quando houver funções C++ específicas.
        "butterworth_lowpass": _bw_lowpass_das,
        "butterworth_highpass": _bw_highpass_das,
        "butterworth_bandpass": _bw_bandpass_das,
        "magnitude_spectrum": _mag_spec_das,
        "psd": _psd_das,
        "cwt": _cwt_das,
        "sta_lta": _sta_lta_das,
        "hilbert_envelope": _hilbert_das,
        "teager_kaiser": _teager_das,
        "median_filter_1d": _median1d_das,
        "median_filter_2d": _median2d_das,
        "svd_denoise": _svd_das,
        "wavelet_denoise": _wdn_das,
        "spectrogram": _spectrogram_das,
        "cross_correlation": _xcorr_das,
        "coherence": _coherence_das,
        "gauge_length_compensation": _glc_das,
        "fk_filter": _fk_das,
        "lms_filter": _lms_das,
        "rls_filter": _rls_das,
        "emd": _emd_das,
        "eemd": _eemd_das,
        "nmf": _nmf_das,
    },
}


def _data_cls(modality: str):
    """Retorna a classe C++ correspondente à modalidade."""
    modality = modality.lower()
    if modality == "das":
        return DASData
    if modality == "dts":
        return DTSData
    if modality == "dss":
        return DSSData
    raise ValueError(f"Modalidade desconhecida: {modality}")


def _patch_to_sensingdata(patch: AlakoroPatch) -> SensingData:
    """Converte AlakoroPatch para o tipo C++ adequado (DASData/DTSData/DSSData).

    Propaga os metadados de aquisição (`sampling_rate_hz`, `spatial_resolution_m`,
    `gauge_length_m`, `data_units`) para `AcquisitionMetadata` quando presentes.
    """
    data = patch.data.astype(np.float64)
    cls = _data_cls(patch.modality)
    obj = cls(n_times=data.shape[0], n_channels=data.shape[1])
    arr = np.array(obj, copy=False)
    arr[:, :] = data
    attrs = patch.attrs
    dt_s = float(attrs.time_step / np.timedelta64(1, "s"))
    for campo, padrao in (
        ("sampling_rate_hz", 1.0 / dt_s if dt_s > 0 else 0.0),
        ("spatial_resolution_m", float(attrs.distance_step)),
    ):
        valor = float(attrs.get(campo, padrao) or padrao)
        if np.isfinite(valor) and valor > 0.0:
            setattr(obj.metadata, campo, valor)
    gauge = float(attrs.get("gauge_length_m", 0.0) or 0.0)
    if np.isfinite(gauge) and gauge > 0.0:
        obj.metadata.gauge_length_m = gauge
    unidades = attrs.get("data_units", "")
    if unidades is not None:
        obj.metadata.units = str(unidades)
    return obj


def _sensingdata_to_array(obj: SensingData) -> np.ndarray:
    """Retorna cópia dos dados do objeto C++ como array NumPy 2D."""
    return np.array(obj, copy=True)


def _proc(name: str, modality: str):
    """Roteia para o processador C++ correto conforme modalidade."""
    modality = modality.lower()
    if modality not in _PROCESSOR_MAP:
        raise ValueError(f"Modalidade desconhecida: {modality}")
    proc = _PROCESSOR_MAP[modality].get(name)
    if proc is None:
        raise NotImplementedError(
            f"Processador '{name}' não disponível para modalidade '{modality}'"
        )
    return proc


def _prepare_input(
    patch: AlakoroPatch,
    nan_policy: str = "raise",
) -> Tuple[SensingData, Dict[str, Any]]:
    """Inspeciona a qualidade do patch e aplica ``nan_policy`` antes do C++.

    Retorna ``(sensing_data, quality_flags)``. Quando os dados já são finitos
    ou ``nan_policy="preserve"``, reutiliza `_patch_to_sensingdata` sem cópia
    adicional; caso contrário, sanitiza o buffer conforme a política escolhida.
    """
    if nan_policy not in POLITICAS_NAN:
        raise ValueError(f"nan_policy desconhecida: {nan_policy!r}; use uma de {POLITICAS_NAN}")
    arr = np.asarray(patch.data, dtype=np.float64)
    flags = inspect_channel_validity(arr)
    data = _patch_to_sensingdata(patch)
    if flags["n_nonfinite"] > 0 and nan_policy != "preserve":
        np.array(data, copy=False)[:, :] = sanitize_nonfinite(arr, policy=nan_policy)
    return data, flags


def _finalize_patch(
    arr: np.ndarray,
    patch: AlakoroPatch,
    flags: Optional[Dict[str, Any]] = None,
    nan_policy: str = "raise",
    return_quality: bool = False,
) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Reconstrói AlakoroPatch preservando coords/dims/attrs e anexa qualidade.

    Quando ``flags`` é fornecido, grava os contadores escalares JSON-safe em
    ``Patch.attrs`` (``n_nonfinite``, ``n_invalid_channels``, ``n_dead_channels``,
    ``nan_policy``) e a inspeção completa em ``out.quality_flags``.
    """
    from dascore import Patch

    arr_2d = np.asarray(arr, dtype=np.float64).reshape(patch.shape)
    if flags is None:
        new_patch = Patch(
            data=arr_2d,
            coords=patch.patch.coords,
            dims=patch.patch.dims,
            attrs=patch.attrs,
        )
        out = AlakoroPatch(new_patch, well_id=patch.well_id, modality=patch.modality)
        return (out, {}) if return_quality else out

    attrs = dict(patch.attrs)
    attrs.update(resumir_quality_flags(flags, nan_policy))
    new_patch = Patch(
        data=arr_2d,
        coords=patch.patch.coords,
        dims=patch.patch.dims,
        attrs=attrs,
    )
    out = AlakoroPatch(new_patch, well_id=patch.well_id, modality=patch.modality)
    out.quality_flags = {**flags, "nan_policy": str(nan_policy)}
    return (out, dict(out.quality_flags)) if return_quality else out


def _finalize_result(
    result: Any,
    flags: Dict[str, Any],
    nan_policy: str,
    return_quality: bool,
) -> Any:
    """Devolve ``result`` ou ``(result, quality_flags)`` conforme ``return_quality``."""
    if return_quality:
        return result, {**flags, "nan_policy": str(nan_policy)}
    return result


def _patch_from_array(obj: SensingData, patch: AlakoroPatch) -> AlakoroPatch:
    """Reconstrói AlakoroPatch a partir de um objeto C++ preservando metadados."""
    return _finalize_patch(_sensingdata_to_array(obj), patch)  # type: ignore[return-value]


# ──────────────────────────────────────────────────────────────────────────────
# Filtros Butterworth
# ──────────────────────────────────────────────────────────────────────────────

def butterworth_lowpass(patch: AlakoroPatch,
                        sample_rate_hz: float,
                        cutoff_hz: float,
                        *,
                        nan_policy: str = "raise",
                        return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Aplica filtro passa-baixa Butterworth de 2ª ordem.

    ``nan_policy``: ``"raise"`` (padrão), ``"interpolate"``, ``"zero"`` ou ``"preserve"``.
    Com ``return_quality=True``, devolve ``(patch, quality_flags)``.
    """
    data, flags = _prepare_input(patch, nan_policy)
    _proc("butterworth_lowpass", patch.modality)(data, sample_rate_hz, cutoff_hz)
    return _finalize_patch(_sensingdata_to_array(data), patch, flags, nan_policy, return_quality)


def butterworth_highpass(patch: AlakoroPatch,
                         sample_rate_hz: float,
                         cutoff_hz: float,
                         *,
                         nan_policy: str = "raise",
                         return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Aplica filtro passa-alta Butterworth de 2ª ordem (ver ``butterworth_lowpass``)."""
    data, flags = _prepare_input(patch, nan_policy)
    _proc("butterworth_highpass", patch.modality)(data, sample_rate_hz, cutoff_hz)
    return _finalize_patch(_sensingdata_to_array(data), patch, flags, nan_policy, return_quality)


def butterworth_bandpass(patch: AlakoroPatch,
                         sample_rate_hz: float,
                         low_hz: float,
                         high_hz: float,
                         *,
                         nan_policy: str = "raise",
                         return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Aplica filtro passa-faixa Butterworth de 2ª ordem (ver ``butterworth_lowpass``)."""
    data, flags = _prepare_input(patch, nan_policy)
    _proc("butterworth_bandpass", patch.modality)(data, sample_rate_hz, low_hz, high_hz)
    return _finalize_patch(_sensingdata_to_array(data), patch, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# FFT / Espectro
# ──────────────────────────────────────────────────────────────────────────────

def magnitude_spectrum(patch: AlakoroPatch,
                       *,
                       nan_policy: str = "raise",
                       return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula magnitude do espectro por canal.

    Retorna array de shape (n_freq, n_channels), onde n_freq = n_times/2 + 1.
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("magnitude_spectrum", patch.modality)(data)
    return _finalize_result(result, flags, nan_policy, return_quality)


def psd(patch: AlakoroPatch,
        sample_rate_hz: float,
        *,
        nan_policy: str = "raise",
        return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula densidade espectral de potência por canal.

    Retorna array de shape (n_freq, n_channels).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("psd", patch.modality)(data, sample_rate_hz)
    return _finalize_result(result, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# Wavelet
# ──────────────────────────────────────────────────────────────────────────────

def cwt(patch: AlakoroPatch,
        scales: List[float],
        sample_rate_hz: float,
        wavelet: str = "morlet",
        *,
        nan_policy: str = "raise",
        return_quality: bool = False) -> Union[List[np.ndarray], Tuple[List[np.ndarray], Dict[str, Any]]]:
    """
    Calcula CWT para cada canal.

    Retorna lista de arrays com shape (n_scales, n_times).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("cwt", patch.modality)(data, scales, sample_rate_hz, wavelet)
    return _finalize_result(result, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# Detecção de eventos
# ──────────────────────────────────────────────────────────────────────────────

def sta_lta(patch: AlakoroPatch,
            n_sta: int,
            n_lta: int,
            *,
            nan_policy: str = "raise",
            return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula razão STA/LTA para cada canal.

    Retorna array 1D flat com shape (n_valid * n_channels,).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("sta_lta", patch.modality)(data, n_sta, n_lta)
    return _finalize_result(result, flags, nan_policy, return_quality)


def hilbert_envelope(patch: AlakoroPatch,
                     *,
                     nan_policy: str = "raise",
                     return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula a envoltória de Hilbert para cada canal.

    Retorna array 1D flat com shape (n_times * n_channels,).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("hilbert_envelope", patch.modality)(data)
    return _finalize_result(result, flags, nan_policy, return_quality)


def teager_kaiser(patch: AlakoroPatch,
                  *,
                  nan_policy: str = "raise",
                  return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula o operador de energia de Teager-Kaiser para cada canal.

    Retorna array 1D flat com shape (n_times * n_channels,).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("teager_kaiser", patch.modality)(data)
    return _finalize_result(result, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# Denoising
# ──────────────────────────────────────────────────────────────────────────────

def median_filter_1d(patch: AlakoroPatch,
                     window_size: int,
                     *,
                     nan_policy: str = "raise",
                     return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Aplica filtro de mediana 1D por canal (ver ``butterworth_lowpass``)."""
    data, flags = _prepare_input(patch, nan_policy)
    filtered = _proc("median_filter_1d", patch.modality)(data, window_size)
    return _finalize_patch(filtered.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


def median_filter_2d(patch: AlakoroPatch,
                     window_t: int,
                     window_c: int,
                     *,
                     nan_policy: str = "raise",
                     return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Aplica filtro de mediana 2D (tempo x canais) (ver ``butterworth_lowpass``)."""
    data, flags = _prepare_input(patch, nan_policy)
    filtered = _proc("median_filter_2d", patch.modality)(data, window_t, window_c)
    return _finalize_patch(filtered.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


def svd_denoise(patch: AlakoroPatch,
                n_components: int,
                *,
                nan_policy: str = "raise",
                return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Denoising por SVD/PCA mantendo n_components componentes principais."""
    data, flags = _prepare_input(patch, nan_policy)
    denoised = _proc("svd_denoise", patch.modality)(data, n_components)
    return _finalize_patch(denoised.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


def wavelet_denoise(patch: AlakoroPatch,
                    scales: List[float],
                    sample_rate_hz: float,
                    threshold: float,
                    rule: str = "soft",
                    *,
                    nan_policy: str = "raise",
                    return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Denoising por thresholding de coeficientes wavelet (Morlet)."""
    data, flags = _prepare_input(patch, nan_policy)
    denoised = _proc("wavelet_denoise", patch.modality)(
        data, scales, sample_rate_hz, threshold, rule
    )
    return _finalize_patch(denoised.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# Tempo-frequência
# ──────────────────────────────────────────────────────────────────────────────

def spectrogram(patch: AlakoroPatch,
                window_size: int,
                hop_size: int,
                n_fft: int,
                *,
                nan_policy: str = "raise",
                return_quality: bool = False) -> Union[List[np.ndarray], Tuple[List[np.ndarray], Dict[str, Any]]]:
    """
    Calcula o espectrograma para cada canal.

    Retorna lista de arrays com shape (n_frames, n_freq).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("spectrogram", patch.modality)(data, window_size, hop_size, n_fft)
    return _finalize_result(result, flags, nan_policy, return_quality)


def cross_correlation_channels(patch: AlakoroPatch,
                               max_lag: int,
                               *,
                               nan_policy: str = "raise",
                               return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula correlação cruzada entre canais adjacentes.

    Retorna array 1D flat de shape (n_channels * (2*max_lag+1),).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("cross_correlation", patch.modality)(data, max_lag)
    return _finalize_result(result, flags, nan_policy, return_quality)


def coherence_channels(patch: AlakoroPatch,
                       window_size: int,
                       hop_size: int,
                       n_fft: int,
                       *,
                       nan_policy: str = "raise",
                       return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula magnitude squared coherence entre canais adjacentes.

    Retorna array 1D flat de shape (n_channels * (n_fft/2+1),).
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("coherence", patch.modality)(data, window_size, hop_size, n_fft)
    return _finalize_result(result, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# Adaptativos
# ──────────────────────────────────────────────────────────────────────────────

def gauge_length_compensation(patch: AlakoroPatch,
                              gauge_length_m: Optional[float] = None,
                              channel_spacing_m: Optional[float] = None,
                              regularization: float = 0.3,
                              method: str = "tikhonov",
                              diff_order: int = 1,
                              *,
                              nan_policy: str = "preserve",
                              return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Deconvolução espacial do filtro passa-baixa de gauge length (CL-10).

    O gauge length L_G do interrogador DAS atua como uma média móvel espacial
    (boxcar) que atenua estruturas menores que L_G. O método padrão
    (``method="tikhonov"``) resolve em C++20 o problema inverso regularizado
    ``min_x ||A x - y||² + λ ||D_p x||²`` via FFT com reflexão simétrica nas
    bordas (Dean et al., 2017; Shragge et al., 2022), restaurando amplitude e
    bordas na banda passante sem explodir ruído nos nulos espectrais.

    **Limite físico:** a deconvolução regularizada NÃO recupera de forma
    confiável estruturas muito menores que L_G (além do primeiro nulo
    ``kx = 2π/L_G``); seu ganho real é corrigir a atenuação na banda passante
    (``|kx| < 2π/L_G``). ``method="unsharp"`` mantém o realce ad-hoc legado.

    Parameters
    ----------
    patch : AlakoroPatch
        Patch de entrada `(n_times, n_channels)` (DAS, DTS ou DSS).
    gauge_length_m : float, opcional
        Comprimento gauge L_G [m]. Se None, lê `patch.attrs["gauge_length_m"]`.
    channel_spacing_m : float, opcional
        Espaçamento espacial Δz entre canais [m]. Se None, usa
        `patch.attrs["spatial_resolution_m"]` ou `patch.attrs.distance_step`.
    regularization : float
        Peso λ >= 0 da regularização na grade de canais (padrão: 0.3).
    method : str
        ``"tikhonov"`` (padrão) ou ``"unsharp"`` (legado).
    diff_order : int
        Ordem p da suavização no Tikhonov: 0 (Wiener, encolhe DC), 1 (padrão)
        ou 2.
    nan_policy : str, opcional
        ``"preserve"`` (padrão: o núcleo C++ já sanitiza não finitos para zero),
        ``"raise"``, ``"interpolate"`` ou ``"zero"``.
    return_quality : bool, opcional
        Se True, devolve ``(patch, quality_flags)``.

    Returns
    -------
    AlakoroPatch
        Patch compensado com mesmo shape, coordenadas, `time_step`, `distance_step` e `attrs`.
    """
    if method not in ("tikhonov", "unsharp"):
        raise ValueError(f"method deve ser 'tikhonov' ou 'unsharp'; recebido {method!r}")
    attrs = patch.attrs
    g = float(gauge_length_m) if gauge_length_m is not None else float(attrs.get("gauge_length_m", 0.0) or 0.0)
    if channel_spacing_m is not None:
        dz = float(channel_spacing_m)
    else:
        dz = float(attrs.get("spatial_resolution_m", 0.0) or 0.0)
        if dz <= 0.0:
            dz = float(attrs.distance_step)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError("gauge_length_m deve ser finito e > 0 (argumento ou patch.attrs['gauge_length_m'])")
    if not np.isfinite(dz) or dz <= 0.0:
        raise ValueError("channel_spacing_m deve ser finito e > 0 (argumento ou patch.attrs.distance_step)")

    data, flags = _prepare_input(patch, nan_policy)
    compensated = _proc("gauge_length_compensation", patch.modality)(
        data, g, dz, float(regularization), method, int(diff_order)
    )
    return _finalize_patch(compensated, patch, flags, nan_policy, return_quality)


class GaugeLengthCompensator:
    """Compensador de gauge length calibrável (inclusive via Lua, CL-10).

    Os atributos de classe `regularization`, `diff_order` e `method` podem ser
    calibrados por `alakoro.processing.calibration.aplica_calibracao` a partir
    de um arquivo Lua com `return { thresholds = { ... } }` (ex.:
    `examples/calibracao_gauge_length.lua`), sem dependência obrigatória de Lua.

    Parameters
    ----------
    regularization : float
        Peso λ >= 0 da regularização de Tikhonov na grade de canais (padrão: 0.3).
    diff_order : int
        Ordem p da suavização: 0 (Wiener), 1 (padrão) ou 2.
    method : str
        ``"tikhonov"`` (padrão) ou ``"unsharp"`` (legado).
    """

    regularization: float = 0.3
    diff_order: int = 1
    method: str = "tikhonov"

    def __init__(self, regularization: float = 0.3, diff_order: int = 1,
                 method: str = "tikhonov"):
        self.regularization = float(regularization)
        self.diff_order = int(diff_order)
        self.method = str(method)

    def apply(self, patch: AlakoroPatch, gauge_length_m: Optional[float] = None,
              channel_spacing_m: Optional[float] = None) -> AlakoroPatch:
        """Aplica a compensação configurada preservando coordenadas e metadados."""
        return gauge_length_compensation(
            patch,
            gauge_length_m=gauge_length_m,
            channel_spacing_m=channel_spacing_m,
            regularization=self.regularization,
            method=self.method,
            diff_order=self.diff_order,
        )


def fk_filter(patch: AlakoroPatch,
              v_min: float,
              v_max: float = float("inf"),
              sampling_rate_hz: Optional[float] = None,
              channel_spacing_m: Optional[float] = None,
              direction: str = "both",
              velocity_taper_ms: float = 50.0,
              edge_taper: bool = True,
              *,
              nan_policy: str = "preserve",
              return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Filtro 2D f-k / dip-velocity para remoção de ruído coerente de baixa velocidade.

    Aplica FFT 2D no painel `(tempo, canal)` em C++20 e preserva apenas a banda de
    velocidade aparente `v_min <= |v| <= v_max` na direção escolhida, com rampa de
    cosseno nas bordas para evitar ringing e sem introduzir *notches* espectrais
    periódicos de número de onda (Shragge et al., 2022).

    `nan_policy="preserve"` (padrão) mantém a sanitização de não finitos para
    zero já feita pelo núcleo C++; `return_quality=True` devolve `(patch, flags)`.
    """
    attrs = patch.attrs
    if sampling_rate_hz is not None:
        fs_hz = float(sampling_rate_hz)
    else:
        dt_s = float(attrs.time_step / np.timedelta64(1, "s"))
        fs_hz = float(attrs.get("sampling_rate_hz", 0.0) or 0.0)
        if fs_hz <= 0.0 and dt_s > 0.0:
            fs_hz = 1.0 / dt_s
    if channel_spacing_m is not None:
        dz_m = float(channel_spacing_m)
    else:
        dz_m = float(attrs.get("spatial_resolution_m", 0.0) or 0.0)
        if dz_m <= 0.0:
            dz_m = float(attrs.distance_step)
    if not np.isfinite(fs_hz) or fs_hz <= 0.0:
        raise ValueError("sampling_rate_hz deve ser finito e > 0 (argumento ou patch.attrs.time_step)")
    if not np.isfinite(dz_m) or dz_m <= 0.0:
        raise ValueError("channel_spacing_m deve ser finito e > 0 (argumento ou patch.attrs.distance_step)")
    if direction not in ("both", "positive", "negative"):
        raise ValueError(f"direction deve ser 'both', 'positive' ou 'negative'; recebido {direction!r}")

    data, flags = _prepare_input(patch, nan_policy)
    filtrado = _proc("fk_filter", patch.modality)(
        data, float(v_min), float(v_max), fs_hz, dz_m, direction, float(velocity_taper_ms), bool(edge_taper)
    )
    return _finalize_patch(filtrado, patch, flags, nan_policy, return_quality)


def dip_velocity_filter(patch: AlakoroPatch,
                        v_min: float,
                        v_max: float = float("inf"),
                        sampling_rate_hz: Optional[float] = None,
                        channel_spacing_m: Optional[float] = None,
                        direction: str = "both",
                        velocity_taper_ms: float = 50.0,
                        edge_taper: bool = True,
                        *,
                        nan_policy: str = "preserve",
                        return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """Alias de :func:`fk_filter` (filtro 2D de velocidade aparente / dip-velocity)."""
    return fk_filter(
        patch, v_min=v_min, v_max=v_max, sampling_rate_hz=sampling_rate_hz,
        channel_spacing_m=channel_spacing_m, direction=direction,
        velocity_taper_ms=velocity_taper_ms, edge_taper=edge_taper,
        nan_policy=nan_policy, return_quality=return_quality,
    )


class FKFilter:
    """Filtro 2D f-k / dip-velocity calibrável via Lua (CL-14).

    Os atributos de classe `v_min`, `v_max`, `direction`, `velocity_taper_ms` e
    `edge_taper` podem ser calibrados por `aplica_calibracao` a partir de um
    script Lua com `return { thresholds = { ... } }` (ex.:
    `examples/calibracao_edge_reduction.lua`), sem dependência obrigatória de Lua.
    """

    v_min: float = 100.0
    v_max: float = 1500.0
    direction: str = "both"
    velocity_taper_ms: float = 50.0
    edge_taper: bool = True

    def __init__(self, v_min: float = 100.0, v_max: float = 1500.0,
                 direction: str = "both", velocity_taper_ms: float = 50.0,
                 edge_taper: bool = True):
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.direction = str(direction)
        self.velocity_taper_ms = float(velocity_taper_ms)
        self.edge_taper = bool(edge_taper)

    def apply(self, patch: AlakoroPatch, sampling_rate_hz: Optional[float] = None,
              channel_spacing_m: Optional[float] = None) -> AlakoroPatch:
        """Aplica o filtro f-k configurado preservando coordenadas e metadados."""
        return fk_filter(
            patch, v_min=self.v_min, v_max=self.v_max,
            sampling_rate_hz=sampling_rate_hz, channel_spacing_m=channel_spacing_m,
            direction=self.direction, velocity_taper_ms=self.velocity_taper_ms,
            edge_taper=self.edge_taper,
        )  # type: ignore[return-value]


def lms_filter(patch: AlakoroPatch,
               mu: float,
               filter_order: int,
               *,
               nan_policy: str = "raise",
               return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """
    Aplica filtro adaptativo LMS por canal.

    Usa o canal vizinho como referência e retorna o sinal de erro.
    """
    data, flags = _prepare_input(patch, nan_policy)
    filtered = _proc("lms_filter", patch.modality)(data, mu, filter_order)
    return _finalize_patch(filtered.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


def rls_filter(patch: AlakoroPatch,
               lambda_: float,
               delta: float,
               filter_order: int,
               *,
               nan_policy: str = "raise",
               return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """
    Aplica filtro adaptativo RLS por canal.

    Usa o canal vizinho como referência e retorna o sinal de erro.
    """
    data, flags = _prepare_input(patch, nan_policy)
    filtered = _proc("rls_filter", patch.modality)(data, lambda_, delta, filter_order)
    return _finalize_patch(filtered.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# Decomposições
# ──────────────────────────────────────────────────────────────────────────────

def emd(patch: AlakoroPatch,
        max_imfs: int = 5,
        *,
        nan_policy: str = "raise",
        return_quality: bool = False) -> Union[List[List[np.ndarray]], Tuple[List[List[np.ndarray]], Dict[str, Any]]]:
    """
    EMD por canal.

    Retorna lista de listas: [channel][imf] -> array 1D.
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("emd", patch.modality)(data, max_imfs)
    return _finalize_result(result, flags, nan_policy, return_quality)


def eemd(patch: AlakoroPatch,
         n_ensembles: int,
         noise_std: float,
         max_imfs: int = 5,
         *,
         nan_policy: str = "raise",
         return_quality: bool = False) -> Union[List[List[np.ndarray]], Tuple[List[List[np.ndarray]], Dict[str, Any]]]:
    """
    EEMD por canal.

    Retorna lista de listas: [channel][imf] -> array 1D.
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("eemd", patch.modality)(data, n_ensembles, noise_std, max_imfs)
    return _finalize_result(result, flags, nan_policy, return_quality)


def nmf(patch: AlakoroPatch,
        n_components: int,
        max_iter: int = 100,
        *,
        nan_policy: str = "raise",
        return_quality: bool = False) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[Tuple[np.ndarray, np.ndarray], Dict[str, Any]]]:
    """
    NMF da matriz (time, channels).

    Retorna (W, H) onde data ≈ W @ H.
    """
    data, flags = _prepare_input(patch, nan_policy)
    result = _proc("nmf", patch.modality)(data, n_components, max_iter)
    return _finalize_result(result, flags, nan_policy, return_quality)


# ──────────────────────────────────────────────────────────────────────────────
# Processadores térmicos (DTS)
# ──────────────────────────────────────────────────────────────────────────────

def thermal_gradient(patch: AlakoroPatch,
                     depth_step_m: float,
                     *,
                     nan_policy: str = "raise",
                     return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Calcula gradiente térmico dT/dz para cada canal de profundidade.

    Retorna array de shape (n_times, n_channels).
    """
    if patch.modality != "dts":
        raise ValueError("thermal_gradient é exclusivo para modalidade DTS")
    data, flags = _prepare_input(patch, nan_policy)
    result = _thermal_gradient_d(data, depth_step_m)
    return _finalize_result(result, flags, nan_policy, return_quality)


def geothermal_baseline_correction(patch: AlakoroPatch,
                                   depth_step_m: float,
                                   surface_temp: float,
                                   gradient: float,
                                   *,
                                   nan_policy: str = "raise",
                                   return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """
    Remove baseline geotérmico linear estimado de cada perfil de temperatura.
    """
    if patch.modality != "dts":
        raise ValueError("geothermal_baseline_correction é exclusivo para modalidade DTS")
    data, flags = _prepare_input(patch, nan_policy)
    corrected = _geothermal_baseline_d(data, depth_step_m, surface_temp, gradient)
    return _finalize_patch(corrected.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


def thermal_anomaly_detection(patch: AlakoroPatch,
                              threshold_sigma: float,
                              *,
                              nan_policy: str = "raise",
                              return_quality: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """
    Detecta anomalias térmicas por canal usando desvio padrão temporal.

    Retorna array binário de shape (n_times, n_channels).
    """
    if patch.modality != "dts":
        raise ValueError("thermal_anomaly_detection é exclusivo para modalidade DTS")
    data, flags = _prepare_input(patch, nan_policy)
    result = _thermal_anomaly_d(data, threshold_sigma)
    return _finalize_result(result, flags, nan_policy, return_quality)


def spatial_median_filter(patch: AlakoroPatch,
                          window_size: int,
                          *,
                          nan_policy: str = "raise",
                          return_quality: bool = False) -> Union[AlakoroPatch, Tuple[AlakoroPatch, Dict[str, Any]]]:
    """
    Aplica filtro de mediana espacial ao longo da profundidade (DTS).
    """
    if patch.modality != "dts":
        raise ValueError("spatial_median_filter é exclusivo para modalidade DTS")
    data, flags = _prepare_input(patch, nan_policy)
    filtered = _spatial_median_d(data, window_size)
    return _finalize_patch(filtered.reshape(data.n_times, data.n_channels),
                           patch, flags, nan_policy, return_quality)


__all__ = [
    "butterworth_lowpass",
    "butterworth_highpass",
    "butterworth_bandpass",
    "magnitude_spectrum",
    "psd",
    "cwt",
    "sta_lta",
    "hilbert_envelope",
    "teager_kaiser",
    "median_filter_1d",
    "median_filter_2d",
    "svd_denoise",
    "wavelet_denoise",
    "spectrogram",
    "cross_correlation_channels",
    "coherence_channels",
    "gauge_length_compensation",
    "GaugeLengthCompensator",
    "fk_filter",
    "dip_velocity_filter",
    "FKFilter",
    "lms_filter",
    "rls_filter",
    "emd",
    "eemd",
    "nmf",
    "thermal_gradient",
    "geothermal_baseline_correction",
    "thermal_anomaly_detection",
    "spatial_median_filter",
    "extract_lfdas",
    "extract_hf_das",
    "inspect_channel_validity",
    "sanitize_nonfinite",
]


# ──────────────────────────────────────────────────────────────────────────────
# Extração de bandas LF-DAS / HF-DAS (PP:A-03, Onda 2)
# ──────────────────────────────────────────────────────────────────────────────

def _butter_filter_columns(data: np.ndarray,
                           fs_hz: float,
                           kind: str,
                           band_hz: Tuple[float, float]) -> np.ndarray:
    """Filtra um array 2D (time, channels) por canal com Butterworth + filtfilt."""
    from scipy import signal as scipy_signal

    n_t, _ = data.shape
    nyquist = fs_hz / 2.0
    low, high = band_hz
    if not (0.0 < low < high < nyquist):
        raise ValueError(
            f"Banda {band_hz} inválida para Nyquist={nyquist} Hz; "
            "exigido 0 < low < high < Nyquist"
        )
    if n_t < 8:
        raise ValueError(f"Sinal curto demais para filtragem estável (n_t={n_t} < 8)")

    b, a = scipy_signal.butter(4, [low / nyquist, high / nyquist], btype=kind)
    filtered = np.zeros_like(data, dtype=np.float64)
    for c in range(data.shape[1]):
        filtered[:, c] = scipy_signal.filtfilt(b, a, data[:, c])
    return filtered


def extract_lfdas(data: np.ndarray,
                  fs_hz: float,
                  band_hz: Tuple[float, float] = (0.05, 1.0)) -> np.ndarray:
    """
    Extrai a banda LF-DAS (default 0.05–1.0 Hz) de um array (time, channels).

    Conveniência PP:A-03 usada pelas rotas explícitas de análise de fluxo;
    equivale ao filtro de banda de `LFDASProcessor.process_lf`, sem decimação
    nem conversão para temperatura. / Extracts the LF-DAS band (default
    0.05–1.0 Hz) from a (time, channels) array without decimation or
    phase-to-temperature conversion.

    Args:
        data: Array 2D (time, channels).
        fs_hz: Taxa de amostragem temporal [Hz] / Temporal sampling rate.
        band_hz: Banda passa-faixa (low, high) em Hz / Bandpass band.

    Returns:
        Array filtrado com o mesmo shape da entrada / Filtered array.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("extract_lfdas espera array 2D (time, channels)")
    return _butter_filter_columns(arr, fs_hz, "band", band_hz)


def extract_hf_das(data: np.ndarray,
                   fs_hz: float,
                   low_cutoff_hz: float = 1.0) -> np.ndarray:
    """
    Extrai o conteúdo acústico HF-DAS (> low_cutoff_hz, default 1.0 Hz).

    Remove a banda ≤ low_cutoff_hz (incluindo o conteúdo capturado pelo
    low-pass de 1 Hz) — complementar a `extract_lfdas`. / Extracts the HF-DAS
    acoustic content (> low_cutoff_hz, default 1.0 Hz), removing the
    ≤ low_cutoff_hz band.

    Args:
        data: Array 2D (time, channels).
        fs_hz: Taxa de amostragem temporal [Hz] / Temporal sampling rate.
        low_cutoff_hz: Frequência de corte do passa-alta [Hz] / High-pass cutoff.

    Returns:
        Array filtrado com o mesmo shape da entrada / Filtered array.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("extract_hf_das espera array 2D (time, channels)")
    nyquist = fs_hz / 2.0
    if not (0.0 < low_cutoff_hz < nyquist):
        raise ValueError(f"low_cutoff_hz={low_cutoff_hz} inválido para Nyquist={nyquist} Hz")
    from scipy import signal as scipy_signal

    n_t, n_c = arr.shape
    if n_t < 8:
        raise ValueError(f"Sinal curto demais para filtragem estável (n_t={n_t} < 8)")
    b, a = scipy_signal.butter(4, low_cutoff_hz / nyquist, btype="high")
    filtered = np.zeros_like(arr)
    for c in range(n_c):
        filtered[:, c] = scipy_signal.filtfilt(b, a, arr[:, c])
    return filtered
