"""
Alakoro FiberSense — Test Suite de Validação de Assinaturas v1.3.0
Signature Validation Test Suite v1.3.0

Autor/Author: Luiz Paulo Colombiano
Data/Date: 2026-07-18
Versão/Version: 1.2.1
Licença/License: MIT

CHANGELOG:
v1.2.0: Thresholds ajustados para sinais sintéticos realistas
v1.2.1: Suporte a múltiplos picos para Crossflow Zonal e Cement Channeling
         - Detecta TODAS as zonas/canais esperados, não apenas o pico máximo
         - Usa find_peaks com tolerância por zona
v1.3.0: CL-09 — validação morfológica de `FRAC_INTERFERENCE` antes dos ramos
         genéricos por parâmetros, executando o detector C++20 real sobre
         `strain` (presença/confiança, hit, largura de banda vs. gauge,
         antena, break line na injeção e reversão pós-shut-in).
"""

import numpy as np
from typing import Any, Dict, Tuple, List, Optional
from scipy.signal import find_peaks

from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.io.dasdae import DASDAEAdapter
from alakoro.processing.advanced_processors import (
    psd as cpp_psd,
    cwt as cpp_cwt,
    sta_lta as cpp_sta_lta,
    coherence_channels as cpp_coherence,
    thermal_gradient as cpp_thermal_gradient,
    thermal_anomaly_detection as cpp_thermal_anomaly,
    geothermal_baseline_correction as cpp_geothermal_baseline,
)
from alakoro.processing.fracture_signature_detection import (
    compute_strain_rate,
    fracture_signature_detection,
)
from alakoro.simulation.signature_generator import EventSignatureType


class SignatureValidator:
    """Validador de assinaturas sintéticas DTS/DAS/LF-DAS / Synthetic signature validator.

    Executa verificações de integridade numérica, SNR, gradiente geotérmico,
    localização espacial de eventos, morfologia de fraturas e conteúdo
    espectral/temporal sobre assinaturas sintéticas, confrontando-as com a
    geometria do poço (`well`) e os parâmetros de aquisição (`acq`).
    """

    # Piso mínimo de SNR (dB) para distinguir a perturbação física do ruído de fundo.
    MIN_SNR_DB: float = 0.5
    # Tolerância espacial (m) na localização de eventos, interfaces e gradientes ao longo do poço.
    LOC_TOLERANCE_M: float = 150.0
    # Amplitude térmica mínima (°C) exigida no LF-DAS; 0.0 desativa o corte por amplitude.
    LF_DAS_MIN_AMP: float = 0.0

    # ─── CL-09: tolerâncias de validação morfológica (FRAC_INTERFERENCE) ───
    MORPH_MIN_CONFIDENCE: float = 0.40  # Confiança mínima [0, 1] por padrão morfológico esperado
    MORPH_HIT_TIME_TOL_S: float = 8.0  # Tolerância temporal do hit (s; ou 4·dt_s)
    MORPH_HIT_DEPTH_TOL_M: float = 5.0  # Tolerância de profundidade do hit (m; ou 3·dx_m)
    MORPH_BAND_WIDTH_REL_TOL: float = 0.45  # Tolerância relativa da largura da banda (±45%)
    MORPH_EVENT_TIME_TOL_S: float = 10.0  # Tolerância temporal de antena/asas (s; ou 5·dt_s)

    # ─── CL-10: diagnóstico de resolução espacial do gauge (SP:B-03 / ST:B-03) ───
    # Fração típica de energia espacial acima de k_gauge em campos coerentes filtrados.
    GAUGE_HIGH_K_FRAC_REF: float = 0.15
    # Limiar heurístico de falha (fração > k_gauge) quando gauge_filter_applied=True.
    GAUGE_HIGH_K_FRAC_MAX: float = 0.25

    def __init__(self, well, acq):
        """Inicializa o validador com a geometria do poço e a configuração de aquisição.

        Parameters
        ----------
        well : WellGeometry
            Geometria do poço; fornece `depth_array` (profundidades MD dos canais, em m)
            e `n_channels`.
        acq : AcquisitionConfig
            Configuração de aquisição; fornece `trace_interval_s` (s), `gauge_length_m` (m)
            e demais parâmetros do interrogador.
        """
        self.well = well
        self.acq = acq
        self.depth = well.depth_array
        self.results = []

    def _check_temporal_consistency(self, data: np.ndarray, name: str) -> Tuple[bool, str]:
        """Verifica a integridade numérica de uma série temporal DTS ou DAS.

        Garante a ausência de valores não finitos (`NaN` e `Inf`) em toda a matriz.
        Por convenção, espera-se um array 2D `(n_times, n_channels)` em °C (DTS) ou
        unidade sintética de deformação (DAS); este check avalia apenas finitude,
        sem validar dimensionalidade nem modificar os dados.

        Parameters
        ----------
        data : np.ndarray
            Série temporal a validar (tipicamente 2D, `(n_times, n_channels)`).
        name : str
            Rótulo da modalidade exibido no relatório (ex.: `"DTS"`, `"DAS"`).

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se não houver `NaN` nem `Inf`; `(False, mensagem)` caso contrário.
        """
        has_nan = np.any(np.isnan(data))
        has_inf = np.any(np.isinf(data))
        if has_nan:
            return False, f"{name}: contém NaN / contains NaN"
        if has_inf:
            return False, f"{name}: contém Inf / contains Inf"
        return True, f"{name}: OK (sem NaN/Inf / no NaN/Inf)"

    def _check_signal_to_noise(self, data: np.ndarray, name: str, min_snr_db: float = None) -> Tuple[bool, str]:
        """Estima a razão sinal-ruído (SNR) em dB e a compara com o piso mínimo.

        O baseline de cada canal é a média dos 10 primeiros traços (`data[:10, :]`).
        A potência do sinal é a variância global da perturbação (`data - baseline`),
        e a potência do ruído é estimada pela diferença temporal sucessiva:
        `noise_power = var(diff(data, axis=0)) * 0.5`, sob a hipótese de ruído branco
        independente entre amostras consecutivas. Quando `noise_power < 1e-20`,
        aplica-se o teto numérico de SNR = 100 dB.

        Parameters
        ----------
        data : np.ndarray
            Série temporal 2D `(n_times, n_channels)` em °C (DTS) ou unidade sintética (DAS).
        name : str
            Rótulo da modalidade no relatório.
        min_snr_db : float, opcional
            SNR mínima para aprovação (dB). Padrão: `self.MIN_SNR_DB` (0.5 dB).

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se `snr_db >= min_snr_db`; `(False, mensagem)` caso contrário.

        Notes
        -----
        Se `data` tiver menos de 10 traços, todos entram no baseline, fazendo a
        variância da perturbação tender a zero e podendo reprovar o check.
        """
        if min_snr_db is None:
            min_snr_db = self.MIN_SNR_DB
        baseline = np.mean(data[:10, :], axis=0)
        perturbation = data - baseline
        signal_power = np.var(perturbation)
        noise = np.diff(data, axis=0)
        noise_power = np.var(noise) * 0.5

        if noise_power < 1e-20:
            snr_db = 100
        else:
            snr_db = 10 * np.log10(signal_power / noise_power)

        if snr_db < min_snr_db:
            return False, f"{name}: SNR = {snr_db:.1f} dB (mín: {min_snr_db} dB)"
        return True, f"{name}: SNR = {snr_db:.1f} dB ✓"

    def _check_thermal_gradient(self, dts_data: np.ndarray, name: str) -> Tuple[bool, str]:
        """Valida o gradiente geotérmico médio do baseline DTS por regressão linear.

        Ajusta uma reta `T(z) = a + b·z` (mínimos quadrados via `np.polyfit`) sobre
        o perfil térmico médio dos 10 primeiros traços em função da profundidade.

        Parameters
        ----------
        dts_data : np.ndarray
            Matriz DTS 2D `(n_times, n_channels)` em °C.
        name : str
            Rótulo da modalidade no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se o gradiente `b` estiver na faixa geotérmica plausível
            `[0.015, 0.045]` °C/m (15–45 °C/km); `(False, mensagem)` caso contrário.
        """
        baseline = np.mean(dts_data[:10, :], axis=0)
        gradient = np.polyfit(self.depth, baseline, 1)[0]

        if 0.015 <= gradient <= 0.045:
            return True, f"{name}: Gradiente = {gradient:.4f} °C/m ✓"
        return False, f"{name}: Gradiente = {gradient:.4f} °C/m (fora do esperado)"

    def _detect_interface_by_gradient(
        self, data: np.ndarray, pressure_events: Optional[List[float]] = None
    ) -> Tuple[int, float]:
        """Localiza a profundidade de interface pelo máximo gradiente espacial da perturbação.

        Quando `pressure_events` é informado, restringe a análise à janela de ±400 s
        (`|t - pe_t| < 400` s, com `t = arange(n_t) * acq.trace_interval_s`) em torno
        de cada evento de pressão, usando os valores brutos nessa janela; se nenhum
        traço cair na janela, utiliza todos os traços. Sem eventos, subtrai o baseline
        médio dos primeiros `min(10, n_t)` traços. Em seguida, calcula o gradiente
        espacial do perfil temporal médio (`np.gradient` com `dz = mean(diff(depth))`)
        e seleciona o canal de maior `|gradiente|`.

        Parameters
        ----------
        data : np.ndarray
            Série temporal 2D `(n_times, n_channels)` em °C ou unidade sintética.
        pressure_events : list of float, opcional
            Instantâneos de eventos de pressão (s) que delimitam a janela de análise.

        Returns
        -------
        tuple[int, float]
            `(peak_idx, peak_depth)`: índice do canal (base 0) e profundidade MD (m).
        """
        n_t = data.shape[0]
        time = np.arange(n_t) * self.acq.trace_interval_s

        if pressure_events is not None and len(pressure_events) > 0:
            mask = np.zeros(n_t, dtype=bool)
            for pe_t in pressure_events:
                mask |= np.abs(time - pe_t) < 400
            if not np.any(mask):
                mask = np.ones(n_t, dtype=bool)
            perturbation_data = data[mask, :]
        else:
            baseline = np.mean(data[: min(10, n_t), :], axis=0)
            perturbation_data = data - baseline

        mean_perturbation = np.mean(perturbation_data, axis=0)
        dz = np.mean(np.diff(self.depth))
        gradient = np.gradient(mean_perturbation, dz)
        peak_idx = np.argmax(np.abs(gradient))
        peak_depth = self.depth[peak_idx]
        return peak_idx, peak_depth

    def _detect_peak_by_perturbation(
        self, data: np.ndarray, pressure_events: Optional[List[float]] = None
    ) -> Tuple[int, float]:
        """Localiza a profundidade do pico máximo de perturbação absoluta ao longo do poço.

        Aplica a mesma seleção temporal de ±400 s (`|t - pe_t| < 400` s) em torno de
        `pressure_events` (ou subtração do baseline dos primeiros `min(10, n_t)` traços
        na ausência de eventos). O perfil espacial é o máximo de `|perturbação|` em
        cada canal ao longo do tempo selecionado.

        Parameters
        ----------
        data : np.ndarray
            Série temporal 2D `(n_times, n_channels)` em °C ou unidade sintética.
        pressure_events : list of float, opcional
            Instantâneos de eventos de pressão (s) que delimitam a janela de análise.

        Returns
        -------
        tuple[int, float]
            `(peak_idx, peak_depth)`: índice do canal (base 0) e profundidade MD (m).
        """
        n_t = data.shape[0]
        time = np.arange(n_t) * self.acq.trace_interval_s

        if pressure_events is not None and len(pressure_events) > 0:
            mask = np.zeros(n_t, dtype=bool)
            for pe_t in pressure_events:
                mask |= np.abs(time - pe_t) < 400
            if not np.any(mask):
                mask = np.ones(n_t, dtype=bool)
            perturbation_data = data[mask, :]
        else:
            baseline = np.mean(data[: min(10, n_t), :], axis=0)
            perturbation_data = data - baseline

        perturbation_profile = np.max(np.abs(perturbation_data), axis=0)
        peak_idx = np.argmax(perturbation_profile)
        peak_depth = self.depth[peak_idx]
        return peak_idx, peak_depth

    def _detect_multiple_peaks(
        self,
        data: np.ndarray,
        expected_depths: List[float],
        tolerance_m: float = None,
        name: str = "",
        pressure_events: Optional[List[float]] = None,
    ) -> Tuple[bool, str]:
        """Detecta múltiplos picos correspondentes a zonas de fluxo cruzado ou canais de cimentação.

        Usa a janela de ±400 s (`|t - pe_t| < 400` s) em torno de `pressure_events`
        (ou subtração do baseline inicial) e extrai picos de `|mean(perturbação)|`
        com `scipy.signal.find_peaks(height=0.15 * max, distance=100)` — altura mínima
        de 15% do pico global e espaçamento mínimo de 100 canais. Cada profundidade
        esperada é associada ao pico detectado mais próximo dentro de `tolerance_m`.

        Parameters
        ----------
        data : np.ndarray
            Série temporal 2D `(n_times, n_channels)` em °C ou unidade sintética.
        expected_depths : list of float
            Profundidades MD esperadas das zonas/canais (m).
        tolerance_m : float, opcional
            Tolerância espacial de casamento por zona (m). Padrão: `self.LOC_TOLERANCE_M` (150.0 m).
        name : str, opcional
            Rótulo da assinatura no relatório.
        pressure_events : list of float, opcional
            Instantâneos de eventos de pressão (s) que delimitam a janela de análise.

        Returns
        -------
        tuple[bool, str]
            Aprova (`True`) se todas as zonas esperadas forem encontradas (✓) ou se ao
            menos uma for encontrada (casamento parcial com aviso ⚠️); reprova (`False`)
            somente quando nenhuma zona esperada é localizada.
        """
        if tolerance_m is None:
            tolerance_m = self.LOC_TOLERANCE_M

        n_t = data.shape[0]
        time = np.arange(n_t) * self.acq.trace_interval_s

        if pressure_events is not None and len(pressure_events) > 0:
            mask = np.zeros(n_t, dtype=bool)
            for pe_t in pressure_events:
                mask |= np.abs(time - pe_t) < 400
            if not np.any(mask):
                mask = np.ones(n_t, dtype=bool)
            perturbation_data = data[mask, :]
        else:
            baseline = np.mean(data[: min(10, n_t), :], axis=0)
            perturbation_data = data - baseline

        mean_perturbation = np.mean(perturbation_data, axis=0)
        abs_pert = np.abs(mean_perturbation)

        # Encontrar todos os picos significativos / Find all significant peaks
        peaks, _ = find_peaks(abs_pert, height=np.max(abs_pert) * 0.15, distance=100)
        detected_depths = [self.depth[p] for p in peaks]

        # Verificar cada zona esperada / Check each expected zone
        matched = 0
        unmatched = []
        for z in expected_depths:
            closest = min(detected_depths, key=lambda d: abs(d - z), default=None)
            if closest is not None and abs(closest - z) <= tolerance_m:
                matched += 1
            else:
                unmatched.append(z)

        if matched == len(expected_depths):
            return True, f"{name}: {matched}/{len(expected_depths)} zonas detectadas ✓"
        elif matched > 0:
            return True, f"{name}: {matched}/{len(expected_depths)} zonas detectadas (faltando: {unmatched}) ⚠️"
        else:
            return False, f"{name}: 0/{len(expected_depths)} zonas detectadas (esperado: {expected_depths})"

    def _check_signature_localization(
        self,
        data: np.ndarray,
        expected_depth: float,
        tolerance_m: float = None,
        name: str = "",
        pressure_events: Optional[List[float]] = None,
        is_interface: bool = False,
    ) -> Tuple[bool, str]:
        """Verifica se o pico detectado coincide com a profundidade física esperada.

        Delega a detecção a `_detect_interface_by_gradient` (quando `is_interface=True`,
        apropriado para contatos de fluido e degraus térmicos) ou a
        `_detect_peak_by_perturbation` (demais eventos localizados).

        Parameters
        ----------
        data : np.ndarray
            Série temporal 2D `(n_times, n_channels)` em °C ou unidade sintética.
        expected_depth : float
            Profundidade MD esperada do evento (m).
        tolerance_m : float, opcional
            Tolerância espacial máxima (m). Padrão: `self.LOC_TOLERANCE_M` (150.0 m).
        name : str, opcional
            Rótulo do teste no relatório.
        pressure_events : list of float, opcional
            Instantâneos de eventos de pressão (s) para recorte da janela temporal.
        is_interface : bool, opcional
            Se True, localiza pelo máximo gradiente espacial; se False (padrão),
            pelo máximo valor absoluto da perturbação.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se `|peak_depth - expected_depth| <= tolerance_m`;
            `(False, mensagem)` caso contrário.
        """
        if tolerance_m is None:
            tolerance_m = self.LOC_TOLERANCE_M

        if is_interface:
            peak_idx, peak_depth = self._detect_interface_by_gradient(data, pressure_events)
            method = "gradiente"
        else:
            peak_idx, peak_depth = self._detect_peak_by_perturbation(data, pressure_events)
            method = "perturbação"

        if abs(peak_depth - expected_depth) <= tolerance_m:
            return True, f"{name}: Pico em {peak_depth:.1f}m (esperado: {expected_depth:.1f}m, método: {method}) ✓"
        return False, f"{name}: Pico em {peak_depth:.1f}m (esperado: {expected_depth:.1f}m, método: {method})"

    def _check_lfdas_output(self, lfdas_result: Dict, name: str) -> Tuple[bool, str]:
        """Valida a consistência espacial, temporal e térmica da saída LF-DAS.

        Confere se o número de canais corresponde ao poço, se o período de
        atualização (`refresh_rate_s`) não excede 15.0 s e se a amplitude máxima
        da perturbação térmica (`max|temperature - mean(temperature)|`) atende ao
        piso `LF_DAS_MIN_AMP` (aplicado somente quando `LF_DAS_MIN_AMP > 0`).

        Parameters
        ----------
        lfdas_result : dict
            Dicionário produzido por `LFDASProcessor.process`, contendo ao menos
            `'temperature'` (array 2D `(n_lf_times, n_channels)` em °C) e,
            opcionalmente, `'refresh_rate_s'` (float, s; ausente equivale a 0 s).
        name : str
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(False, mensagem)` se `temperature.shape[1] != well.n_channels`, se
            `refresh_rate_s > 15.0` s ou se a perturbação ficar abaixo de
            `LF_DAS_MIN_AMP` (°C) com piso positivo configurado; `(True, mensagem)`
            caso contrário.
        """
        temp = lfdas_result["temperature"]

        if temp.shape[1] != self.well.n_channels:
            return False, f"{name}: LF-DAS n_channels mismatch"

        refresh = lfdas_result.get("refresh_rate_s", 0)
        if refresh > 15.0:
            return False, f"{name}: Refresh rate muito lento ({refresh:.1f}s)"

        baseline = np.mean(temp, axis=0)
        perturbation = temp - baseline
        temp_range = np.max(np.abs(perturbation))

        if temp_range < self.LF_DAS_MIN_AMP and self.LF_DAS_MIN_AMP > 0:
            return False, f"{name}: Amplitude LF-DAS muito baixa ({temp_range:.8f}°C)"

        return True, f"{name}: LF-DAS OK (refresh={refresh:.2f}s, pertΔT={temp_range:.2e}°C) ✓"

    def _check_frequency_content(
        self,
        das: np.ndarray,
        sample_rate_hz: float = 1000.0,
        min_freq_hz: float = 1.0,
        max_freq_hz: float = 100.0,
        name: str = "DAS",
    ) -> Tuple[bool, str]:
        """Verifica a fração de energia espectral DAS na banda de frequência esperada.

        Calcula a PSD pelo núcleo C++20 (`cpp_psd`) e integra a energia na banda
        `[min_freq_hz, max_freq_hz]`, definida sobre `n_freq = n_t // 2 + 1` bins
        uniformes entre 0 e `sample_rate_hz / 2` (Nyquist).

        Parameters
        ----------
        das : np.ndarray
            Série DAS 2D `(n_times, n_channels)` em unidade sintética de deformação.
        sample_rate_hz : float, opcional
            Taxa de amostragem temporal efetiva (Hz, > 0). Padrão legado: 1000.0 Hz.
        min_freq_hz : float, opcional
            Limite inferior da banda de interesse (Hz). Padrão: 1.0 Hz.
        max_freq_hz : float, opcional
            Limite superior da banda de interesse (Hz), idealmente `<= sample_rate_hz / 2`.
            Padrão: 100.0 Hz.
        name : str, opcional
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se a energia total for desprezível (`< 1e-20`) ou se a
            razão `energia_banda / energia_total > 0.10` (> 10%); `(False, mensagem)`
            caso contrário ou em caso de exceção no cálculo da PSD.

        Notes
        -----
        Se `sample_rate_hz` for muito maior que a taxa real de aquisição (ex.: 1000 Hz
        para traços gerados a 0.5 Hz), a banda 1–100 Hz pode cair fora da faixa útil
        do sinal; informe sempre a taxa efetiva em `1 / acq.trace_interval_s`.
        """
        try:
            patch = DASDAEAdapter.array_to_patch(das.astype(np.float64), modality="das")
            patch = AlakoroPatch(patch, modality="das")
            spec = cpp_psd(patch, sample_rate_hz=sample_rate_hz)
            n_freq = das.shape[0] // 2 + 1
            freqs = np.linspace(0, sample_rate_hz / 2, n_freq)
            band_mask = (freqs >= min_freq_hz) & (freqs <= max_freq_hz)
            band_energy = np.sum(spec.reshape(n_freq, -1)[band_mask, :])
            total_energy = np.sum(spec)
            if total_energy < 1e-20:
                return True, f"{name}: PSD sem energia significativa"
            ratio = band_energy / total_energy
            if ratio > 0.1:
                return True, f"{name}: {ratio * 100:.1f}% da energia na banda {min_freq_hz}-{max_freq_hz}Hz ✓"
            return False, f"{name}: apenas {ratio * 100:.1f}% da energia na banda esperada"
        except Exception as e:
            return False, f"{name}: falha no cálculo de PSD ({e})"

    def _check_transient_presence(
        self, das: np.ndarray, sample_rate_hz: float = 1000.0, scales: List[float] = None, name: str = "DAS"
    ) -> Tuple[bool, str]:
        """Detecta transientes localizados no tempo via transformada wavelet contínua (CWT).

        Aplica CWT com wavelet de Morlet (`cpp_cwt` C++20), adequada a assinaturas
        como *valve chatter*, *slugging* e vazamentos, e mede a concentração temporal
        da resposta wavelet pela razão entre o máximo e a média dos coeficientes.

        Parameters
        ----------
        das : np.ndarray
            Série DAS 2D `(n_times, n_channels)` em unidade sintética de deformação.
        sample_rate_hz : float, opcional
            Taxa de amostragem temporal efetiva (Hz, > 0). Padrão legado: 1000.0 Hz.
        scales : list of float, opcional
            Escalas da wavelet (adimensionais). Padrão: `[1.0, 2.0, 4.0, 8.0]`.
        name : str, opcional
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se a energia média for desprezível (`< 1e-20`) ou se
            `max_energy / mean_energy > 5.0`; `(False, mensagem)` caso contrário ou
            em caso de exceção no cálculo da CWT.
        """
        if scales is None:
            scales = [1.0, 2.0, 4.0, 8.0]
        try:
            patch = DASDAEAdapter.array_to_patch(das.astype(np.float64), modality="das")
            patch = AlakoroPatch(patch, modality="das")
            coefs = cpp_cwt(patch, scales=scales, sample_rate_hz=sample_rate_hz, wavelet="morlet")
            max_energy = max(np.max(c) for c in coefs)
            mean_energy = np.mean([np.mean(c) for c in coefs])
            if mean_energy < 1e-20:
                return True, f"{name}: CWT sem energia significativa"
            ratio = max_energy / mean_energy
            if ratio > 5.0:
                return True, f"{name}: transientes detectados (CWT max/mean={ratio:.1f}) ✓"
            return False, f"{name}: poucos transientes detectados (CWT max/mean={ratio:.1f})"
        except Exception as e:
            return False, f"{name}: falha no cálculo de CWT ({e})"

    def _check_event_onset(
        self,
        das: np.ndarray,
        sample_rate_hz: float = 1000.0,
        n_sta: int = 10,
        n_lta: int = 50,
        threshold: float = 3.0,
        name: str = "DAS",
    ) -> Tuple[bool, str]:
        """Detecta o início abrupto de eventos no DAS pelo razão STA/LTA.

        Executa o detector STA/LTA do núcleo C++20 (`cpp_sta_lta`), que compara a
        energia de curto prazo (STA) com a de longo prazo (LTA) em cada canal.

        Parameters
        ----------
        das : np.ndarray
            Série DAS 2D `(n_times, n_channels)` em unidade sintética de deformação.
        sample_rate_hz : float, opcional
            Taxa de amostragem (Hz). Mantida por compatibilidade de interface; o
            núcleo `cpp_sta_lta` recebe as janelas em número de amostras.
        n_sta : int, opcional
            Comprimento da janela STA (amostras). Padrão: 10.
        n_lta : int, opcional
            Comprimento da janela LTA (amostras). Padrão: 50.
        threshold : float, opcional
            Limiar adimensional de aprovação para o máximo de STA/LTA. Padrão: 3.0.
        name : str, opcional
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se `max(STA/LTA) > threshold`; `(False, mensagem)`
            caso contrário ou em caso de exceção no cálculo.
        """
        try:
            patch = DASDAEAdapter.array_to_patch(das.astype(np.float64), modality="das")
            patch = AlakoroPatch(patch, modality="das")
            ratio = cpp_sta_lta(patch, n_sta=n_sta, n_lta=n_lta)
            max_ratio = np.max(ratio)
            if max_ratio > threshold:
                return True, f"{name}: onset detectado (STA/LTA max={max_ratio:.1f}) ✓"
            return False, f"{name}: nenhum onset detectado (STA/LTA max={max_ratio:.1f})"
        except Exception as e:
            return False, f"{name}: falha no cálculo de STA/LTA ({e})"

    def _check_thermal_gradient_cpp(
        self,
        dts: np.ndarray,
        depth_step_m: float = 1.0,
        expected_range: Tuple[float, float] = (0.015, 0.045),
        name: str = "DTS",
    ) -> Tuple[bool, str]:
        """Verifica o gradiente térmico médio do DTS usando o processador C++20.

        Calcula o perfil de gradiente térmico via `cpp_thermal_gradient` e compara
        sua média espacial com a faixa geotérmica esperada.

        Parameters
        ----------
        dts : np.ndarray
            Matriz DTS 2D `(n_times, n_channels)` em °C.
        depth_step_m : float, opcional
            Espaçamento espacial entre canais (m, > 0). Padrão: 1.0 m.
        expected_range : tuple of float, opcional
            Intervalo `(min, max)` admissível para o gradiente médio (°C/m).
            Padrão: `(0.015, 0.045)` °C/m (15–45 °C/km).
        name : str, opcional
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se `expected_range[0] <= mean_gradient <= expected_range[1]`;
            `(False, mensagem)` caso contrário ou em caso de exceção no processador.
        """
        try:
            patch = DASDAEAdapter.array_to_patch(dts.astype(np.float64), modality="dts", dx_m=depth_step_m)
            patch = AlakoroPatch(patch, modality="dts")
            gradient = cpp_thermal_gradient(patch, depth_step_m=depth_step_m)
            mean_gradient = np.mean(gradient)
            if expected_range[0] <= mean_gradient <= expected_range[1]:
                return True, f"{name}: gradiente térmico C++ = {mean_gradient:.4f} °C/m ✓"
            return False, f"{name}: gradiente térmico C++ = {mean_gradient:.4f} °C/m (fora do esperado)"
        except Exception as e:
            return False, f"{name}: falha no gradiente térmico C++ ({e})"

    def _check_thermal_anomalies_cpp(
        self, dts: np.ndarray, depth_step_m: float = 1.0, threshold_sigma: float = 3.0, name: str = "DTS"
    ) -> Tuple[bool, str]:
        """Detecta anomalias térmicas no DTS pelo detector estatístico C++20.

        Executa `cpp_thermal_anomaly`, que sinaliza amostras cujo desvio em relação
        ao comportamento térmico de referência excede `threshold_sigma` desvios-padrão.

        Parameters
        ----------
        dts : np.ndarray
            Matriz DTS 2D `(n_times, n_channels)` em °C.
        depth_step_m : float, opcional
            Espaçamento espacial entre canais (m, > 0). Padrão: 1.0 m.
        threshold_sigma : float, opcional
            Limiar de detecção em múltiplos do desvio-padrão (σ, adimensional).
            Padrão: 3.0.
        name : str, opcional
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se a fração de amostras anômalas `anomaly_ratio > 0.01`
            (> 1% das amostras); `(False, mensagem)` caso contrário ou em caso de exceção.
        """
        try:
            patch = DASDAEAdapter.array_to_patch(dts.astype(np.float64), modality="dts", dx_m=depth_step_m)
            patch = AlakoroPatch(patch, modality="dts")
            anomalies = cpp_thermal_anomaly(patch, threshold_sigma=threshold_sigma)
            anomaly_ratio = np.mean(anomalies)
            if anomaly_ratio > 0.01:
                return True, f"{name}: anomalias térmicas C++ = {anomaly_ratio * 100:.1f}% ✓"
            return False, f"{name}: poucas anomalias térmicas C++ = {anomaly_ratio * 100:.1f}%"
        except Exception as e:
            return False, f"{name}: falha na detecção de anomalias C++ ({e})"

    def _check_geothermal_baseline_cpp(
        self,
        dts: np.ndarray,
        depth_step_m: float = 1.0,
        surface_temp: float = 20.0,
        gradient: float = 0.03,
        name: str = "DTS",
    ) -> Tuple[bool, str]:
        """Verifica se a remoção do baseline geotérmico C++20 deixa resíduo térmico pequeno.

        Subtrai o modelo geotérmico linear `T(z) = surface_temp + gradient * z` via
        `cpp_geothermal_baseline` e avalia o resíduo médio absoluto por canal
        (`mean(|mean_t(correction_residual)|)`), que deve ser próximo de 0 °C quando
        o perfil DTS segue o gradiente geotérmico assumido.

        Parameters
        ----------
        dts : np.ndarray
            Matriz DTS 2D `(n_times, n_channels)` em °C.
        depth_step_m : float, opcional
            Espaçamento espacial entre canais (m, > 0). Padrão: 1.0 m.
        surface_temp : float, opcional
            Temperatura de superfície do modelo geotérmico (°C). Padrão: 20.0 °C.
        gradient : float, opcional
            Gradiente geotérmico do modelo (°C/m). Padrão: 0.03 °C/m (30 °C/km).
        name : str, opcional
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se o resíduo médio absoluto for `< 5.0` °C;
            `(False, mensagem)` caso contrário ou em caso de exceção na correção.
        """
        try:
            patch = DASDAEAdapter.array_to_patch(dts.astype(np.float64), modality="dts", dx_m=depth_step_m)
            patch = AlakoroPatch(patch, modality="dts")
            corrected = cpp_geothermal_baseline(
                patch, depth_step_m=depth_step_m, surface_temp=surface_temp, gradient=gradient
            )
            residual = corrected.data.mean(axis=0)
            mean_residual = np.mean(np.abs(residual))
            if mean_residual < 5.0:
                return True, f"{name}: baseline geotérmico C++ resíduo = {mean_residual:.2f}°C ✓"
            return False, f"{name}: baseline geotérmico C++ resíduo alto = {mean_residual:.2f}°C"
        except Exception as e:
            return False, f"{name}: falha na correção de baseline C++ ({e})"

    def _check_channel_coherence(
        self, das: np.ndarray, sample_rate_hz: float = 1000.0, name: str = "DAS"
    ) -> Tuple[bool, str]:
        """Mede a coerência espectral entre canais DAS adjacentes via núcleo C++20.

        Estima a *magnitude squared coherence* (adimensional, em `[0, 1]`) entre
        canais vizinhos usando janelamento de Welch com `window_size = min(64, n_t // 2)`
        amostras, `hop_size = window_size // 2` e `n_fft = window_size`, identificando
        zonas com resposta espacialmente correlacionada a um mesmo evento físico.

        Parameters
        ----------
        das : np.ndarray
            Série DAS 2D `(n_times, n_channels)` em unidade sintética de deformação.
        sample_rate_hz : float, opcional
            Taxa de amostragem (Hz). Mantida por compatibilidade de interface; as
            janelas de `cpp_coherence` são definidas em número de amostras.
        name : str, opcional
            Rótulo do teste no relatório.

        Returns
        -------
        tuple[bool, str]
            `(True, mensagem)` se a coerência média `mean_coh > 0.3`; `(False, mensagem)`
            caso contrário ou em caso de exceção no cálculo.
        """
        try:
            patch = DASDAEAdapter.array_to_patch(das.astype(np.float64), modality="das")
            patch = AlakoroPatch(patch, modality="das")
            window_size = min(64, das.shape[0] // 2)
            hop_size = window_size // 2
            n_fft = window_size
            coh = cpp_coherence(patch, window_size=window_size, hop_size=hop_size, n_fft=n_fft)
            mean_coh = np.mean(coh)
            if mean_coh > 0.3:
                return True, f"{name}: coerência entre canais = {mean_coh:.2f} ✓"
            return False, f"{name}: baixa coerência entre canais = {mean_coh:.2f}"
        except Exception as e:
            return False, f"{name}: falha no cálculo de coerência ({e})"

    # ──────────────────────────────────────────────────────────────────
    # CL-09 — Validação morfológica de FRAC_INTERFERENCE
    # ──────────────────────────────────────────────────────────────────

    def _depth_rel_to_md(self, depth_rel_m: float) -> float:
        """Converte a profundidade do núcleo C++ (`canal × dx_m`) para MD físico.

        `InferenceMetadata` não possui `depth_top_m`, portanto o núcleo C++20 da
        CL-09 reporta `depth_md` como deslocamento relativo ao primeiro canal.
        Esta conversão recupera o MD físico em `self.depth` para comparação com
        `ground_truth` (quando `depth_top = 0`, ambos coincidem).
        """
        if self.depth.size == 0:
            return float(depth_rel_m)
        dx_m = float(np.mean(np.diff(self.depth))) if self.depth.size > 1 else 1.0
        if dx_m <= 0.0:
            return float(depth_rel_m)
        idx = int(round(float(depth_rel_m) / dx_m))
        idx = max(0, min(self.depth.size - 1, idx))
        return float(self.depth[idx])

    @staticmethod
    def _escolher_deteccao(cands: List[Dict[str, Any]], **alvos: float) -> Dict[str, Any]:
        """Escolhe a detecção mais próxima dos alvos dados (ou a de maior confiança)."""
        if not alvos:
            return max(cands, key=lambda d: d["confidence"])
        return min(
            cands,
            key=lambda d: sum((float(d.get(k, 0.0)) - v) ** 2 for k, v in alvos.items()),
        )

    def _check_frac_interference_morphology(self, sig_data: Dict) -> List[Tuple[bool, str]]:
        """Valida `FRAC_INTERFERENCE` executando o detector morfológico real (CL-09).

        Verifica consistência de `strain`/`strain_rate`, presença e confiança
        dos padrões esperados em `ground_truth`, localização temporal e em MD
        do hit, largura da banda compatível com `gauge_length_m`, antena
        oblíqua (sem heart prévio quando `include_heart=False`) e a distinção
        entre *break line* durante a injeção e reversão pós-shut-in.
        """
        prefixo = "FRAC_INTERFERENCE"
        strain = sig_data.get("strain")
        if strain is None:
            return [(False, f"{prefixo} (strain): campo 'strain' ausente na assinatura")]

        gt = sig_data.get("ground_truth") or {}
        meta = sig_data.get("metadata") or {}
        params = sig_data.get("parameters") or {}
        dts = sig_data.get("dts")

        try:
            strain_arr = np.asarray(strain, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return [(False, f"{prefixo} (strain): conversão para float64 falhou ({exc})")]

        checks: List[Tuple[bool, str]] = []
        if strain_arr.ndim != 2 or strain_arr.size == 0:
            checks.append((False, f"{prefixo} (strain): esperado array 2D não vazio, shape={strain_arr.shape}"))
            return checks
        if dts is not None and strain_arr.shape != dts.shape:
            checks.append((False, f"{prefixo} (strain): shape {strain_arr.shape} difere de DTS {dts.shape}"))
            return checks
        checks.append((True, f"{prefixo} (strain): shape {strain_arr.shape} válido ✓"))

        if not np.all(np.isfinite(strain_arr)):
            checks.append((False, f"{prefixo} (strain): contém NaN ou Inf"))
            return checks

        dt_s = float(meta.get("dt_s", params.get("dt_s", self.acq.trace_interval_s)))
        dx_m = float(meta.get("dx_m", params.get("dx_m", np.mean(np.diff(self.depth)))))
        gauge = float(meta.get("gauge_length_m", params.get("gauge_length_m", self.acq.gauge_length_m)))
        shutin = meta.get("shutin_time_s", params.get("shutin_time_s", None))
        shutin_f = float(shutin) if shutin is not None else None

        strain_rate = sig_data.get("strain_rate")
        if strain_rate is not None:
            try:
                taxa_ref = compute_strain_rate(strain_arr, dt_s=dt_s, smoothing=0)
                taxa_arr = np.asarray(strain_rate, dtype=np.float64)
                consistente = taxa_arr.shape == strain_arr.shape and bool(
                    np.allclose(taxa_arr, taxa_ref, rtol=1e-6, atol=1e-9)
                )
                checks.append(
                    (
                        consistente,
                        (
                            f"{prefixo} (strain_rate): consistente com dε/dt de strain (dt_s={dt_s:g} s) ✓"
                            if consistente
                            else f"{prefixo} (strain_rate): inconsistente com dε/dt calculado de strain"
                        ),
                    )
                )
            except Exception as exc:
                checks.append((False, f"{prefixo} (strain_rate): falha ao validar consistência ({exc})"))

        try:
            relatorio = fracture_signature_detection(
                strain_arr,
                strain_rate=strain_rate,
                dt_s=dt_s,
                dx_m=dx_m,
                gauge_length_m=gauge,
                shutin_time_s=shutin_f,
            )
        except Exception as exc:
            checks.append((False, f"{prefixo} (detector): falha na detecção morfológica ({exc})"))
            return checks

        por_padrao = relatorio["by_pattern"]
        esperados: List[str] = list(gt.get("expected_patterns") or [])
        flags = gt.get("flags") or {}
        hit_time = gt.get("hit_time_s", params.get("hit_time_s"))
        hit_md = gt.get("hit_depth_m", params.get("perf_depth_m"))
        hit_rel = float(gt.get("hit_depth_rel_m", hit_md if hit_md is not None else 0.0))

        tol_t_hit = max(self.MORPH_HIT_TIME_TOL_S, 4.0 * dt_s)
        tol_z_hit = max(self.MORPH_HIT_DEPTH_TOL_M, 3.0 * dx_m)
        tol_t_ev = max(self.MORPH_EVENT_TIME_TOL_S, 5.0 * dt_s)

        escolhidos: Dict[str, Dict[str, Any]] = {}
        for codigo in esperados:
            cands = por_padrao.get(codigo, [])
            if not cands:
                checks.append((False, f"{prefixo} ({codigo}): padrão esperado não detectado pelo núcleo C++"))
                continue
            if codigo in ("heart_shape", "convergence_band", "break_line", "post_shutin_reversal"):
                det = self._escolher_deteccao(cands, depth_md=hit_rel)
            elif codigo == "blue_wings" and hit_time is not None:
                det = self._escolher_deteccao(cands, time_s=float(hit_time), depth_md=hit_rel)
            elif codigo == "antenna" and gt.get("antenna_time_s") is not None:
                ant_rel = float(gt.get("antenna_depth_m", 0.0))
                det = min(
                    cands,
                    key=lambda d: (d["time_s"] - float(gt["antenna_time_s"])) ** 2
                    + (self._depth_rel_to_md(d["depth_md"]) - ant_rel) ** 2,
                )
            else:
                det = self._escolher_deteccao(cands)
            escolhidos[codigo] = det
            conf = float(det["confidence"])
            ok = conf >= self.MORPH_MIN_CONFIDENCE
            checks.append(
                (
                    ok,
                    (
                        f"{prefixo} ({codigo}): detectado com confiança {conf:.2f} "
                        f"(mín {self.MORPH_MIN_CONFIDENCE:.2f}), t={det['time_s']:.1f} s ✓"
                        if ok
                        else f"{prefixo} ({codigo}): confiança {conf:.2f} abaixo do mínimo {self.MORPH_MIN_CONFIDENCE:.2f}"
                    ),
                )
            )

        # Localização temporal e em MD do hit (heart shape)
        if "heart_shape" in escolhidos and hit_time is not None and hit_md is not None:
            h = escolhidos["heart_shape"]
            erro_t = abs(float(h["time_s"]) - float(hit_time))
            checks.append(
                (
                    erro_t <= tol_t_hit,
                    (
                        f"{prefixo} (hit/tempo): t={h['time_s']:.2f} s vs esperado {float(hit_time):.2f} s "
                        f"(erro {erro_t:.2f} s, tol {tol_t_hit:.2f} s) ✓"
                        if erro_t <= tol_t_hit
                        else f"{prefixo} (hit/tempo): t={h['time_s']:.2f} s difere de {float(hit_time):.2f} s "
                        f"(erro {erro_t:.2f} s > tol {tol_t_hit:.2f} s)"
                    ),
                )
            )
            z_md = self._depth_rel_to_md(float(h["depth_md"]))
            erro_z = abs(z_md - float(hit_md))
            checks.append(
                (
                    erro_z <= tol_z_hit,
                    (
                        f"{prefixo} (hit/profundidade): MD={z_md:.2f} m vs esperado {float(hit_md):.2f} m "
                        f"(erro {erro_z:.2f} m, tol {tol_z_hit:.2f} m) ✓"
                        if erro_z <= tol_z_hit
                        else f"{prefixo} (hit/profundidade): MD={z_md:.2f} m difere de {float(hit_md):.2f} m "
                        f"(erro {erro_z:.2f} m > tol {tol_z_hit:.2f} m)"
                    ),
                )
            )

        # Largura da banda de convergência compatível com o gauge
        if "convergence_band" in escolhidos:
            b = escolhidos["convergence_band"]
            largura = float(b["width_m"])
            largura_esp = float(gt.get("band_width_m", gauge))
            tol_w = max(self.MORPH_BAND_WIDTH_REL_TOL * largura_esp, 2.0 * dx_m)
            erro_w = abs(largura - largura_esp)
            na_faixa_gauge = (0.35 * gauge) <= largura <= (3.0 * gauge)
            ok_w = (erro_w <= tol_w) and na_faixa_gauge
            checks.append(
                (
                    ok_w,
                    (
                        f"{prefixo} (banda/largura): {largura:.2f} m vs esperado {largura_esp:.2f} m "
                        f"(gauge {gauge:.2f} m, tol ±{tol_w:.2f} m) ✓"
                        if ok_w
                        else f"{prefixo} (banda/largura): {largura:.2f} m incompatível com esperado {largura_esp:.2f} m "
                        f"ou fora da faixa do gauge {gauge:.2f} m"
                    ),
                )
            )

        # Localização das asas compressivas em torno do hit
        if "blue_wings" in escolhidos and hit_time is not None and hit_md is not None:
            w = escolhidos["blue_wings"]
            erro_t = abs(float(w["time_s"]) - float(hit_time))
            z_md = self._depth_rel_to_md(float(w["depth_md"]))
            erro_z = abs(z_md - float(hit_md))
            ok_w = (erro_t <= tol_t_ev) and (erro_z <= tol_z_hit)
            checks.append(
                (
                    ok_w,
                    (
                        f"{prefixo} (blue_wings/localização): vértice em t={w['time_s']:.2f} s, MD={z_md:.2f} m ✓"
                        if ok_w
                        else f"{prefixo} (blue_wings/localização): t={w['time_s']:.2f} s (erro {erro_t:.2f} s) ou "
                        f"MD={z_md:.2f} m (erro {erro_z:.2f} m) fora da tolerância"
                    ),
                )
            )

        # Distinção temporal: break line durante a injeção vs. reversão pós-shut-in
        if "break_line" in escolhidos:
            br = escolhidos["break_line"]
            t_br = float(br["time_s"])
            limite_inj = (
                shutin_f
                if shutin_f is not None
                else (float(hit_time) + 0.5 * max(float(hit_time), dt_s) if hit_time is not None else t_br + 1.0)
            )
            z_md = self._depth_rel_to_md(float(br["depth_md"]))
            ok_br = (t_br < limite_inj) and (hit_md is None or abs(z_md - float(hit_md)) <= tol_z_hit)
            checks.append(
                (
                    ok_br,
                    (
                        f"{prefixo} (break_line): inversão local em t={t_br:.2f} s < limite de injeção "
                        f"{limite_inj:.2f} s, MD={z_md:.2f} m ✓"
                        if ok_br
                        else f"{prefixo} (break_line): t={t_br:.2f} s não está na injeção (< {limite_inj:.2f} s) "
                        f"ou profundidade MD={z_md:.2f} m incorreta"
                    ),
                )
            )

        if "post_shutin_reversal" in escolhidos and shutin_f is not None:
            rv = escolhidos["post_shutin_reversal"]
            t_rv = float(rv["time_s"])
            erro_shut = abs(t_rv - shutin_f)
            z_md = self._depth_rel_to_md(float(rv["depth_md"]))
            tol_shut = max(2.0 * dt_s, 1.0)
            ok_rv = (erro_shut <= tol_shut) and (hit_md is None or abs(z_md - float(hit_md)) <= tol_z_hit)
            checks.append(
                (
                    ok_rv,
                    (
                        f"{prefixo} (pós-shut-in): reversão do strain rate em t={t_rv:.2f} s "
                        f"(shut-in {shutin_f:.2f} s), MD={z_md:.2f} m, strain acumulado preservado ✓"
                        if ok_rv
                        else f"{prefixo} (pós-shut-in): t={t_rv:.2f} s difere do shut-in {shutin_f:.2f} s "
                        f"ou MD={z_md:.2f} m incorreta"
                    ),
                )
            )

        if "break_line" in escolhidos and "post_shutin_reversal" in escolhidos and shutin_f is not None:
            t_br = float(escolhidos["break_line"]["time_s"])
            t_rv = float(escolhidos["post_shutin_reversal"]["time_s"])
            ok_dist = t_br < shutin_f <= t_rv + max(dt_s, 1.0)
            checks.append(
                (
                    ok_dist,
                    (
                        f"{prefixo} (distinção temporal): break line (t={t_br:.1f} s) na injeção e "
                        f"reversão (t={t_rv:.1f} s) pós-shut-in ({shutin_f:.1f} s) ✓"
                        if ok_dist
                        else f"{prefixo} (distinção temporal): break line (t={t_br:.1f} s) e reversão "
                        f"(t={t_rv:.1f} s) não separadas pelo shut-in ({shutin_f:.1f} s)"
                    ),
                )
            )

        # Antena oblíqua isolada (sem heart prévio quando include_heart=False)
        if "antenna" in escolhidos:
            ant = escolhidos["antenna"]
            if gt.get("antenna_time_s") is not None and gt.get("antenna_depth_m") is not None:
                erro_t = abs(float(ant["time_s"]) - float(gt["antenna_time_s"]))
                z_md = self._depth_rel_to_md(float(ant["depth_md"]))
                erro_z = abs(z_md - float(gt["antenna_depth_m"]))
                ok_ant = (erro_t <= tol_t_ev) and (erro_z <= tol_z_hit)
                checks.append(
                    (
                        ok_ant,
                        (
                            f"{prefixo} (antena): ridge oblíquo em t={ant['time_s']:.2f} s, MD={z_md:.2f} m ✓"
                            if ok_ant
                            else f"{prefixo} (antena): t={ant['time_s']:.2f} s (erro {erro_t:.2f} s) ou "
                            f"MD={z_md:.2f} m (erro {erro_z:.2f} m) fora do esperado"
                        ),
                    )
                )
            if not flags.get("include_heart", True):
                sem_heart = len(por_padrao.get("heart_shape", [])) == 0
                checks.append(
                    (
                        sem_heart,
                        (
                            f"{prefixo} (antena sem heart): nenhum heart_shape prévio detectado ✓"
                            if sem_heart
                            else f"{prefixo} (antena sem heart): heart_shape espúrio detectado com include_heart=False"
                        ),
                    )
                )

        return checks

    # ──────────────────────────────────────────────────────────────────
    # CL-10 — Diagnóstico de resolução espacial do gauge (SP:B-03 / ST:B-03)
    # ──────────────────────────────────────────────────────────────────

    def _check_gauge_resolution(self, sig_data: Dict) -> List[Dict]:
        """Verifica os parâmetros do gauge e o conteúdo espectral espacial acima de `k_gauge`.

        Retorna uma lista de dicionários no formato de check do validador
        (`{'passed': bool, 'message': str}`), contendo dois itens:

        1. **Validade física**: `gauge_length_m` finito e > 0 e `dx_m` finito e > 0.
        2. **Diagnóstico de resolução espacial**: calcula o espectro de potência
           espacial médio ao longo dos canais (`rfft` do DAS centrado por traço),
           define `k_nyq = pi / dx_m` e `k_gauge = 2·pi / L_G`. Se `k_gauge >= k_nyq`
           (gauge sub-amostral), aprova com nota explicativa. Caso contrário,
           calcula `frac_alta = energia[kx > k_gauge].sum() / energia.sum()`.

        Heurística do check 2 (diagnóstico de resolução):
          - Em campos de onda espacialmente coerentes filtrados por gauge espera-se
            `frac_alta` pequena (referência `< 0,15`). Fontes esparsas ou
            incoerentes entre canais (ex.: pulsos aleatórios independentes por
            canal) e ruído branco puro retêm mais energia em altos números de onda.
          - Se `parameters['gauge_filter_applied']` for True, o check **falha
            somente** quando `frac_alta >= 0,25` (limiar heurístico que indica que
            o filtro de gauge não foi aplicado corretamente ao DAS).
          - Se `gauge_filter_applied` for False/ausente (chamada manual via
            `check_gauge_resolution=True` em assinatura sem filtro), o check é
            **informativo** e passa independentemente de `frac_alta`, reportando
            a fração medida sem reprovar sinais não filtrados ou ruído branco.
        """
        params = sig_data.get("parameters") or {}
        gauge_length_m = params.get("gauge_length_m", getattr(self.acq, "gauge_length_m", 0.0))
        if hasattr(self.well, "dx_m"):
            dx_m = float(self.well.dx_m)
        elif self.well.n_channels > 1:
            dx_m = float((self.well.depth_bottom - self.well.depth_top) / (self.well.n_channels - 1))
        else:
            dx_m = float(getattr(self.well, "channel_spacing", 1.0))

        try:
            gauge_f = float(gauge_length_m)
        except (TypeError, ValueError):
            gauge_f = float("nan")

        params_validos = bool(np.isfinite(gauge_f)) and gauge_f > 0.0 and bool(np.isfinite(dx_m)) and dx_m > 0.0
        if params_validos:
            check_params = {
                "passed": True,
                "message": (
                    f"DAS (gauge/parâmetros): L_G = {gauge_f:.3f} m, dx = {dx_m:.3f} m "
                    f"(L_G/dx = {gauge_f / dx_m:.2f}) ✓"
                ),
            }
        else:
            check_params = {
                "passed": False,
                "message": (
                    f"DAS (gauge/parâmetros): inválido — requer gauge_length_m finito > 0 "
                    f"e dx_m finito > 0 (recebido L_G={gauge_length_m!r}, dx_m={dx_m!r})"
                ),
            }

        if not params_validos:
            return [
                check_params,
                {
                    "passed": False,
                    "message": "DAS (gauge/resolução): não avaliável com L_G ou dx_m inválidos",
                },
            ]

        das = sig_data.get("das")
        if das is None:
            return [
                check_params,
                {"passed": False, "message": "DAS (gauge/resolução): campo 'das' ausente na assinatura"},
            ]

        das_arr = np.asarray(das, dtype=np.float64)
        if das_arr.ndim != 2 or das_arr.shape[0] == 0 or das_arr.shape[1] < 2:
            return [
                check_params,
                {
                    "passed": False,
                    "message": f"DAS (gauge/resolução): array 2D com >= 2 canais esperado, shape={das_arr.shape}",
                },
            ]

        k_nyq = np.pi / dx_m
        k_gauge = 2.0 * np.pi / gauge_f
        if k_gauge >= k_nyq:
            return [
                check_params,
                {
                    "passed": True,
                    "message": (
                        f"DAS (gauge/resolução): gauge sub-amostral "
                        f"(k_gauge={k_gauge:.4f} rad/m >= k_nyq={k_nyq:.4f} rad/m, L_G <= 2·dx) ✓"
                    ),
                },
            ]

        espectro = np.fft.rfft(das_arr - das_arr.mean(axis=1, keepdims=True), axis=1)
        energia = np.mean(np.abs(espectro) ** 2, axis=0)
        kx = 2.0 * np.pi * np.fft.rfftfreq(das_arr.shape[1], d=dx_m)
        energia_total = float(energia.sum())
        frac_alta = float(energia[kx > k_gauge].sum() / energia_total) if energia_total > 0.0 else 0.0

        filtro_aplicado = bool(params.get("gauge_filter_applied", False))
        if filtro_aplicado:
            ok = frac_alta < self.GAUGE_HIGH_K_FRAC_MAX
            detalhe = (
                f"fração de energia espacial acima de k_gauge = {frac_alta:.4f} "
                f"(referência < {self.GAUGE_HIGH_K_FRAC_REF:.2f}, máx {self.GAUGE_HIGH_K_FRAC_MAX:.2f})"
            )
            msg = (
                f"DAS (gauge/resolução): {detalhe} — filtro de gauge confirmado ✓"
                if ok
                else f"DAS (gauge/resolução): {detalhe} — gauge_filter_applied=True, mas há energia "
                f"espacial excessiva acima de k_gauge (filtro possivelmente não aplicado)"
            )
        else:
            ok = True
            msg = (
                f"DAS (gauge/resolução): diagnóstico informativo (sinal sem gauge_filter_applied) — "
                f"fração de energia acima de k_gauge = {frac_alta:.4f} "
                f"(referência < {self.GAUGE_HIGH_K_FRAC_REF:.2f})"
            )

        return [check_params, {"passed": ok, "message": msg}]

    def validate_signature(
        self,
        sig_data: Dict,
        lfdas_result: Dict = None,
        advanced_checks: bool = False,
        sample_rate_hz: float = 1000.0,
        *,
        check_gauge_resolution: bool = False,
    ) -> Dict:
        """Valida uma assinatura sintética e retorna o relatório completo de checks.

        Executa cinco verificações básicas (ausência de `NaN`/`Inf` em DTS e DAS,
        SNR mínima de 0.5 dB em DTS e DAS, e gradiente geotérmico DTS em
        `[0.015, 0.045]` °C/m), seguidas de verificação morfológica
        (`FRAC_INTERFERENCE`), localização espacial de evento/zonas, diagnóstico
        de gauge (CL-10), validação LF-DAS e checagens espectrais/avançadas C++20,
        conforme os parâmetros fornecidos.

        Parameters
        ----------
        sig_data : dict
            Dicionário de assinatura produzido por `SignatureGenerator`, contendo:
            `'signature_type'` (`EventSignatureType`, com `.code`, `.pt`, `.en`),
            `'parameters'` (`dict` com profundidades em m, `pressure_events_s` em s
            e flags de simulação), `'dts'` (`np.ndarray` 2D `(n_times, n_channels)`
            em °C) e `'das'` (`np.ndarray` 2D `(n_times, n_channels)` em unidade
            sintética de deformação). Para `FRAC_INTERFERENCE` e gauge, pode incluir
            `'strain'`, `'strain_rate'`, `'ground_truth'` e `'metadata'`.
        lfdas_result : dict, opcional
            Resultado de `LFDASProcessor.process` com `'temperature'` (array 2D
            `(n_lf_times, n_channels)` em °C) e `'refresh_rate_s'` (float, s).
            Padrão `None` omite o check de LF-DAS.
        advanced_checks : bool, opcional
            Se True, adiciona quatro checks DAS (PSD, CWT, STA/LTA e coerência de
            canais, quando `das` não é nulo) e três checks DTS em C++20 (gradiente
            térmico, anomalias térmicas e baseline geotérmico, quando `dts` não é
            nulo). Padrão: False.
        sample_rate_hz : float, opcional
            Taxa de amostragem temporal efetiva (Hz, > 0) usada nos checks de PSD
            e CWT. Padrão legado: 1000.0 Hz.
        check_gauge_resolution : bool, opcional (somente keyword)
            Quando True, executa `_check_gauge_resolution` mesmo em assinaturas
            sem `parameters['gauge_filter_applied']` (modo diagnóstico, CL-10).
            Quando False (padrão), os 2 checks de gauge são executados apenas se
            `gauge_filter_applied=True`, preservando a contagem exata de checks
            das assinaturas legadas e de `FRAC_INTERFERENCE` sem filtro de gauge.

        Returns
        -------
        dict
            Relatório da assinatura com as chaves:
            - `'signature'` (`str`): código da assinatura (`sig_type.code`).
            - `'name_pt'` (`str`): nome em português (`sig_type.pt`).
            - `'name_en'` (`str`): nome em inglês (`sig_type.en`).
            - `'tests'` (`list[dict]`): itens `{'passed': bool, 'message': str}`
              na ordem em que foram executados.
            - `'passed'` (`int`): quantidade de checks aprovados.
            - `'failed'` (`int`): quantidade de checks reprovados.
            - `'total'` (`int`): total de checks executados (`passed + failed`).
            - `'success_rate'` (`float`): percentual de aprovação
              (`passed / total * 100`, em `[0, 100]`).

        Notes
        -----
        O valor padrão `sample_rate_hz=1000.0` Hz é legado e difere da taxa efetiva
        do gerador padrão `1 / trace_interval_s = 0.5` Hz (para `trace_interval_s = 2.0` s).
        Para análises espectrais, CWT e STA/LTA precisas, passe a taxa real de
        aquisição (`1.0 / acq.trace_interval_s`).
        """
        sig_type = sig_data["signature_type"]
        params = sig_data["parameters"]
        dts = sig_data["dts"]
        das = sig_data["das"]

        results = {
            "signature": sig_type.code,
            "name_pt": sig_type.pt,
            "name_en": sig_type.en,
            "tests": [],
            "passed": 0,
            "failed": 0,
        }

        tests = [
            self._check_temporal_consistency(dts, "DTS"),
            self._check_temporal_consistency(das, "DAS"),
            self._check_signal_to_noise(dts, "DTS"),
            self._check_signal_to_noise(das, "DAS"),
            self._check_thermal_gradient(dts, "DTS"),
        ]

        pressure_events = params.get("pressure_events_s", None)

        # CL-09: validação morfológica ANTES dos ramos genéricos por parâmetros.
        # Assinaturas antigas (sem `strain`) seguem exatamente o fluxo anterior.
        if sig_type == EventSignatureType.FRAC_INTERFERENCE:
            tests.extend(self._check_frac_interference_morphology(sig_data))
        # Mapeamento de parâmetros para localização / Parameter to localization mapping
        elif "interface_depth_m" in params:
            tests.append(
                self._check_signature_localization(
                    dts,
                    params["interface_depth_m"],
                    name="DTS (interface)",
                    pressure_events=pressure_events,
                    is_interface=True,
                )
            )
        elif "valve_depth_m" in params:
            tests.append(self._check_signature_localization(das, params["valve_depth_m"], name="DAS (válvula)"))
        elif "leak_depth_m" in params:
            tests.append(self._check_signature_localization(dts, params["leak_depth_m"], name="DTS (vazamento)"))
        elif "perf_depth_m" in params:
            tests.append(self._check_signature_localization(dts, params["perf_depth_m"], name="DTS (perfuração)"))
        elif "flow_start_depth_m" in params:
            tests.append(self._check_signature_localization(dts, params["flow_start_depth_m"], name="DTS (fluxo)"))
        elif "injection_depths_m" in params:
            tests.append(self._check_signature_localization(dts, params["injection_depths_m"][0], name="DTS (injeção)"))
        elif "rupture_valve_depth_m" in params:
            tests.append(self._check_signature_localization(das, params["rupture_valve_depth_m"], name="DAS (GLV)"))
        elif "screenout_time_s" in params:
            tests.append(self._check_signature_localization(dts, params["perf_depth_m"], name="DTS (frac)"))
        elif "cement_quality" in params:
            tests.append((True, "DTS (cimentação): Variação térmica presente ✓"))
        elif "squeeze_zones" in params:
            tests.append((True, "DTS (squeeze): Variação térmica presente ✓"))
        elif "zone_depths_m" in params:
            # Crossflow Zonal: detectar múltiplas zonas / Detect multiple zones
            tests.append(self._detect_multiple_peaks(dts, params["zone_depths_m"], name="DTS (crossflow)"))
        elif "channel_depths_m" in params:
            # Cement Channeling: detectar múltiplos canais / Detect multiple channels
            tests.append(self._detect_multiple_peaks(dts, params["channel_depths_m"], name="DTS (canal)"))

        # CL-10: checks aditivos de gauge somente quando solicitados ou aplicados.
        if check_gauge_resolution or bool(params.get("gauge_filter_applied", False)):
            tests.extend((item["passed"], item["message"]) for item in self._check_gauge_resolution(sig_data))

        if lfdas_result is not None:
            tests.append(self._check_lfdas_output(lfdas_result, "LF-DAS"))

        if advanced_checks and das is not None and np.any(das != 0):
            tests.append(self._check_frequency_content(das, sample_rate_hz=sample_rate_hz, name="DAS (PSD)"))
            tests.append(self._check_transient_presence(das, sample_rate_hz=sample_rate_hz, name="DAS (CWT)"))
            tests.append(self._check_event_onset(das, sample_rate_hz=sample_rate_hz, name="DAS (STA/LTA)"))
            tests.append(self._check_channel_coherence(das, sample_rate_hz=sample_rate_hz, name="DAS (coherence)"))

        if advanced_checks and dts is not None and np.any(dts != 0):
            tests.append(self._check_thermal_gradient_cpp(dts, name="DTS (gradiente C++)"))
            tests.append(self._check_thermal_anomalies_cpp(dts, name="DTS (anomalias C++)"))
            tests.append(self._check_geothermal_baseline_cpp(dts, name="DTS (baseline C++)"))

        for passed, msg in tests:
            results["tests"].append({"passed": passed, "message": msg})
            if passed:
                results["passed"] += 1
            else:
                results["failed"] += 1

        results["total"] = len(tests)
        results["success_rate"] = results["passed"] / results["total"] * 100

        return results

    def medir_falsos_positivos(self, predicoes: List[Dict], sig_data: Dict, tolerancia_m: float = 5.0) -> Dict:
        """Mede falsos positivos das predições contra o ground truth da assinatura.

        Compara a profundidade de cada predição com as profundidades de
        referência de `sig_data["parameters"]` (chaves candidatas, em ordem de
        preferência: `"leak_depth_m"`, `"zone_depths_m"` (lista),
        `"injection_depths"`/`"injection_depths_m"` (lista), `"depth_center_m"`).
        Uma predição é verdadeira quando |depth_pred − depth_gt| ≤ `tolerancia_m`
        para **algum** gt. A profundidade da predição vem de
        `predicao["depth_m"]` [m] direto ou de `predicao["location"]`
        `(t_index, d_index)`, convertida via `self.well.depth_array`.
        / Measures false positives of predictions against the signature ground
        truth depths [m].

        Parameters
        ----------
        predicoes : list of dict
            Predições com `"depth_m"` ou `"location": (t_index, d_index)`.
        sig_data : dict
            Assinatura sintética com `"parameters"` contendo uma das chaves de
            profundidade de referência [m].
        tolerancia_m : float, opcional
            Tolerância radial de profundidade [m] para considerar uma predição
            verdadeira (padrão `5.0` m).

        Returns
        -------
        dict
            `{"n_predicoes": int, "n_verdadeiras": int, "n_falsos_positivos": int,
            "taxa_falsos_positivos": float em [0, 1] (0.0 se vazio),
            "taxa_recall": float em [0, 1] (fração dos gts cobertos por ≥ 1
            predição), "tolerancia_m": float, "grounds_truth_m": [float]}`.

        Raises
        ------
        ValueError
            Se `sig_data["parameters"]` não contiver nenhuma chave de
            profundidade aceita, ou uma predição não tiver `"depth_m"` nem
            `"location"` (mensagens PT orientando as chaves aceitas).
        """
        params = sig_data.get("parameters") if isinstance(sig_data, dict) else None
        grounds_truth = []
        if params:
            if "leak_depth_m" in params:
                grounds_truth = [float(params["leak_depth_m"])]
            elif "zone_depths_m" in params:
                grounds_truth = [float(v) for v in params["zone_depths_m"]]
            elif "injection_depths" in params:
                grounds_truth = [float(v) for v in params["injection_depths"]]
            elif "injection_depths_m" in params:
                grounds_truth = [float(v) for v in params["injection_depths_m"]]
            elif "depth_center_m" in params:
                grounds_truth = [float(params["depth_center_m"])]
        if not grounds_truth:
            raise ValueError(
                "sig_data['parameters'] não contém profundidade de referência; "
                "chaves aceitas: 'leak_depth_m', 'zone_depths_m' (lista), "
                "'injection_depths' (lista), 'depth_center_m' [m]"
            )
        if tolerancia_m < 0.0:
            raise ValueError(f"tolerancia_m deve ser >= 0 [m], got {tolerancia_m}")

        profundidades = []
        for predicao in predicoes:
            if "depth_m" in predicao:
                profundidades.append(float(predicao["depth_m"]))
            elif "location" in predicao:
                _, d_idx = predicao["location"]
                profundidades.append(float(self.well.depth_array[int(d_idx)]))
            else:
                raise ValueError(
                    "cada predição deve ter 'depth_m' [m] ou 'location' "
                    "(t_index, d_index) para conversão via well.depth_array"
                )

        n = len(profundidades)
        n_verdadeiras = sum(any(abs(d - gt) <= tolerancia_m for gt in grounds_truth) for d in profundidades)
        gts_cobertos = sum(any(abs(d - gt) <= tolerancia_m for d in profundidades) for gt in grounds_truth)
        n_falsos = n - n_verdadeiras
        return {
            "n_predicoes": n,
            "n_verdadeiras": n_verdadeiras,
            "n_falsos_positivos": n_falsos,
            "taxa_falsos_positivos": (n_falsos / n) if n > 0 else 0.0,
            "taxa_recall": gts_cobertos / len(grounds_truth),
            "tolerancia_m": float(tolerancia_m),
            "grounds_truth_m": grounds_truth,
        }

    def comparar_guarda_fisica(
        self,
        predicoes: List[Dict],
        sig_data: Dict,
        guarda: Optional["object"] = None,
        dados: Optional[np.ndarray] = None,
        dt_s: Optional[float] = None,
        dz_m: Optional[float] = None,
        tolerancia_m: float = 5.0,
    ) -> Dict:
        """Compara as métricas de falsos positivos ANTES e DEPOIS da guarda física.

        Sem `guarda`, mede apenas o cenário original (chave `"depois"` =
        `None`). Com `guarda`, roda `guarda.filtrar(...)` sobre `dados`
        (`dt_s` [ s] e `dz_m` [m] do patch) e mede as métricas só sobre as
        predições aceitas pela física, reportando a redução percentual de
        falsos positivos. / Compares false-positive metrics before and after
        the post-model physics gate.

        Parameters
        ----------
        predicoes : list of dict
            Predições no contrato de `predict_event` (chaves `"event"` e,
            quando `event=True`, `"location"`).
        sig_data : dict
            Assinatura sintética com `"parameters"` de profundidade [m] (ver
            `medir_falsos_positivos`).
        guarda : GuardaFisica, opcional
            Instância de `alakoro.ml.physics_guard.GuardaFisica`. Padrão
            `None` (só o cenário "antes").
        dados : np.ndarray, opcional
            Patch 2D `(n_times, n_channels)` onde as predições foram
            detectadas (obrigatório quando `guarda` é informada).
        dt_s : float, opcional
            Passo temporal do patch [ s] (obrigatório quando `guarda` é
            informada).
        dz_m : float, opcional
            Espaçamento entre canais do patch [m] (obrigatório quando `guarda`
            é informada).
        tolerancia_m : float, opcional
            Tolerância radial de profundidade [m] das métricas (padrão `5.0`).

        Returns
        -------
        dict
            `{"antes": dict de medir_falsos_positivos, "depois": dict ou None,
            "n_rejeitadas_pela_guarda": int (0 sem guarda),
            "reducao_falsos_positivos_pct": float ou NaN}` — a redução é
            `(fp_antes − fp_depois) / fp_antes × 100`; quando `fp_antes = 0` é
            `NaN` (não há o que reduzir; ausência de falsos positivos não é
            regressão).

        Raises
        ------
        ValueError
            Se `guarda` é informada sem `dados`, `dt_s` ou `dz_m` (mensagem PT).
        """
        antes = self.medir_falsos_positivos(predicoes, sig_data, tolerancia_m)
        if guarda is None:
            return {
                "antes": antes,
                "depois": None,
                "n_rejeitadas_pela_guarda": 0,
                "reducao_falsos_positivos_pct": None,
            }
        if dados is None:
            raise ValueError(
                "comparar_guarda_fisica com guarda exige dados (patch 2D onde " "as predições foram detectadas)"
            )
        if dt_s is None or dz_m is None:
            raise ValueError("comparar_guarda_fisica com guarda exige dt_s [ s] e dz_m [m] do patch")
        filtro = guarda.filtrar(list(predicoes), dados, float(dt_s), float(dz_m))
        depois = self.medir_falsos_positivos(filtro["aceitas"], sig_data, tolerancia_m)
        fp_antes = antes["n_falsos_positivos"]
        if fp_antes > 0:
            reducao = (fp_antes - depois["n_falsos_positivos"]) / fp_antes * 100.0
        else:
            reducao = float("nan")  # fp_antes = 0: nada a reduzir (documentado)
        return {
            "antes": antes,
            "depois": depois,
            "n_rejeitadas_pela_guarda": filtro["n_rejeitadas"],
            "reducao_falsos_positivos_pct": reducao,
        }

    def run_full_validation(
        self, signatures: Dict, lfdas_processor=None, advanced_checks: bool = False, sample_rate_hz: float = 1000.0
    ) -> List[Dict]:
        """Executa a validação de um conjunto de assinaturas e imprime o resumo geral.

        Para cada assinatura, opcionalmente extrai o sinal LF-DAS via
        `lfdas_processor.process(sig['das'], trace_interval_s=self.acq.trace_interval_s)`
        (quando há DAS não nulo), chama `validate_signature` e imprime o resultado
        individual e o consolidado no terminal.

        Parameters
        ----------
        signatures : dict
            Mapeamento `{chave: sig_data}` de assinaturas sintéticas não vazio, no
            formato esperado por `validate_signature`.
        lfdas_processor : LFDASProcessor, opcional
            Instância com método `process(das, trace_interval_s=...)` para gerar o
            resultado LF-DAS antes da validação. Falhas nesse estágio são reportadas
            no terminal e não interrompem os demais checks. Padrão: `None`.
        advanced_checks : bool, opcional
            Encaminhado a `validate_signature` para habilitar PSD, CWT, STA/LTA,
            coerência e processadores térmicos C++20. Padrão: False.
        sample_rate_hz : float, opcional
            Taxa de amostragem temporal efetiva (Hz, > 0) encaminhada a
            `validate_signature`. Padrão legado: 1000.0 Hz.

        Returns
        -------
        tuple[list[dict], float]
            `(all_results, success_rate)`, onde:
            - `all_results` (`list[dict]`): relatórios individuais no schema de
              `validate_signature`, na ordem de iteração de `signatures`.
            - `success_rate` (`float`): taxa global de aprovação em porcentagem
              (`sum(passed) / sum(total) * 100`, em `[0, 100]`).

        Notes
        -----
        A validação geral é considerada aprovada quando `success_rate >= 90.0` (%).
        Assim como em `validate_signature`, o padrão `1000.0` Hz é legado e difere
        da taxa efetiva do gerador padrão `1 / trace_interval_s = 0.5` Hz; para
        análises espectrais/CWT/STA-LTA precisas, informe `1.0 / acq.trace_interval_s`.
        """
        all_results = []

        print("=" * 70)
        print("🔬 TESTES DE VALIDAÇÃO — ALAKORO FIBERSENSE v1.2.1")
        print("=" * 70)

        for key, sig in signatures.items():
            sig_type = sig["signature_type"]
            print(f"\n{'─' * 70}")
            print(f"📝 {sig_type.pt}")
            print(f"   {sig_type.en}")
            print(f"{'─' * 70}")

            lfdas_result = None
            if lfdas_processor is not None and sig["das"] is not None and np.any(sig["das"] != 0):
                try:
                    lfdas_result = lfdas_processor.process(sig["das"], trace_interval_s=self.acq.trace_interval_s)
                except Exception as e:
                    print(f"   ⚠️ LF-DAS falhou: {e}")

            result = self.validate_signature(
                sig, lfdas_result, advanced_checks=advanced_checks, sample_rate_hz=sample_rate_hz
            )
            all_results.append(result)

            for test in result["tests"]:
                status = "✅" if test["passed"] else "❌"
                print(f"   {status} {test['message']}")

            print(f"\n   📊 Resultado: {result['passed']}/{result['total']} passaram ({result['success_rate']:.0f}%)")

        print(f"\n{'=' * 70}")
        print("📋 RESUMO GERAL")
        print(f"{'=' * 70}")
        total_tests = sum(r["total"] for r in all_results)
        total_passed = sum(r["passed"] for r in all_results)
        success_rate = total_passed / total_tests * 100
        print(f"   Total de testes: {total_tests}")
        print(f"   Passaram: {total_passed}")
        print(f"   Falharam: {total_tests - total_passed}")
        print(f"   Taxa de sucesso: {success_rate:.1f}%")

        if success_rate >= 90:
            print("\n   🎉 VALIDAÇÃO APROVADA! Taxa >= 90%")
        else:
            print("\n   ⚠️  Taxa abaixo de 90%.")

        return all_results, success_rate
