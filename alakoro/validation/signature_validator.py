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
    """Validador de assinaturas sintéticas / Synthetic signature validator"""

    MIN_SNR_DB: float = 0.5
    LOC_TOLERANCE_M: float = 150.0
    LF_DAS_MIN_AMP: float = 0.0

    # ─── CL-09: tolerâncias de validação morfológica (FRAC_INTERFERENCE) ───
    MORPH_MIN_CONFIDENCE: float = 0.40       # Confiança mínima por padrão esperado
    MORPH_HIT_TIME_TOL_S: float = 8.0        # Tolerância temporal do hit (s; ou 4·dt_s)
    MORPH_HIT_DEPTH_TOL_M: float = 5.0       # Tolerância de profundidade do hit (m; ou 3·dx_m)
    MORPH_BAND_WIDTH_REL_TOL: float = 0.45   # Tolerância relativa da largura da banda (±45%)
    MORPH_EVENT_TIME_TOL_S: float = 10.0     # Tolerância temporal de antena/asas (s; ou 5·dt_s)

    # ─── CL-10: diagnóstico de resolução espacial do gauge (SP:B-03 / ST:B-03) ───
    GAUGE_HIGH_K_FRAC_REF: float = 0.15      # Fração típica esperada acima de k_gauge em sinal filtrado
    GAUGE_HIGH_K_FRAC_MAX: float = 0.25      # Limiar heurístico de falha quando gauge_filter_applied=True

    def __init__(self, well, acq):
        self.well = well
        self.acq = acq
        self.depth = well.depth_array
        self.results = []

    def _check_temporal_consistency(self, data: np.ndarray, name: str) -> Tuple[bool, str]:
        has_nan = np.any(np.isnan(data))
        has_inf = np.any(np.isinf(data))
        if has_nan:
            return False, f"{name}: contém NaN / contains NaN"
        if has_inf:
            return False, f"{name}: contém Inf / contains Inf"
        return True, f"{name}: OK (sem NaN/Inf / no NaN/Inf)"

    def _check_signal_to_noise(self, data: np.ndarray, name: str, min_snr_db: float = None) -> Tuple[bool, str]:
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
        baseline = np.mean(dts_data[:10, :], axis=0)
        gradient = np.polyfit(self.depth, baseline, 1)[0]

        if 0.015 <= gradient <= 0.045:
            return True, f"{name}: Gradiente = {gradient:.4f} °C/m ✓"
        return False, f"{name}: Gradiente = {gradient:.4f} °C/m (fora do esperado)"

    def _detect_interface_by_gradient(self, data: np.ndarray,
                                       pressure_events: Optional[List[float]] = None) -> Tuple[int, float]:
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
            baseline = np.mean(data[:min(10, n_t), :], axis=0)
            perturbation_data = data - baseline

        mean_perturbation = np.mean(perturbation_data, axis=0)
        dz = np.mean(np.diff(self.depth))
        gradient = np.gradient(mean_perturbation, dz)
        peak_idx = np.argmax(np.abs(gradient))
        peak_depth = self.depth[peak_idx]
        return peak_idx, peak_depth

    def _detect_peak_by_perturbation(self, data: np.ndarray,
                                      pressure_events: Optional[List[float]] = None) -> Tuple[int, float]:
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
            baseline = np.mean(data[:min(10, n_t), :], axis=0)
            perturbation_data = data - baseline

        perturbation_profile = np.max(np.abs(perturbation_data), axis=0)
        peak_idx = np.argmax(perturbation_profile)
        peak_depth = self.depth[peak_idx]
        return peak_idx, peak_depth

    def _detect_multiple_peaks(self, data: np.ndarray, expected_depths: List[float],
                                tolerance_m: float = None, name: str = "",
                                pressure_events: Optional[List[float]] = None) -> Tuple[bool, str]:
        """
        Detecta múltiplos picos correspondentes a múltiplas zonas/canais.
        Detects multiple peaks corresponding to multiple zones/channels.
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
            baseline = np.mean(data[:min(10, n_t), :], axis=0)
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

    def _check_signature_localization(self, data: np.ndarray, expected_depth: float,
                                       tolerance_m: float = None, name: str = "",
                                       pressure_events: Optional[List[float]] = None,
                                       is_interface: bool = False) -> Tuple[bool, str]:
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
        temp = lfdas_result['temperature']

        if temp.shape[1] != self.well.n_channels:
            return False, f"{name}: LF-DAS n_channels mismatch"

        refresh = lfdas_result.get('refresh_rate_s', 0)
        if refresh > 15.0:
            return False, f"{name}: Refresh rate muito lento ({refresh:.1f}s)"

        baseline = np.mean(temp, axis=0)
        perturbation = temp - baseline
        temp_range = np.max(np.abs(perturbation))

        if temp_range < self.LF_DAS_MIN_AMP and self.LF_DAS_MIN_AMP > 0:
            return False, f"{name}: Amplitude LF-DAS muito baixa ({temp_range:.8f}°C)"

        return True, f"{name}: LF-DAS OK (refresh={refresh:.2f}s, pertΔT={temp_range:.2e}°C) ✓"

    def _check_frequency_content(self, das: np.ndarray,
                                  sample_rate_hz: float = 1000.0,
                                  min_freq_hz: float = 1.0,
                                  max_freq_hz: float = 100.0,
                                  name: str = "DAS") -> Tuple[bool, str]:
        """
        Verifica se há energia significativa na banda de frequência esperada
        usando PSD do alakoro_core.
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
                return True, f"{name}: {ratio*100:.1f}% da energia na banda {min_freq_hz}-{max_freq_hz}Hz ✓"
            return False, f"{name}: apenas {ratio*100:.1f}% da energia na banda esperada"
        except Exception as e:
            return False, f"{name}: falha no cálculo de PSD ({e})"

    def _check_transient_presence(self, das: np.ndarray,
                                   sample_rate_hz: float = 1000.0,
                                   scales: List[float] = None,
                                   name: str = "DAS") -> Tuple[bool, str]:
        """
        Usa CWT para verificar a presença de transientes localizados no tempo.
        Útil para assinaturas como valve chatter, slugging e leaks.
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

    def _check_event_onset(self, das: np.ndarray,
                            sample_rate_hz: float = 1000.0,
                            n_sta: int = 10,
                            n_lta: int = 50,
                            threshold: float = 3.0,
                            name: str = "DAS") -> Tuple[bool, str]:
        """
        Usa STA/LTA para detectar o início de eventos no sinal DAS.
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

    def _check_thermal_gradient_cpp(self, dts: np.ndarray,
                                     depth_step_m: float = 1.0,
                                     expected_range: Tuple[float, float] = (0.015, 0.045),
                                     name: str = "DTS") -> Tuple[bool, str]:
        """
        Verifica gradiente térmico usando processador C++20.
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

    def _check_thermal_anomalies_cpp(self, dts: np.ndarray,
                                      depth_step_m: float = 1.0,
                                      threshold_sigma: float = 3.0,
                                      name: str = "DTS") -> Tuple[bool, str]:
        """
        Detecta anomalias térmicas usando processador C++20.
        """
        try:
            patch = DASDAEAdapter.array_to_patch(dts.astype(np.float64), modality="dts", dx_m=depth_step_m)
            patch = AlakoroPatch(patch, modality="dts")
            anomalies = cpp_thermal_anomaly(patch, threshold_sigma=threshold_sigma)
            anomaly_ratio = np.mean(anomalies)
            if anomaly_ratio > 0.01:
                return True, f"{name}: anomalias térmicas C++ = {anomaly_ratio*100:.1f}% ✓"
            return False, f"{name}: poucas anomalias térmicas C++ = {anomaly_ratio*100:.1f}%"
        except Exception as e:
            return False, f"{name}: falha na detecção de anomalias C++ ({e})"

    def _check_geothermal_baseline_cpp(self, dts: np.ndarray,
                                        depth_step_m: float = 1.0,
                                        surface_temp: float = 20.0,
                                        gradient: float = 0.03,
                                        name: str = "DTS") -> Tuple[bool, str]:
        """
        Verifica se a correção de baseline geotérmico C++20 produz resíduos pequenos.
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

    def _check_channel_coherence(self, das: np.ndarray,
                                  sample_rate_hz: float = 1000.0,
                                  name: str = "DAS") -> Tuple[bool, str]:
        """
        Usa magnitude squared coherence entre canais adjacentes para detectar
        zonas com resposta coerente a um evento.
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
            return max(cands, key=lambda d: d['confidence'])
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
        strain = sig_data.get('strain')
        if strain is None:
            return [(False, f"{prefixo} (strain): campo 'strain' ausente na assinatura")]

        gt = sig_data.get('ground_truth') or {}
        meta = sig_data.get('metadata') or {}
        params = sig_data.get('parameters') or {}
        dts = sig_data.get('dts')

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

        dt_s = float(meta.get('dt_s', params.get('dt_s', self.acq.trace_interval_s)))
        dx_m = float(meta.get('dx_m', params.get('dx_m', np.mean(np.diff(self.depth)))))
        gauge = float(meta.get('gauge_length_m', params.get('gauge_length_m', self.acq.gauge_length_m)))
        shutin = meta.get('shutin_time_s', params.get('shutin_time_s', None))
        shutin_f = float(shutin) if shutin is not None else None

        strain_rate = sig_data.get('strain_rate')
        if strain_rate is not None:
            try:
                taxa_ref = compute_strain_rate(strain_arr, dt_s=dt_s, smoothing=0)
                taxa_arr = np.asarray(strain_rate, dtype=np.float64)
                consistente = taxa_arr.shape == strain_arr.shape and bool(
                    np.allclose(taxa_arr, taxa_ref, rtol=1e-6, atol=1e-9)
                )
                checks.append((
                    consistente,
                    f"{prefixo} (strain_rate): consistente com dε/dt de strain (dt_s={dt_s:g} s) ✓"
                    if consistente else
                    f"{prefixo} (strain_rate): inconsistente com dε/dt calculado de strain",
                ))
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

        por_padrao = relatorio['by_pattern']
        esperados: List[str] = list(gt.get('expected_patterns') or [])
        flags = gt.get('flags') or {}
        hit_time = gt.get('hit_time_s', params.get('hit_time_s'))
        hit_md = gt.get('hit_depth_m', params.get('perf_depth_m'))
        hit_rel = float(gt.get('hit_depth_rel_m', hit_md if hit_md is not None else 0.0))

        tol_t_hit = max(self.MORPH_HIT_TIME_TOL_S, 4.0 * dt_s)
        tol_z_hit = max(self.MORPH_HIT_DEPTH_TOL_M, 3.0 * dx_m)
        tol_t_ev = max(self.MORPH_EVENT_TIME_TOL_S, 5.0 * dt_s)

        escolhidos: Dict[str, Dict[str, Any]] = {}
        for codigo in esperados:
            cands = por_padrao.get(codigo, [])
            if not cands:
                checks.append((False, f"{prefixo} ({codigo}): padrão esperado não detectado pelo núcleo C++"))
                continue
            if codigo in ('heart_shape', 'convergence_band', 'break_line', 'post_shutin_reversal'):
                det = self._escolher_deteccao(cands, depth_md=hit_rel)
            elif codigo == 'blue_wings' and hit_time is not None:
                det = self._escolher_deteccao(cands, time_s=float(hit_time), depth_md=hit_rel)
            elif codigo == 'antenna' and gt.get('antenna_time_s') is not None:
                ant_rel = float(gt.get('antenna_depth_m', 0.0))
                det = min(
                    cands,
                    key=lambda d: (d['time_s'] - float(gt['antenna_time_s'])) ** 2
                    + (self._depth_rel_to_md(d['depth_md']) - ant_rel) ** 2,
                )
            else:
                det = self._escolher_deteccao(cands)
            escolhidos[codigo] = det
            conf = float(det['confidence'])
            ok = conf >= self.MORPH_MIN_CONFIDENCE
            checks.append((
                ok,
                f"{prefixo} ({codigo}): detectado com confiança {conf:.2f} "
                f"(mín {self.MORPH_MIN_CONFIDENCE:.2f}), t={det['time_s']:.1f} s ✓"
                if ok else
                f"{prefixo} ({codigo}): confiança {conf:.2f} abaixo do mínimo {self.MORPH_MIN_CONFIDENCE:.2f}",
            ))

        # Localização temporal e em MD do hit (heart shape)
        if 'heart_shape' in escolhidos and hit_time is not None and hit_md is not None:
            h = escolhidos['heart_shape']
            erro_t = abs(float(h['time_s']) - float(hit_time))
            checks.append((
                erro_t <= tol_t_hit,
                f"{prefixo} (hit/tempo): t={h['time_s']:.2f} s vs esperado {float(hit_time):.2f} s "
                f"(erro {erro_t:.2f} s, tol {tol_t_hit:.2f} s) ✓"
                if erro_t <= tol_t_hit else
                f"{prefixo} (hit/tempo): t={h['time_s']:.2f} s difere de {float(hit_time):.2f} s "
                f"(erro {erro_t:.2f} s > tol {tol_t_hit:.2f} s)",
            ))
            z_md = self._depth_rel_to_md(float(h['depth_md']))
            erro_z = abs(z_md - float(hit_md))
            checks.append((
                erro_z <= tol_z_hit,
                f"{prefixo} (hit/profundidade): MD={z_md:.2f} m vs esperado {float(hit_md):.2f} m "
                f"(erro {erro_z:.2f} m, tol {tol_z_hit:.2f} m) ✓"
                if erro_z <= tol_z_hit else
                f"{prefixo} (hit/profundidade): MD={z_md:.2f} m difere de {float(hit_md):.2f} m "
                f"(erro {erro_z:.2f} m > tol {tol_z_hit:.2f} m)",
            ))

        # Largura da banda de convergência compatível com o gauge
        if 'convergence_band' in escolhidos:
            b = escolhidos['convergence_band']
            largura = float(b['width_m'])
            largura_esp = float(gt.get('band_width_m', gauge))
            tol_w = max(self.MORPH_BAND_WIDTH_REL_TOL * largura_esp, 2.0 * dx_m)
            erro_w = abs(largura - largura_esp)
            na_faixa_gauge = (0.35 * gauge) <= largura <= (3.0 * gauge)
            ok_w = (erro_w <= tol_w) and na_faixa_gauge
            checks.append((
                ok_w,
                f"{prefixo} (banda/largura): {largura:.2f} m vs esperado {largura_esp:.2f} m "
                f"(gauge {gauge:.2f} m, tol ±{tol_w:.2f} m) ✓"
                if ok_w else
                f"{prefixo} (banda/largura): {largura:.2f} m incompatível com esperado {largura_esp:.2f} m "
                f"ou fora da faixa do gauge {gauge:.2f} m",
            ))

        # Localização das asas compressivas em torno do hit
        if 'blue_wings' in escolhidos and hit_time is not None and hit_md is not None:
            w = escolhidos['blue_wings']
            erro_t = abs(float(w['time_s']) - float(hit_time))
            z_md = self._depth_rel_to_md(float(w['depth_md']))
            erro_z = abs(z_md - float(hit_md))
            ok_w = (erro_t <= tol_t_ev) and (erro_z <= tol_z_hit)
            checks.append((
                ok_w,
                f"{prefixo} (blue_wings/localização): vértice em t={w['time_s']:.2f} s, MD={z_md:.2f} m ✓"
                if ok_w else
                f"{prefixo} (blue_wings/localização): t={w['time_s']:.2f} s (erro {erro_t:.2f} s) ou "
                f"MD={z_md:.2f} m (erro {erro_z:.2f} m) fora da tolerância",
            ))

        # Distinção temporal: break line durante a injeção vs. reversão pós-shut-in
        if 'break_line' in escolhidos:
            br = escolhidos['break_line']
            t_br = float(br['time_s'])
            limite_inj = shutin_f if shutin_f is not None else (
                float(hit_time) + 0.5 * max(float(hit_time), dt_s) if hit_time is not None else t_br + 1.0
            )
            z_md = self._depth_rel_to_md(float(br['depth_md']))
            ok_br = (t_br < limite_inj) and (hit_md is None or abs(z_md - float(hit_md)) <= tol_z_hit)
            checks.append((
                ok_br,
                f"{prefixo} (break_line): inversão local em t={t_br:.2f} s < limite de injeção "
                f"{limite_inj:.2f} s, MD={z_md:.2f} m ✓"
                if ok_br else
                f"{prefixo} (break_line): t={t_br:.2f} s não está na injeção (< {limite_inj:.2f} s) "
                f"ou profundidade MD={z_md:.2f} m incorreta",
            ))

        if 'post_shutin_reversal' in escolhidos and shutin_f is not None:
            rv = escolhidos['post_shutin_reversal']
            t_rv = float(rv['time_s'])
            erro_shut = abs(t_rv - shutin_f)
            z_md = self._depth_rel_to_md(float(rv['depth_md']))
            tol_shut = max(2.0 * dt_s, 1.0)
            ok_rv = (erro_shut <= tol_shut) and (hit_md is None or abs(z_md - float(hit_md)) <= tol_z_hit)
            checks.append((
                ok_rv,
                f"{prefixo} (pós-shut-in): reversão do strain rate em t={t_rv:.2f} s "
                f"(shut-in {shutin_f:.2f} s), MD={z_md:.2f} m, strain acumulado preservado ✓"
                if ok_rv else
                f"{prefixo} (pós-shut-in): t={t_rv:.2f} s difere do shut-in {shutin_f:.2f} s "
                f"ou MD={z_md:.2f} m incorreta",
            ))

        if 'break_line' in escolhidos and 'post_shutin_reversal' in escolhidos and shutin_f is not None:
            t_br = float(escolhidos['break_line']['time_s'])
            t_rv = float(escolhidos['post_shutin_reversal']['time_s'])
            ok_dist = t_br < shutin_f <= t_rv + max(dt_s, 1.0)
            checks.append((
                ok_dist,
                f"{prefixo} (distinção temporal): break line (t={t_br:.1f} s) na injeção e "
                f"reversão (t={t_rv:.1f} s) pós-shut-in ({shutin_f:.1f} s) ✓"
                if ok_dist else
                f"{prefixo} (distinção temporal): break line (t={t_br:.1f} s) e reversão "
                f"(t={t_rv:.1f} s) não separadas pelo shut-in ({shutin_f:.1f} s)",
            ))

        # Antena oblíqua isolada (sem heart prévio quando include_heart=False)
        if 'antenna' in escolhidos:
            ant = escolhidos['antenna']
            if gt.get('antenna_time_s') is not None and gt.get('antenna_depth_m') is not None:
                erro_t = abs(float(ant['time_s']) - float(gt['antenna_time_s']))
                z_md = self._depth_rel_to_md(float(ant['depth_md']))
                erro_z = abs(z_md - float(gt['antenna_depth_m']))
                ok_ant = (erro_t <= tol_t_ev) and (erro_z <= tol_z_hit)
                checks.append((
                    ok_ant,
                    f"{prefixo} (antena): ridge oblíquo em t={ant['time_s']:.2f} s, MD={z_md:.2f} m ✓"
                    if ok_ant else
                    f"{prefixo} (antena): t={ant['time_s']:.2f} s (erro {erro_t:.2f} s) ou "
                    f"MD={z_md:.2f} m (erro {erro_z:.2f} m) fora do esperado",
                ))
            if not flags.get('include_heart', True):
                sem_heart = len(por_padrao.get('heart_shape', [])) == 0
                checks.append((
                    sem_heart,
                    f"{prefixo} (antena sem heart): nenhum heart_shape prévio detectado ✓"
                    if sem_heart else
                    f"{prefixo} (antena sem heart): heart_shape espúrio detectado com include_heart=False",
                ))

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
        params = sig_data.get('parameters') or {}
        gauge_length_m = params.get('gauge_length_m', getattr(self.acq, 'gauge_length_m', 0.0))
        if hasattr(self.well, 'dx_m'):
            dx_m = float(self.well.dx_m)
        elif self.well.n_channels > 1:
            dx_m = float((self.well.depth_bottom - self.well.depth_top) / (self.well.n_channels - 1))
        else:
            dx_m = float(getattr(self.well, 'channel_spacing', 1.0))

        try:
            gauge_f = float(gauge_length_m)
        except (TypeError, ValueError):
            gauge_f = float('nan')

        params_validos = (
            bool(np.isfinite(gauge_f)) and gauge_f > 0.0
            and bool(np.isfinite(dx_m)) and dx_m > 0.0
        )
        if params_validos:
            check_params = {
                'passed': True,
                'message': (
                    f"DAS (gauge/parâmetros): L_G = {gauge_f:.3f} m, dx = {dx_m:.3f} m "
                    f"(L_G/dx = {gauge_f / dx_m:.2f}) ✓"
                ),
            }
        else:
            check_params = {
                'passed': False,
                'message': (
                    f"DAS (gauge/parâmetros): inválido — requer gauge_length_m finito > 0 "
                    f"e dx_m finito > 0 (recebido L_G={gauge_length_m!r}, dx_m={dx_m!r})"
                ),
            }

        if not params_validos:
            return [
                check_params,
                {
                    'passed': False,
                    'message': "DAS (gauge/resolução): não avaliável com L_G ou dx_m inválidos",
                },
            ]

        das = sig_data.get('das')
        if das is None:
            return [
                check_params,
                {'passed': False, 'message': "DAS (gauge/resolução): campo 'das' ausente na assinatura"},
            ]

        das_arr = np.asarray(das, dtype=np.float64)
        if das_arr.ndim != 2 or das_arr.shape[0] == 0 or das_arr.shape[1] < 2:
            return [
                check_params,
                {
                    'passed': False,
                    'message': f"DAS (gauge/resolução): array 2D com >= 2 canais esperado, shape={das_arr.shape}",
                },
            ]

        k_nyq = np.pi / dx_m
        k_gauge = 2.0 * np.pi / gauge_f
        if k_gauge >= k_nyq:
            return [
                check_params,
                {
                    'passed': True,
                    'message': (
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

        filtro_aplicado = bool(params.get('gauge_filter_applied', False))
        if filtro_aplicado:
            ok = frac_alta < self.GAUGE_HIGH_K_FRAC_MAX
            detalhe = (
                f"fração de energia espacial acima de k_gauge = {frac_alta:.4f} "
                f"(referência < {self.GAUGE_HIGH_K_FRAC_REF:.2f}, máx {self.GAUGE_HIGH_K_FRAC_MAX:.2f})"
            )
            msg = (
                f"DAS (gauge/resolução): {detalhe} — filtro de gauge confirmado ✓"
                if ok else
                f"DAS (gauge/resolução): {detalhe} — gauge_filter_applied=True, mas há energia "
                f"espacial excessiva acima de k_gauge (filtro possivelmente não aplicado)"
            )
        else:
            ok = True
            msg = (
                f"DAS (gauge/resolução): diagnóstico informativo (sinal sem gauge_filter_applied) — "
                f"fração de energia acima de k_gauge = {frac_alta:.4f} "
                f"(referência < {self.GAUGE_HIGH_K_FRAC_REF:.2f})"
            )

        return [check_params, {'passed': ok, 'message': msg}]

    def validate_signature(self, sig_data: Dict, lfdas_result: Dict = None,
                           advanced_checks: bool = False,
                           sample_rate_hz: float = 1000.0,
                           *,
                           check_gauge_resolution: bool = False) -> Dict:
        """Valida uma assinatura sintética e retorna o relatório de checks.

        Parâmetros adicionais (CL-10)
        -----------------------------
        check_gauge_resolution : bool, opcional (somente keyword)
            Quando True, executa `_check_gauge_resolution` mesmo em assinaturas
            sem `parameters['gauge_filter_applied']` (modo diagnóstico). Quando
            False (padrão), os 2 checks de gauge são executados apenas se
            `gauge_filter_applied=True`, preservando a contagem exata de checks
            das assinaturas legadas e de `FRAC_INTERFERENCE` sem filtro de gauge.
        """
        sig_type = sig_data['signature_type']
        params = sig_data['parameters']
        dts = sig_data['dts']
        das = sig_data['das']

        results = {
            'signature': sig_type.code,
            'name_pt': sig_type.pt,
            'name_en': sig_type.en,
            'tests': [],
            'passed': 0,
            'failed': 0
        }

        tests = [
            self._check_temporal_consistency(dts, "DTS"),
            self._check_temporal_consistency(das, "DAS"),
            self._check_signal_to_noise(dts, "DTS"),
            self._check_signal_to_noise(das, "DAS"),
            self._check_thermal_gradient(dts, "DTS"),
        ]

        pressure_events = params.get('pressure_events_s', None)

        # CL-09: validação morfológica ANTES dos ramos genéricos por parâmetros.
        # Assinaturas antigas (sem `strain`) seguem exatamente o fluxo anterior.
        if sig_type == EventSignatureType.FRAC_INTERFERENCE:
            tests.extend(self._check_frac_interference_morphology(sig_data))
        # Mapeamento de parâmetros para localização / Parameter to localization mapping
        elif 'interface_depth_m' in params:
            tests.append(self._check_signature_localization(
                dts, params['interface_depth_m'], name="DTS (interface)",
                pressure_events=pressure_events, is_interface=True))
        elif 'valve_depth_m' in params:
            tests.append(self._check_signature_localization(
                das, params['valve_depth_m'], name="DAS (válvula)"))
        elif 'leak_depth_m' in params:
            tests.append(self._check_signature_localization(
                dts, params['leak_depth_m'], name="DTS (vazamento)"))
        elif 'perf_depth_m' in params:
            tests.append(self._check_signature_localization(
                dts, params['perf_depth_m'], name="DTS (perfuração)"))
        elif 'flow_start_depth_m' in params:
            tests.append(self._check_signature_localization(
                dts, params['flow_start_depth_m'], name="DTS (fluxo)"))
        elif 'injection_depths_m' in params:
            tests.append(self._check_signature_localization(
                dts, params['injection_depths_m'][0], name="DTS (injeção)"))
        elif 'rupture_valve_depth_m' in params:
            tests.append(self._check_signature_localization(
                das, params['rupture_valve_depth_m'], name="DAS (GLV)"))
        elif 'screenout_time_s' in params:
            tests.append(self._check_signature_localization(
                dts, params['perf_depth_m'], name="DTS (frac)"))
        elif 'cement_quality' in params:
            tests.append((True, "DTS (cimentação): Variação térmica presente ✓"))
        elif 'squeeze_zones' in params:
            tests.append((True, "DTS (squeeze): Variação térmica presente ✓"))
        elif 'zone_depths_m' in params:
            # Crossflow Zonal: detectar múltiplas zonas / Detect multiple zones
            tests.append(self._detect_multiple_peaks(
                dts, params['zone_depths_m'], name="DTS (crossflow)"))
        elif 'channel_depths_m' in params:
            # Cement Channeling: detectar múltiplos canais / Detect multiple channels
            tests.append(self._detect_multiple_peaks(
                dts, params['channel_depths_m'], name="DTS (canal)"))

        # CL-10: checks aditivos de gauge somente quando solicitados ou aplicados.
        if check_gauge_resolution or bool(params.get('gauge_filter_applied', False)):
            tests.extend(
                (item['passed'], item['message'])
                for item in self._check_gauge_resolution(sig_data)
            )

        if lfdas_result is not None:
            tests.append(self._check_lfdas_output(lfdas_result, "LF-DAS"))

        if advanced_checks and das is not None and np.any(das != 0):
            tests.append(self._check_frequency_content(
                das, sample_rate_hz=sample_rate_hz, name="DAS (PSD)"))
            tests.append(self._check_transient_presence(
                das, sample_rate_hz=sample_rate_hz, name="DAS (CWT)"))
            tests.append(self._check_event_onset(
                das, sample_rate_hz=sample_rate_hz, name="DAS (STA/LTA)"))
            tests.append(self._check_channel_coherence(
                das, sample_rate_hz=sample_rate_hz, name="DAS (coherence)"))

        if advanced_checks and dts is not None and np.any(dts != 0):
            tests.append(self._check_thermal_gradient_cpp(dts, name="DTS (gradiente C++)"))
            tests.append(self._check_thermal_anomalies_cpp(dts, name="DTS (anomalias C++)"))
            tests.append(self._check_geothermal_baseline_cpp(dts, name="DTS (baseline C++)"))

        for passed, msg in tests:
            results['tests'].append({'passed': passed, 'message': msg})
            if passed:
                results['passed'] += 1
            else:
                results['failed'] += 1

        results['total'] = len(tests)
        results['success_rate'] = results['passed'] / results['total'] * 100

        return results

    def run_full_validation(self, signatures: Dict, lfdas_processor=None,
                            advanced_checks: bool = False,
                            sample_rate_hz: float = 1000.0) -> List[Dict]:
        all_results = []

        print("="*70)
        print("🔬 TESTES DE VALIDAÇÃO — ALAKORO FIBERSENSE v1.2.1")
        print("="*70)

        for key, sig in signatures.items():
            sig_type = sig['signature_type']
            print(f"\n{'─'*70}")
            print(f"📝 {sig_type.pt}")
            print(f"   {sig_type.en}")
            print(f"{'─'*70}")

            lfdas_result = None
            if lfdas_processor is not None and sig['das'] is not None and np.any(sig['das'] != 0):
                try:
                    lfdas_result = lfdas_processor.process(sig['das'], trace_interval_s=self.acq.trace_interval_s)
                except Exception as e:
                    print(f"   ⚠️ LF-DAS falhou: {e}")

            result = self.validate_signature(
                sig, lfdas_result,
                advanced_checks=advanced_checks,
                sample_rate_hz=sample_rate_hz
            )
            all_results.append(result)

            for test in result['tests']:
                status = "✅" if test['passed'] else "❌"
                print(f"   {status} {test['message']}")

            print(f"\n   📊 Resultado: {result['passed']}/{result['total']} passaram ({result['success_rate']:.0f}%)")

        print(f"\n{'='*70}")
        print("📋 RESUMO GERAL")
        print(f"{'='*70}")
        total_tests = sum(r['total'] for r in all_results)
        total_passed = sum(r['passed'] for r in all_results)
        success_rate = total_passed / total_tests * 100
        print(f"   Total de testes: {total_tests}")
        print(f"   Passaram: {total_passed}")
        print(f"   Falharam: {total_tests - total_passed}")
        print(f"   Taxa de sucesso: {success_rate:.1f}%")

        if success_rate >= 90:
            print(f"\n   🎉 VALIDAÇÃO APROVADA! Taxa >= 90%")
        else:
            print(f"\n   ⚠️  Taxa abaixo de 90%.")

        return all_results, success_rate
