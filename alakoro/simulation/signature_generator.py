"""
Alakoro FiberSense — Simulador de Assinaturas Canônicas (M15) v4.2
Canonical Signature Simulator v4.2

Autor/Author: Luiz Paulo Colombiano
Data/Date: 2026-07-18
Licença/License: MIT

16 assinaturas: 6 originais + 5 fraturamento/canhoneio/GLV + 4 cimentação/fluxo
cruzado + 1 interferência morfológica de fraturamento em strain (CL-09:
`FRAC_INTERFERENCE`, com `strain`, `strain_rate`, `metadata` e `ground_truth`).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from enum import Enum, auto
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from alakoro.processing.fracture_signature_detection import compute_strain_rate


class SurveyPhaseType(Enum):
    BASELINE = ("Baseline", "Baseline")
    ANNULUS_BLEED = ("Bleed de Ânulo", "Annulus Bleed")
    SHUT_IN = ("Shut-In", "Shut-In")
    PRODUCTION = ("Produção", "Production")
    PRESSURIZATION = ("Pressurização", "Pressurization")
    WARM_BACK = ("Warm-Back", "Warm-Back")
    STEP_RATE_TEST = ("Step Rate Test", "Step Rate Test")
    INJECTION = ("Injeção", "Injection")
    PERFORATION = ("Canhoneio", "Perforation")
    FRAC_STIMULATION = ("Estimulação por Fraturamento", "Fracture Stimulation")
    CEMENTING = ("Cimentação", "Cementing")
    RE_CEMENTING = ("Recimentação", "Re-Cementing")

    def __init__(self, pt, en):
        self.pt = pt
        self.en = en


class EventSignatureType(Enum):
    JOULE_THOMSON = ("dipolo_thermal_jt", "Dipolo Térmico Joule-Thomson", "Joule-Thomson Thermal Dipole")
    SLOPE_VELOCITY = ("slope_velocity_tracking", "Rastreamento de Inclinação (Velocidade)", "Slope Tracking (Velocity)")
    WARM_BACK = ("warm_back_recovery", "Recuperação Térmica (Warm-Back)", "Thermal Recovery (Warm-Back)")
    VALVE_CHATTER = ("valve_chatter_multipointing", "Chatter/Multipointing de Válvula", "Valve Chatter/Multipointing")
    SLUGGING_CYCLE = ("slugging_cyclic", "Ciclo de Slugging", "Slugging Cycle")
    LEAK_PATH = ("leak_path_tubing_annulus", "Caminho de Vazamento Tubing↔Ânulo", "Leak Path Tubing↔Annulus")
    GLV_BELLOW_RUPTURE = ("glv_bellow_rupture", "Fole Furado de Válvula de Gás Lift (GLV)", "Gas Lift Valve Bellow Rupture")
    PERFORATION_EFFECTIVENESS = ("perforation_effectiveness", "Efetividade de Canhoneio", "Perforation Effectiveness")
    FRAC_SCREENOUT = ("frac_screenout", "Embuchamento de Fratura (Screen-out)", "Fracture Screen-out")
    FRAC_PROPPANT_DISTRIBUTION = ("frac_proppant_distribution", "Distribuição de Propante", "Proppant Distribution")
    FRAC_HEIGHT_GROWTH = ("frac_height_growth", "Crescimento de Altura de Fratura", "Fracture Height Growth")
    CEMENT_BOND_EVALUATION = ("cement_bond_evaluation", "Avaliação de Cimentação (CBL/VDL)", "Cement Bond Evaluation (CBL/VDL)")
    RE_CEMENTING_ASSESSMENT = ("re_cementing_assessment", "Avaliação de Recimentação", "Re-Cementing Assessment")
    CROSSFLOW_ZONAL = ("crossflow_zonal", "Fluxo Cruzado Zonal", "Zonal Crossflow")
    CEMENT_CHANNELING = ("cement_channeling", "Canalização de Cimento", "Cement Channeling")
    FRAC_INTERFERENCE = ("frac_interference", "Interferência de Fraturamento (Morfologia em Strain)", "Fracture Interference (Strain Morphology)")

    def __init__(self, code, pt, en):
        self.code = code
        self.pt = pt
        self.en = en


@dataclass
class WellGeometry:
    depth_top: float = 0.0
    depth_bottom: float = 3000.0
    n_channels: int = 3000
    channel_spacing: float = 1.0

    @property
    def depth_array(self) -> np.ndarray:
        return np.linspace(self.depth_top, self.depth_bottom, self.n_channels)

    @property
    def dx_m(self) -> float:
        """Espaçamento espacial real entre canais consecutivos (m).

        Para `n_channels > 1`, corresponde a `(depth_bottom - depth_top) / (n_channels - 1)`,
        coerente com `depth_array`; para `n_channels == 1`, retorna `float(channel_spacing)`.
        """
        if self.n_channels > 1:
            return (self.depth_bottom - self.depth_top) / (self.n_channels - 1)
        return float(self.channel_spacing)


@dataclass
class AcquisitionConfig:
    """Configuração de aquisição DFOS e do filtro espacial de gauge (CL-10).

    O comprimento de gauge (`gauge_length_m`, L_G) representa a extensão espacial
    sobre a qual o interrogador DAS integra/averaja a deformação da fibra. Quando
    `apply_gauge_filter=True`, o DAS sintético passa por um filtro espacial
    passa-baixa de largura L_G **antes** da adição de ruído, atenuando eventos com
    escala espacial menor que L_G e limitando a resolução espacial efetiva a ≈ L_G
    (Dean et al., 2017; Shragge et al., 2022).

    Atributos
    ---------
    apply_gauge_filter : bool
        Ativa o filtro espacial de gauge no DAS (padrão `False`, preservando
        integralmente os valores legados).
    gauge_filter_kind : str
        `"boxcar"` (padrão): média móvel física de largura L_G
        (`scipy.ndimage.uniform_filter1d`); `"gaussian"`: filtro gaussiano com
        `sigma = gauge_sigma_ratio * gauge_length_m`
        (`scipy.ndimage.gaussian_filter1d`).
    gauge_sigma_ratio : float
        Razão `sigma / L_G` do filtro gaussiano (padrão `0.5`).

    Referências
    -----------
    Dean et al. (2017) e Shragge et al. (2022): resolução espacial e efeito do
    comprimento de gauge em medições DAS de campo distribuído.
    """

    spatial_resolution_m: float = 1.0
    gauge_length_m: float = 5.0
    sampling_rate_hz: float = 1000.0
    trace_interval_s: float = 2.0
    duration_s: float = 3600.0
    apply_gauge_filter: bool = False
    gauge_filter_kind: str = "boxcar"
    gauge_sigma_ratio: float = 0.5

    @property
    def n_time_samples(self) -> int:
        return int(self.duration_s / self.trace_interval_s)


class SignatureGenerator:
    """Gerador de 15 assinaturas canônicas de poço de petróleo / 
    Generator of 15 canonical oil well signatures"""

    # Parâmetros físicos padrão / Default physical parameters
    T_GRADIENT: float = 0.03       # °C/m
    T_SURFACE: float = 20.0      # °C
    SNR_DTS: float = 25.0          # dB
    SNR_DAS: float = 20.0        # dB

    def __init__(self, well: WellGeometry, acq: AcquisitionConfig, seed: Optional[int] = 42):
        self.well = well
        self.acq = acq
        self.depth = well.depth_array
        self.time = np.arange(0, acq.duration_s, acq.trace_interval_s)
        self.n_t = len(self.time)
        self.n_z = well.n_channels
        self._baseline_temp = self.T_SURFACE + self.T_GRADIENT * self.depth
        # Gerador local: testes determinísticos e imunes a consumo de estado
        # global por outros módulos (ex: GUI, NumPy).
        self._rng = np.random.default_rng(seed)

    # ─────────────────────────────────────────────────────────
    # MÉTODOS UTILITÁRIOS / UTILITY METHODS
    # ─────────────────────────────────────────────────────────

    def _add_noise(self, data: np.ndarray, snr_db: float = 25) -> np.ndarray:
        signal_power = np.mean(data**2) if np.mean(data**2) > 0 else 1e-10
        noise_power = signal_power / (10**(snr_db/10))
        noise = self._rng.normal(0, np.sqrt(noise_power), data.shape)
        return data + noise

    def _init_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Inicializa arrays DTS e DAS zerados / Initialize zeroed DTS and DAS arrays"""
        return np.zeros((self.n_t, self.n_z)), np.zeros((self.n_t, self.n_z))

    def _get_baseline(self) -> np.ndarray:
        """Retorna perfil de temperatura base geotérmica / Returns geothermal baseline temperature profile"""
        return self._baseline_temp.copy()

    def _apply_spatial_gauge(self, das: np.ndarray) -> np.ndarray:
        """Aplica o filtro espacial passa-baixa do comprimento de gauge (L_G) ao DAS.

        Modela a média espacial realizada pelo interrogador ao longo de L_G
        (Dean et al., 2017; Shragge et al., 2022), atenuando eventos com extensão
        espacial menor que L_G e limitando a resolução espacial efetiva a ≈ L_G.
        Atua somente no eixo de canais (`axis=1`); nunca altera DTS, `strain` ou
        `strain_rate` e não consome o estado do gerador aleatório.

        Parâmetros
        ----------
        das : np.ndarray
            Array DAS 2D `(n_t, n_z)` antes da adição de ruído.

        Retorna
        -------
        np.ndarray
            DAS filtrado, ou o próprio `das` (sem cópia) quando o filtro está
            desativado, o sinal é nulo, L_G é sub-amostral (`<= dx_m`) ou a
            largura discretizada é de 1 canal.

        Raises
        ------
        ValueError
            Se `gauge_length_m` não for finito e > 0, `dx_m` não for finito e > 0,
            `gauge_filter_kind` for desconhecido ou `gauge_sigma_ratio` for
            inválido para o filtro gaussiano.
        """
        if not self.acq.apply_gauge_filter or not np.any(das != 0):
            return das

        gauge_length_m = float(self.acq.gauge_length_m)
        if not np.isfinite(gauge_length_m) or gauge_length_m <= 0.0:
            raise ValueError(
                f"acq.gauge_length_m deve ser finito e > 0 para aplicar o filtro de gauge; "
                f"recebido {self.acq.gauge_length_m!r}"
            )
        dx_m = float(self.well.dx_m)
        if not np.isfinite(dx_m) or dx_m <= 0.0:
            raise ValueError(
                f"Espaçamento espacial dx_m deve ser finito e > 0 para aplicar o filtro de gauge; "
                f"recebido {dx_m!r}"
            )

        if gauge_length_m <= dx_m:
            return das

        kind = self.acq.gauge_filter_kind
        if kind == "boxcar":
            largura = max(1, int(round(gauge_length_m / dx_m)))
            if largura <= 1:
                return das
            return uniform_filter1d(das, size=largura, axis=1, mode="reflect")
        if kind == "gaussian":
            sigma_ratio = float(self.acq.gauge_sigma_ratio)
            if not np.isfinite(sigma_ratio) or sigma_ratio <= 0.0:
                raise ValueError(
                    f"acq.gauge_sigma_ratio deve ser finito e > 0 para o filtro gaussiano; "
                    f"recebido {self.acq.gauge_sigma_ratio!r}"
                )
            sigma_canais = (sigma_ratio * gauge_length_m) / dx_m
            return gaussian_filter1d(das, sigma=sigma_canais, axis=1, mode="reflect")
        raise ValueError(
            f"acq.gauge_filter_kind inválido: {kind!r}; use 'boxcar' ou 'gaussian'"
        )

    def _finalize(self, dts: np.ndarray, das: np.ndarray, sig_type: EventSignatureType,
                  parameters: Dict) -> Dict:
        """Finaliza assinatura com filtro de gauge, ruído e metadados.

        Quando `acq.apply_gauge_filter=True` e há sinal DAS não nulo, aplica
        `_apply_spatial_gauge` **antes** de `_add_noise(..., snr_db=SNR_DAS)` para
        não suavizar nem reduzir a variância do ruído branco adicionado. O filtro
        representa a média espacial sobre L_G, que atenua eventos com extensão
        < L_G e estabelece resolução espacial efetiva ≈ L_G (Dean et al., 2017;
        Shragge et al., 2022). Nesses casos, registra `gauge_length_m`,
        `gauge_filter_applied=True` e `gauge_filter_kind` em uma cópia de
        `parameters`, sem remover chaves existentes.

        Com `apply_gauge_filter=False` (padrão), o fluxo e os valores numéricos
        legados são preservados bit a bit.
        """
        dts = self._add_noise(dts, snr_db=self.SNR_DTS)
        tem_sinal_das = bool(np.any(das != 0))
        das = self._apply_spatial_gauge(das)
        if tem_sinal_das:
            das = self._add_noise(das, snr_db=self.SNR_DAS)
        if self.acq.apply_gauge_filter and tem_sinal_das:
            parameters = dict(parameters)
            parameters["gauge_length_m"] = float(self.acq.gauge_length_m)
            parameters["gauge_filter_applied"] = True
            parameters["gauge_filter_kind"] = self.acq.gauge_filter_kind
        return {
            'dts': dts, 'das': das,
            'signature_type': sig_type,
            'parameters': parameters
        }

    # ─────────────────────────────────────────────────────────
    # 15 ASSINATURAS CANÔNICAS / 15 CANONICAL SIGNATURES
    # ─────────────────────────────────────────────────────────

    # --- 1. Joule-Thomson ---
    def generate_joule_thomson(self, interface_depth=1500.0, delta_t_cold=-50.0,
                                delta_t_hot=30.0, transition_width=15.0,
                                pressure_event_times=None, das_lf_amplitude=2e-1):
        if pressure_event_times is None:
            pressure_event_times = [300, 900, 1500, 2100, 2700]
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            for pe_t in pressure_event_times:
                if abs(t - pe_t) < 400:
                    strength = np.exp(-((t - pe_t)/150)**2)
                    transition = 0.5 * (1 + np.tanh((self.depth - interface_depth) / (transition_width/2)))
                    temp_profile += strength * (delta_t_cold * (1 - transition) + delta_t_hot * transition)
                    lf_signal = das_lf_amplitude * strength * np.sin(2 * np.pi * 0.1 * t) *                                 np.exp(-0.5 * ((self.depth - interface_depth) / 50)**2)
                    dc_component = das_lf_amplitude * 0.5 * strength * ((1 - transition) * 0.8 + transition * (-0.5))
                    das_data[i, :] = lf_signal + dc_component
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.JOULE_THOMSON, {
            'interface_depth_m': interface_depth, 'delta_t_cold_c': delta_t_cold,
            'delta_t_hot_c': delta_t_hot, 'pressure_events_s': pressure_event_times,
            'das_lf_amplitude': das_lf_amplitude
        })

    # --- 2. Slope Velocity ---
    def generate_slope_velocity(self, flow_start_depth=1000.0, flow_velocity_ms=0.3,
                                 flow_duration_s=600.0, start_time_s=300.0):
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if start_time_s <= t <= (start_time_s + flow_duration_s):
                elapsed = t - start_time_s
                front_depth = flow_start_depth + flow_velocity_ms * elapsed
                delta_t = -50.0 * np.exp(-0.5 * ((self.depth - front_depth) / 50)**2)
                temp_profile += delta_t
                flow_sig = np.exp(-0.5 * ((self.depth - front_depth) / 30)**2)
                das_data[i, :] = flow_sig * 5e-4 * np.sin(2 * np.pi * 2 * elapsed)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.SLOPE_VELOCITY, {
            'flow_start_depth_m': flow_start_depth, 'flow_velocity_ms': flow_velocity_ms,
            'flow_duration_s': flow_duration_s, 'start_time_s': start_time_s
        })

    # --- 3. Warm-Back ---
    def generate_warm_back(self, injection_depths=None, injection_temp_delta=-60.0,
                            warm_back_tau_s=1800.0, injection_start_s=300.0, injection_duration_s=600.0):
        if injection_depths is None:
            injection_depths = [1200.0, 1500.0, 1800.0]
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if t < injection_start_s:
                pass
            elif injection_start_s <= t < (injection_start_s + injection_duration_s):
                for z_inj in injection_depths:
                    temp_profile += injection_temp_delta * np.exp(-0.5 * ((self.depth - z_inj) / 30)**2)
            else:
                elapsed_post = t - (injection_start_s + injection_duration_s)
                recovery = 1 - np.exp(-elapsed_post / warm_back_tau_s)
                for z_inj in injection_depths:
                    temp_profile += injection_temp_delta * (1 - recovery) * np.exp(-0.5 * ((self.depth - z_inj) / 30)**2)
            dts_data[i, :] = temp_profile

            # DAS: gerado no mesmo loop para consistência temporal
            if injection_start_s <= t:
                das_data[i, :] = 5e-3 * np.sin(2 * np.pi * 0.05 * t) * np.exp(-0.5 * ((self.depth - 1500) / 200)**2)

        return self._finalize(dts_data, das_data, EventSignatureType.WARM_BACK, {
            'injection_depths_m': injection_depths, 'injection_temp_delta_c': injection_temp_delta,
            'warm_back_tau_s': warm_back_tau_s
        })

    # --- 4. Valve Chatter ---
    def generate_valve_chatter(self, valve_depth=1400.0, chatter_frequency_hz=0.5,
                                multipointing_cycle_min=30.0, n_cycles=8, start_time_s=600.0):
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if t >= start_time_s:
                elapsed = t - start_time_s
                cycle_period_s = multipointing_cycle_min * 60
                cycle_phase = (elapsed % cycle_period_s) / cycle_period_s
                if cycle_phase < 0.3:
                    activity = np.sin(np.pi * cycle_phase / 0.3)
                    chatter = activity * np.sin(2 * np.pi * chatter_frequency_hz * elapsed) *                               np.exp(-0.5 * ((self.depth - valve_depth) / 5)**2)
                    das_data[i, :] = chatter * 5e-3
                    temp_profile += activity * 20.0 * np.exp(-0.5 * ((self.depth - valve_depth) / 10)**2)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.VALVE_CHATTER, {
            'valve_depth_m': valve_depth, 'chatter_frequency_hz': chatter_frequency_hz,
            'multipointing_cycle_min': multipointing_cycle_min, 'n_cycles': n_cycles
        })

    # --- 5. Slugging Cycle ---
    def generate_slugging_cycle(self, slug_period_min=27.5, slug_depth_range=(1000.0, 2000.0),
                                 start_time_s=300.0, n_cycles=8):
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if t >= start_time_s:
                elapsed = t - start_time_s
                period_s = slug_period_min * 60
                phase = 2 * np.pi * elapsed / period_s
                z_mask = (self.depth >= slug_depth_range[0]) & (self.depth <= slug_depth_range[1])
                amplitude = np.zeros_like(self.depth)
                amplitude[z_mask] = 30.0 * np.sin(phase - self.depth[z_mask] / 100)
                das_sig = np.zeros_like(self.depth)
                das_sig[z_mask] = 5e-4 * np.sin(phase) * np.sin(2 * np.pi * 0.1 * self.depth[z_mask] / self.well.depth_bottom)
                temp_profile += amplitude
                das_data[i, :] = das_sig
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.SLUGGING_CYCLE, {
            'slug_period_min': slug_period_min, 'slug_depth_range_m': slug_depth_range,
            'n_cycles': n_cycles
        })

    # --- 6. Leak Path ---
    def generate_leak_path(self, leak_depth=1914.0, leak_strength=30.0,
                            bleed_start_s=300.0, bleed_duration_s=900.0):
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if bleed_start_s <= t <= (bleed_start_s + bleed_duration_s):
                progress = (t - bleed_start_s) / bleed_duration_s
                temp_profile += leak_strength * progress * np.exp(-0.5 * ((self.depth - leak_depth) / 20)**2)
                das_data[i, :] = 5e-4 * progress * np.sin(2 * np.pi * 3 * self.depth / self.well.depth_bottom) *                                   np.exp(-0.5 * ((self.depth - leak_depth) / 15)**2)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.LEAK_PATH, {
            'leak_depth_m': leak_depth, 'leak_strength_c': leak_strength,
            'bleed_duration_s': bleed_duration_s
        })

    # --- 7. GLV Bellow Rupture ---
    def generate_glv_bellow_rupture(self, valve_depth=1400.0, n_valves=5,
                                     rupture_valve_idx=2, start_time_s=0.0,
                                     rupture_duration_s=300.0):
        dts_data, das_data = self._init_arrays()
        valve_spacing = 50.0
        valve_depths = [valve_depth + i * valve_spacing for i in range(n_valves)]

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if t >= start_time_s:
                elapsed = t - start_time_s
                cycle_period_s = 30.0 * 60
                cycle_phase = (elapsed % cycle_period_s) / cycle_period_s
                for v_idx, v_depth in enumerate(valve_depths):
                    if v_idx == rupture_valve_idx and elapsed > rupture_duration_s:
                        continue
                    if cycle_phase < 0.3:
                        activity = np.sin(np.pi * cycle_phase / 0.3)
                        # Frequência 0.3 Hz evita alias exato com trace_interval=2s
                        # (0.5 Hz seria sempre nulo nas amostras de tempo par).
                        chatter = activity * np.sin(2 * np.pi * 0.3 * elapsed) *                                   np.exp(-0.5 * ((self.depth - v_depth) / 5)**2)
                        # Amplitude elevada para destacar válvulas sobre o ruído.
                        das_data[i, :] += chatter * 10.0
                        temp_profile += activity * 30.0 * np.exp(-0.5 * ((self.depth - v_depth) / 10)**2)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.GLV_BELLOW_RUPTURE, {
            'valve_depth_m': valve_depth, 'n_valves': n_valves,
            'rupture_valve_idx': rupture_valve_idx,
            'rupture_valve_depth_m': valve_depths[rupture_valve_idx],
            'rupture_duration_s': rupture_duration_s,
            'valve_depths_m': valve_depths
        })

    # --- 8. Perforation Effectiveness ---
    def generate_perforation_effectiveness(self, perf_depths=None, effective_perfs=None,
                                            shot_density_spm=6.0, start_time_s=300.0, flow_duration_s=1800.0):
        if perf_depths is None:
            perf_depths = [(1500.0, 1520.0), (1600.0, 1620.0)]
        if effective_perfs is None:
            effective_perfs = [True, False]
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t <= (start_time_s + flow_duration_s):
                progress = (t - start_time_s) / flow_duration_s
                for (z_top, z_bottom), is_effective in zip(perf_depths, effective_perfs):
                    if is_effective:
                        z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                        temp_profile[z_mask] += progress * (-30.0)
                        das_data[i, z_mask] += progress * 2e-4 * np.sin(2 * np.pi * 0.05 * self.depth[z_mask] / (z_bottom - z_top))
                    else:
                        n_shots = int((z_bottom - z_top) * shot_density_spm / 0.3048)
                        n_open = max(1, n_shots // 3)
                        for j in range(n_open):
                            z_shot = z_top + j * (z_bottom - z_top) / n_open
                            temp_profile += progress * (-60.0) * np.exp(-0.5 * ((self.depth - z_shot) / 2)**2)
                            das_data[i, :] += progress * 5e-4 * np.exp(-0.5 * ((self.depth - z_shot) / 2)**2) * np.sin(2 * np.pi * 0.1 * t)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.PERFORATION_EFFECTIVENESS, {
            'perf_depths_m': perf_depths, 'effective_perfs': effective_perfs,
            'shot_density_spm': shot_density_spm, 'flow_duration_s': flow_duration_s
        })

    # --- 9. Frac Screen-out ---
    def generate_frac_screenout(self, perf_depth=2000.0, frac_half_length_m=100.0,
                                 screenout_time_s=1800.0, start_time_s=300.0, injection_rate_bpm=10.0):
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t:
                elapsed = t - start_time_s
                if elapsed < screenout_time_s:
                    frac_tip = perf_depth + min(elapsed * 0.05, frac_half_length_m)
                    z_mask = (self.depth >= perf_depth) & (self.depth <= frac_tip + perf_depth)
                    temp_profile[z_mask] += -30.0 * np.exp(-0.5 * ((self.depth[z_mask] - perf_depth) / 30)**2)
                    das_data[i, z_mask] += 1e-4 * self._rng.standard_normal(np.sum(z_mask))
                else:
                    post_screen = elapsed - screenout_time_s
                    z_mask = (self.depth >= perf_depth - 20) & (self.depth <= perf_depth + frac_half_length_m + 20)
                    temp_profile[z_mask] += 40.0 * (1 - np.exp(-post_screen / 60)) * np.exp(-0.5 * ((self.depth[z_mask] - perf_depth) / 50)**2)
                    das_data[i, :] += 5e-4 * np.sin(2 * np.pi * 5 * post_screen) * np.exp(-0.5 * ((self.depth - perf_depth) / 30)**2)
                    if post_screen < 60:
                        das_data[i, :] += 2e-3 * np.exp(-post_screen / 10) * np.sin(2 * np.pi * 50 * post_screen)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.FRAC_SCREENOUT, {
            'perf_depth_m': perf_depth, 'frac_half_length_m': frac_half_length_m,
            'screenout_time_s': screenout_time_s, 'injection_rate_bpm': injection_rate_bpm
        })

    # --- 10. Frac Proppant Distribution ---
    def generate_frac_proppant_distribution(self, perf_depth=2000.0, frac_height_m=50.0,
                                               proppant_stages=None, start_time_s=300.0, stage_duration_s=300.0):
        if proppant_stages is None:
            proppant_stages = [
                {'name': 'Pad', 'concentration_ppg': 0, 'depth_bias': 0},
                {'name': 'Stage_1', 'concentration_ppg': 1, 'depth_bias': -10},
                {'name': 'Stage_2', 'concentration_ppg': 2, 'depth_bias': 5},
                {'name': 'Stage_3', 'concentration_ppg': 3, 'depth_bias': -5},
                {'name': 'Flush', 'concentration_ppg': 0, 'depth_bias': 0}
            ]
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t:
                elapsed = t - start_time_s
                stage_idx = int(elapsed / stage_duration_s)
                if stage_idx < len(proppant_stages):
                    stage = proppant_stages[stage_idx]
                    stage_progress = (elapsed % stage_duration_s) / stage_duration_s
                    z_top = perf_depth - frac_height_m/2 + stage['depth_bias']
                    z_bottom = perf_depth + frac_height_m/2 + stage['depth_bias']
                    z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                    temp_profile[z_mask] += -15.0 * stage_progress * (1 + stage['concentration_ppg'] * 0.5)
                    if stage['concentration_ppg'] > 0:
                        das_data[i, z_mask] += 2e-4 * stage['concentration_ppg'] * self._rng.standard_normal(np.sum(z_mask))
                    if stage_progress < 0.1:
                        marker_depth = perf_depth - frac_height_m/2 - 20
                        temp_profile += 5.0 * np.exp(-0.5 * ((self.depth - marker_depth) / 3)**2)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.FRAC_PROPPANT_DISTRIBUTION, {
            'perf_depth_m': perf_depth, 'frac_height_m': frac_height_m,
            'proppant_stages': proppant_stages, 'stage_duration_s': stage_duration_s
        })

    # --- 11. Frac Height Growth ---
    def generate_frac_height_growth(self, perf_depth=2000.0, target_height_m=80.0,
                                     actual_height_m=120.0, barrier_depth=2050.0,
                                     start_time_s=300.0, injection_duration_s=1800.0):
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t <= (start_time_s + injection_duration_s):
                elapsed = t - start_time_s
                progress = elapsed / injection_duration_s
                target_top = perf_depth - target_height_m/2
                target_bottom = perf_depth + target_height_m/2
                actual_top = perf_depth - actual_height_m/2 * progress
                actual_bottom = perf_depth + actual_height_m/2 * progress
                z_target = (self.depth >= target_top) & (self.depth <= target_bottom)
                temp_profile[z_target] += -20.0 * progress
                z_excess = ((self.depth >= actual_top) & (self.depth < target_top)) |                            ((self.depth > target_bottom) & (self.depth <= actual_bottom))
                temp_profile[z_excess] += -8.0 * progress * 0.5
                if progress > 0.5:
                    n_events = int(5 * progress)
                    for _ in range(n_events):
                        z_event = self._rng.choice(self.depth[z_excess]) if np.any(z_excess) else perf_depth
                        das_data[i, :] += 2e-4 * np.exp(-0.5 * ((self.depth - z_event) / 5)**2) * np.sin(2 * np.pi * self._rng.uniform(10, 100) * elapsed)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.FRAC_HEIGHT_GROWTH, {
            'perf_depth_m': perf_depth, 'target_height_m': target_height_m,
            'actual_height_m': actual_height_m, 'barrier_depth_m': barrier_depth,
            'injection_duration_s': injection_duration_s
        })

    # --- 12. Cement Bond Evaluation ---
    def generate_cement_bond_evaluation(self, casing_depths=None,
                                         cement_quality=None,
                                         start_time_s=300.0,
                                         evaluation_duration_s=600.0):
        if casing_depths is None:
            casing_depths = [(500.0, 3000.0)]
        if cement_quality is None:
            cement_quality = [
                {'depth_range': (500, 1000), 'quality': 0.9},
                {'depth_range': (1000, 1500), 'quality': 0.7},
                {'depth_range': (1500, 2000), 'quality': 0.3},
                {'depth_range': (2000, 2500), 'quality': 0.8},
                {'depth_range': (2500, 3000), 'quality': 0.2},
            ]
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if start_time_s <= t <= (start_time_s + evaluation_duration_s):
                progress = (t - start_time_s) / evaluation_duration_s
                for cq in cement_quality:
                    z_top, z_bottom = cq['depth_range']
                    quality = cq['quality']
                    z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                    if quality > 0.7:
                        pass
                    elif quality > 0.4:
                        temp_profile[z_mask] += progress * (-10.0 * (1 - quality)) * np.sin(2 * np.pi * self.depth[z_mask] / 100)
                    else:
                        n_channels = max(1, int(5 * (1 - quality)))
                        for _ in range(n_channels):
                            z_channel = self._rng.uniform(z_top, z_bottom)
                            temp_profile += progress * (-40.0) * np.exp(-0.5 * ((self.depth - z_channel) / 5)**2)
                            das_data[i, :] += progress * 1e-3 * np.exp(-0.5 * ((self.depth - z_channel) / 3)**2) * np.sin(2 * np.pi * 0.5 * t)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.CEMENT_BOND_EVALUATION, {
            'casing_depths_m': casing_depths,
            'cement_quality': cement_quality,
            'evaluation_duration_s': evaluation_duration_s
        })

    # --- 13. Re-Cementing Assessment ---
    def generate_re_cementing_assessment(self, original_cement_depths=None,
                                          squeeze_zones=None,
                                          start_time_s=300.0,
                                          squeeze_duration_s=900.0):
        if original_cement_depths is None:
            original_cement_depths = [(1500, 1600)]
        if squeeze_zones is None:
            squeeze_zones = [
                {'depth_range': (1500, 1550), 'effectiveness': 0.8},
                {'depth_range': (1550, 1600), 'effectiveness': 0.3},
            ]
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t:
                elapsed = t - start_time_s
                if elapsed < squeeze_duration_s:
                    progress = elapsed / squeeze_duration_s
                    for sz in squeeze_zones:
                        z_top, z_bottom = sz['depth_range']
                        z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                        temp_profile[z_mask] += progress * (-40.0)
                        das_data[i, z_mask] += progress * 2e-4 * self._rng.standard_normal(np.sum(z_mask))
                else:
                    post_squeeze = elapsed - squeeze_duration_s
                    recovery = 1 - np.exp(-post_squeeze / 600)
                    for sz in squeeze_zones:
                        z_top, z_bottom = sz['depth_range']
                        effectiveness = sz['effectiveness']
                        z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                        if effectiveness > 0.6:
                            temp_profile[z_mask] += -40.0 * (1 - recovery) * 0.5
                        else:
                            temp_profile[z_mask] += -40.0 * (1 - recovery * 0.3)
                            das_data[i, z_mask] += 2e-4 * (1 - recovery) * np.sin(2 * np.pi * 0.1 * post_squeeze)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.RE_CEMENTING_ASSESSMENT, {
            'original_cement_depths_m': original_cement_depths,
            'squeeze_zones': squeeze_zones,
            'squeeze_duration_s': squeeze_duration_s
        })

    # --- 14. Crossflow Zonal ---
    def generate_crossflow_zonal(self, zone_depths=None,
                                  crossflow_rate_ms=None,
                                  start_time_s=300.0,
                                  crossflow_duration_s=1800.0):
        if zone_depths is None:
            zone_depths = [1200.0, 1800.0, 2400.0]
        if crossflow_rate_ms is None:
            crossflow_rate_ms = [0.1, -0.05, 0.08]
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t <= (start_time_s + crossflow_duration_s):
                elapsed = t - start_time_s
                progress = elapsed / crossflow_duration_s
                for z_idx, (z_depth, z_rate) in enumerate(zip(zone_depths, crossflow_rate_ms)):
                    front_depth = z_depth + z_rate * elapsed
                    if z_rate > 0:
                        delta_t = -20.0 * progress * np.exp(-0.5 * ((self.depth - front_depth) / 40)**2)
                    else:
                        delta_t = 15.0 * progress * np.exp(-0.5 * ((self.depth - front_depth) / 40)**2)
                    temp_profile += delta_t
                    flow_sig = np.exp(-0.5 * ((self.depth - z_depth) / 25)**2)
                    das_data[i, :] += flow_sig * 1e-4 * np.sin(2 * np.pi * abs(z_rate) * 10 * elapsed)
                for j in range(len(zone_depths) - 1):
                    z_mid = (zone_depths[j] + zone_depths[j+1]) / 2
                    temp_profile += 8.0 * progress * np.exp(-0.5 * ((self.depth - z_mid) / 30)**2)
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.CROSSFLOW_ZONAL, {
            'zone_depths_m': zone_depths,
            'crossflow_rate_ms': crossflow_rate_ms,
            'crossflow_duration_s': crossflow_duration_s
        })

    # --- 15. Cement Channeling ---
    def generate_cement_channeling(self, channel_depths=None,
                                     channel_widths=None,
                                     start_time_s=300.0,
                                     flow_duration_s=1800.0):
        if channel_depths is None:
            channel_depths = [1300.0, 1700.0, 2200.0]
        if channel_widths is None:
            channel_widths = [5.0, 8.0, 3.0]
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t <= (start_time_s + flow_duration_s):
                progress = (t - start_time_s) / flow_duration_s
                for z_chan, w_chan in zip(channel_depths, channel_widths):
                    z_mask = (self.depth >= z_chan - w_chan/2) & (self.depth <= z_chan + w_chan/2)
                    temp_profile[z_mask] += progress * (-25.0)
                    das_data[i, z_mask] += progress * 2e-4 * self._rng.standard_normal(np.sum(z_mask))
                    channel_extension = 50.0
                    z_ext_mask = (self.depth >= z_chan - channel_extension) & (self.depth <= z_chan + channel_extension)
                    distance_factor = np.exp(-0.5 * ((self.depth - z_chan) / (channel_extension/2))**2)
                    temp_profile += progress * (-10.0) * distance_factor
            dts_data[i, :] = temp_profile

        return self._finalize(dts_data, das_data, EventSignatureType.CEMENT_CHANNELING, {
            'channel_depths_m': channel_depths,
            'channel_widths_m': channel_widths,
            'flow_duration_s': flow_duration_s
        })

    # --- 16. Fracture Interference (CL-09 — padrões morfológicos em strain) ---
    def generate_frac_interference(
        self,
        perf_depth: Optional[float] = None,
        hit_time_s: Optional[float] = None,
        shutin_time_s: Optional[float] = None,
        *,
        include_heart: bool = True,
        include_antenna: bool = False,
        include_break_line: bool = True,
        include_shutin_reversal: bool = True,
        include_blue_wings: bool = True,
        include_band: bool = True,
        strain_amplitude_ustrain: float = 40.0,
        strain_noise_ustrain: Optional[float] = None,
        lobe_separation_m: float = 90.0,
        heart_duration_s: Optional[float] = None,
        wings_max_offset_m: Optional[float] = None,
    ) -> Dict:
        """Gera o cenário A→B→C→D de interferência de fraturamento (CL-09).

        Estágios sintetizados diretamente na grade real `self.time`
        (`dt_s = acq.trace_interval_s`), sem oscilações acima de Nyquist:

        - **A (pré-hit)**: antena oblíqua isolada opcional (`include_antenna=True`),
          seguida de dois lóbulos em taxa de strain convergindo para
          `(hit_time_s, perf_depth)` (*heart shape*, `include_heart=True`).
          Para permitir validar a antena isoladamente sem heart prévio, basta
          chamar com `include_heart=False, include_antenna=True`.
        - **B (hit)**: pulso de tração compacto (cosseno elevado) em `perf_depth`
          e início da banda persistente cuja largura acompanha
          `acq.gauge_length_m`, com inversão local de sinal opcional no centro
          da banda (*break line* durante a injeção, `include_break_line=True`).
        - **C (pós-hit / injeção)**: flancos compressivos simétricos divergindo
          de `perf_depth` (*blue wings*, `include_blue_wings=True`), modelados
          como pulso bipolar unilateral no tempo retardado (compressão seguida
          de recuperação elástica de integral nula, sem esteira permanente fora
          da banda).
        - **D (pós-shut-in)**: reversão global do strain rate na banda ativa
          após `shutin_time_s` (`include_shutin_reversal=True`), preservando o
          sinal positivo do strain acumulado.

        Notas de compatibilidade com o núcleo C++20 (documentadas, sem alterar o C++):
          1. `InferenceMetadata` não possui `depth_top_m`: o núcleo C++ reporta
             `depth_md = canal × dx_m` (deslocamento relativo ao primeiro canal).
             `ground_truth` registra tanto o MD físico (`hit_depth_m`) quanto a
             profundidade na convenção C++ (`hit_depth_rel_m`) e o canal (`hit_channel`).
          2. O rastreador C++ usa diferença central + suavização temporal de raio 1
             e desvincula trilhas com intervalo > 2 índices. Por isso, os lóbulos
             do heart cessam em `i_hit - 2` (mantendo trajetória reta até perto do
             vértice) e os eventos pós-hit iniciam em `i_hit + 4`, evitando que uma
             trilha de lóbulo se funda à banda pós-hit e vire uma trilha híbrida.
          3. A velocidade mínima dos lóbulos é `max(0,55 m/s, 2·σ_z/dt_s)` para
             não acionar o portão de trilha estacionária do C++ nem amostrar o
             ridge com menos de ~1,5 canal espacial.

        Parameters
        ----------
        perf_depth : float, opcional
            Profundidade MD do canhoneio/hit (m). Padrão: ponto médio de `self.depth`.
        hit_time_s : float, opcional
            Instante do hit (s). Padrão: índice `round(0,47·(n_t − 1))` em `self.time`.
        shutin_time_s : float, opcional
            Instante de shut-in (s). Padrão: índice `round(0,72·(n_t − 1))` em `self.time`.
        include_heart, include_antenna, include_break_line,
        include_shutin_reversal, include_blue_wings, include_band : bool
            Liga/desliga cada elemento morfológico do cenário.
        strain_amplitude_ustrain : float
            Escala de strain geomecânico em µε (`>= 0`; `0` gera campo sem sinal).
        strain_noise_ustrain : float, opcional
            Desvio padrão do ruído branco aditivo em µε (padrão: `0,0005·amplitude`).
        lobe_separation_m : float
            Separação inicial desejada entre os dois lóbulos do heart (m).
        heart_duration_s : float, opcional
            Duração da convergência do heart (s). Padrão adaptativo à grade.
        wings_max_offset_m : float, opcional
            Deslocamento máximo das asas compressivas a partir do hit (m).

        Returns
        -------
        dict
            Assinatura com `dts`, `das`, `signature_type`, `parameters` e, apenas
            nesta assinatura, `strain`, `strain_rate`, `metadata` e `ground_truth`.

        Raises
        ------
        ValueError
            Se a grade temporal/espacial for insuficiente ou os instantes/profundidade
            estiverem fora de ordem ou fora do domínio do poço.
        """
        if self.n_t < 16 or self.n_z < 5:
            raise ValueError(
                f"generate_frac_interference requer n_t >= 16 e n_z >= 5; "
                f"recebido n_t={self.n_t}, n_z={self.n_z}"
            )
        if strain_amplitude_ustrain < 0.0:
            raise ValueError("strain_amplitude_ustrain deve ser >= 0")

        dt_s = float(self.acq.trace_interval_s)
        if dt_s <= 0.0:
            raise ValueError("acq.trace_interval_s deve ser > 0")
        dx_m = float(np.mean(np.diff(self.depth))) if self.n_z > 1 else 1.0
        if dx_m <= 0.0:
            raise ValueError("Espaçamento entre canais de self.depth deve ser > 0")

        z_top = float(self.depth[0])
        z_bot = float(self.depth[-1])
        if perf_depth is None:
            perf_depth = 0.5 * (z_top + z_bot)
        perf_depth = float(perf_depth)
        if not (z_top <= perf_depth <= z_bot):
            raise ValueError(f"perf_depth={perf_depth} fora de [{z_top}, {z_bot}]")

        n_t = self.n_t
        i_hit = int(round(0.47 * (n_t - 1))) if hit_time_s is None else int(round(float(hit_time_s) / dt_s))
        i_shut = int(round(0.72 * (n_t - 1))) if shutin_time_s is None else int(round(float(shutin_time_s) / dt_s))
        if not (4 <= i_hit < i_shut <= n_t - 2):
            raise ValueError(
                f"Instantes inválidos para a grade: exigido 4 <= i_hit < i_shut <= n_t-2 "
                f"(obtido i_hit={i_hit}, i_shut={i_shut}, n_t={n_t})"
            )
        hit_time_s = float(self.time[i_hit])
        shutin_time_s = float(self.time[i_shut])
        t_fim = float(self.time[-1])
        dur_inj = shutin_time_s - hit_time_s

        amp = float(strain_amplitude_ustrain)
        ruido_ustrain = (
            float(strain_noise_ustrain)
            if strain_noise_ustrain is not None
            else (0.0005 * amp if amp > 0.0 else 0.001)
        )
        if ruido_ustrain < 0.0:
            raise ValueError("strain_noise_ustrain deve ser >= 0")

        gauge = float(self.acq.gauge_length_m)
        if gauge <= 0.0:
            raise ValueError("acq.gauge_length_m deve ser > 0")

        rate = np.zeros((n_t, self.n_z), dtype=np.float64)
        c_perf = int(np.argmin(np.abs(self.depth - perf_depth)))
        band_mask = (self.depth >= perf_depth - 0.5 * gauge) & (self.depth <= perf_depth + 0.5 * gauge)
        if int(np.count_nonzero(band_mask)) < 3:
            band_mask = np.zeros(self.n_z, dtype=bool)
            c_a = max(0, c_perf - 1)
            c_b = min(self.n_z, c_a + 3)
            c_a = max(0, c_b - 3)
            band_mask[c_a:c_b] = True
        canais_banda = np.flatnonzero(band_mask)
        n_band = int(canais_banda.size)
        band_top_md = float(self.depth[canais_banda[0]])
        band_bottom_md = float(self.depth[canais_banda[-1]])
        expected_band_width_m = float(n_band * dx_m)

        band_rate = 1.2 * amp / dur_inj
        sigma_ridge = max(0.75 * dx_m, 0.10 * gauge)

        # ── Estágio A1 (opcional): antena oblíqua isolada antes do heart ──
        ant_time_mean: Optional[float] = None
        ant_depth_mean: Optional[float] = None
        if include_antenna:
            i_a0 = max(1, int(0.04 * n_t))
            espaco_sup = perf_depth - z_top
            espaco_inf = z_bot - perf_depth
            span = min(30.0, 0.40 * max(espaco_sup, espaco_inf))
            if span < 3.0 * dx_m:
                raise ValueError("Poço sem extensão vertical suficiente para a antena oblíqua")
            # Mantém |dz/dt| >= 0,60 m/s para não fragmentar no portão estacionário do C++.
            n_ant = max(10, int(round(span / (0.60 * dt_s))))
            i_a1 = min(max(i_a0 + 10, i_a0 + n_ant), int(0.14 * n_t), max(i_a0 + 4, i_hit - 8))
            if espaco_sup >= espaco_inf:
                z_ini = perf_depth - span - 3.0 * gauge
                z_fim_ant = z_ini + span
            else:
                z_ini = perf_depth + span + 3.0 * gauge
                z_fim_ant = z_ini - span
            t_a0 = float(self.time[i_a0])
            t_a1 = float(self.time[i_a1])
            z_ridge = z_ini + (z_fim_ant - z_ini) * (self.time[i_a0:i_a1 + 1] - t_a0) / max(t_a1 - t_a0, dt_s)
            rate[i_a0:i_a1 + 1] += (0.5 * band_rate) * np.exp(
                -0.5 * ((self.depth[None, :] - z_ridge[:, None]) / sigma_ridge) ** 2
            )
            ant_time_mean = 0.5 * (t_a0 + t_a1)
            ant_depth_mean = 0.5 * (z_ini + z_fim_ant)

        # ── Estágio A2: heart shape convergindo para (hit_time_s, perf_depth) ──
        if include_heart:
            half_sep = min(0.5 * float(lobe_separation_m), 0.25 * (z_bot - z_top))
            if half_sep < 2.0 * sigma_ridge:
                half_sep = 2.0 * sigma_ridge
            vel_min = max(0.55, 2.0 * sigma_ridge / dt_s)
            if heart_duration_s is not None:
                dur_heart = float(heart_duration_s)
            else:
                dur_heart = max(10.0 * dt_s, min(0.22 * t_fim, 150.0, half_sep / vel_min))
            i_h0 = max(2, i_hit - int(round(dur_heart / dt_s)))
            if i_h0 >= i_hit - 3:
                i_h0 = max(2, i_hit - 4)
            vel = half_sep / max((i_hit - i_h0) * dt_s, dt_s)
            idx_h = np.arange(i_h0 - 1, i_hit - 1)
            dt_hit = hit_time_s - self.time[idx_h]
            z_sup = perf_depth - vel * dt_hit
            z_inf = perf_depth + vel * dt_hit
            rampa_in = np.clip((idx_h - (i_h0 - 1)) / 2.0, 0.0, 1.0)
            rate[idx_h] += (0.8 * band_rate * rampa_in[:, None]) * (
                np.exp(-0.5 * ((self.depth[None, :] - z_sup[:, None]) / sigma_ridge) ** 2)
                + np.exp(-0.5 * ((self.depth[None, :] - z_inf[:, None]) / sigma_ridge) ** 2)
            )

        # ── Estágio B: pulso de hit compacto + banda persistente + break line ──
        i_b0 = min(i_shut - 4, i_hit + 4)
        t_w0 = float(self.time[i_b0])
        u_bump = (np.arange(n_t, dtype=np.float64) - (i_b0 + 1.0)) / 1.5
        bump = np.where(
            np.abs(u_bump) <= 1.0,
            0.5 * (1.0 + np.cos(np.pi * np.clip(u_bump, -1.0, 1.0))),
            0.0,
        )
        rate += (2.0 * band_rate) * bump[:, None] * np.exp(
            -0.5 * ((self.depth[None, :] - perf_depth) / (0.35 * gauge)) ** 2
        )

        if include_band:
            pos_banda = (np.arange(n_t) >= i_b0) & (np.arange(n_t) < i_shut)
            rate[np.ix_(pos_banda, band_mask)] += band_rate
            if include_break_line and n_band >= 3:
                n_brk = max(1, min(n_band - 2, n_band // 3))
                pos_meio = n_band // 2
                p_a = max(1, pos_meio - n_brk // 2)
                p_b = min(n_band - 1, p_a + n_brk)
                p_a = max(1, p_b - n_brk)
                canais_break = canais_banda[p_a:p_b]
                rate[np.ix_(pos_banda, canais_break)] -= 2.0 * band_rate

        # ── Estágio C: blue wings compressivos (bipolares unilaterais, integral nula) ──
        if include_blue_wings:
            margem_z = max(dx_m, 0.40 * min(perf_depth - z_top, z_bot - perf_depth))
            if wings_max_offset_m is not None:
                max_off = min(float(wings_max_offset_m), margem_z)
            else:
                max_off = min(50.0, margem_z)
            max_off = max(max_off, 4.0 * dx_m)
            # Mantém |dz/dt| >= 0,60 m/s para coerência das trilhas no rastreador C++.
            dur_w = min(dur_inj, max_off / 0.60)
            vel_w = max_off / dur_w
            s_rec = max(4.0 * dt_s, 0.4 * gauge / vel_w)
            s_ret = (self.time[:, None] - t_w0) - np.abs(self.depth[None, :] - perf_depth) / vel_w
            fase = np.clip(s_ret / s_rec, 0.0, 1.0)
            bipolar = np.where(
                (s_ret >= 0.0) & (s_ret <= s_rec),
                -np.sin(2.0 * np.pi * fase),
                0.0,
            )
            rate += (0.75 * band_rate) * bipolar

        # ── Estágio D: reversão global do strain rate pós-shut-in ──
        if include_shutin_reversal and include_band:
            rate[i_shut:, :][:, band_mask] -= 0.5 * band_rate

        strain = np.cumsum(rate, axis=0) * dt_s
        if ruido_ustrain > 0.0:
            strain = strain + self._rng.normal(0.0, ruido_ustrain, strain.shape)
        strain_rate = compute_strain_rate(strain, dt_s=dt_s, smoothing=0)

        # DTS: baseline geotérmico válido + resfriamento de injeção na banda (25 °C).
        dts_data, das_data = self._init_arrays()
        t_inj_inicio = float(self.time[0])
        sigma_dts = max(4.0 * gauge, 4.0 * dx_m)
        perfil_z = np.exp(-0.5 * ((self.depth - perf_depth) / sigma_dts) ** 2)
        # Período lento (>= 8 traces) para não aliasar na grade self.time do DAS.
        periodo_das = max(8.0 * dt_s, 0.20 * dur_inj)
        for i, t in enumerate(self.time):
            perfil_t = self._get_baseline()
            if i_hit <= i < i_shut:
                progresso = (t - hit_time_s) / dur_inj
                perfil_t = perfil_t - 25.0 * progresso * perfil_z
            elif i >= i_shut:
                relax = np.exp(-(t - shutin_time_s) / max(dur_inj, dt_s))
                perfil_t = perfil_t - 25.0 * relax * perfil_z
            dts_data[i, :] = perfil_t

            if i_hit <= i <= i_shut:
                env = np.exp(-0.5 * ((t - hit_time_s) / max(2.0 * dt_s, 0.25 * dur_inj)) ** 2)
                das_data[i, :] = 2e-3 * env * np.cos(2.0 * np.pi * (t - hit_time_s) / periodo_das) * perfil_z

        esperados: List[str] = []
        if include_heart:
            esperados.append('heart_shape')
        if include_band:
            esperados.append('convergence_band')
        if include_blue_wings:
            esperados.append('blue_wings')
        if include_break_line and include_band and n_band >= 3:
            esperados.append('break_line')
        if include_shutin_reversal and include_band:
            esperados.append('post_shutin_reversal')
        if include_antenna:
            esperados.append('antenna')

        flags = {
            'include_heart': bool(include_heart),
            'include_antenna': bool(include_antenna),
            'include_break_line': bool(include_break_line),
            'include_shutin_reversal': bool(include_shutin_reversal),
            'include_blue_wings': bool(include_blue_wings),
            'include_band': bool(include_band),
        }
        shutin_efetivo = float(shutin_time_s) if include_shutin_reversal else None

        sig = self._finalize(dts_data, das_data, EventSignatureType.FRAC_INTERFERENCE, {
            'perf_depth_m': perf_depth,
            'hit_depth_m': perf_depth,
            'hit_time_s': hit_time_s,
            'shutin_time_s': shutin_efetivo,
            'gauge_length_m': gauge,
            'dt_s': dt_s,
            'dx_m': dx_m,
            'sampling_rate_hz': 1.0 / dt_s,
            'strain_amplitude_ustrain': amp,
            'strain_noise_ustrain': float(ruido_ustrain),
            'expected_band_width_m': expected_band_width_m,
            **flags,
        })
        sig['strain'] = strain
        sig['strain_rate'] = strain_rate
        sig['metadata'] = {
            'dt_s': dt_s,
            'dx_m': dx_m,
            'gauge_length_m': gauge,
            'shutin_time_s': shutin_efetivo,
        }
        sig['ground_truth'] = {
            'expected_patterns': esperados,
            'hit_time_s': hit_time_s,
            'hit_depth_m': perf_depth,
            'hit_channel': int(c_perf),
            'hit_depth_rel_m': float(c_perf * dx_m),
            'shutin_time_s': shutin_efetivo,
            'injection_start_s': t_inj_inicio,
            'band_top_md': band_top_md,
            'band_bottom_md': band_bottom_md,
            'band_width_m': expected_band_width_m,
            'gauge_length_m': gauge,
            'antenna_time_s': ant_time_mean,
            'antenna_depth_m': ant_depth_mean,
            'flags': flags,
        }
        return sig
