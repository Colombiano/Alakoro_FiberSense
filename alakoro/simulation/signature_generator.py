"""
Alakoro FiberSense — Simulador de Assinaturas Canônicas (M15) v4.2
Canonical Signature Simulator v4.2

Autor/Author: Luiz Paulo Colombiano
Data/Date: 2026-07-18
Licença/License: MIT

18 assinaturas: 6 originais + 5 fraturamento/canhoneio/GLV + 4 cimentação/fluxo
cruzado + 1 interferência morfológica de fraturamento em strain (CL-09:
`FRAC_INTERFERENCE`, com `strain`, `strain_rate`, `metadata` e `ground_truth`)
+ 1 avanço de água (Fase 9/CL-12: `WATER_BREAKTHROUGH`) + 1 fratura
hidráulica KGD acoplada à geomecânica (Fase 8: `HYDRAULIC_FRACTURE_KGD`).
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from alakoro.processing.fracture_signature_detection import compute_strain_rate


class SurveyPhaseType(Enum):
    """Fases operacionais de um levantamento ou intervenção de poço DFOS.

    Cada membro é definido pela tupla `(pt, en)`, contendo os rótulos legíveis
    da fase operacional em português e em inglês para relatórios e interface
    gráfica.

    Membros (12 fases):

    - `BASELINE`: Baseline — condição inicial de referência do poço.
    - `ANNULUS_BLEED`: Bleed de Ânulo — sangria de pressão do ânulo.
    - `SHUT_IN`: Shut-In — fechamento do poço.
    - `PRODUCTION`: Produção — fluxo de fluidos da formação para a superfície.
    - `PRESSURIZATION`: Pressurização — elevação controlada de pressão.
    - `WARM_BACK`: Warm-Back — recuperação térmica após injeção/circulação.
    - `STEP_RATE_TEST`: Step Rate Test — teste de degraus de vazão/pressão.
    - `INJECTION`: Injeção — injeção de fluido (água, gás ou cimento).
    - `PERFORATION`: Canhoneio — abertura de comunicação com a formação.
    - `FRAC_STIMULATION`: Estimulação por Fraturamento — fraturamento hidráulico.
    - `CEMENTING`: Cimentação — colocação da bainha de cimento.
    - `RE_CEMENTING`: Recimentação — squeeze ou reparo de cimentação existente.

    Attributes
    ----------
    pt : str
        Rótulo da fase em português.
    en : str
        Rótulo da fase em inglês.
    """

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
    """Tipos de assinaturas canônicas de eventos simulados em poços DFOS.

    Cada membro é definido pela tupla `(code, pt, en)`, contendo o identificador
    estável em `snake_case` (usado em metadados, serialização e validação), o
    rótulo em português e o rótulo em inglês. Abrange as **15 assinaturas
    canônicas originais (M15)** mais a assinatura estendida `FRAC_INTERFERENCE`
    (CL-09), `WATER_BREAKTHROUGH` (Fase 9/CL-12) e `HYDRAULIC_FRACTURE_KGD`
    (Fase 8, geomecânica KGD), totalizando **18 assinaturas**.

    Membros (15 canônicas M15 + 1 estendida CL-09 + 1 Fase 9 + 1 Fase 8):

    - `JOULE_THOMSON` (`"dipolo_thermal_jt"`): Dipolo Térmico Joule-Thomson.
    - `SLOPE_VELOCITY` (`"slope_velocity_tracking"`): Rastreamento de Inclinação (Velocidade).
    - `WARM_BACK` (`"warm_back_recovery"`): Recuperação Térmica (Warm-Back).
    - `VALVE_CHATTER` (`"valve_chatter_multipointing"`): Chatter/Multipointing de Válvula.
    - `SLUGGING_CYCLE` (`"slugging_cyclic"`): Ciclo de Slugging.
    - `LEAK_PATH` (`"leak_path_tubing_annulus"`): Caminho de Vazamento Tubing↔Ânulo.
    - `GLV_BELLOW_RUPTURE` (`"glv_bellow_rupture"`): Fole Furado de Válvula de Gás Lift (GLV).
    - `PERFORATION_EFFECTIVENESS` (`"perforation_effectiveness"`): Efetividade de Canhoneio.
    - `FRAC_SCREENOUT` (`"frac_screenout"`): Embuchamento de Fratura (Screen-out).
    - `FRAC_PROPPANT_DISTRIBUTION` (`"frac_proppant_distribution"`): Distribuição de Propante.
    - `FRAC_HEIGHT_GROWTH` (`"frac_height_growth"`): Crescimento de Altura de Fratura.
    - `CEMENT_BOND_EVALUATION` (`"cement_bond_evaluation"`): Avaliação de Cimentação (CBL/VDL).
    - `RE_CEMENTING_ASSESSMENT` (`"re_cementing_assessment"`): Avaliação de Recimentação.
    - `CROSSFLOW_ZONAL` (`"crossflow_zonal"`): Fluxo Cruzado Zonal.
    - `CEMENT_CHANNELING` (`"cement_channeling"`): Canalização de Cimento.
    - `FRAC_INTERFERENCE` (`"frac_interference"`): Interferência de Fraturamento
      (Morfologia em Strain, CL-09 — adiciona `strain`, `strain_rate`, `metadata`
      e `ground_truth` ao dicionário de saída).
    - `WATER_BREAKTHROUGH` (`"water_breakthrough"`): Avanço de Água
      (Water Breakthrough, Fase 9/CL-12 — cluster térmico em dipolo, água
      mais fria avançando sobre a zona de produção).
    - `HYDRAULIC_FRACTURE_KGD` (`"hydraulic_fracture_kgd"`): Fratura
      Hidráulica KGD (Fase 8 — banda DAS/strain cuja posição/espalhamento
      segue o half-length L(t) do propagador geomecânico; inclui a
      trajetória `frac_half_length_m` [m] e a pressão `frac_net_pressure_pa`
      [Pa] em `parameters`).

    Attributes
    ----------
    code : str
        Código identificador estável da assinatura em `snake_case`.
    pt : str
        Rótulo da assinatura em português.
    en : str
        Rótulo da assinatura em inglês.
    """

    JOULE_THOMSON = ("dipolo_thermal_jt", "Dipolo Térmico Joule-Thomson", "Joule-Thomson Thermal Dipole")
    SLOPE_VELOCITY = ("slope_velocity_tracking", "Rastreamento de Inclinação (Velocidade)", "Slope Tracking (Velocity)")
    WARM_BACK = ("warm_back_recovery", "Recuperação Térmica (Warm-Back)", "Thermal Recovery (Warm-Back)")
    VALVE_CHATTER = ("valve_chatter_multipointing", "Chatter/Multipointing de Válvula", "Valve Chatter/Multipointing")
    SLUGGING_CYCLE = ("slugging_cyclic", "Ciclo de Slugging", "Slugging Cycle")
    LEAK_PATH = ("leak_path_tubing_annulus", "Caminho de Vazamento Tubing↔Ânulo", "Leak Path Tubing↔Annulus")
    GLV_BELLOW_RUPTURE = (
        "glv_bellow_rupture",
        "Fole Furado de Válvula de Gás Lift (GLV)",
        "Gas Lift Valve Bellow Rupture",
    )
    PERFORATION_EFFECTIVENESS = ("perforation_effectiveness", "Efetividade de Canhoneio", "Perforation Effectiveness")
    FRAC_SCREENOUT = ("frac_screenout", "Embuchamento de Fratura (Screen-out)", "Fracture Screen-out")
    FRAC_PROPPANT_DISTRIBUTION = ("frac_proppant_distribution", "Distribuição de Propante", "Proppant Distribution")
    FRAC_HEIGHT_GROWTH = ("frac_height_growth", "Crescimento de Altura de Fratura", "Fracture Height Growth")
    CEMENT_BOND_EVALUATION = (
        "cement_bond_evaluation",
        "Avaliação de Cimentação (CBL/VDL)",
        "Cement Bond Evaluation (CBL/VDL)",
    )
    RE_CEMENTING_ASSESSMENT = ("re_cementing_assessment", "Avaliação de Recimentação", "Re-Cementing Assessment")
    CROSSFLOW_ZONAL = ("crossflow_zonal", "Fluxo Cruzado Zonal", "Zonal Crossflow")
    CEMENT_CHANNELING = ("cement_channeling", "Canalização de Cimento", "Cement Channeling")
    FRAC_INTERFERENCE = (
        "frac_interference",
        "Interferência de Fraturamento (Morfologia em Strain)",
        "Fracture Interference (Strain Morphology)",
    )
    WATER_BREAKTHROUGH = ("water_breakthrough", "Avanço de Água (Water Breakthrough)", "Water Breakthrough")
    HYDRAULIC_FRACTURE_KGD = (
        "hydraulic_fracture_kgd",
        "Fratura Hidráulica KGD (Geomecânica)",
        "Hydraulic Fracture KGD (Geomechanics)",
    )

    def __init__(self, code, pt, en):
        self.code = code
        self.pt = pt
        self.en = en


@dataclass
class WellGeometry:
    """Geometria espacial do trecho de poço monitorado por fibra óptica.

    Define a grade unidimensional de profundidades MD (*measured depth*) ao longo
    da qual os canais DFOS são sintetizados. Para `n_channels > 1`, os canais são
    distribuídos uniformemente entre `depth_top` e `depth_bottom` (inclusive),
    de modo que o espaçamento real `dx_m` é ditado pelo intervalo e pelo número
    de canais, e não por `channel_spacing`.

    Attributes
    ----------
    depth_top : float
        Profundidade MD do topo do trecho monitorado (m, `>= 0`; padrão `0.0`).
    depth_bottom : float
        Profundidade MD do fundo do trecho monitorado (m, `> depth_top`;
        padrão `3000.0`).
    n_channels : int
        Número de canais espaciais da fibra (inteiro `>= 1`; padrão `3000`).
    channel_spacing : float
        Espaçamento nominal entre canais (m, `> 0`; padrão `1.0`). Usado apenas
        como valor de fallback em `dx_m` quando `n_channels == 1`.
    depth_array : np.ndarray
        Vetor `float64` de shape `(n_channels,)` com as profundidades MD dos
        canais (m), calculado por `np.linspace(depth_top, depth_bottom, n_channels)`.
    dx_m : float
        Espaçamento espacial real entre canais consecutivos (m):
        `(depth_bottom - depth_top) / (n_channels - 1)` para `n_channels > 1`,
        ou `float(channel_spacing)` para `n_channels == 1`.

    Notes
    -----
    O dataclass não valida os atributos em `__post_init__`: intervalos invertidos
    (`depth_bottom <= depth_top`) ou `n_channels < 1` propagam-se para a grade e
    podem levantar `ValueError` em `_apply_spatial_gauge` quando o filtro de
    gauge está ativo (`dx_m <= 0`).
    """

    depth_top: float = 0.0
    depth_bottom: float = 3000.0
    n_channels: int = 3000
    channel_spacing: float = 1.0

    @property
    def depth_array(self) -> np.ndarray:
        """Vetor 1D `float64` `(n_channels,)` com as profundidades MD dos canais (m).

        Returns
        -------
        np.ndarray
            Profundidades MD em metros (m), de shape `(n_channels,)`, geradas por
            `np.linspace(depth_top, depth_bottom, n_channels)`.
        """
        return np.linspace(self.depth_top, self.depth_bottom, self.n_channels)

    @property
    def dx_m(self) -> float:
        """Espaçamento espacial real entre canais consecutivos (m).

        Para `n_channels > 1`, corresponde a `(depth_bottom - depth_top) / (n_channels - 1)`,
        coerente com `depth_array`; para `n_channels == 1`, retorna `float(channel_spacing)`.

        Returns
        -------
        float
            Espaçamento espacial real entre canais em metros (m).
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

    Attributes
    ----------
    spatial_resolution_m : float
        Resolução espacial nominal do interrogador (m, `> 0`; padrão `1.0`).
        Atua como **metadado**: não altera a grade espacial, que é definida por
        `WellGeometry` (`dx_m`).
    gauge_length_m : float
        Comprimento de gauge (*gauge length*, L_G) do interrogador DAS (m, `> 0`;
        padrão `5.0`, valor típico entre 1 e 15 m em interrogadores comerciais).
        Define a largura do filtro espacial quando `apply_gauge_filter=True` e a
        largura da banda de convergência em `generate_frac_interference`.
    sampling_rate_hz : float
        Taxa de amostragem temporal nominal do interrogador (Hz, `> 0`; padrão
        `1000.0`). **Importante:** é apenas metadado do interrogador; a grade
        temporal efetiva do gerador é construída a partir de `trace_interval_s`,
        cuja taxa de amostragem efetiva é `1 / trace_interval_s` (0,5 Hz no padrão).
    trace_interval_s : float
        Intervalo entre traços temporais consecutivos (s, `> 0`; padrão `2.0` s,
        correspondendo a taxa efetiva de `0.5` Hz). Define
        `np.arange(0, duration_s, trace_interval_s)` em `SignatureGenerator.time`.
    duration_s : float
        Duração total da aquisição sintética (s, `> 0`; padrão `3600.0` s = 1 h).
    apply_gauge_filter : bool
        Ativa o filtro espacial de gauge no DAS (padrão `False`, preservando
        integralmente os valores legados).
    gauge_filter_kind : str
        Tipo de filtro espacial de gauge: `"boxcar"` (padrão), média móvel física
        de largura L_G (`scipy.ndimage.uniform_filter1d`, borda reflexiva), ou
        `"gaussian"`, filtro gaussiano com `sigma = gauge_sigma_ratio * gauge_length_m`
        (`scipy.ndimage.gaussian_filter1d`, borda reflexiva). Qualquer outro valor
        levanta `ValueError` quando o filtro está ativo e há sinal DAS não nulo.
    gauge_sigma_ratio : float
        Razão adimensional `sigma / L_G` do filtro gaussiano (`> 0`; padrão `0.5`,
        isto é, `sigma ≈ L_G / 2`). Ignorada quando `gauge_filter_kind == "boxcar"`.
    n_time_samples : int
        Número nominal de amostras temporais `int(duration_s / trace_interval_s)`,
        truncando a parte fracionária (padrão `1800` para 3600 s / 2 s).

    Notes
    -----
    A frequência de Nyquist da grade efetiva é `f_N = 1 / (2 * trace_interval_s)`
    (0,25 Hz para `trace_interval_s = 2.0` s). Oscilações DAS sintéticas com
    frequência superior a `f_N` sofrem aliasing na grade temporal do gerador,
    independentemente de `sampling_rate_hz`. Além disso, `SignatureGenerator`
    calcula `n_t = len(self.time)` via `np.arange`, que pode diferir de
    `n_time_samples` por erro de ponto flutuante (ex.: `0.3 / 0.1`). Não há
    validação em `__post_init__`: `trace_interval_s <= 0` causa `ZeroDivisionError`
    em `n_time_samples` e `duration_s <= 0` produz grade temporal vazia.

    References
    ----------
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
        """Número nominal de amostras temporais `int(duration_s / trace_interval_s)` (inteiro >= 0).

        Returns
        -------
        int
            Número de amostras temporais nominais (amostras), truncado para
            inteiro a partir de `duration_s / trace_interval_s`.
        """
        return int(self.duration_s / self.trace_interval_s)


class SignatureGenerator:
    """Gerador de assinaturas de poço de petróleo e gás (18 tipadas + séries P × Q da FIP).

    Sintetiza respostas DTS (temperatura distribuída) e DAS (deformação acústica
    distribuída / LF-DAS) sobre uma grade temporal `(n_times,)` e espacial
    `(n_channels,)`, partindo de um perfil geotérmico linear
    `T_base(z) = T_SURFACE + T_GRADIENT * z`. Inclui as 15 assinaturas canônicas
    originais (M15), `generate_frac_interference` (CL-09), que adiciona campos
    morfológicos de strain geomecânico, `generate_hydraulic_fracture_kgd`
    (Fase 8 — banda de fratura seguindo o half-length KGD L(t)) e os geradores
    de Fase 9/CL-12:
    `generate_water_breakthrough` (avanço de água) e `generate_fip_pressurization`
    (séries pressão × vazão para a regra FIP — sem campo DTS).

    Attributes
    ----------
    well : WellGeometry
        Geometria do poço (fornece `n_channels` e `depth_array`).
    acq : AcquisitionConfig
        Configuração de aquisição (`duration_s`, `trace_interval_s`, parâmetros
        de gauge e metadados do interrogador).
    depth : np.ndarray
        Vetor 1D `float64` de shape `(n_channels,)` com as profundidades MD (m).
    time : np.ndarray
        Vetor 1D `float64` de shape `(n_times,)` com os instantes de aquisição
        (s), dado por `np.arange(0, acq.duration_s, acq.trace_interval_s)`.
    n_t : int
        Número de amostras temporais (`len(time)`).
    n_z : int
        Número de canais espaciais (`well.n_channels`).

    Notes
    -----
    Convenções de saída dos métodos `generate_*`:

    - `dts` : `np.ndarray` 2D `float64` de shape `(n_times, n_channels)` em °C,
      sempre com ruído gaussiano aditivo de SNR `SNR_DTS` (25 dB).
    - `das` : `np.ndarray` 2D `float64` de shape `(n_times, n_channels)` em
      amplitude sintética / rad equivalente. **Limitação conhecida:** a escala
      de amplitude **não é calibrada entre geradores** — os fatores de escala
      variam de `1e-4` a `10.0` conforme o método e não representam uma unidade
      física única (µε, µε/s ou rad) comparável entre eventos distintos. Quando
      `apply_gauge_filter=True` e há sinal DAS não nulo, o array passa pelo filtro
      espacial de L_G antes da adição de ruído (`SNR_DAS` = 20 dB). Se o DAS for
      identicamente nulo (ex.: assinaturas puramente térmicas), nenhum ruído é
      adicionado ao DAS.
    - `signature_type` : `EventSignatureType` correspondente ao evento simulado.
    - `parameters` : `dict` com os argumentos de entrada e grandezas derivadas;
      quando o filtro de gauge é aplicado, inclui `gauge_length_m`,
      `gauge_filter_applied=True` e `gauge_filter_kind`.
    - `strain` (µε), `strain_rate` (µε/s), `metadata` e `ground_truth`: presentes
      apenas em `generate_frac_interference` (CL-09), com shape
      `(n_times, n_channels)` para os arrays 2D.

    Justificativa das constantes físicas e de ruído:

    - `T_GRADIENT = 0.03` °C/m (30 °C/km): gradiente geotérmico típico de bacias
      sedimentares (faixa usual de 15 a 40 °C/km).
    - `T_SURFACE = 20.0` °C: temperatura de superfície de referência (média
      anual típica de clima tropical/subtropical em regiões de exploração).
    - `SNR_DTS = 25.0` dB e `SNR_DAS = 20.0` dB: razões sinal-ruído nominais de
      interrogadores DFOS comerciais em fibra bem acoplada (instalação típica
      em revestimento cimentado ou formação consolidada). O SNR do DAS é menor
      que o do DTS devido ao acoplamento mecânico fibra–cimento–formação e ao
      ruído de fase coerente do φ-OTDR. O ruído é branco gaussiano com potência
      `P_ruido = P_sinal / 10^(SNR_dB / 10)`.
    """

    # Parâmetros físicos padrão / Default physical parameters
    T_GRADIENT: float = 0.03  # °C/m: gradiente geotérmico típico de bacias sedimentares (~30 °C/km; usual 15–40 °C/km)
    T_SURFACE: float = 20.0  # °C: temperatura de superfície de referência; T_base(z) = T_SURFACE + T_GRADIENT * z
    SNR_DTS: float = 25.0  # dB: SNR nominal de interrogador DTS comercial em fibra bem acoplada
    SNR_DAS: float = 20.0  # dB: SNR nominal de interrogador DAS (φ-OTDR) comercial em fibra bem acoplada

    def __init__(self, well: WellGeometry, acq: AcquisitionConfig, seed: Optional[int] = 42):
        """Inicializa o gerador com a geometria do poço, a aquisição e a semente aleatória.

        Parameters
        ----------
        well : WellGeometry
            Geometria do poço; define `depth_array` (m), `n_channels` e `dx_m`.
        acq : AcquisitionConfig
            Configuração de aquisição; `duration_s` (s) e `trace_interval_s` (s)
            definem a grade temporal efetiva (`self.time`), e `apply_gauge_filter`
            controla a aplicação do filtro espacial de L_G.
        seed : int, opcional
            Semente para o gerador de números pseudoaleatórios local
            `np.random.default_rng(seed)` (padrão `42`). Torna a geração
            determinística e isolada do estado global do NumPy; `None` sorteia
            uma semente aleatória do sistema operacional.
        """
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
        """Adiciona ruído branco gaussiano de média zero com SNR especificada em dB.

        A potência do sinal é `P = mean(data**2)`. A potência do ruído é
        `P_ruido = P / 10**(snr_db / 10)` e o desvio padrão é `sqrt(P_ruido)`,
        sorteado de `self._rng.normal` com o mesmo shape de `data`.

        Parameters
        ----------
        data : np.ndarray
            Array de entrada (1D, 2D ou N-D), tipicamente `float64`.
        snr_db : float
            Razão sinal-ruído em decibéis (dB; padrão `25`). Valores maiores
            reduzem a variância do ruído.

        Returns
        -------
        np.ndarray
            Cópia de `data` acrescida do ruído gaussiano, com o mesmo shape e
            dtype promovido a `float64`.

        Notes
        -----
        Quando `P <= 0` (sinal identicamente nulo), aplica-se o piso de potência
        `P = 1e-10` para evitar potência de ruído nula/inválida, gerando um piso
        de ruído de fundo com variância `1e-10 / 10**(snr_db / 10)`. Em
        `_finalize`, o DAS só recebe ruído quando já contém ao menos um elemento
        não nulo, de modo que assinaturas sem resposta DAS permanecem zeradas.
        """
        signal_power = np.mean(data**2) if np.mean(data**2) > 0 else 1e-10
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = self._rng.normal(0, np.sqrt(noise_power), data.shape)
        return data + noise

    def _init_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Inicializa arrays DTS e DAS zerados / Initialize zeroed DTS and DAS arrays.

        Returns
        -------
        tuple of np.ndarray
            Par `(dts, das)` de arrays `float64` zerados com shape `(n_t, n_z)`.
        """
        return np.zeros((self.n_t, self.n_z)), np.zeros((self.n_t, self.n_z))

    def _get_baseline(self) -> np.ndarray:
        """Retorna perfil de temperatura base geotérmica / Returns geothermal baseline temperature profile.

        Returns
        -------
        np.ndarray
            Cópia 1D `float64` de shape `(n_z,)` em °C (`T_SURFACE + T_GRADIENT * depth`).
        """
        return self._baseline_temp.copy()

    def _apply_spatial_gauge(self, das: np.ndarray) -> np.ndarray:
        """Aplica o filtro espacial passa-baixa do comprimento de gauge (L_G) ao DAS.

        Modela a média espacial realizada pelo interrogador ao longo de L_G
        (Dean et al., 2017; Shragge et al., 2022), atenuando eventos com extensão
        espacial menor que L_G e limitando a resolução espacial efetiva a ≈ L_G.
        Atua somente no eixo de canais (`axis=1`); nunca altera DTS, `strain` ou
        `strain_rate` e não consome o estado do gerador aleatório.

        Parameters
        ----------
        das : np.ndarray
            Array DAS 2D `(n_t, n_z)` antes da adição de ruído.

        Returns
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
                f"Espaçamento espacial dx_m deve ser finito e > 0 para aplicar o filtro de gauge; " f"recebido {dx_m!r}"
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
        raise ValueError(f"acq.gauge_filter_kind inválido: {kind!r}; use 'boxcar' ou 'gaussian'")

    def _finalize(self, dts: np.ndarray, das: np.ndarray, sig_type: EventSignatureType, parameters: Dict) -> Dict:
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

        Parameters
        ----------
        dts : np.ndarray
            Array DTS 2D `float64` `(n_t, n_z)` em °C antes do ruído.
        das : np.ndarray
            Array DAS 2D `float64` `(n_t, n_z)` em unidade sintética antes do
            filtro de gauge e do ruído.
        sig_type : EventSignatureType
            Tipo de assinatura canônica a registrar no dicionário de saída.
        parameters : dict
            Metadados e parâmetros do evento a incluir na saída.

        Returns
        -------
        dict
            Dicionário com chaves `'dts'`, `'das'`, `'signature_type'` e
            `'parameters'`, com shapes `(n_t, n_z)` em `dts` e `das`.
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
        return {"dts": dts, "das": das, "signature_type": sig_type, "parameters": parameters}

    # ─────────────────────────────────────────────────────────
    # 15 ASSINATURAS CANÔNICAS + ESTENDIDAS (CL-09, Fase 9/CL-12)
    # 15 CANONICAL + EXTENDED (CL-09, Fase 9/CL-12) SIGNATURES
    # ─────────────────────────────────────────────────────────

    # --- 1. Joule-Thomson ---
    def generate_joule_thomson(
        self,
        interface_depth=1500.0,
        delta_t_cold=-50.0,
        delta_t_hot=30.0,
        transition_width=15.0,
        pressure_event_times=None,
        das_lf_amplitude=2e-1,
    ):
        """Gera o dipolo térmico de Joule-Thomson associado a eventos de pressão.

        Simula o resfriamento por expansão de gás acima de uma interface de
        fluido (ex.: contato gás/óleo ou influxo gasoso) e o aquecimento no lado
        profundo durante transientes de pressão (drawdown/buildup), com transição
        hiperbólica suave na interface e resposta LF-DAS de baixa frequência.

        Parameters
        ----------
        interface_depth : float
            Profundidade MD da interface de fluido (m; padrão `1500.0`).
            Fisicamente, deve situar-se dentro de `[depth_top, depth_bottom]`.
        delta_t_cold : float
            Variação de temperatura no lado raso (acima da interface) devido à
            expansão Joule-Thomson (°C; padrão `-50.0`; tipicamente `< 0`).
        delta_t_hot : float
            Variação de temperatura no lado profundo (abaixo da interface) (°C;
            padrão `30.0`; tipicamente `>= 0`).
        transition_width : float
            Escala espacial da transição térmica na interface (m, `> 0`; padrão
            `15.0`). O argumento de `tanh` é `(z - interface_depth) / (w / 2)`,
            de modo que a largura 10%–90% da transição é `≈ 2,2 * transition_width`.
        pressure_event_times : list of float, opcional
            Instantes centrais dos eventos de pressão (s; padrão
            `[300, 900, 1500, 2100, 2700]`). Cada evento tem envelope gaussiano
            `exp(-((t - t_ev) / 150)**2)` e atua na janela `|t - t_ev| < 400` s.
            Se `None`, utiliza a lista padrão.
        das_lf_amplitude : float
            Amplitude do sinal DAS de baixa frequência (unidade sintética / rad
            equivalente, `>= 0`; padrão `2e-1` = 0,2). Escala linearmente tanto
            a componente oscilatória quanto a componente contínua (DC) do DAS.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.JOULE_THOMSON`) e
            `'parameters'` (`dict` com `interface_depth_m`, `delta_t_cold_c`,
            `delta_t_hot_c`, `pressure_events_s` e `das_lf_amplitude`, mais as
            chaves de gauge quando `apply_gauge_filter=True`).

        Notes
        -----
        - O DTS acumula as perturbações de todos os eventos simultaneamente ativos
          no mesmo instante `t`, sem saturação térmica. No DAS, a atribuição é
          sobrescrita (`das_data[i, :] = ...`) a cada evento ativo: se dois
          eventos se sobrepuserem no tempo, apenas o último da lista contribui
          para o DAS daquele traço.
        - A oscilação DAS usa frequência fixa de `0.1` Hz e envelope espacial fixo
          com `sigma_z = 50` m; a componente DC usa fatores fixos `+0.8` (lado
          frio) e `-0.5` (lado quente). Com `trace_interval_s = 2.0` s, `0.1` Hz
          é amostrada com 5 pontos por ciclo (abaixo de Nyquist, `0.25` Hz).
        - `transition_width <= 0` degenera a transição em degrau ou gera `NaN`
          exatamente em `z == interface_depth` (`0 / 0`). A lista passada em
          `pressure_event_times` é armazenada por referência em `parameters`.
        """
        if pressure_event_times is None:
            pressure_event_times = [300, 900, 1500, 2100, 2700]
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            for pe_t in pressure_event_times:
                if abs(t - pe_t) < 400:
                    strength = np.exp(-(((t - pe_t) / 150) ** 2))
                    transition = 0.5 * (1 + np.tanh((self.depth - interface_depth) / (transition_width / 2)))
                    temp_profile += strength * (delta_t_cold * (1 - transition) + delta_t_hot * transition)
                    lf_signal = (
                        das_lf_amplitude
                        * strength
                        * np.sin(2 * np.pi * 0.1 * t)
                        * np.exp(-0.5 * ((self.depth - interface_depth) / 50) ** 2)
                    )
                    dc_component = das_lf_amplitude * 0.5 * strength * ((1 - transition) * 0.8 + transition * (-0.5))
                    das_data[i, :] = lf_signal + dc_component
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.JOULE_THOMSON,
            {
                "interface_depth_m": interface_depth,
                "delta_t_cold_c": delta_t_cold,
                "delta_t_hot_c": delta_t_hot,
                "pressure_events_s": pressure_event_times,
                "das_lf_amplitude": das_lf_amplitude,
            },
        )

    # --- 2. Slope Velocity ---
    def generate_slope_velocity(
        self, flow_start_depth=1000.0, flow_velocity_ms=0.3, flow_duration_s=600.0, start_time_s=300.0
    ):
        """Gera o rastreamento de frente térmica em deslocamento (Slope Velocity).

        Simula um pistão/slug de fluido frio deslocando-se verticalmente a
        velocidade constante ao longo do poço; a inclinação da anomalia térmica
        no diagrama profundidade × tempo (`dz/dt`) permite estimar a velocidade
        de fluxo no poço.

        Parameters
        ----------
        flow_start_depth : float
            Profundidade MD inicial da frente de fluxo em `start_time_s` (m;
            padrão `1000.0`). Fisicamente dentro de `[depth_top, depth_bottom]`.
        flow_velocity_ms : float
            Velocidade vertical da frente de fluxo (m/s; padrão `0.3` m/s).
            Valores positivos indicam deslocamento descendente (para maiores
            profundidades); valores negativos indicam deslocamento ascendente.
        flow_duration_s : float
            Duração da janela de fluxo ativo (s, `>= 0`; padrão `600.0` s).
        start_time_s : float
            Instante inicial do evento de fluxo (s, `>= 0`; padrão `300.0` s).

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.SLOPE_VELOCITY`) e
            `'parameters'` (`dict` com `flow_start_depth_m`, `flow_velocity_ms`,
            `flow_duration_s` e `start_time_s`, mais as chaves de gauge quando
            aplicável).

        Notes
        -----
        - O resfriamento térmico tem amplitude fixa de `-50.0` °C e largura
          espacial fixa `sigma_z = 50` m, sem parâmetros de configuração. A frente
          não sofre reflexão nem truncamento ao ultrapassar `depth_bottom`: o
          envelope gaussiano simplesmente se desloca para fora da grade.
        - **Limitação de aliasing no DAS:** o DAS usa amplitude fixa `5e-4`,
          envelope `sigma_z = 30` m e oscilação fixa de `2` Hz. Com o padrão
          `trace_interval_s = 2.0` s (taxa efetiva `0.5` Hz, Nyquist `0.25` Hz) e
          `start_time_s = 300.0` s, `sin(2π * 2 * elapsed)` degenera para resíduos
          de ponto flutuante (`~1e-16`), tornando o DAS fisicamente nulo nessa
          grade. Para observar o DAS de `2` Hz sem aliasing, utilize
          `trace_interval_s <= 0.2` s.
        """
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if start_time_s <= t <= (start_time_s + flow_duration_s):
                elapsed = t - start_time_s
                front_depth = flow_start_depth + flow_velocity_ms * elapsed
                delta_t = -50.0 * np.exp(-0.5 * ((self.depth - front_depth) / 50) ** 2)
                temp_profile += delta_t
                flow_sig = np.exp(-0.5 * ((self.depth - front_depth) / 30) ** 2)
                das_data[i, :] = flow_sig * 5e-4 * np.sin(2 * np.pi * 2 * elapsed)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.SLOPE_VELOCITY,
            {
                "flow_start_depth_m": flow_start_depth,
                "flow_velocity_ms": flow_velocity_ms,
                "flow_duration_s": flow_duration_s,
                "start_time_s": start_time_s,
            },
        )

    # --- 3. Warm-Back ---
    def generate_warm_back(
        self,
        injection_depths=None,
        injection_temp_delta=-60.0,
        warm_back_tau_s=1800.0,
        injection_start_s=300.0,
        injection_duration_s=600.0,
    ):
        """Gera a recuperação térmica (warm-back) após injeção de fluido frio.

        Simula o resfriamento do poço durante a injeção em zonas permeáveis e a
        subsequente recuperação exponencial da temperatura em direção ao perfil
        geotérmico de equilíbrio após o cessamento da injeção.

        Parameters
        ----------
        injection_depths : list of float, opcional
            Profundidades MD dos pontos de injeção/perda de fluido frio (m;
            padrão `[1200.0, 1500.0, 1800.0]`). Cada ponto gera um resfriamento
            gaussiano com largura fixa `sigma_z = 30` m. Se `None`, usa o padrão.
        injection_temp_delta : float
            Variação de temperatura durante a injeção ativa (°C; padrão `-60.0`,
            tipicamente `< 0` para fluido de injeção mais frio que a formação).
        warm_back_tau_s : float
            Constante de tempo da recuperação térmica exponencial (s, `> 0`;
            padrão `1800.0` s = 30 min). Define `recovery = 1 - exp(-t_pos / tau)`;
            a recuperação atinge ~63% em `tau` e ~95% em `3 * tau`.
        injection_start_s : float
            Instante de início da injeção (s, `>= 0`; padrão `300.0` s).
        injection_duration_s : float
            Duração da injeção ativa (s, `>= 0`; padrão `600.0` s = 10 min).

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.WARM_BACK`) e `'parameters'`
            (`dict` com `injection_depths_m`, `injection_temp_delta_c` e
            `warm_back_tau_s`, mais as chaves de gauge quando aplicável).

        Notes
        -----
        - Durante a injeção (`injection_start_s <= t < injection_start_s +
          injection_duration_s`), o resfriamento é constante (sem rampa de
          entrada); a recuperação exponencial inicia-se somente após o fim da
          injeção. Com `warm_back_tau_s <= 0`, ocorre divisão por zero ou
          recuperação instantânea.
        - **Limitação do DAS:** o DAS não acompanha a dinâmica térmica do
          warm-back: para todo `t >= injection_start_s` (incluindo a fase de
          recuperação), gera senoide fixa de `0.05` Hz com amplitude `5e-3` e
          envelope espacial fixo centrado em `1500` m (`sigma_z = 200` m),
          independentemente de `injection_depths`.
        - `injection_start_s` e `injection_duration_s` **não** são incluídos no
          dicionário `parameters` retornado.
        """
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
                    temp_profile += injection_temp_delta * np.exp(-0.5 * ((self.depth - z_inj) / 30) ** 2)
            else:
                elapsed_post = t - (injection_start_s + injection_duration_s)
                recovery = 1 - np.exp(-elapsed_post / warm_back_tau_s)
                for z_inj in injection_depths:
                    temp_profile += (
                        injection_temp_delta * (1 - recovery) * np.exp(-0.5 * ((self.depth - z_inj) / 30) ** 2)
                    )
            dts_data[i, :] = temp_profile

            # DAS: gerado no mesmo loop para consistência temporal
            if injection_start_s <= t:
                das_data[i, :] = 5e-3 * np.sin(2 * np.pi * 0.05 * t) * np.exp(-0.5 * ((self.depth - 1500) / 200) ** 2)

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.WARM_BACK,
            {
                "injection_depths_m": injection_depths,
                "injection_temp_delta_c": injection_temp_delta,
                "warm_back_tau_s": warm_back_tau_s,
            },
        )

    # --- 4. Valve Chatter ---
    def generate_valve_chatter(
        self, valve_depth=1400.0, chatter_frequency_hz=0.5, multipointing_cycle_min=30.0, n_cycles=8, start_time_s=600.0
    ):
        """Gera chatter/multipointing de válvula de gás lift (GLV).

        Simula a vibração mecânica de alta frequência do obturador de uma válvula
        de gás lift durante a fase aberta de ciclos intermitentes (multipointing),
        gerando resposta DAS localizada na válvula e aquecimento térmico por
        expansão de gás.

        Parameters
        ----------
        valve_depth : float
            Profundidade MD da válvula (m; padrão `1400.0`). Fisicamente dentro
            de `[depth_top, depth_bottom]`.
        chatter_frequency_hz : float
            Frequência da oscilação de chatter da válvula (Hz, `> 0`; padrão
            `0.5` Hz). Deve ser `< 1 / (2 * trace_interval_s)` para evitar
            aliasing na grade temporal efetiva.
        multipointing_cycle_min : float
            Período do ciclo de multipointing (min, `> 0`; padrão `30.0` min =
            1800 s). A válvula permanece ativa nos primeiros 30% de cada ciclo.
        n_cycles : int
            Número nominal de ciclos (inteiro `>= 1`; padrão `8`). **Limitação:**
            é apenas informativo/registrado em `parameters` — **não limita** o
            loop temporal nem encerra o sinal após `n_cycles` ciclos.
        start_time_s : float
            Instante de início dos ciclos (s, `>= 0`; padrão `600.0` s).

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.VALVE_CHATTER`) e
            `'parameters'` (`dict` com `valve_depth_m`, `chatter_frequency_hz`,
            `multipointing_cycle_min` e `n_cycles`, mais as chaves de gauge quando
            aplicável).

        Notes
        -----
        - **Periocidade na duração total:** `n_cycles` não interrompe a geração;
          o sinal repete-se periodicamente até o fim de `acq.duration_s`.
        - **Aliasing com o padrão de 2 s:** com `chatter_frequency_hz = 0.5` Hz e
          `trace_interval_s = 2.0` s (taxa efetiva `0.5` Hz, Nyquist `0.25` Hz), a
          frequência de chatter coincide com a taxa de amostragem, fazendo com que
          `sin(2π * 0.5 * elapsed)` seja nulo (resíduo `~1e-15`) nos traços de
          tempo par (`elapsed` múltiplo de 2 s). Para resolver o chatter sem
          aliasing, use `trace_interval_s < 1.0` s (ex.: `0.1` s).
        - Constantes fixas no modelo: fase ativa de 30% do ciclo com envelope
          `sin(π * fase / 0.3)`, DAS com amplitude `5e-3` e `sigma_z = 5` m, e
          aquecimento térmico de até `+20.0` °C com `sigma_z = 10` m.
        """
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if t >= start_time_s:
                elapsed = t - start_time_s
                cycle_period_s = multipointing_cycle_min * 60
                cycle_phase = (elapsed % cycle_period_s) / cycle_period_s
                if cycle_phase < 0.3:
                    activity = np.sin(np.pi * cycle_phase / 0.3)
                    chatter = (
                        activity
                        * np.sin(2 * np.pi * chatter_frequency_hz * elapsed)
                        * np.exp(-0.5 * ((self.depth - valve_depth) / 5) ** 2)
                    )
                    das_data[i, :] = chatter * 5e-3
                    temp_profile += activity * 20.0 * np.exp(-0.5 * ((self.depth - valve_depth) / 10) ** 2)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.VALVE_CHATTER,
            {
                "valve_depth_m": valve_depth,
                "chatter_frequency_hz": chatter_frequency_hz,
                "multipointing_cycle_min": multipointing_cycle_min,
                "n_cycles": n_cycles,
            },
        )

    # --- 5. Slugging Cycle ---
    def generate_slugging_cycle(
        self, slug_period_min=27.5, slug_depth_range=(1000.0, 2000.0), start_time_s=300.0, n_cycles=8
    ):
        """Gera o ciclo periódico de slugging em trecho de produção bifásica.

        Simula flutuações cíclicas de pressão e temperatura causadas pela
        alternância de slugs de líquido e gás em um intervalo produtor, com
        defasagem de fase que aumenta com a profundidade (propagação do slug).

        Parameters
        ----------
        slug_period_min : float
            Período do ciclo de slugging (min, `> 0`; padrão `27.5` min = 1650 s;
            ciclos típicos de slugging severo variam de ~5 a 60 min).
        slug_depth_range : tuple of float
            Par `(z_topo, z_fundo)` delimitando o trecho afetado pelo slugging
            (m; padrão `(1000.0, 2000.0)`). Fora desse intervalo, o DTS permanece
            no baseline geotérmico e o DAS é nulo.
        start_time_s : float
            Instante de início do slugging (s, `>= 0`; padrão `300.0` s).
        n_cycles : int
            Número nominal de ciclos (inteiro `>= 1`; padrão `8`). **Limitação:**
            parâmetro meramente informativo — **não limita** o loop temporal nem
            o número de ciclos sintetizados.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.SLUGGING_CYCLE`) e
            `'parameters'` (`dict` com `slug_period_min`, `slug_depth_range_m` e
            `n_cycles`, mais as chaves de gauge quando aplicável).

        Notes
        -----
        - **Periocidade na duração total:** assim como em `generate_valve_chatter`,
          `n_cycles` não encerra o sinal; a oscilação periódica persiste durante
          toda `acq.duration_s` após `start_time_s`.
        - Constantes fixas: amplitude térmica senoidal de `30.0` °C com defasagem
          espacial linear `sin(fase - z / 100)` (comprimento de onda espacial
          `2π * 100 ≈ 628` m) e DAS de amplitude `5e-4` modulado espacialmente por
          `sin(2π * 0.1 * z / depth_bottom)`. Se `well.depth_bottom == 0`, ocorre
          divisão por zero no cálculo do DAS.
        - `start_time_s` não é registrado no dicionário `parameters`.
        """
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
                das_sig[z_mask] = (
                    5e-4 * np.sin(phase) * np.sin(2 * np.pi * 0.1 * self.depth[z_mask] / self.well.depth_bottom)
                )
                temp_profile += amplitude
                das_data[i, :] = das_sig
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.SLUGGING_CYCLE,
            {"slug_period_min": slug_period_min, "slug_depth_range_m": slug_depth_range, "n_cycles": n_cycles},
        )

    # --- 6. Leak Path ---
    def generate_leak_path(self, leak_depth=1914.0, leak_strength=30.0, bleed_start_s=300.0, bleed_duration_s=900.0):
        """Gera o caminho de vazamento entre tubing e ânulo durante bleed.

        Simula a comunicação indevida entre a coluna de produção e o ânulo
        durante uma operação de sangria (bleed), produzindo anomalia térmica
        progressiva no ponto de vazamento e resposta DAS crescente com o volume
        de fluido deslocado.

        Parameters
        ----------
        leak_depth : float
            Profundidade MD do ponto de vazamento (m; padrão `1914.0`).
            Fisicamente dentro de `[depth_top, depth_bottom]`.
        leak_strength : float
            Amplitude máxima da anomalia térmica ao final do bleed (°C; padrão
            `30.0`). Valores positivos representam aquecimento (fluido quente do
            tubing para o ânulo) e negativos representam resfriamento.
        bleed_start_s : float
            Instante de início do bleed de ânulo (s, `>= 0`; padrão `300.0` s).
        bleed_duration_s : float
            Duração do bleed (s, `> 0`; padrão `900.0` s = 15 min). Define a
            rampa linear `progress = (t - bleed_start_s) / bleed_duration_s`.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.LEAK_PATH`) e `'parameters'`
            (`dict` com `leak_depth_m`, `leak_strength_c` e `bleed_duration_s`,
            mais as chaves de gauge quando aplicável).

        Notes
        -----
        - A anomalia térmica cresce linearmente com `progress` (envelope espacial
          fixo `sigma_z = 20` m) e **cessa abruptamente** ao final de
          `bleed_duration_s`: não há fase de relaxamento/warm-back pós-bleed.
        - O DAS é uma função puramente espacial modulada por `progress`
          (`5e-4 * progress * sin(2π * 3 * z / depth_bottom)` com `sigma_z = 15` m),
          sem conteúdo espectral temporal de jato turbulento. Com
          `well.depth_bottom == 0`, ocorre divisão por zero.
        - `bleed_start_s` não é incluído no dicionário `parameters` retornado.
        """
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if bleed_start_s <= t <= (bleed_start_s + bleed_duration_s):
                progress = (t - bleed_start_s) / bleed_duration_s
                temp_profile += leak_strength * progress * np.exp(-0.5 * ((self.depth - leak_depth) / 20) ** 2)
                das_data[i, :] = (
                    5e-4
                    * progress
                    * np.sin(2 * np.pi * 3 * self.depth / self.well.depth_bottom)
                    * np.exp(-0.5 * ((self.depth - leak_depth) / 15) ** 2)
                )
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.LEAK_PATH,
            {"leak_depth_m": leak_depth, "leak_strength_c": leak_strength, "bleed_duration_s": bleed_duration_s},
        )

    # --- 7. GLV Bellow Rupture ---
    def generate_glv_bellow_rupture(
        self, valve_depth=1400.0, n_valves=5, rupture_valve_idx=2, start_time_s=0.0, rupture_duration_s=300.0
    ):
        """Gera a ruptura de fole (bellow) em válvula de gás lift (GLV).

        Simula a operação cíclica de uma mandrilha de válvulas de gás lift e a
        perda de estanqueidade do fole de uma válvula específica: após
        `rupture_duration_s`, a válvula rompida deixa de injetar gás e sua
        assinatura cessa, enquanto as demais válvulas continuam ciclando.

        Parameters
        ----------
        valve_depth : float
            Profundidade MD da válvula mais rasa, de índice 0 (m; padrão
            `1400.0`). As demais válvulas são posicionadas com espaçamento fixo
            de `50.0` m (`valve_depth + 50 * i`).
        n_valves : int
            Número total de válvulas na mandrilha (inteiro `>= 1`; padrão `5`).
        rupture_valve_idx : int
            Índice baseado em zero da válvula com fole furado (inteiro em
            `[0, n_valves - 1]`; padrão `2`, ou seja, 3ª válvula em `1500.0` m).
            Índices fora dos limites levantam `IndexError` ao montar `parameters`.
        start_time_s : float
            Instante inicial do ciclo de injeção de gás (s, `>= 0`; padrão `0.0` s).
        rupture_duration_s : float
            Tempo de operação normal antes da ruptura do fole (s, `>= 0`; padrão
            `300.0` s). Para `elapsed > rupture_duration_s`, a válvula rompida é
            desativada.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.GLV_BELLOW_RUPTURE`) e
            `'parameters'` (`dict` com `valve_depth_m`, `n_valves`,
            `rupture_valve_idx`, `rupture_valve_depth_m`, `rupture_duration_s` e
            `valve_depths_m`, mais as chaves de gauge quando aplicável).

        Notes
        -----
        - Ciclo de multipointing fixo em `30.0` min com fase ativa de 30%
          (envelope `sin(π * fase / 0.3)`), aquecimento térmico de até `+30.0` °C
          (`sigma_z = 10` m) e DAS acumulado (`+=`) por válvula.
        - **Chatter limitado a `0.3` Hz:** a frequência do chatter é fixa em
          `0.3` Hz (não configurável) para evitar aliasing exato com
          `trace_interval_s = 2.0` s — `0.5` Hz seria sempre nulo nas amostras de
          tempo par, pois coincide com a taxa efetiva `1 / dt = 0.5` Hz. Ainda
          assim, `0.3` Hz supera a frequência de Nyquist (`0.25` Hz em `dt = 2` s)
          e aliasa para `0.2` Hz na grade padrão; para resolvê-la sem aliasing,
          use `trace_interval_s < 1 / 0.6 ≈ 1.67` s.
        - **Amplitude DAS não calibrada:** cada válvula ativa contribui com
          amplitude `10.0` (muito maior que os `1e-4`–`5e-3` de outros geradores)
          propositalmente para destacar o sinal sobre o ruído de 20 dB. Não
          compare amplitudes DAS deste método diretamente com outros eventos.
        - `start_time_s` não é registrado em `parameters`.
        """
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
                        chatter = (
                            activity
                            * np.sin(2 * np.pi * 0.3 * elapsed)
                            * np.exp(-0.5 * ((self.depth - v_depth) / 5) ** 2)
                        )
                        # Amplitude elevada para destacar válvulas sobre o ruído.
                        das_data[i, :] += chatter * 10.0
                        temp_profile += activity * 30.0 * np.exp(-0.5 * ((self.depth - v_depth) / 10) ** 2)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.GLV_BELLOW_RUPTURE,
            {
                "valve_depth_m": valve_depth,
                "n_valves": n_valves,
                "rupture_valve_idx": rupture_valve_idx,
                "rupture_valve_depth_m": valve_depths[rupture_valve_idx],
                "rupture_duration_s": rupture_duration_s,
                "valve_depths_m": valve_depths,
            },
        )

    # --- 8. Perforation Effectiveness ---
    def generate_perforation_effectiveness(
        self, perf_depths=None, effective_perfs=None, shot_density_spm=6.0, start_time_s=300.0, flow_duration_s=1800.0
    ):
        """Gera a avaliação de efetividade de canhoneio em intervalos produtores/injetores.

        Compara o perfil térmico e acústico de intervalos canhoneados efetivos
        (fluxo distribuído uniformemente ao longo do intervalo) com intervalos
        inefetivos/parcialmente entupidos (fluxo concentrado em poucos canais
        abertos associados a tiros de canhoneio).

        Parameters
        ----------
        perf_depths : list of tuple of float, opcional
            Lista de intervalos `(z_top, z_bottom)` de canhoneio (m; padrão
            `[(1500.0, 1520.0), (1600.0, 1620.0)]`). Requer `z_bottom > z_top`
            para evitar divisão por zero no DAS dos intervalos efetivos.
        effective_perfs : list of bool, opcional
            Indica se cada intervalo correspondente em `perf_depths` é efetivo
            (`True`) ou inefetivo/entupido (`False`); padrão `[True, False]`.
        shot_density_spm : float
            Densidade de tiros de canhoneio (tiros/m — *shots per meter*;
            padrão `6.0` tiros/m; faixa típica de campo de 4 a 16 tiros/m).
            Utilizada **somente** nos intervalos com `is_effective=False` para
            estimar o número de canais abertos (`n_open = max(1, n_shots // 3)`).
        start_time_s : float
            Instante de início do fluxo (s, `>= 0`; padrão `300.0` s).
        flow_duration_s : float
            Duração do fluxo (s, `> 0`; padrão `1800.0` s = 30 min). Define a
            rampa linear `progress = (t - start_time_s) / flow_duration_s`.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.PERFORATION_EFFECTIVENESS`) e
            `'parameters'` (`dict` com `perf_depths_m`, `effective_perfs`,
            `shot_density_spm` e `flow_duration_s`, mais as chaves de gauge quando
            aplicável).

        Notes
        -----
        - **Conversão fixa `0.3048` m/ft (limitação legada):** o código calcula
          `n_shots = int((z_bottom - z_top) * shot_density_spm / 0.3048)`. Como
          o comprimento já está em metros e `shot_density_spm` já é dada em
          tiros/m, dividir por `0.3048` m/ft aplica indevidamente um fator de
          conversão pé–metro, inflando `n_shots` em `1 / 0.3048 ≈ 3,281` vezes
          (ex.: 20 m a 6 tiros/m dariam 120 tiros, mas o código obtém `393` tiros
          e `131` canais abertos). O comportamento numérico é preservado por
          compatibilidade com os testes legados.
        - Nos intervalos efetivos, o resfriamento atinge `-30.0` °C e o DAS usa
          oscilação espacial `sin(2π * 0.05 * z / (z_bottom - z_top))` (sem
          oscilação temporal); nos inefetivos, cada canal aberto gera resfriamento
          gaussiano de até `-60.0` °C (`sigma_z = 2` m) e DAS de `5e-4` a `0.1` Hz.
        - As listas são percorridas com `zip`: o número de intervalos simulados é
          `min(len(perf_depths), len(effective_perfs))`. `start_time_s` não é salvo
          em `parameters`, e as anomalias desaparecem abruptamente após
          `flow_duration_s` (sem warm-back).
        """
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
                        das_data[i, z_mask] += (
                            progress * 2e-4 * np.sin(2 * np.pi * 0.05 * self.depth[z_mask] / (z_bottom - z_top))
                        )
                    else:
                        n_shots = int((z_bottom - z_top) * shot_density_spm / 0.3048)
                        n_open = max(1, n_shots // 3)
                        for j in range(n_open):
                            z_shot = z_top + j * (z_bottom - z_top) / n_open
                            temp_profile += progress * (-60.0) * np.exp(-0.5 * ((self.depth - z_shot) / 2) ** 2)
                            das_data[i, :] += (
                                progress
                                * 5e-4
                                * np.exp(-0.5 * ((self.depth - z_shot) / 2) ** 2)
                                * np.sin(2 * np.pi * 0.1 * t)
                            )
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.PERFORATION_EFFECTIVENESS,
            {
                "perf_depths_m": perf_depths,
                "effective_perfs": effective_perfs,
                "shot_density_spm": shot_density_spm,
                "flow_duration_s": flow_duration_s,
            },
        )

    # --- 9. Frac Screen-out ---
    def generate_frac_screenout(
        self,
        perf_depth=2000.0,
        frac_half_length_m=100.0,
        screenout_time_s=1800.0,
        start_time_s=300.0,
        injection_rate_bpm=10.0,
    ):
        """Gera o embuchamento de fratura (screen-out) durante estimulação hidráulica.

        Simula a propagação inicial da fratura seguida de um *screen-out*
        (ponte de propante próxima ao poço), caracterizado pela mudança do
        resfriamento ao longo da fratura para aquecimento localizado por atrito
        e picos acústicos de alta amplitude junto ao canhoneio.

        Parameters
        ----------
        perf_depth : float
            Profundidade MD do canhoneio (m; padrão `2000.0`). Origem da fratura
            e centro da anomalia pós-screen-out.
        frac_half_length_m : float
            Semi-comprimento máximo da fratura (m, `>= 0`; padrão `100.0`).
        screenout_time_s : float
            Tempo decorrido desde `start_time_s` até a ocorrência do screen-out
            (s, `> 0`; padrão `1800.0` s = 30 min).
        start_time_s : float
            Instante de início da injeção de fluido de fraturamento (s, `>= 0`;
            padrão `300.0` s).
        injection_rate_bpm : float
            Vazão de injeção de fluido (bbl/min — barris por minuto; padrão
            `10.0` bbl/min; faixa típica de fraturamento de 5 a 60 bbl/min).
            **Limitação:** atua apenas como metadado em `parameters`, sem alterar
            a velocidade de propagação nem as amplitudes térmicas/DAS.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.FRAC_SCREENOUT`) e
            `'parameters'` (`dict` com `perf_depth_m`, `frac_half_length_m`,
            `screenout_time_s` e `injection_rate_bpm`, mais as chaves de gauge
            quando aplicável).

        Notes
        -----
        - Antes do screen-out, a ponta da fratura avança unidirecionalmente para
          profundidades maiores a `0.05` m/s fixo (`min(0.05 * elapsed,
          frac_half_length_m)`), com resfriamento de `-30.0` °C (`sigma_z = 30` m)
          e ruído DAS branco `1e-4 * N(0, 1)` na zona fracturada.
        - Após o screen-out, a zona afetada estende-se fixamente por `±20` m além
          de `[perf_depth, perf_depth + frac_half_length_m]`, com aquecimento de
          até `+40.0` °C (`tau = 60` s, `sigma_z = 50` m).
        - **Aliasing no DAS pós-screen-out:** o DAS usa oscilações fixas de `5` Hz
          e, nos primeiros 60 s pós-screen-out, um transiente de `50` Hz com
          decaimento `exp(-t / 10)`. Com `trace_interval_s = 2.0` s e
          `screenout_time_s = 1800.0` s (Nyquist `0.25` Hz), ambas as senoides
          degeneram para zero numérico (`~1e-15`); assim, na grade padrão, o DAS
          pós-screen-out fica essencialmente nulo. Use `trace_interval_s < 0.01` s
          para resolver o transiente de `50` Hz.
        - `start_time_s` não é salvo em `parameters`.
        """
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t:
                elapsed = t - start_time_s
                if elapsed < screenout_time_s:
                    frac_tip = perf_depth + min(elapsed * 0.05, frac_half_length_m)
                    z_mask = (self.depth >= perf_depth) & (self.depth <= frac_tip + perf_depth)
                    temp_profile[z_mask] += -30.0 * np.exp(-0.5 * ((self.depth[z_mask] - perf_depth) / 30) ** 2)
                    das_data[i, z_mask] += 1e-4 * self._rng.standard_normal(np.sum(z_mask))
                else:
                    post_screen = elapsed - screenout_time_s
                    z_mask = (self.depth >= perf_depth - 20) & (self.depth <= perf_depth + frac_half_length_m + 20)
                    temp_profile[z_mask] += (
                        40.0
                        * (1 - np.exp(-post_screen / 60))
                        * np.exp(-0.5 * ((self.depth[z_mask] - perf_depth) / 50) ** 2)
                    )
                    das_data[i, :] += (
                        5e-4
                        * np.sin(2 * np.pi * 5 * post_screen)
                        * np.exp(-0.5 * ((self.depth - perf_depth) / 30) ** 2)
                    )
                    if post_screen < 60:
                        das_data[i, :] += 2e-3 * np.exp(-post_screen / 10) * np.sin(2 * np.pi * 50 * post_screen)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.FRAC_SCREENOUT,
            {
                "perf_depth_m": perf_depth,
                "frac_half_length_m": frac_half_length_m,
                "screenout_time_s": screenout_time_s,
                "injection_rate_bpm": injection_rate_bpm,
            },
        )

    # --- 10. Frac Proppant Distribution ---
    def generate_frac_proppant_distribution(
        self, perf_depth=2000.0, frac_height_m=50.0, proppant_stages=None, start_time_s=300.0, stage_duration_s=300.0
    ):
        """Gera a distribuição de propante ao longo de estágios de fraturamento.

        Simula a sequência de estágios de injeção (pad, estágios com concentração
        crescente de propante e flush), refletindo a variação de altura efetiva
        e o resfriamento térmico proporcional à concentração de propante em cada
        estágio.

        Parameters
        ----------
        perf_depth : float
            Profundidade MD de referência do canhoneio (m; padrão `2000.0`).
            Centro da janela vertical da fratura antes do deslocamento `depth_bias`.
        frac_height_m : float
            Altura total da fratura em cada estágio (m, `> 0`; padrão `50.0`),
            definindo a janela `[perf_depth - H/2 + bias, perf_depth + H/2 + bias]`.
        proppant_stages : list of dict, opcional
            Sequência de estágios de injeção. Cada dicionário deve conter:

            - `'name'` (`str`): rótulo do estágio (ex.: `'Pad'`, `'Stage_1'`).
            - `'concentration_ppg'` (`float`): concentração de propante em lb/gal
              (*pounds per gallon*, `>= 0`; padrão de 0 a 3 ppg nos estágios).
            - `'depth_bias'` (`float`): deslocamento vertical da janela de altura
              (m; valores negativos deslocam para cima, positivos para baixo).

            Padrão: `Pad` (0 ppg, 0 m), `Stage_1` (1 ppg, -10 m), `Stage_2`
            (2 ppg, +5 m), `Stage_3` (3 ppg, -5 m) e `Flush` (0 ppg, 0 m).
        start_time_s : float
            Instante de início da injeção (s, `>= 0`; padrão `300.0` s).
        stage_duration_s : float
            Duração de cada estágio (s, `> 0`; padrão `300.0` s = 5 min).

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.FRAC_PROPPANT_DISTRIBUTION`) e
            `'parameters'` (`dict` com `perf_depth_m`, `frac_height_m`,
            `proppant_stages` e `stage_duration_s`, mais as chaves de gauge quando
            aplicável).

        Notes
        -----
        - A concentração `concentration_ppg` (lb/gal) é usada como fator de escala
          adimensional no resfriamento (`-15 * progress * (1 + 0.5 * ppg)` °C) e
          no ruído DAS (`2e-4 * ppg * N(0, 1)` quando `ppg > 0`); não há modelo
          físico de assentamento gravitacional (*proppant settling*) ou formação
          de leito de propante. `depth_bias` apenas translada rigidamente a janela
          de altura, sem modelar crescimento assimétrico.
        - Nos primeiros 10% de cada estágio (`stage_progress < 0.1`), adiciona-se
          um marcador térmico fixo de `+5.0` °C (`sigma_z = 3` m) 20 m acima do
          topo base da fratura (`perf_depth - frac_height_m / 2 - 20`), sem aplicar
          `depth_bias` ao marcador.
        - Após o último estágio (`elapsed >= len(proppant_stages) * stage_duration_s`),
          DTS e DAS retornam ao baseline/zero. Dicionários de estágio sem as três
          chaves levantam `KeyError`, e `start_time_s` não é salvo em `parameters`.
        """
        if proppant_stages is None:
            proppant_stages = [
                {"name": "Pad", "concentration_ppg": 0, "depth_bias": 0},
                {"name": "Stage_1", "concentration_ppg": 1, "depth_bias": -10},
                {"name": "Stage_2", "concentration_ppg": 2, "depth_bias": 5},
                {"name": "Stage_3", "concentration_ppg": 3, "depth_bias": -5},
                {"name": "Flush", "concentration_ppg": 0, "depth_bias": 0},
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
                    z_top = perf_depth - frac_height_m / 2 + stage["depth_bias"]
                    z_bottom = perf_depth + frac_height_m / 2 + stage["depth_bias"]
                    z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                    temp_profile[z_mask] += -15.0 * stage_progress * (1 + stage["concentration_ppg"] * 0.5)
                    if stage["concentration_ppg"] > 0:
                        das_data[i, z_mask] += (
                            2e-4 * stage["concentration_ppg"] * self._rng.standard_normal(np.sum(z_mask))
                        )
                    if stage_progress < 0.1:
                        marker_depth = perf_depth - frac_height_m / 2 - 20
                        temp_profile += 5.0 * np.exp(-0.5 * ((self.depth - marker_depth) / 3) ** 2)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.FRAC_PROPPANT_DISTRIBUTION,
            {
                "perf_depth_m": perf_depth,
                "frac_height_m": frac_height_m,
                "proppant_stages": proppant_stages,
                "stage_duration_s": stage_duration_s,
            },
        )

    # --- 11. Frac Height Growth ---
    def generate_frac_height_growth(
        self,
        perf_depth=2000.0,
        target_height_m=80.0,
        actual_height_m=120.0,
        barrier_depth=2050.0,
        start_time_s=300.0,
        injection_duration_s=1800.0,
    ):
        """Gera o crescimento vertical de altura de fratura durante a injeção.

        Simula a expansão progressiva da altura da fratura em relação à altura
        projetada (alvo), destacando o crescimento fora da zona-alvo (*out-of-zone
        growth*) e os eventos acústicos associados à ruptura na zona de excesso.

        Parameters
        ----------
        perf_depth : float
            Profundidade MD do canhoneio (m; padrão `2000.0`). Centro de
            simetria das alturas alvo e real.
        target_height_m : float
            Altura de fratura projetada/desejada (m, `> 0`; padrão `80.0` m),
            delimitando a janela `[perf_depth - H_alvo/2, perf_depth + H_alvo/2]`.
        actual_height_m : float
            Altura de fratura real ao final da injeção (m, `> 0`; padrão
            `120.0` m). Cresce linearmente com `progress = elapsed / injection_duration_s`,
            de forma simétrica para cima e para baixo a partir de `perf_depth`.
        barrier_depth : float
            Profundidade MD nominal de uma barreira geomecânica (m; padrão
            `2050.0`). **Limitação:** parâmetro **apenas informativo** — é salvo
            em `parameters['barrier_depth_m']`, mas não restringe nem altera o
            crescimento vertical da fratura no cálculo.
        start_time_s : float
            Instante de início da injeção (s, `>= 0`; padrão `300.0` s).
        injection_duration_s : float
            Duração da injeção (s, `> 0`; padrão `1800.0` s = 30 min).

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.FRAC_HEIGHT_GROWTH`) e
            `'parameters'` (`dict` com `perf_depth_m`, `target_height_m`,
            `actual_height_m`, `barrier_depth_m` e `injection_duration_s`, mais
            as chaves de gauge quando aplicável).

        Notes
        -----
        - A zona-alvo recebe resfriamento linear de até `-20.0` °C; o excesso de
          altura (`z_excess`, faixas entre a altura real e a alvo) recebe
          resfriamento de até `-8.0 * 0.5 = -4.0` °C. O crescimento é sempre
          simétrico em torno de `perf_depth` e atravessa `barrier_depth` sem
          impedimento.
        - **Eventos DAS e aliasing:** somente para `progress > 0.5`, sorteiam-se
          `int(5 * progress)` eventos por traço (de 1 a 4) na máscara `z_excess`
          (ou em `perf_depth` se `z_excess` estiver vazio, embora `actual_height_m
          <= target_height_m` não gere excesso), com envelope `sigma_z = 5` m,
          amplitude `2e-4` e frequência aleatória uniforme entre `10` e `100` Hz.
          Com `trace_interval_s = 2.0` s (Nyquist `0.25` Hz), essas oscilações
          sofrem forte aliasing na grade padrão.
        - `start_time_s` não é salvo em `parameters`, e as anomalias térmicas
          cessam abruptamente ao fim de `injection_duration_s`.
        """
        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()

        for i, t in enumerate(self.time):
            temp_profile = baseline.copy()
            if start_time_s <= t <= (start_time_s + injection_duration_s):
                elapsed = t - start_time_s
                progress = elapsed / injection_duration_s
                target_top = perf_depth - target_height_m / 2
                target_bottom = perf_depth + target_height_m / 2
                actual_top = perf_depth - actual_height_m / 2 * progress
                actual_bottom = perf_depth + actual_height_m / 2 * progress
                z_target = (self.depth >= target_top) & (self.depth <= target_bottom)
                temp_profile[z_target] += -20.0 * progress
                z_excess = ((self.depth >= actual_top) & (self.depth < target_top)) | (
                    (self.depth > target_bottom) & (self.depth <= actual_bottom)
                )
                temp_profile[z_excess] += -8.0 * progress * 0.5
                if progress > 0.5:
                    n_events = int(5 * progress)
                    for _ in range(n_events):
                        z_event = self._rng.choice(self.depth[z_excess]) if np.any(z_excess) else perf_depth
                        das_data[i, :] += (
                            2e-4
                            * np.exp(-0.5 * ((self.depth - z_event) / 5) ** 2)
                            * np.sin(2 * np.pi * self._rng.uniform(10, 100) * elapsed)
                        )
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.FRAC_HEIGHT_GROWTH,
            {
                "perf_depth_m": perf_depth,
                "target_height_m": target_height_m,
                "actual_height_m": actual_height_m,
                "barrier_depth_m": barrier_depth,
                "injection_duration_s": injection_duration_s,
            },
        )

    # --- 12. Cement Bond Evaluation ---
    def generate_cement_bond_evaluation(
        self, casing_depths=None, cement_quality=None, start_time_s=300.0, evaluation_duration_s=600.0
    ):
        """Gera a avaliação de aderência de cimentação (CBL/VDL ou equivalente térmico).

        Simula um perfil de qualidade de cimentação ao longo do revestimento,
        distinguindo trechos bem cimentados, aderência moderada e microcanais de
        cimento deficiente que permitem migração de fluidos e ruído acústico.

        Parameters
        ----------
        casing_depths : list of tuple of float, opcional
            Intervalos de revestimento `(z_top, z_bottom)` (m; padrão
            `[(500.0, 3000.0)]`). **Limitação:** atua apenas como metadado em
            `parameters['casing_depths_m']`; não restringe espacialmente o
            cálculo, que é governado por `cement_quality`.
        cement_quality : list of dict, opcional
            Lista de zonas de cimentação. Cada dicionário contém:

            - `'depth_range'` (`tuple` de `float`): intervalo `(z_top, z_bottom)`
              em metros (m).
            - `'quality'` (`float`): índice adimensional de qualidade da
              cimentação em `[0, 1]` (`1` = aderência perfeita; `0` = ausência
              de cimento).

            Padrão: cinco zonas de 500 m entre 500 e 3000 m com qualidades
            `0.9`, `0.7`, `0.3`, `0.8` e `0.2`.
        start_time_s : float
            Instante de início da avaliação (s, `>= 0`; padrão `300.0` s).
        evaluation_duration_s : float
            Duração da avaliação (s, `> 0`; padrão `600.0` s = 10 min). Define a
            rampa temporal `progress = (t - start_time_s) / evaluation_duration_s`.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.CEMENT_BOND_EVALUATION`) e
            `'parameters'` (`dict` com `casing_depths_m`, `cement_quality` e
            `evaluation_duration_s`, mais as chaves de gauge quando aplicável).

        Notes
        -----
        - Classificação fixa de qualidade:

          - `quality > 0.7`: cimentação boa, sem anomalia (`pass`).
          - `0.4 < quality <= 0.7`: aderência moderada, com ondulação térmica de
            amplitude `progress * (-10 * (1 - quality))` °C e período espacial
            de `100` m, sem sinal DAS.
          - `quality <= 0.4`: cimentação ruim/canalizada, com `max(1, int(5 * (1 - quality)))`
            microcanais sorteados em `[z_top, z_bottom]`, resfriamento local de
            até `-40.0` °C (`sigma_z = 5` m) e DAS de `1e-3` a `0.5` Hz
            (`sigma_z = 3` m).

        - Os microcanais são ressorteados a cada traço (sem persistência espacial
          ao longo do tempo), e valores de `quality` fora de `[0, 1]` não são
          validados.
        - **Aliasing com `dt = 2` s:** o DAS de `0.5` Hz coincide com a taxa
          efetiva `1 / trace_interval_s = 0.5` Hz; com os parâmetros padrão
          (`start_time_s = 300` s, `trace_interval_s = 2.0` s), `sin(2π * 0.5 * t)`
          é nulo em todos os traços (resíduo `~1e-16`), deixando o DAS fisicamente
          nulo na grade padrão. Use `trace_interval_s < 1.0` s para resolvê-lo.
        - `start_time_s` não é salvo em `parameters`.
        """
        if casing_depths is None:
            casing_depths = [(500.0, 3000.0)]
        if cement_quality is None:
            cement_quality = [
                {"depth_range": (500, 1000), "quality": 0.9},
                {"depth_range": (1000, 1500), "quality": 0.7},
                {"depth_range": (1500, 2000), "quality": 0.3},
                {"depth_range": (2000, 2500), "quality": 0.8},
                {"depth_range": (2500, 3000), "quality": 0.2},
            ]
        dts_data, das_data = self._init_arrays()

        for i, t in enumerate(self.time):
            temp_profile = self._get_baseline()
            if start_time_s <= t <= (start_time_s + evaluation_duration_s):
                progress = (t - start_time_s) / evaluation_duration_s
                for cq in cement_quality:
                    z_top, z_bottom = cq["depth_range"]
                    quality = cq["quality"]
                    z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                    if quality > 0.7:
                        pass
                    elif quality > 0.4:
                        temp_profile[z_mask] += (
                            progress * (-10.0 * (1 - quality)) * np.sin(2 * np.pi * self.depth[z_mask] / 100)
                        )
                    else:
                        n_channels = max(1, int(5 * (1 - quality)))
                        for _ in range(n_channels):
                            z_channel = self._rng.uniform(z_top, z_bottom)
                            temp_profile += progress * (-40.0) * np.exp(-0.5 * ((self.depth - z_channel) / 5) ** 2)
                            das_data[i, :] += (
                                progress
                                * 1e-3
                                * np.exp(-0.5 * ((self.depth - z_channel) / 3) ** 2)
                                * np.sin(2 * np.pi * 0.5 * t)
                            )
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.CEMENT_BOND_EVALUATION,
            {
                "casing_depths_m": casing_depths,
                "cement_quality": cement_quality,
                "evaluation_duration_s": evaluation_duration_s,
            },
        )

    # --- 13. Re-Cementing Assessment ---
    def generate_re_cementing_assessment(
        self, original_cement_depths=None, squeeze_zones=None, start_time_s=300.0, squeeze_duration_s=900.0
    ):
        """Gera a avaliação de recimentação (squeeze) em zonas deficientes.

        Simula a injeção de cimento de reparo (*squeeze*) sobre intervalos com
        cimentação original deficiente e avalia a efetividade do reparo durante
        o resfriamento/cura pós-squeeze, contrastando zonas de squeeze efetivo e
        inefetivo.

        Parameters
        ----------
        original_cement_depths : list of tuple of float, opcional
            Intervalos da cimentação original a reparar `(z_top, z_bottom)` (m;
            padrão `[(1500, 1600)]`). **Limitação:** apenas metadado em
            `parameters['original_cement_depths_m']`; não entra no cálculo numérico.
        squeeze_zones : list of dict, opcional
            Lista de zonas de squeeze. Cada dicionário contém:

            - `'depth_range'` (`tuple` de `float`): intervalo `(z_top, z_bottom)`
              em metros (m).
            - `'effectiveness'` (`float`): efetividade adimensional do squeeze em
              `[0, 1]` (limiar interno em `0.6`).

            Padrão: `(1500, 1550)` com efetividade `0.8` e `(1550, 1600)` com
            efetividade `0.3`.
        start_time_s : float
            Instante de início do squeeze (s, `>= 0`; padrão `300.0` s).
        squeeze_duration_s : float
            Duração da injeção do cimento (s, `> 0`; padrão `900.0` s = 15 min).

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.RE_CEMENTING_ASSESSMENT`) e
            `'parameters'` (`dict` com `original_cement_depths_m`, `squeeze_zones`
            e `squeeze_duration_s`, mais as chaves de gauge quando aplicável).

        Notes
        -----
        - Durante o squeeze (`elapsed < squeeze_duration_s`), todas as zonas
          recebem a mesma rampa de resfriamento de até `-40.0` °C e ruído DAS
          `2e-4 * progress * N(0, 1)`, sem distinguir `effectiveness`.
        - Após o squeeze, usa-se recuperação exponencial fixa `recovery = 1 -
          exp(-post_squeeze / 600)` (`tau = 600` s fixo): zonas com `effectiveness > 0.6`
          relaxam para `-20.0` °C residuais sem DAS; zonas com `effectiveness <= 0.6`
          retêm `-40 * (1 - 0.3 * recovery)` °C (resíduo permanente de `-28` °C)
          e DAS residual de `2e-4` a `0.1` Hz com envelope `1 - recovery`.
        - `original_cement_depths` e `start_time_s` não entram no cálculo (este
          último também não é salvo em `parameters`), e não há validação de
          `effectiveness` fora de `[0, 1]`.
        """
        if original_cement_depths is None:
            original_cement_depths = [(1500, 1600)]
        if squeeze_zones is None:
            squeeze_zones = [
                {"depth_range": (1500, 1550), "effectiveness": 0.8},
                {"depth_range": (1550, 1600), "effectiveness": 0.3},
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
                        z_top, z_bottom = sz["depth_range"]
                        z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                        temp_profile[z_mask] += progress * (-40.0)
                        das_data[i, z_mask] += progress * 2e-4 * self._rng.standard_normal(np.sum(z_mask))
                else:
                    post_squeeze = elapsed - squeeze_duration_s
                    recovery = 1 - np.exp(-post_squeeze / 600)
                    for sz in squeeze_zones:
                        z_top, z_bottom = sz["depth_range"]
                        effectiveness = sz["effectiveness"]
                        z_mask = (self.depth >= z_top) & (self.depth <= z_bottom)
                        if effectiveness > 0.6:
                            temp_profile[z_mask] += -40.0 * (1 - recovery) * 0.5
                        else:
                            temp_profile[z_mask] += -40.0 * (1 - recovery * 0.3)
                            das_data[i, z_mask] += 2e-4 * (1 - recovery) * np.sin(2 * np.pi * 0.1 * post_squeeze)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.RE_CEMENTING_ASSESSMENT,
            {
                "original_cement_depths_m": original_cement_depths,
                "squeeze_zones": squeeze_zones,
                "squeeze_duration_s": squeeze_duration_s,
            },
        )

    # --- 14. Crossflow Zonal ---
    def generate_crossflow_zonal(
        self, zone_depths=None, crossflow_rate_ms=None, start_time_s=300.0, crossflow_duration_s=1800.0
    ):
        """Gera o fluxo cruzado zonal (*crossflow*) entre camadas permeáveis.

        Simula a migração de fluidos entre zonas de diferentes pressões quando o
        poço está fechado ou em desequilíbrio de pressão, produzindo frentes
        térmicas móveis e anomalias inter-zonais ao longo do poço.

        Parameters
        ----------
        zone_depths : list of float, opcional
            Profundidades MD das zonas permeáveis (m; padrão `[1200.0, 1800.0,
            2400.0]`). Recomenda-se ordenação crescente, pois o código adiciona
            anomalias nos pontos médios entre zonas consecutivas.
        crossflow_rate_ms : list of float, opcional
            Velocidades de deslocamento das frentes de fluxo em cada zona (m/s;
            padrão `[0.1, -0.05, 0.08]`). **Convenção de sinal:**

            - `z_rate > 0`: fluxo descendente (perda/injeção da coluna para a
              formação), gerando anomalia fria de até `-20.0 * progress` °C.
            - `z_rate < 0`: **refluxo** (fluxo ascendente da formação para o
              poço), gerando anomalia quente de até `+15.0 * progress` °C.
            - `z_rate == 0`: cai no ramo `else` (anomalia quente estacionária),
              com DAS nulo pois a frequência é proporcional a `abs(z_rate)`.

        start_time_s : float
            Instante de início do fluxo cruzado (s, `>= 0`; padrão `300.0` s).
        crossflow_duration_s : float
            Duração do fluxo cruzado (s, `> 0`; padrão `1800.0` s = 30 min).

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.CROSSFLOW_ZONAL`) e
            `'parameters'` (`dict` com `zone_depths_m`, `crossflow_rate_ms` e
            `crossflow_duration_s`, mais as chaves de gauge quando aplicável).

        Notes
        -----
        - As frentes deslocam-se como `front_depth = z_depth + z_rate * elapsed`
          (envelope `sigma_z = 40` m), enquanto o DAS é centrado na profundidade
          estática `z_depth` (`sigma_z = 25` m) com amplitude `1e-4` e frequência
          `abs(z_rate) * 10` Hz (ex.: `1.0` Hz e `0.5` Hz no padrão, sujeitas a
          aliasing em `trace_interval_s = 2.0` s).
        - Adiciona aquecimento fixo de `+8.0 * progress` °C (`sigma_z = 30` m)
          nos pontos médios `(zone_depths[j] + zone_depths[j+1]) / 2`.
        - As listas são combinadas via `zip` (número de zonas ativas =
          `min(len(zone_depths), len(crossflow_rate_ms))`), sem validação de
          comprimento ou balanço de massa entre zonas. `start_time_s` não é salvo
          em `parameters`, e as anomalias cessam abruptamente após
          `crossflow_duration_s`.
        """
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
                        delta_t = -20.0 * progress * np.exp(-0.5 * ((self.depth - front_depth) / 40) ** 2)
                    else:
                        delta_t = 15.0 * progress * np.exp(-0.5 * ((self.depth - front_depth) / 40) ** 2)
                    temp_profile += delta_t
                    flow_sig = np.exp(-0.5 * ((self.depth - z_depth) / 25) ** 2)
                    das_data[i, :] += flow_sig * 1e-4 * np.sin(2 * np.pi * abs(z_rate) * 10 * elapsed)
                for j in range(len(zone_depths) - 1):
                    z_mid = (zone_depths[j] + zone_depths[j + 1]) / 2
                    temp_profile += 8.0 * progress * np.exp(-0.5 * ((self.depth - z_mid) / 30) ** 2)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.CROSSFLOW_ZONAL,
            {
                "zone_depths_m": zone_depths,
                "crossflow_rate_ms": crossflow_rate_ms,
                "crossflow_duration_s": crossflow_duration_s,
            },
        )

    # --- 15. Cement Channeling ---
    def generate_cement_channeling(
        self, channel_depths=None, channel_widths=None, start_time_s=300.0, flow_duration_s=1800.0
    ):
        """Gera a canalização de cimento (*cement channeling*) atrás do revestimento.

        Simula microcanais/contínuos de vazio na bainha de cimento que permitem
        migração de fluidos, produzindo resfriamento localizado e ruído DAS na
        largura do canal, além de um halo térmico estendido ao seu redor.

        Parameters
        ----------
        channel_depths : list of float, opcional
            Profundidades MD centrais dos canais de cimento (m; padrão
            `[1300.0, 1700.0, 2200.0]`). Fisicamente dentro de
            `[depth_top, depth_bottom]`.
        channel_widths : list of float, opcional
            Larguras espaciais de cada canal (m, `> 0`; padrão `[5.0, 8.0, 3.0]`).
            O resfriamento principal e o DAS atuam na janela
            `[z_chan - w_chan / 2, z_chan + w_chan / 2]`.
        start_time_s : float
            Instante de início do fluxo pelos canais (s, `>= 0`; padrão `300.0` s).
        flow_duration_s : float
            Duração do fluxo (s, `> 0`; padrão `1800.0` s = 30 min). Define a
            rampa linear `progress = (t - start_time_s) / flow_duration_s`.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade sintética),
            `'signature_type'` (`EventSignatureType.CEMENT_CHANNELING`) e
            `'parameters'` (`dict` com `channel_depths_m`, `channel_widths_m` e
            `flow_duration_s`, mais as chaves de gauge quando aplicável).

        Notes
        -----
        - Dentro da largura `w_chan`, o resfriamento atinge `-25.0 * progress` °C
          e o DAS recebe ruído branco `2e-4 * progress * N(0, 1)`. Adicionalmente,
          um halo térmico gaussiano de extensão fixa `channel_extension = 50.0` m
          (`±50` m em torno de `z_chan`, `sigma_z = 25` m) adiciona resfriamento
          de `-10.0 * progress` °C a todo o perfil de profundidades.
        - A máscara `z_ext_mask` (`±50` m) é calculada no laço, mas não utilizada
          para restringir `distance_factor` (variável morta do código legado).
        - As listas são combinadas via `zip` (número de canais simulados =
          `min(len(channel_depths), len(channel_widths))`), sem validação de
          dimensão. `start_time_s` não é salvo em `parameters`, e as anomalias
          desaparecem abruptamente após `flow_duration_s`, sem relaxamento térmico.
        """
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
                    z_mask = (self.depth >= z_chan - w_chan / 2) & (self.depth <= z_chan + w_chan / 2)
                    temp_profile[z_mask] += progress * (-25.0)
                    das_data[i, z_mask] += progress * 2e-4 * self._rng.standard_normal(np.sum(z_mask))
                    channel_extension = 50.0
                    distance_factor = np.exp(-0.5 * ((self.depth - z_chan) / (channel_extension / 2)) ** 2)
                    temp_profile += progress * (-10.0) * distance_factor
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.CEMENT_CHANNELING,
            {
                "channel_depths_m": channel_depths,
                "channel_widths_m": channel_widths,
                "flow_duration_s": flow_duration_s,
            },
        )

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
            Assinatura com `dts` (`np.ndarray` 2D `float64` `(n_t, n_z)` em °C,
            com resfriamento de injeção de até `-25.0` °C na banda e relaxamento
            exponencial pós-shut-in), `das` (`np.ndarray` 2D `float64` `(n_t, n_z)`
            em unidade sintética, amplitude `2e-3` entre hit e shut-in),
            `signature_type` (`EventSignatureType.FRAC_INTERFERENCE`), `parameters`
            (`dict` com `perf_depth_m`, `hit_depth_m`, `hit_time_s`, `shutin_time_s`,
            `gauge_length_m`, `dt_s`, `dx_m`, `sampling_rate_hz`, amplitudes,
            largura esperada da banda e flags) e, apenas nesta assinatura,
            `strain` (µε), `strain_rate` (µε/s), `metadata` e `ground_truth`.

        Raises
        ------
        ValueError
            Se a grade temporal/espacial for insuficiente ou os instantes/profundidade
            estiverem fora de ordem ou fora do domínio do poço.
        """
        if self.n_t < 16 or self.n_z < 5:
            raise ValueError(
                f"generate_frac_interference requer n_t >= 16 e n_z >= 5; " f"recebido n_t={self.n_t}, n_z={self.n_z}"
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
            float(strain_noise_ustrain) if strain_noise_ustrain is not None else (0.0005 * amp if amp > 0.0 else 0.001)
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
            z_ridge = z_ini + (z_fim_ant - z_ini) * (self.time[i_a0 : i_a1 + 1] - t_a0) / max(  # noqa: E203
                t_a1 - t_a0, dt_s
            )
            rate[i_a0 : i_a1 + 1] += (0.5 * band_rate) * np.exp(  # noqa: E203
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
        rate += (
            (2.0 * band_rate)
            * bump[:, None]
            * np.exp(-0.5 * ((self.depth[None, :] - perf_depth) / (0.35 * gauge)) ** 2)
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
            esperados.append("heart_shape")
        if include_band:
            esperados.append("convergence_band")
        if include_blue_wings:
            esperados.append("blue_wings")
        if include_break_line and include_band and n_band >= 3:
            esperados.append("break_line")
        if include_shutin_reversal and include_band:
            esperados.append("post_shutin_reversal")
        if include_antenna:
            esperados.append("antenna")

        flags = {
            "include_heart": bool(include_heart),
            "include_antenna": bool(include_antenna),
            "include_break_line": bool(include_break_line),
            "include_shutin_reversal": bool(include_shutin_reversal),
            "include_blue_wings": bool(include_blue_wings),
            "include_band": bool(include_band),
        }
        shutin_efetivo = float(shutin_time_s) if include_shutin_reversal else None

        sig = self._finalize(
            dts_data,
            das_data,
            EventSignatureType.FRAC_INTERFERENCE,
            {
                "perf_depth_m": perf_depth,
                "hit_depth_m": perf_depth,
                "hit_time_s": hit_time_s,
                "shutin_time_s": shutin_efetivo,
                "gauge_length_m": gauge,
                "dt_s": dt_s,
                "dx_m": dx_m,
                "sampling_rate_hz": 1.0 / dt_s,
                "strain_amplitude_ustrain": amp,
                "strain_noise_ustrain": float(ruido_ustrain),
                "expected_band_width_m": expected_band_width_m,
                **flags,
            },
        )
        sig["strain"] = strain
        sig["strain_rate"] = strain_rate
        sig["metadata"] = {
            "dt_s": dt_s,
            "dx_m": dx_m,
            "gauge_length_m": gauge,
            "shutin_time_s": shutin_efetivo,
        }
        sig["ground_truth"] = {
            "expected_patterns": esperados,
            "hit_time_s": hit_time_s,
            "hit_depth_m": perf_depth,
            "hit_channel": int(c_perf),
            "hit_depth_rel_m": float(c_perf * dx_m),
            "shutin_time_s": shutin_efetivo,
            "injection_start_s": t_inj_inicio,
            "band_top_md": band_top_md,
            "band_bottom_md": band_bottom_md,
            "band_width_m": expected_band_width_m,
            "gauge_length_m": gauge,
            "antenna_time_s": ant_time_mean,
            "antenna_depth_m": ant_depth_mean,
            "flags": flags,
        }
        return sig

    # --- 17. Water Breakthrough (Fase 9 / CL-12) ---
    def generate_water_breakthrough(
        self, depth_center_m=1500.0, cluster_width_m=40.0, delta_t_c=-8.0, producao_ramp=None, snr_db=30.0
    ):
        """Gera a assinatura térmica de avanço de água (water breakthrough).

        Poço produtor com chegada de água mais fria: cluster térmico centrado
        em ``depth_center_m`` cuja amplitude cresce ao longo do tempo (rampa
        de ``0`` até ``delta_t_c``, tipicamente negativo em °C). A anomalia é
        modelada em **dipolo**: um núcleo frio (água invadindo a zona) com
        meia-largura ``cluster_width_m / 4`` e um halo térmico oposto nas
        bordas do cluster (amplitude ``0.6 × |delta_t_c|``, mesmo sinal do
        contrário — modelagem simplificada do aquecimento compensador por
        estrangulamento/JT). O halo mantém o mediano espacial estável e
        satisfaz o critério de persistência de desvio positivo da
        ``WaterBreakthroughRule`` do motor C++20 (Fase 9/CL-12, F-04), de
        modo que a assinatura dispara o evento ``water_breakthrough`` ao
        passar por ``InferenceEngine.infer``. A extensão total do dipolo é
        ``cluster_width_m`` (a razão ΔT/X_f reportada usa o cluster inteiro).

        Parameters
        ----------
        depth_center_m : float
            Profundidade MD do centro do cluster [m; padrão `1500.0`],
            fisicamente dentro de `[depth_top, depth_bottom]`.
        cluster_width_m : float
            Largura total do cluster (núcleo + halo) [m, `> 0`; padrão `40.0`].
        delta_t_c : float
            Amplitude da anomalia do núcleo no fim da rampa [°C; padrão
            `-8.0`, tipicamente `< 0` (água mais fria)]. O halo usa o sinal
            oposto com magnitude `0.6 × |delta_t_c|`.
        producao_ramp : float, optional
            Fração da duração da aquisição ao longo da qual a amplitude rampa
            de 0 até ``delta_t_c`` (em seguida permanece saturada). Aceita
            `0 < producao_ramp <= 1`; `None` (padrão) rampa sobre a primeira
            metade (`0.5`) e satura na segunda.
        snr_db : float
            Razão sinal-ruído do ruído gaussiano adicionado ao DTS [dB;
            padrão `30.0`], relativa à potência do campo de anomalia (não ao
            baseline geotérmico). `None` desativa o ruído.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em
            °C — baseline uniforme + dipolo rampado + ruído), `'das'`
            (zeros — sem resposta DAS nesta assinatura), `'signature_type'`
            (`EventSignatureType.WATER_BREAKTHROUGH`) e `'parameters'`
            (`depth_center_m`, `cluster_width_m`, `delta_t_c`,
            `producao_ramp` efetiva e `snr_db`).

        Notes
        -----
        - **Baseline uniforme:** a ``WaterBreakthroughRule`` mede o desvio de
          cada canal contra o mediano espacial do próprio traço (port da
          feature ML ``delta_T_over_xf``). Um perfil geotérmico em rampa
          geraria desvios de borda maiores que o cluster e mascararia o
          evento, então esta assinatura usa um baseline espacialmente
          constante (temperatura de referência no centro do cluster, °C) em
          vez de `_get_baseline()`.
        - Determinístico via ``self._rng`` (seed do construtor): a mesma seed
          reproduz o mesmo array, e chamadas consecutivas consomem o estado
          do gerador local (padrão da classe).
        - O ruído é dimensionado pela potência média do campo de anomalia,
          de modo que o ``snr_db`` reflita a detectabilidade do cluster, e
          não a do baseline (cuja potência dominaría o cálculo).
        """
        if not np.isfinite(depth_center_m):
            raise ValueError(f"depth_center_m deve ser finito, recebido {depth_center_m!r}")
        if not np.isfinite(cluster_width_m) or cluster_width_m <= 0.0:
            raise ValueError(f"cluster_width_m deve ser finito e > 0, recebido {cluster_width_m!r}")
        if not np.isfinite(delta_t_c) or delta_t_c == 0.0:
            raise ValueError(f"delta_t_c deve ser finito e != 0, recebido {delta_t_c!r}")
        if producao_ramp is None:
            fracao_ramp = 0.5
        else:
            fracao_ramp = float(producao_ramp)
            if not np.isfinite(fracao_ramp) or not 0.0 < fracao_ramp <= 1.0:
                raise ValueError(f"producao_ramp deve ser None ou 0 < frac <= 1, recebido {producao_ramp!r}")
        if snr_db is not None and (not np.isfinite(snr_db) or snr_db <= 0.0):
            raise ValueError(f"snr_db deve ser None ou > 0, recebido {snr_db!r}")

        meia_largura = cluster_width_m / 2.0
        meia_nucleo = meia_largura / 2.0
        distancia = np.abs(self.depth - depth_center_m)
        mascara_nucleo = distancia <= meia_nucleo
        mascara_halo = (distancia > meia_nucleo) & (distancia <= meia_largura)
        if not np.any(mascara_nucleo) or not np.any(mascara_halo):
            raise ValueError(
                "cluster_width_m é sub-amostral para a grade espacial: o núcleo "
                "ou o halo não cobrem nenhum canal (aumente cluster_width_m ou "
                "a resolução espacial)"
            )

        t_ramp = fracao_ramp * self.acq.duration_s
        rampa = np.minimum(1.0, self.time / max(t_ramp, 1e-12))

        campo = np.zeros((self.n_t, self.n_z))
        campo[:, mascara_nucleo] += (delta_t_c * rampa)[:, None]
        campo[:, mascara_halo] += (-0.6 * delta_t_c * rampa)[:, None]

        # Baseline espacialmente constante (ver Notes): cancela no desvio ao
        # mediano espacial que a WaterBreakthroughRule usa por traço.
        temperatura_ref = float(self.T_SURFACE + self.T_GRADIENT * depth_center_m)
        dts = temperatura_ref + campo
        if snr_db is not None:
            potencia = float(np.mean(campo**2))
            if potencia > 0.0:
                desvio = np.sqrt(potencia / 10.0 ** (snr_db / 10.0))
                dts = dts + self._rng.normal(0.0, desvio, dts.shape)
        das = np.zeros((self.n_t, self.n_z))

        return {
            "dts": dts,
            "das": das,
            "signature_type": EventSignatureType.WATER_BREAKTHROUGH,
            "parameters": {
                "depth_center_m": float(depth_center_m),
                "cluster_width_m": float(cluster_width_m),
                "delta_t_c": float(delta_t_c),
                "producao_ramp": float(fracao_ramp),
                "snr_db": None if snr_db is None else float(snr_db),
            },
        }

    # --- 18. FIP Pressurization (Fase 9 / CL-12) ---
    def generate_fip_pressurization(
        self,
        p_q_mpa=None,
        q_break_m3_min=4.0,
        pre_slope_mpa_per_m3min=1.2,
        post_slope_mpa_per_m3min=3.0,
        n_pontos=200,
        ruido_mpa=0.0,
    ):
        """Gera séries sintéticas pressão [MPa] × vazão [m³/min] com FIP conhecida.

        Curva de pressurização de poço com quebra de inclinação ("joelho") em
        ``q_break_m3_min``: antes do joelho a reta descreve a resposta elástica
        (``pre_slope_mpa_per_m3min``); depois, a propagação hidráulica com
        inclinação maior (``post_slope_mpa_per_m3min``). Serve de entrada para
        a regra FIP do motor (``InferenceEngine.infer(..., pressao_mpa=...,
        vazao_m3_min=...)``) e para o ``DetectorFIP``. Não modela temperatura
        (°C): diferente dos demais geradores, o dict de saída **não** contém
        as chaves `'dts'`, `'das'`, `'signature_type'` nem `'parameters'`.

        Parameters
        ----------
        p_q_mpa : float, optional
            Pressão de base no início da curva [MPa; padrão `20.0` quando
            `None`]. O joelho fica em ``p_q_mpa + pre_slope × q_break``.
        q_break_m3_min : float
            Vazão do joelho da quebra de inclinação [m³/min, `> 0`; padrão
            `4.0`]. A grade de vazão cobre `[0, 2 × q_break]` (metade dos
            pontos antes do joelho, metade depois).
        pre_slope_mpa_per_m3min : float
            Inclinação da reta elástica antes do joelho [MPa por m³/min;
            padrão `1.2`].
        post_slope_mpa_per_m3min : float
            Inclinação da reta de propagação após o joelho [MPa por m³/min;
            padrão `3.0`].
        n_pontos : int
            Número de pontos das séries (inteiro `>= 11` — mínimo da regra
            FIP para 2 segmentos com 5 pontos cada; padrão `200`).
        ruido_mpa : float
            Desvio-padrão do ruído gaussiano adicionado à pressão [MPa;
            padrão `0.0` = sem ruído]. Quando `> 0`, o ruído é sorteado de
            ``self._rng`` (determinístico pela seed do construtor).

        Returns
        -------
        dict
            Dicionário com `'pressao_mpa'` (`np.ndarray` 1D `float64` [MPa]),
            `'vazao_m3_min'` (`np.ndarray` 1D `float64` [m³/min]),
            `'fip_esperado_mpa'` (float [MPa] — valor no joelho pela mesma
            convenção do C++: média das ordenadas das duas retas em
            ``q_break``, que aqui coincide com ``p_q_mpa + pre_slope ×
            q_break``) e `'q_joelho_esperado'` (float [m³/min]).

        Notes
        -----
        - Determinístico: com ``ruido_mpa = 0`` as séries são exatas (o ajuste
          de 2 segmentos devolve R² = 1); com ruído, a mesma seed do
          construtor reproduz as mesmas séries.
        """
        base = 20.0 if p_q_mpa is None else float(p_q_mpa)
        if not np.isfinite(base):
            raise ValueError(f"p_q_mpa deve ser finito, recebido {p_q_mpa!r}")
        if not np.isfinite(q_break_m3_min) or q_break_m3_min <= 0.0:
            raise ValueError(f"q_break_m3_min deve ser finito e > 0, recebido {q_break_m3_min!r}")
        if not np.isfinite(pre_slope_mpa_per_m3min) or not np.isfinite(post_slope_mpa_per_m3min):
            raise ValueError("pre_slope_mpa_per_m3min e post_slope_mpa_per_m3min devem ser finitos")
        n_pontos = int(n_pontos)
        if n_pontos < 11:
            raise ValueError(f"n_pontos deve ser >= 11 (mínimo da regra FIP), recebido {n_pontos}")
        if not np.isfinite(ruido_mpa) or ruido_mpa < 0.0:
            raise ValueError(f"ruido_mpa deve ser finito e >= 0, recebido {ruido_mpa!r}")

        vazao = np.linspace(0.0, 2.0 * q_break_m3_min, n_pontos)
        pressao = np.where(
            vazao <= q_break_m3_min,
            base + pre_slope_mpa_per_m3min * vazao,
            base + pre_slope_mpa_per_m3min * q_break_m3_min + post_slope_mpa_per_m3min * (vazao - q_break_m3_min),
        )
        if ruido_mpa > 0.0:
            pressao = pressao + self._rng.normal(0.0, ruido_mpa, pressao.shape)

        return {
            "pressao_mpa": pressao.astype(np.float64),
            "vazao_m3_min": vazao.astype(np.float64),
            "fip_esperado_mpa": float(base + pre_slope_mpa_per_m3min * q_break_m3_min),
            "q_joelho_esperado": float(q_break_m3_min),
        }

    # --- 19. Fratura Hidráulica KGD (Fase 8, geomecânica acoplada) ---
    def generate_hydraulic_fracture_kgd(
        self,
        regime="tenacidade",
        e_pascal=20e9,
        poisson=0.20,
        k1c_pam_sqrt=1.5e6,
        viscosidade_pa_s=0.002,
        vazao_m3_s=0.05,
        altura_m=30.0,
        tempo_total_s=600.0,
        snr_db=25.0,
    ):
        """Gera a assinatura de fratura hidráulica KGD (Fase 8, geomecânica).

        Acoplamento com o propagador geomecânico KGD lumped do núcleo C++20
        (Fase 8): obtém a trajetória do half-length L(t) por
        ``alakoro.processing.geomecanica.propaga_fratura_kgd`` e sintetiza um
        campo DAS/strain cujo envelope segue a banda da fratura — a posição da
        frente de propagação e o espalhamento da banda crescem com L(t) ao
        longo do tempo. O sinal é determinístico; apenas o ruído é sorteado
        de ``self._rng`` (determinístico pela seed do construtor).

        Generates the KGD hydraulic-fracture signature (Phase 8): a DAS/strain
        band whose front position and spreading follow the geomechanical KGD
        half-length L(t) from `propaga_fratura_kgd`.

        Parameters
        ----------
        regime : str
            Vértice de regime do propagador: 'tenacidade' (L ∝ t^{2/3}) ou
            'viscosidade' (L ∝ t^{4/5}; padrão 'tenacidade').
        e_pascal : float
            Módulo de Young da formação [Pa; padrão `20e9` = 20 GPa].
        poisson : float
            Coeficiente de Poisson ν [adimensional, `0 <= ν < 0.5`; padrão
            `0.20`].
        k1c_pam_sqrt : float
            Tenacidade K_IC [Pa·m^{1/2}; padrão `1.5e6` = 1.5 MPa·m^0.5].
        viscosidade_pa_s : float
            Viscosidade do fluido [Pa·s; padrão `0.002` = 2 cP].
        vazao_m3_s : float
            Vazão TOTAL de injeção nas duas asas [m³/s; padrão `0.05`].
        altura_m : float
            Altura constante H da fratura [m; padrão `30.0`].
        tempo_total_s : float
            Horizonte da propagação L(t) [s, `> 0`; padrão `600.0`]. A
            trajetória é reamostrada na grade temporal da aquisição
            (`self.time`); instantes além do horizonte ficam no valor final.
        snr_db : float
            Razão sinal-ruído do ruído branco adicionado dentro da banda DAS
            [dB, `>= 0`; padrão `25.0`]. O ruído é sorteado de ``self._rng``.

        Returns
        -------
        dict
            Dicionário com `'dts'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em
            °C — zona resfriada ao redor do poço com largura ∝ L(t)),
            `'das'` (`np.ndarray` 2D `float64` `(n_t, n_z)` em unidade
            sintética — envelope gaussiano cuja frente acompanha L(t) com
            ruído branco na banda), `'signature_type'`
            (`EventSignatureType.HYDRAULIC_FRACTURE_KGD`) e `'parameters'`
            (`dict` com os parâmetros de entrada e as trajetórias
            `frac_half_length_m` [m] e `frac_net_pressure_pa` [Pa], mais as
            chaves de gauge quando aplicável).

        Raises
        ------
        RuntimeError
            Se o módulo geomecânico (`alakoro.processing.geomecanica`) não
            estiver disponível (instalação incompleta).
        ValueError
            Se os parâmetros do propagador forem inválidos (faixas em
            `propaga_fratura_kgd`) ou `snr_db` não for finito e >= 0.

        Notes
        -----
        - Determinístico: mesma seed do construtor → mesmos arrays; apenas o
          ruído consome o estado de ``self._rng``.
        - A banda DAS ocupa uma asa simétrica em torno do centro do trecho
          monitorado (`0.5·(depth[0] + depth[-1])`) com envelope gaussiano
          centrado na frente propagada; a largura do envelope cresce com L(t).
        """
        try:
            from alakoro.processing.geomecanica import (
                propaga_fratura_kgd as _propaga_fratura_kgd,
            )
        except ImportError as exc:  # pragma: no cover - instalação incompleta
            raise RuntimeError(
                "generate_hydraulic_fracture_kgd requer o módulo "
                "'alakoro.processing.geomecanica' (camada Python da Fase 8); "
                "verifique a instalação do pacote alakoro-fibersense."
            ) from exc

        if not np.isfinite(snr_db) or snr_db < 0.0:
            raise ValueError(f"snr_db deve ser finito e >= 0, recebido {snr_db!r}")

        propagacao = _propaga_fratura_kgd(
            regime=regime,
            e_pascal=e_pascal,
            poisson=poisson,
            k1c_pam_sqrt=k1c_pam_sqrt,
            viscosidade_pa_s=viscosidade_pa_s,
            vazao_m3_s=vazao_m3_s,
            altura_m=altura_m,
            tempo_total_s=float(tempo_total_s),
            n_passos=600,
            n_x=128,
        )

        # Reamostra L(t) e p_net(t) na grade temporal da aquisição.
        tempos_prop = np.asarray(propagacao["tempos_s"], dtype=np.float64)
        L_t = np.interp(self.time, tempos_prop, np.asarray(propagacao["comprimento_m"], dtype=np.float64))
        p_net_t = np.interp(self.time, tempos_prop, np.asarray(propagacao["pressao_net_pa"], dtype=np.float64))

        z_centro = 0.5 * (self.depth[0] + self.depth[-1])
        amp_das = 2.0e-3  # amplitude de pico do envelope DAS [unidade sintética]
        resfriamento = -15.0  # resfriamento da zona fracturada [°C]
        fator_ruido = amp_das * 10.0 ** (-float(snr_db) / 20.0)

        # Limita a frente ao trecho monitorado (uma asa de extensão máxima).
        extensao = self.depth[-1] - self.depth[0]
        L_t = np.minimum(L_t, 0.5 * extensao)

        dts_data, das_data = self._init_arrays()
        baseline = self._get_baseline()
        for i, L_i in enumerate(L_t):
            temp_profile = baseline.copy()
            if L_i > 0.0:
                # Envelope gaussiano da banda: frente em z_centro + L_i,
                # espalhamento proporcional a L_i (mínimo: 2 canais).
                sigma = max(0.15 * L_i, 2.0 * self.well.dx_m)
                envelope = amp_das * np.exp(-0.5 * ((self.depth - (z_centro + L_i)) / sigma) ** 2)
                # Limita a banda à região fracturada (poço → frente).
                envelope[self.depth > z_centro + L_i + 3.0 * sigma] = 0.0
                envelope[self.depth < z_centro] = 0.0
                das_data[i, :] = envelope
                banda = envelope != 0.0
                if np.any(banda):
                    das_data[i, banda] += fator_ruido * self._rng.standard_normal(int(np.count_nonzero(banda)))
                # Zona resfriada ao redor do poço, largura ∝ L(t).
                sigma_t = max(0.4 * L_i, 2.0 * self.well.dx_m)
                zona = (self.depth >= z_centro) & (self.depth <= z_centro + L_i)
                temp_profile[zona] += resfriamento * np.exp(-0.5 * ((self.depth[zona] - z_centro) / sigma_t) ** 2)
            dts_data[i, :] = temp_profile

        return self._finalize(
            dts_data,
            das_data,
            EventSignatureType.HYDRAULIC_FRACTURE_KGD,
            {
                "regime": str(propagacao["metadados"]["regime"]),
                "e_pascal": float(e_pascal),
                "poisson": float(poisson),
                "k1c_pam_sqrt": float(k1c_pam_sqrt),
                "viscosidade_pa_s": float(viscosidade_pa_s),
                "vazao_m3_s": float(vazao_m3_s),
                "altura_m": float(altura_m),
                "tempo_total_s": float(tempo_total_s),
                "snr_db": float(snr_db),
                "frac_half_length_m": L_t.astype(np.float64),
                "frac_net_pressure_pa": p_net_t.astype(np.float64),
            },
        )
