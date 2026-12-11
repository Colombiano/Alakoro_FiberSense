Assinaturas Canônicas / Canonical Signatures
===========================================

Visão Geral / Overview
----------------------

O Alakoro FiberSense implementa **15 assinaturas canônicas originais** que cobrem as principais operações de monitoramento de poço de petróleo e gás usando fibra óptica distribuída (DFOS). A partir da CL-09, há ainda **1 assinatura estendida** (`FRAC_INTERFERENCE`, código `frac_interference`), totalizando **16 membros** em `EventSignatureType`.

**Alakoro FiberSense implements the original 15 canonical signatures covering the main oil and gas well monitoring operations using distributed fiber optic sensing (DFOS). Since CL-09, it also provides 1 extended signature (`FRAC_INTERFERENCE`, code `frac_interference`), for a total of 16 members in `EventSignatureType`.**

Categorias / Categories
-----------------------

Fluxo e Pressão / Flow and Pressure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1. **Joule-Thomson** — Interface gás/óleo / Gas/oil interface
2. **Slope Velocity** — Rastreamento de fluxo / Flow tracking
3. **Warm-Back** — Recuperação térmica / Thermal recovery
4. **Slugging Cycle** — Ciclo de slugging / Slugging cycle

Válvulas e Vazamentos / Valves and Leaks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

5. **Valve Chatter** — Chatter de válvula / Valve chatter
6. **Leak Path** — Vazamento tubing↔ânulo / Tubing↔annulus leak
7. **GLV Bellow Rupture** — Fole furado de GLV / GLV bellow rupture

Fraturamento / Fracturing
^^^^^^^^^^^^^^^^^^^^^^^^^

8. **Perforation Effectiveness** — Efetividade de canhoneio / Perforation effectiveness
9. **Frac Screen-out** — Embuchamento de fratura / Fracture screen-out
10. **Proppant Distribution** — Distribuição de propante / Proppant distribution
11. **Frac Height Growth** — Crescimento de altura / Fracture height growth

Cimentação / Cementing
^^^^^^^^^^^^^^^^^^^^^^

12. **Cement Bond Evaluation** — Avaliação de cimentação / Cement bond evaluation
13. **Re-Cementing Assessment** — Avaliação de recimentação / Re-cementing assessment
14. **Zonal Crossflow** — Fluxo cruzado zonal / Zonal crossflow
15. **Cement Channeling** — Canalização de cimento / Cement channeling

Assinatura Estendida (CL-09) / Extended Signature (CL-09)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

16. **Fracture Interference** — Padrões morfológicos em strain geomecânico (`strain`/`strain_rate`) / Fracture interference patterns in geomechanical strain (`strain`/`strain_rate`)

Parâmetros Físicos / Physical Parameters
----------------------------------------

Gradiente Geotérmico / Geothermal Gradient
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   T_GRADIENT = 0.03  # °C/m (padrão / default)
   T_SURFACE = 20.0   # °C (temperatura superficial / surface temperature)

Ruído / Noise
^^^^^^^^^^^^^^

.. code-block:: python

   SNR_DTS = 25.0  # dB (temperatura / temperature)
   SNR_DAS = 20.0  # dB (acústica / acoustic)

Filtro Espacial de Gauge Length (CL-10) / Gauge Length Spatial Filter (CL-10)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

O interrogador φ-OTDR mede a média espacial da deformação sobre o *gauge length* ``L_G`` (tipicamente 5–10 m), atuando como um filtro passa-baixa que atenua eventos menores que ``L_G`` (Dean, Cuny & Hartog, 2017; Shragge et al., 2022). Em ``AcquisitionConfig``, ``apply_gauge_filter=True`` aplica essa suavização espacial ao array ``das`` antes da adição de ruído (``dts``, ``strain`` e ``strain_rate`` não são alterados):

- ``gauge_filter_kind="boxcar"`` (padrão quando ativo): média móvel física de largura ``round(L_G / dx_m)`` canais (``scipy.ndimage.uniform_filter1d``, borda reflexiva).
- ``gauge_filter_kind="gaussian"``: suavização gaussiana com ``σ = gauge_sigma_ratio × L_G`` (padrão ``gauge_sigma_ratio = 0.5``, i.e., ``σ ≈ L_G / 2``).
- O padrão ``apply_gauge_filter=False`` mantém os valores legados inalterados. Quando ativo, ``parameters`` registra ``gauge_length_m``, ``gauge_filter_applied=True`` e ``gauge_filter_kind``, e ``SignatureValidator.validate_signature`` executa automaticamente os checks aditivos de resolução de gauge (também disponíveis via ``check_gauge_resolution=True``).
- Para restaurar amplitude e bordas na banda passante (``|kx| < 2π/L_G``) sem amplificar ruído nos nulos espectrais, use ``alakoro.processing.advanced_processors.gauge_length_compensation`` (deconvolução de Tikhonov em C++20, com limite físico de resolução ≈ ``L_G``).

.. code-block:: python

   acq = AcquisitionConfig(gauge_length_m=5.0, apply_gauge_filter=True, gauge_filter_kind="boxcar")
   gen = SignatureGenerator(well, acq, seed=42)
   sig = gen.generate_valve_chatter(valve_depth=1500.0)

Exemplo de Geração / Generation Example
---------------------------------------

.. code-block:: python

   from alakoro.simulation import SignatureGenerator, WellGeometry, AcquisitionConfig

   well = WellGeometry(depth_top=0, depth_bottom=3000, n_channels=3000)
   acq = AcquisitionConfig(sampling_rate_hz=1000, trace_interval_s=2.0, duration_s=3600)
   gen = SignatureGenerator(well, acq)

   # Gerar as 15 assinaturas canônicas originais / Generate the original 15 canonical signatures
   signatures = {
       'jt': gen.generate_joule_thomson(interface_depth=1500.0),
       'sv': gen.generate_slope_velocity(),
       'wb': gen.generate_warm_back(),
       'vc': gen.generate_valve_chatter(),
       'sc': gen.generate_slugging_cycle(),
       'lp': gen.generate_leak_path(),
       'glv': gen.generate_glv_bellow_rupture(),
       'pe': gen.generate_perforation_effectiveness(),
       'fs': gen.generate_frac_screenout(),
       'fp': gen.generate_frac_proppant_distribution(),
       'fh': gen.generate_frac_height_growth(),
       'cb': gen.generate_cement_bond_evaluation(),
       'rc': gen.generate_re_cementing_assessment(),
       'cf': gen.generate_crossflow_zonal(),
       'cc': gen.generate_cement_channeling(),
   }

Fracture Interference (CL-09)
-----------------------------

`SignatureGenerator.generate_frac_interference` gera o cenário A→B→C→D de interferência de fraturamento diretamente em strain geomecânico (µε) e taxa de strain (µε/s), sem conversão térmica de fase (não se aplica °C/rad). As 15 assinaturas canônicas originais permanecem inalteradas.

- **Estágios e flags**: `include_antenna` (antena oblíqua pré-hit, isolada com `include_heart=False, include_antenna=True`), `include_heart` (dois lóbulos convergindo para o vértice em `hit_time_s`/`perf_depth`), `include_band` (banda persistente com largura ligada a `gauge_length_m`), `include_break_line` (inversão local de sinal na injeção), `include_blue_wings` (flancos compressivos simétricos pós-hit) e `include_shutin_reversal` (reversão global do strain rate após `shutin_time_s`). Amplitude, ruído e geometria são controlados por `strain_amplitude_ustrain`, `strain_noise_ustrain`, `lobe_separation_m`, `heart_duration_s` e `wings_max_offset_m`.
- **Chaves adicionadas ao dicionário**: `strain` (`np.ndarray` float64 2D `(n_times, n_channels)`, em µε), `strain_rate` (µε/s, calculado por `compute_strain_rate(strain, dt_s)`), `metadata` (`dt_s`, `dx_m`, `gauge_length_m`, `shutin_time_s`) e `ground_truth` (`expected_patterns`, `hit_time_s`, `hit_depth_m`, `hit_channel`, `hit_depth_rel_m`, `shutin_time_s`, `injection_start_s`, `band_top_md`, `band_bottom_md`, `band_width_m`, `gauge_length_m`, `antenna_time_s`, `antenna_depth_m`, `flags`). `dts`, `das`, `parameters` e `signature_type` (`EventSignatureType.FRAC_INTERFERENCE`) continuam presentes.
- **Convenção de profundidade**: o núcleo C++ reporta `depth_md = canal × dx_m` (deslocamento relativo ao primeiro canal, pois `InferenceMetadata` não possui `depth_top_m`). `ground_truth` registra tanto o MD físico (`hit_depth_m`) quanto o deslocamento relativo (`hit_depth_rel_m`) e o índice do canal (`hit_channel`).
- **Detecção e validação**: `alakoro.processing.fracture_signature_detection` (ou `FractureSignatureDetector`) detecta os seis padrões `convergence_band`, `heart_shape`, `blue_wings`, `antenna`, `break_line` e `post_shutin_reversal`. `SignatureValidator.validate_signature` executa verificações morfológicas aditivas quando `signature_type` é `FRAC_INTERFERENCE`.

.. code-block:: python

   from alakoro.simulation import SignatureGenerator, WellGeometry, AcquisitionConfig
   from alakoro.processing import fracture_signature_detection
   from alakoro.validation import SignatureValidator

   well = WellGeometry(depth_top=1200.0, depth_bottom=1400.0, n_channels=201)
   acq = AcquisitionConfig(trace_interval_s=0.5, duration_s=120.0, gauge_length_m=5.0)
   gen = SignatureGenerator(well, acq, seed=42)
   validator = SignatureValidator(well, acq)

   sig = gen.generate_frac_interference(perf_depth=1300.0, include_antenna=True)

   relatorio = fracture_signature_detection(
       sig["strain"],
       strain_rate=sig["strain_rate"],
       dt_s=sig["metadata"]["dt_s"],
       dx_m=sig["metadata"]["dx_m"],
       gauge_length_m=sig["metadata"]["gauge_length_m"],
       shutin_time_s=sig["metadata"]["shutin_time_s"],
   )
   padroes = [p["pattern"] for p in relatorio["patterns"]]

   validacao = validator.validate_signature(sig)
   falhas = validacao["failed"]
