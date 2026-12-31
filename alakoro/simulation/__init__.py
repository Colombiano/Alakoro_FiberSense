"""Módulo de Simulação de Assinaturas Canônicas DFOS / Simulation Module.

Sintetiza assinaturas sintéticas de poços de petróleo e gás monitorados por
fibra óptica distribuída (DTS, DAS/LF-DAS e strain geomecânico), cobrindo as
15 assinaturas canônicas originais (M15), a assinatura estendida de
interferência de fraturamento (`FRAC_INTERFERENCE`, CL-09), a de avanço de
água (`WATER_BREAKTHROUGH`, Fase 9/CL-12) e a de fratura hidráulica KGD
acoplada à geomecânica (`HYDRAULIC_FRACTURE_KGD`, Fase 8).

**Exportações:**

- `SignatureGenerator`: gerador das 18 assinaturas tipadas (`generate_*`,
  incluindo as séries pressão × vazão da FIP), com ruído
  gaussiano determinístico (`seed`), perfil geotérmico de referência e filtro
  espacial opcional de comprimento de gauge (CL-10).
- `WellGeometry`: dataclass da grade espacial do poço (`depth_top`,
  `depth_bottom`, `n_channels`, `channel_spacing`, `depth_array` e `dx_m`).
- `AcquisitionConfig`: dataclass dos parâmetros de aquisição (`duration_s`,
  `trace_interval_s`, `sampling_rate_hz`, `spatial_resolution_m`,
  `gauge_length_m`, `apply_gauge_filter`, `gauge_filter_kind`,
  `gauge_sigma_ratio` e `n_time_samples`).
- `EventSignatureType`: enum das 18 assinaturas canônicas (`code`, `pt`, `en`).
- `SurveyPhaseType`: enum das 12 fases operacionais de levantamento/intervenção
  (`pt`, `en`).

**Convenção de shapes e unidades:**

Todos os arrays temporais 2D retornados por `SignatureGenerator` (`dts`, `das`
e, em `FRAC_INTERFERENCE`, `strain` e `strain_rate`) têm shape
`(n_times, n_channels)` em `float64`, onde `n_times` é o número de traços
temporais (`np.arange(0, duration_s, trace_interval_s)`) e `n_channels` é o
número de canais espaciais da fibra (`WellGeometry.n_channels`). O eixo 0 é
sempre o tempo (`time`, em s) e o eixo 1 é sempre a profundidade (`depth`, em m):

- `dts`: temperatura em °C (perfil geotérmico + perturbações + ruído).
- `das`: amplitude sintética / rad equivalente (não calibrada entre geradores).
- `strain`: deformação geomecânica em µε; `strain_rate`: taxa em µε/s (apenas
  em `generate_frac_interference`).
"""

from .signature_generator import (
    SignatureGenerator,
    WellGeometry,
    AcquisitionConfig,
    EventSignatureType,
    SurveyPhaseType,
)

__all__ = [
    "SignatureGenerator",
    "WellGeometry",
    "AcquisitionConfig",
    "EventSignatureType",
    "SurveyPhaseType",
]
