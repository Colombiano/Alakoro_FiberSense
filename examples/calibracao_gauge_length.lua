-- Alakoro FiberSense — Calibração da Deconvolução de Gauge Length (CL-10)
-- =========================================================================
--
-- Uso:
--   from alakoro.processing.calibration import carrega_calibracao_lua, aplica_calibracao
--   from alakoro.processing.advanced_processors import GaugeLengthCompensator
--
--   cal = carrega_calibracao_lua("examples/calibracao_gauge_length.lua")
--   compensador = GaugeLengthCompensator()
--   aplica_calibracao(compensador, cal)
--   patch_deconv = compensador.apply(patch)  -- usa patch.attrs['gauge_length_m']
--
-- Modelo físico (Dean, Cuny & Hartog, 2017, Geophys. Prospect. 65:184–193;
-- Shragge et al., 2022; Chen, Leung & van der Baan, 2024):
--   O interrogador φ-OTDR mede a média espacial boxcar da deformação sobre L_G
--   (primeiro nulo espectral em kx = 2π/L_G, comprimento de onda mínimo = L_G).
--   A deconvolução resolve min_x ||A x - y||² + λ ||D_p x||² no domínio da FFT
--   com reflexão simétrica nas bordas.

return {
  thresholds = {
    -- Peso λ da regularização na grade de canais (adimensional, relativo a Δz).
    -- λ = 0.3 (padrão) equilibra restauração da banda passante e supressão de
    -- ruído junto aos nulos espectrais. Reduzir λ (ex.: 0.05–0.10) recupera mais
    -- amplitude em dados limpos; aumentar (ex.: 0.5–1.0) suaviza dados ruidosos.
    regularization = 0.3,

    -- Ordem p do operador D_p: 0 (Wiener, encolhe o nível DC), 1 (primeira
    -- diferença — preserva DC e limita ruído de alta frequência) ou 2 (segunda
    -- diferença — exige λ maior, ex.: >= 0.3, para não amplificar perto dos nulos).
    diff_order = 1,

    -- Método: "tikhonov" (deconvolução regularizada) ou "unsharp" (legado).
    method = "tikhonov",
  },
}
