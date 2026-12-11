-- Alakoro FiberSense — Calibração de morfologia de fraturamento em strain (CL-09)
--
-- Uso:
--   from alakoro.processing.calibration import carrega_calibracao_lua, aplica_calibracao
--   from alakoro.processing import FractureSignatureDetector
--
--   cal = carrega_calibracao_lua("examples/calibracao_fracture_morphology.lua")
--   detector = FractureSignatureDetector()
--   aplica_calibracao(detector, cal)
--
-- Os sete atributos abaixo correspondem exatamente aos atributos de classe de
-- `FractureSignatureDetector` (alakoro/processing/fracture_signature_detection.py)
-- e são convertidos a cada chamada para `FractureMorphologyConfig` no núcleo C++20.
-- O campo de entrada é strain geomecânico arbitrário (ex.: µε), NÃO temperatura.

return {
  thresholds = {
    -- Confiança mínima [0, 1] para emitir uma detecção.
    -- Faixa plausível: 0,25–0,60 (aumentar reduz falsos positivos em campo ruidoso).
    min_confidence = 0.35,

    -- SNR mínimo adimensional sobre o piso de ruído robusto (MAD / 2ª diferença).
    -- Faixa plausível: 3,0–8,0 (4,5 é o equilíbrio padrão para ruído gaussiano).
    min_snr = 4.5,

    -- Largura mínima da banda de convergência como razão adimensional de gauge_length_m.
    -- Faixa plausível: 0,25–0,60 (0,35 × 5 m = 1,75 m para gauge de 5 m).
    convergence_width_min_ratio = 0.35,

    -- Largura máxima da banda de convergência como razão adimensional de gauge_length_m.
    -- Faixa plausível: 2,0–4,0 (3,0 × 5 m = 15,0 m para gauge de 5 m).
    convergence_width_max_ratio = 3.0,

    -- Resíduo RMS máximo do ajuste linear do ridge oblíquo da antena, em metros [m].
    -- Faixa plausível: 0,5–3,0 m (o núcleo C++ aplica piso de 2·dx_m).
    antenna_max_rms_residual_m = 2.0,

    -- SNR mínimo adimensional das taxas médias pré/pós-shut-in na reversão global.
    -- Faixa plausível: 2,5–6,0 (médias temporais já reduzem o ruído por √N).
    shutin_reversal_min_snr = 3.5,

    -- Raio inteiro da suavização temporal de dε/dt, em amostras (traces) [inteiro >= 0].
    -- Janela resultante: 2·smoothing + 1 traces (1 → 3 traces; 0 desativa a suavização).
    smoothing = 1,
  },
}
