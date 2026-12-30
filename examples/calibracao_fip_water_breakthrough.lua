-- Alakoro FiberSense — Calibração de FIP e water breakthrough (Fase 9 / CL-12)
--
-- Uso:
--   from alakoro.processing.calibration import carrega_calibracao_lua, aplica_calibracao
--   from alakoro.processing import DetectorFIP
--   from alakoro.ontology import InferenceEngine
--
--   cal = carrega_calibracao_lua("examples/calibracao_fip_water_breakthrough.lua")
--   detector = DetectorFIP()
--   aplica_calibracao(detector, cal)   # min_pontos_segmento/confianca_minima
--   engine = InferenceEngine()
--   aplica_calibracao(engine, cal)     # limiar_delta_t_xf/fip_confianca_minima
--
-- Os atributos abaixo correspondem exatamente aos atributos de classe de
-- `DetectorFIP` (alakoro/processing/fip_detector.py) e do `InferenceEngine`
-- da ontologia (alakoro/ontology/inference_engine.py), aplicados genericamente
-- por introspecção via `aplica_calibracao`. As unidades seguem o SI de
-- engenharia de petróleo: pressão [MPa], vazão [m³/min], razão térmica [°C/m].

return {
  thresholds = {
    -- Limiar da razão ΔT/X_f para emitir o evento water breakthrough [°C/m].
    -- Espelha WaterBreakthroughRule::limiar_padrao_dc_m (0.1) do núcleo C++;
    -- no Python vale para pós-processo (o C++ embute o default).
    -- Faixa plausível: 0,05–0,30 (subir reduz falsos positivos em DTS ruidoso).
    limiar_delta_t_xf = 0.12,

    -- Confiança mínima do ajuste de 2 segmentos para emitir o evento FIP [0, 1].
    -- Espelha FIPRule::confianca_minima (0.3) do núcleo C++; no Python vale
    -- para o pós-processo do DetectorFIP e espelhamento do InferenceEngine.
    -- Faixa plausível: 0,20–0,60 (0,3 é o equilíbrio padrão da auditoria F-03).
    fip_confianca_minima = 0.35,

    -- Mínimo de pontos por segmento do ajuste piecewise-linear da FIP [inteiro >= 2].
    -- Consumido pelo DetectorFIP (delega ao binding detect_fip_d do C++20,
    -- que exige n >= 2*min_pontos_segmento + 1 pontos na série P × Q).
    -- Faixa plausível: 3–10 (5 é o padrão; subir suaviza joelhos espúrios).
    min_pontos_segmento = 6,
  },
}
