-- Alakoro FiberSense — Calibração MSE para Estruturas de Madeira e Mistas
-- ========================================================================
--
-- Uso:
--   from alakoro.processing.calibration import carrega_calibracao_lua
--   from alakoro.mse import MotorInferenciaMSE, configura_motor
--
--   cal = carrega_calibracao_lua("examples/calibracao_mse_madeira.lua")
--   motor = MotorInferenciaMSE()
--   configura_motor(motor, cal)
--
-- Os atributos abaixo correspondem exatamente aos atributos de classe de
-- `MotorInferenciaMSE` (alakoro/mse/inference.py). Fundamentação:
--   * Anaf et al. (2020, Sensors 20:305): higroexpansão diária/sazonal em madeira
--     histórica (10–85 µε/%UR; juntas restringidas amplificam o ganho local).
--   * Eurocode 5 (EN 1995-1-1) e O'Ceallaigh et al. (2018, WCTE): creep
--     mecanossorptivo sob UR variável (k_def = 0.8–2.0; +165% a +285% de fluência).
--   * Tu et al. (2022, Forests 13:631) e Zhu et al. (2022, Sensors 22:7550):
--     DAS registra flexão/impacto de baixa frequência; janela espacial local
--     evita diluir o evento pela média de toda a fibra.
--   * Brincker et al. (2001, FDD) e Komarizadehasl et al. (2024): validação de
--     pico espectral (SNR >= 12 dB) e banda modal ampliada (0.2–35 Hz) para
--     torres esbeltas (< 0.5 Hz), naves (1–6 Hz) e modos locais de madeira.

return {
  thresholds = {
    -- Largura da janela espacial local para STA/LTA do DAS [m].
    -- Use 0 (ou false) para voltar à média espacial global legada.
    JANELA_ESPACIAL_AE_M = 1.5,

    -- Filtra o DAS na banda FAIXA_DAS_HZ antes da envoltória de Hilbert.
    FILTRAR_BANDA_DAS = false,

    -- Piso de taxa de deformação para recalque em trechos de madeira [µε/dia].
    LIMIAR_RECALQUE_MADEIRA_UE_DIA = 10.0,

    -- Correlação máxima |r| entre DSS e UR para não classificar umidade como recalque.
    CORRELACAO_MAX_UR_RECALQUE = 0.5,

    -- Teto de CTE para abertura térmica em madeira transversal [µε/K]
    -- (Glass & Zelinka 2021: 24–46 µε/K conforme densidade).
    CTE_MAX_MADEIRA_TRANSV_UE_K = 60.0,

    -- Constante de tempo de difusão de umidade na peça [s] (12 h; use 86400 para madeira densa).
    TAU_HIGRO_PADRAO_S = 43200.0,

    -- Teto do ganho higroscópico estimado por canal [µε/%UR].
    BETA_UR_MAX = 800.0,

    -- Faixa de busca modal [Hz]: cobre torres altas (< 0.5 Hz), naves e tesouras/forros.
    FAIXA_MODAL_HZ = { 0.2, 35.0 },

    -- Janela espacial para análise modal [m] (ex.: apenas a torre/nave).
    -- Use 0 (ou false) para analisar a fibra inteira.
    JANELA_MODAL_M = 0,

    -- SNR espectral mínimo do pico modal sobre o piso local [dB].
    SNR_MIN_PICO_MODAL_DB = 12.0,
  },
}
