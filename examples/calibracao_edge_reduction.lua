-- Alakoro FiberSense — Calibração do Filtro f-k 2D e da Redução Edge (CL-14)
-- ============================================================================
--
-- Uso:
--   from alakoro.processing.calibration import carrega_calibracao_lua, aplica_calibracao
--   from alakoro.processing.advanced_processors import FKFilter
--   from alakoro.processing.edge_reduction import DASReductionPipeline
--
--   cal = carrega_calibracao_lua("examples/calibracao_edge_reduction.lua")
--   fk = FKFilter()
--   aplica_calibracao(fk, cal["fk_filter"])
--   patch_filtrado = fk.apply(patch)
--
--   pipeline = DASReductionPipeline()
--   aplica_calibracao(pipeline, cal["reduction"])
--   resultado = pipeline.process(patch_filtrado)
--
-- Referências:
--   * Shragge et al. (2022, S19): filtro 2D f-k / dip-velocity com bordas suavizadas
--     (Fig. 5f: banda passante de 100–1500 m/s) remove ruído coerente horizontal de
--     baixo número de onda sem introduzir nulos espectrais periódicos (notches).
--   * S05, S08, S15 (J-01): redução edge combina decimação anti-aliasing e energia
--     por bandas via STFT, registrando o fator total de redução nos metadados.

return {
  fk_filter = {
    thresholds = {
      -- Velocidade aparente mínima [m/s]: rejeita ruído coerente lento (< 100 m/s).
      v_min = 100.0,

      -- Velocidade aparente máxima [m/s] (use math.huge para passa-alta sem teto).
      v_max = 1500.0,

      -- Direção de propagação: "both", "positive" ou "negative".
      direction = "both",

      -- Largura da rampa de cosseno nas bordas de velocidade [m/s] (evita ringing).
      velocity_taper_ms = 50.0,

      -- Taper cosseno de 5% nas bordas temporais antes da reflexão 2D.
      edge_taper = true,
    },
  },

  reduction = {
    thresholds = {
      -- Bandas de energia STFT [Hz]: LF-DAS (0–1), baixa (1–10), média (10–100), HF (100–500).
      -- Atenção: a banda superior deve ser <= (fs / decimation_factor) / 2.
      bands_hz = { {0.0, 1.0}, {1.0, 10.0}, {10.0, 100.0}, {100.0, 500.0} },

      -- Fator de decimação anti-aliasing zero-phase do quicklook (>= 1).
      decimation_factor = 10,

      -- Duração da janela e do salto da STFT [s].
      window_s = 2.0,
      hop_s = 1.0,

      -- Razão STA/LTA mínima para eventos no quicklook.
      sta_lta_threshold = 3.0,

      -- Desvio-padrão mínimo para canal não morto.
      dead_channel_eps = 1e-12,
    },
  },
}
