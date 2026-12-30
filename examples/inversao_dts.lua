-- Inversão térmica DTS do Alakoro FiberSense (Fase 7, achado F-01).
-- Configuração lida por alakoro.processing.dts_inversion.carrega_config_inversao.
--
-- Uso:
--   cfg = carrega_config_inversao("examples/inversao_dts.lua")
--   resultado = invert_thermal_flow_profile(dados, cfg=cfg)
--
-- Poço sintético típico: 3 intervalos perfurados a 30/45/60 m monitorados
-- por DTS ao longo de 120 passos de 60 s (2 h de aquisição).

return {
  -- Malha espacial da simulação do modelo direto:
  z0_m = 10.0,     -- profundidade inicial da malha [m]
  n_z = 101,       -- número de nós espaciais (>= 3)
  dz_m = 0.5,      -- espaçamento entre nós [m]

  -- Difusividade térmica da formação [m²/s] (> 0):
  alpha_m2_s = 1e-6,

  -- Discretização temporal:
  dt_s = 60.0,     -- passo de tempo [s]
  n_passos = 120,  -- número de passos de tempo (>= 1)

  -- Passos em que o DTS "observa" o perfil (inteiros, crescentes, < n_passos):
  indices_observacao = { 30, 60, 90, 119 },

  -- Intervalos perfurados: centro [m] e meia-largura [m] de cada fonte
  -- térmica a inverter (pelo menos um intervalo):
  intervalos = {
    { centro_m = 30.0, meia_largura_m = 1.0 },
    { centro_m = 45.0, meia_largura_m = 1.0 },
    { centro_m = 60.0, meia_largura_m = 1.0 },
  },

  -- Regularização de Tikhonov: ordem do operador L (0, 1 ou 2):
  diff_order = 1,

  -- Grade log-uniforme de lambda (lo, hi) e nº de pontos da curva L:
  faixa_lambda = { 1e-4, 1e2 },
  n_lambdas = 40,
}
