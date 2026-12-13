-- Alakoro FiberSense — Calibração do Planejamento de Instalação Heritage
-- ========================================================================
--
-- Uso:
--   from alakoro.processing.calibration import carrega_calibracao_lua, aplica_calibracao
--   from alakoro.heritage.planejamento import ConfigPlanejamentoHeranca
--
--   cal = carrega_calibracao_lua("examples/calibracao_heritage_planning.lua")
--   cfg = ConfigPlanejamentoHeranca()
--   aplica_calibracao(cfg, cal["planning"])
--   resultado = planejar_instalacao(criticidade, origem=(l0, c0), destino=(l1, c1), config=cfg)
--
-- Referências:
--   * Dean, Cuny & Hartog (2017) e Shragge et al. (2022, S19): gauge length —
--     fibra cruzando a fissura na perpendicular maximiza a sensibilidade do
--     DAS/DSS à abertura da fissura (bônus de perpendicularidade).
--   * Rossi et al. (2023, Applied Sciences 13:6450) e ICOMOS: mínima
--     intervenção no patrimônio; o roteamento é um PROJETO PRELIMINAR para
--     validação de engenheiro, não uma prescrição automática de obra.

return {
  planning = {
    thresholds = {
      -- Distância real por célula da grade [m] (= GSD da ortofoto ou múltiplo).
      -- Ortofotos de fachada com GSD 0,2–0,5 mm/px (voo baixo) resolvem
      -- micro-fissuras; 2–5 cm/px só planejam macro-rotas.
      passo_m = 0.05,

      -- Comprimento máximo da fibra [m] (carretel do interrogador + margem de
      -- atenuação por macrobending; curvas abaixo do raio mínimo degradam o sinal).
      comprimento_max_m = 500.0,

      -- Raio mínimo de curvatura da fibra [m] (ver datasheet; típico 0,03–0,15 m
      -- para fibra de campo, maior para cabos com reforço).
      raio_minimo_curvatura_m = 0.10,

      -- Peso da atração por criticidade [0..1]: 0 = menor caminho geométrico;
      -- 1 = roteado inteiramente pela zona de maior criticidade normalizada.
      peso_criticidade = 0.85,

      -- Peso do bônus de perpendicularidade às fissuras (>= 0): quanto maior,
      -- mais a rota prefere cruzar fissuras na perpendicular ao gauge length.
      peso_perpendicularidade = 0.6,

      -- Teto de segurança de expansões do Dijkstra (proteção contra grades
      -- grandes com parâmetros que explorem o espaço de estados).
      max_iteracoes = 2000000,
    },
  },
}
