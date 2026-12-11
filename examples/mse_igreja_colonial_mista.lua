-- Igreja Colonial Luso-Brasileira — Estrutura Mista (Alvenaria + Madeira)
-- ======================================================================
--
-- Cenário do módulo MSE para igrejas coloniais brasileiras de inspiração
-- portuguesa: fachada e torre sineira em alvenaria de pedra/tijolo com
-- argamassa de cal, e nave com tesouras e forro de madeira.
--
-- Uso:
--   from alakoro.mse import (carrega_cenario_lua, constroi_geometria,
--                            constroi_aquisicao, constroi_motor,
--                            GeradorAssinaturasMSE, aplica_cenario)
--
--   cenario = carrega_cenario_lua("examples/mse_igreja_colonial_mista.lua")
--   geom = constroi_geometria(cenario["geometria"])
--   acq = constroi_aquisicao(cenario["aquisicao"])
--   gerador = GeradorAssinaturasMSE(geom, acq, seed=7)
--   res = aplica_cenario(gerador, cenario)
--   motor = constroi_motor(cenario, geometria=geom, acq=acq)
--   eventos = motor.inferir(dts=res["dts"], dss=res["dss"], das=res["das"],
--                           ur_pct=res["parameters"]["ur_pct"])
--
-- Parâmetros físicos e referências:
--   * Alvenaria de tijolo com cal: alpha = 5e-7 m²/s, CTE = 5.6 µε/K
--     (Owczarek et al., 2021, Energies 14:3836).
--   * Madeira tropical densa (ipê/maçaranduba) na nave: alpha_perp = 1.4e-7 m²/s
--     (δ_diário ≈ 6,2 cm), CTE_L = 3.8 µε/K, CTE_T = 46 µε/K, contração
--     tangencial 8.0–9.4% (Glass & Zelinka, 2021, USDA FPL-GTR-282; Chudnoff, 1984).
--   * Umidade relativa no sótão/cobertura: oscilação diária de ±12% UR e
--     semanal de ±15% UR, gerando higroexpansão reversível e creep
--     mecanossorptivo (Anaf et al., 2020, Sensors 20:305; O'Ceallaigh et al., 2018).
--   * Torres históricas e naves: f1 entre 0.2 e 6.5 Hz (Baraccani et al., 2020;
--     Lopez et al., 2019); modos locais de madeira até 35 Hz.

local N = 400  -- 100 m de fibra ao longo de fachada, torre, nave e coro (0,25 m)

local profundidade = {}
for i = 1, N do
  -- Alvenaria mais espessa (até 15 cm); madeira superficial/cola (1–3 cm).
  if i <= 200 then
    profundidade[i] = 0.03 + 0.12 * (i / 200)
  else
    profundidade[i] = 0.01 + 0.02 * ((i - 200) / 200)
  end
end

return {
  nome = "Igreja Colonial Mista — Alvenaria de Cal e Nave de Madeira",
  descricao = "Fachada/torre em alvenaria com fissura ativa; nave de madeira com ciclo de UR e fissura em viga",

  geometria = {
    comprimento_fibra_m = 100.0,
    trechos = {
      { inicio_m = 0.0,  fim_m = 15.0,  exposicao = 1.0, material = "pedra",            orientacao = "longitudinal" },
      { inicio_m = 15.0, fim_m = 35.0,  exposicao = 0.8, material = "tijolo",           orientacao = "longitudinal" },
      { inicio_m = 35.0, fim_m = 85.0,  exposicao = 0.3, material = "madeira_tropical", orientacao = "longitudinal" },
      { inicio_m = 85.0, fim_m = 100.0, exposicao = 0.1, material = "madeira_conifera", orientacao = "longitudinal" },
    },
    profundidade_posicoes = profundidade,
  },

  aquisicao = {
    n_posicoes = N,
    passo_espacial_m = 0.25,
    fs_dts_hz = 1.0 / 60.0,
    fs_dss_hz = 1.0 / 60.0,
    fs_das_hz = 1000.0,
    duracao_s = 86400.0,
  },

  gerador = {
    tipo = "cenario_igreja_colonial_mista",
    posicao_fissura_alvenaria_m = 22.0,
    posicao_fissura_madeira_m = 60.0,
    abertura_alvenaria_mm = 0.5,
    abertura_madeira_mm = 0.3,
    taxa_creep_alvenaria_ue_dia = 12.0,
    taxa_creep_madeira_ue_dia = 4.0,
    offset_ponte_k = 3.5,
    n_eventos_das = 6,
    ur_base_pct = 65.0,
    ur_amplitude_diaria_pct = 12.0,
    ur_amplitude_semanal_pct = 15.0,
    material_madeira = "madeira_tropical",
    orientacao_madeira = "longitudinal",
    duracao_janela_das_s = 60.0,
  },

  -- Limiares do motor para estruturas mistas (aplicados por constroi_motor)
  motor = {
    thresholds = {
      JANELA_ESPACIAL_AE_M = 1.5,
      FAIXA_MODAL_HZ = { 0.2, 35.0 },
      JANELA_MODAL_M = { 0.0, 15.0 },
      SNR_MIN_PICO_MODAL_DB = 12.0,
      LIMIAR_RECALQUE_MADEIRA_UE_DIA = 10.0,
      TAU_HIGRO_PADRAO_S = 43200.0,
    },
  },
}
