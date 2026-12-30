-- Alakoro FiberSense — Calibração geomecânica KGD (Fase 8, fratura hidráulica)
--
-- Uso:
--   from alakoro.processing.geomecanica import (
--       carrega_config_geomecanica, propaga_fratura_kgd, valida_kgd)
--
--   cfg = carrega_config_geomecanica("examples/calibracao_geomecanica.lua")
--   resultado = propaga_fratura_kgd(cfg=cfg)        # kwargs explícitas vencem
--   metricas  = valida_kgd(resultado, cfg, regime=cfg["regime"],
--                          leakoff=cfg["leakoff"])
--
-- As seções são achatadas num dict único por carrega_config_geomecanica; a
-- seção opcional "validacao" fica sob a chave "validacao". Unidades SI:
-- pressão/módulo [Pa], comprimento [m], tempo [s], vazão [m³/s] (TOTAL,
-- q = Q/2 por asa), viscosidade [Pa·s], tenacidade [Pa·m^{1/2}].

return {
  rocha = {
    -- Módulo de Young E da formação [Pa]. Faixa típica: 5e9–60e9 (5–60 GPa);
    -- 20 GPa é um reservatório sedimentar moderadamente compactado.
    e_pascal = 20e9,

    -- Coeficiente de Poisson ν [adimensional, 0 <= ν < 0.5]. 0.20 é típico
    -- de arenitos; valores acima de 0.25 indicam rochas mais plásticas.
    poisson = 0.20,

    -- Tenacidade K_IC da rocha [Pa·m^{1/2}]. 1.5e6 = 1.5 MPa·m^0.5, valor
    -- central para reservatórios sedimentares (faixa 0.5–3 MPa·m^0.5).
    -- Obrigatória no regime "tenacidade"; ignorada (pode ser 0) no "viscosidade".
    k1c_pam_sqrt = 1.5e6,

    -- Altura constante H da fratura [m]. 30 m é uma camada reservatório
    -- delgada; fraturas PKN assumem H constante controlada pelos barriers.
    altura_m = 30.0,
  },

  fluido = {
    -- Viscosidade do fluido de fraturamento μ [Pa·s]. 0.002 = 2 cP (água/
    -- slickwater); guar gel típico fica em 0.05–0.5 Pa·s.
    viscosidade_pa_s = 0.002,

    -- Vazão TOTAL de injeção Q [m³/s] nas duas asas (q = Q/2 por asa).
    -- 0.05 m³/s ≈ 18.9 m³/min ≈ 119 bbl/min, patamar típico de fraturamento.
    vazao_m3_s = 0.05,
  },

  propagacao = {
    -- Vértice de regime: "tenacidade" (L ∝ t^{2/3}, governado por K_IC) ou
    -- "viscosidade" (K_IC→0, L ∝ t^{4/5} — escala PKN/radial, convenção Fase 8).
    regime = "tenacidade",

    -- Modelo de leakoff: "nenhum" (padrão) ou "carter". Com "carter", informe
    -- também leakoff_m_s_sqrt [m/s^{1/2}] = 2·c_l (ex.: 1e-6); o fechamento de
    -- volume deixa de ser exato (método de Euler explícito lumped).
    leakoff = "nenhum",

    -- Horizonte da simulação [s]. 1800 s = 30 min de injeção contínua.
    tempo_total_s = 1800.0,

    -- Número de passos temporais (inteiro >= 50) e pontos da malha do perfil
    -- de abertura (inteiro >= 64). 600 passos dá Δt = 3 s no horizonte acima.
    n_passos = 600,
    n_x = 128,
  },

  validacao = {
    -- Tolerâncias de aceite para valida_kgd [adimensional]: fechamento de
    -- volume e fechamento de tenacidade no instante final. Com leakoff
    -- "nenhum" ambos saem ~1e-13 (exato); com Carter o erro de volume é a
    -- ordem do erro de integração de Euler (tipicamente < 2e-2 em 600 passos).
    erro_max_volume = 0.01,
    erro_max_tenacidade = 0.01,
  },
}
