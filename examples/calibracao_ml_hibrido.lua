-- Alakoro FiberSense — Calibração da guarda física pós-modelo (Fase 10 / CL-12)
--
-- Uso:
--   from alakoro.processing.calibration import carrega_calibracao_lua, aplica_calibracao
--   from alakoro.ml.physics_guard import GuardaFisica
--
--   cal = carrega_calibracao_lua("examples/calibracao_ml_hibrido.lua")
--   guarda = GuardaFisica()
--   aplica_calibracao(guarda, cal)   # limiares físicos do gate pós-modelo
--
-- Os atributos abaixo correspondem exatamente aos atributos de classe de
-- `GuardaFisica` (alakoro/ml/physics_guard.py), aplicados genericamente por
-- introspecção via `aplica_calibracao` (thresholds.* só valem para atributos
-- de classe existentes — nenhum atributo espúrio é criado). Espelham o struct
-- `alakoro::ml_physics::LimiaresFisicos` do núcleo C++20 (binding
-- `alakoro_core.avalia_predicao_fisica_d`).

return {
  thresholds = {
    -- Rejeição absoluta: |v aparente| nunca excede o som na fibra [m/s].
    -- Espelha LimiaresFisicos::velocidade_som_fibra_m_s (5000.0) do C++;
    -- no Python vale para o fallback NumPy e é repassada ao binding.
    -- Faixa plausível: 4000–6000 (quartzo ~ 5000 m/s; não reduzir sem
    -- justificativa física — é o teto absoluto da física do acoplamento).
    velocidade_som_fibra_m_s = 5000.0,

    -- Limite plausível de velocidade aparente para eventos de poço [m/s].
    -- Eventos hidráulicos/estruturais tipicamente < 1500 m/s aparentes;
    -- entre este valor e o som da fibra a predição vira "VelocidadePlausivel".
    -- Faixa plausível: 500–3000 (subir reduz rejeições de eventos rápidos
    -- genuínos; descer filtra mais falsos positivos de correlação espúria).
    velocidade_plausivel_max_m_s = 1500.0,

    -- Piso da faixa geotérmica plausível do gradiente térmico local [°C/m].
    -- Gradientes |dT/dz| abaixo deste piso indicam anomalia térmica sem
    -- estratificação geotérmica (ex.: ruído térmico isolado).
    -- Faixa plausível: 0.010–0.020 (15 °C/km é o valor geotérmico normal).
    gradiente_termico_min_cpm = 0.015,

    -- Teto da faixa geotérmica plausível do gradiente térmico local [°C/m].
    -- Acima deste valor o gradiente é termicamente implausível para o poço
    -- (ex.: artefato de medida ou evento não térmico classificado como térmico).
    -- Faixa plausível: 0.030–0.060 (45 °C/km é o teto geotérmico normal).
    gradiente_termico_max_cpm = 0.045,

    -- Contraste local mínimo do pico vs o fundo robusto da janela [σ].
    -- Medido como pico / (1.4826·MAD do fundo, excluída a amostra do pico);
    -- abaixo de 2σ a "predição" não tem evidência local no patch.
    -- Faixa plausível: 1.5–4.0 (subir reduz falsos positivos em dados
    -- ruidosos; descer recupera eventos fracos de baixo SNR).
    contraste_sigma_minimo = 2.0,

    -- Meia-janela espacial (canais) do gradiente/contraste e janela temporal
    -- (amostras) da correlação cruzada [inteiro >= 2].
    -- Faixa plausível: 5–20 (subir estabiliza a mediana/MAD do fundo em
    -- canais densos; descer localiza eventos estreitos).
    janela_canais = 10,
  },
}
