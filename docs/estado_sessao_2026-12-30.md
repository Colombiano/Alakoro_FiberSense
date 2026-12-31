# Estado da Sessão — 2026-12-30 (fim de dia)

**Propósito:** retomar o trabalho no Alakoro FiberSense exatamente de onde
paramos. Ao voltar, ler este arquivo antes de qualquer outra coisa — ele
registra o que está pronto, o estado do ambiente e as frentes pendentes.
(Herde quirks e convenções de `docs/estado_sessao_2026-12-29.md`.)

---

## 0. Ponto de parada — fim da sessão de 2026-12-30

**Balanço do dia:** **Fases 7, 9, 8, 10, 11 e 12 CONCLUÍDAS.** Fase 7:
inversão térmica DTS (43 testes). Fase 9: FIP + water breakthrough (46).
Fase 8: geomecânica KGD lumped (45). Fase 10: ML híbrido físico-guidado —
`alakoro::ml_physics`, `GuardaFisica`, métricas de falsos positivos (42;
fecha D-04). Fase 11: notebooks de benchmark de campo — subpacote
`alakoro.benchmarks` (5 casos realistas com fontes SPE), 5 notebooks
executáveis via nbclient no pytest, fecha H-03. Suíte:
**1487 passed / 10 skipped** (1298 → 1341 → 1387 → 1432 → 1474 → 1487).

**Próxima da fila (plano `docs/plano_implementacao_pendencias.md`):**
Fase 12 (CI/CD com build C++ no GitHub Actions, P/M — casa com a 16,
PyPI). Item 4 da Fase 5 (solvers externos Code_Aster/CalculiX) segue
pendente. Stretch pós-MVP da Fase 8 registrado no plano.

**Estado da máquina:** inalterado em relação a 2026-12-29 (ver §0 e §3
daquele arquivo). Regra crítica segue válida: **NUNCA apt install/remove em
pacotes nvidia/driver/libcuda** (quirk 18) — sempre `apt-get install -s`
antes.

---

## 1. O que foi entregue nesta sessão (2026-12-30) — Fase 7

Inversão térmica DTS (achado F-01 da auditoria — fechado): modelo direto 1D
de condução transiente com termo fonte por intervalo perfurado + inversão
de Tikhonov `min ‖Gm − d‖² + λ²‖Lm‖²` com λ por curva L.

1. **Núcleo C++20** `alakoro/cpp/include/alakoro/dts_inversion.hpp`
   (header-only, namespace `alakoro::dts_inversion`):
   - `FatoracaoTridiagonal<T>` — Thomas/LU de tridiagonal simétrica,
     **move-only** (copy deletado); fatora UMA vez, reutilizada em todos os
     passos de tempo e colunas de G.
   - `forward_model_1d` — Euler implícito, CC de Neumann (nó fantasma
     espelhado, 2ª ordem), fonte boxcar normalizada por intervalo.
   - `monta_operador_g` — G (n_obs·n_z × n_fontes), uma coluna por fonte
     unitária; fatoração tridiagonal única (ponto de eficiência).
   - `inversao_tikhonov<T, DiffOrder>` — normal equations com Cholesky
     denso (não existia solver denso no projeto; o Tikhonov CL-10 é FFT
     espectral e não serve aqui); LᵀL por bandas com `if constexpr`
     (ordem 0/1/2); dispatcher runtime 0/1/2.
   - `curva_l` / `inverte_perfil_termico` — ρ=‖Gmλ−d‖, η=‖Lmλ‖ por λ;
     curvatura da polilinha log-log por círculo circumscrito (Hansen);
     `ResultadoInversao` retornado por valor (move).
   - Bindings `_d` em `bindings.cpp` (+ re-export) e `alakoro_core/__init__.py`.
2. **Wrapper Python** `alakoro/processing/dts_inversion.py`:
   `invert_thermal_flow_profile` (nome do F-01), `modelo_direto_1d`,
   `monta_operador_g`, `aplica_operador_g`, `inversao_tikhonov`, `curva_l`,
   `carrega_config_inversao` (Lua, padrão benchmark_fotogrametria). Guard
   `try/except ImportError` com **fallback NumPy espelhado**.
3. **Integração** `DTSThermalProcessor(inverter=True, inversion_intervalos=,
   inversion_cfg=)` — etapa opcional (default desligado, sem breaking
   change); sanitiza NaN por interpolação (`sanitize_nonfinite`) antes de
   inverter; saída ganha `flow_profile` + `metadata["inversion_enabled"]`.
   Config de exemplo: `examples/inversao_dts.lua`.
4. **Validação real:** sem ruído, m_verdade=[1.0,0.4,0.7] recuperado com erro
   relativo 0,004% (E2E via Lua: 3,7e-5, backend cpp); com ruído σ=1%,
   recuperação qualitativa com λ da curva L; paridade C++ vs NumPy ~4e-16.
   Suíte 1298/10 → **1341 passed / 10 skipped**.

---

## 1.5 Fase 9 — FIP + water breakthrough (entregue 2026-12-30, tarde)

Fecha os achados **F-03** (FIP: piecewise 2-segmentos em Q×P downhole) e
**F-04** (ΔT/xf por cluster térmico) da auditoria, integrados ao
`CanonicalInferenceEngine` como regras ontológicas (padrão aditivo CL-09/CL-12).

- **C++20**: header novo `alakoro/cpp/include/alakoro/fracture_pressure.hpp`
  (`alakoro::frac_pressure::detect_fip` — varredura do joelho por somas
  prefixo, O(n); `ResultadoFIP` por valor/move) + `inference_engine.hpp`:
  eventos `FractureInitiationPressure`/`WaterBreakthrough` AO FINAL do
  enum (19 eventos), campos aditivos em `InferenceResult`
  (`fip_pressure_mpa`, `fip_flow_m3_min`, `delta_t_over_xf`,
  `cluster_width_m`), vetores `pressao_mpa`/`vazao_m3_min` em
  `InferenceMetadata` (vazios = regra silenciosa), `FIPRule` (try/catch
  interno — corrotina não pode propagar exceção) e `WaterBreakthroughRule`
  (port de `ml/features.py:389` + persistência ≥ 50% dos instantes).
  Bindings `detect_fip_d` + kwargs `pressao_mpa`/`vazao_m3_min` em
  `infer`/`infer_events_d`.
- **Python**: `FractureInitiationPressureEvent`/`WaterBreakthroughEvent`
  (ontologia, 6 datatype properties), `_EVENT_CLASS_MAP`/`_result_to_event`
  atualizados (`cluster_depth_range_m` derivado de depth_md ∓ largura/2 —
  campo não existe no C++; documentado), `DetectorFIP` (fallback NumPy
  **bit a bit** vs C++, calibrável via Lua), geradores
  `generate_water_breakthrough`/`generate_fip_pressurization`,
  `examples/calibracao_fip_water_breakthrough.lua`.
  **+46 testes** (`tests/test_fip_water_breakthrough.py`). Suíte 1341 →
  **1387 passed / 10 skipped**.
- **Quirk 21 (novo, Fase 9):** a `WaterBreakthroughRule` exige desvio
  **positivo** ≥ 50% do pico em ≥ 50% dos instantes — anomalia fria pura
  (água fria em produtor) NUNCA dispara. O gerador sintético usa núcleo
  frio + halo quente oposto (0,6×) para satisfazer o critério; limitação
  documentada na docstring. Melhoria futura: critério bipolar na regra.

---

## 2. Quirks novos (não re-descobrir!)

19. **(2026-12-30, Fase 7)** A matriz do sistema implícito do forward 1D
    precisa ser **simétrica com a subdiagonal dobrada nas DUAS
    extremidades** (Neumann espelhado). No fallback NumPy, uma versão
    "visualmente equivalente" mas assimétrica acumulava ~1% de divergência
    em 120 passos. O C++ usa um único vetor off-diagonal para ambos os
    lados — qualquer reimplementação deve espelhar isso.
20. **(2026-12-30, Fase 7)** Curva L degenerada: quando a faixa de λ não
    regulariza nada (‖colunas de G‖ ≫ λ_max), a curva fica plana no piso
    de ruído e o "λ ótimo" cai no extremo. Dimensionar a grade de λ pela
    norma das colunas de G, não por palpite. Monotonicidade clássica
    (Hansen 1992): ρ não-decresce e η não-cresce com λ — não inverter.
21. **(2026-12-30, Fase 9)** Corrotinas C++ (`co_yield` das regras do motor
    de inferência) **não podem propagar exceções** — terminate se escapar.
    Regras que chamam funções que lançam (ex.: `detect_fip`) precisam de
    try/catch interno. Detalhe da WaterBreakthroughRule: critério de
    desvio positivo puro — ver §1.5.
22. **(2026-12-30, Fase 8)** Expoente do vértice viscoso: para KGD
    plano-deformação estrito com K_IC=0 a solução clássica (Detournay
    2004) é L ∝ t^{2/3}; t^{4/5} é da família PKN/radial. O propagador
    lumped do MVP usa t^{4/5} para o regime "viscosidade" (documentado
    em destaque no header e no CHANGELOG) — corrigir para 2/3 se se
    adotar KGD estrito; alternativa stretch: solver PDE de lubrificação.

---

## 3. Convenções de trabalho (manter)

- Commits em PT no estilo `feat(escopo): resumo` — histórico em `git log`.
- Código novo: nomes PT, docstrings bilíngues com Parameters NumPy +
  unidades, mensagens de erro PT, extras opcionais com guard `HAS_X`,
  sem novas deps no núcleo C++ (STL puro).
- Rodar `.venv/bin/python -m pytest tests/ -q` da raiz antes de commitar
  (baseline: 1341 passed / 10 skipped). GUI: `QT_QPA_PLATFORM=offscreen`.
- Subagentes codificadores fazem o trabalho pesado com briefs precisos;
  validação de execução real (não só mocks) — a Fase 7 pegou um bug só na
  paridade C++/NumPy do fallback.
- Ao concluir cada fase: atualizar `CHANGELOG.md`,
  `docs/estado_sessao_<data>.md` e o plano (riscar o item e registrar o
  commit).
