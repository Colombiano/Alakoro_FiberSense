# Plano de Implementação — Pendências do Alakoro FiberSense

**Data do plano:** 2026-12-28 (noite)
**Propósito:** mapa de retomada para as pendências listadas a partir de
`docs/planejamento_heritage_ortofotos.md` (§7), `docs/technical_audit_das_dts_dss.md`
(§7) e `docs/estado_sessao_2026-12-29.md`. **Ao retomar qualquer item, leia
primeiro `docs/estado_sessao_2026-12-30.md`** (quirks do ambiente e convenções)
e este plano.

**Estado atual da base:** suíte 1487 passed / 10 skipped; venv editável
(`pip install -e . --no-deps` — nunca mais cópia manual de `.so`); Fases 1a
(ortofoto da malha na GUI, commit `9f131d5`), 1b (OSP modal na GUI,
`5acbf41`), 2 (escrita georreferenciada GDAL, `89eec40`), 3 (regiões
desenhadas + mapa de materiais + classificação ML, `42ed9cd`) e **4 (tiling
gigapixel + relatório PDF/SVG)** **concluídas em 2026-12-29** (ver §1a/§1b/§2);
as três frentes de retomada (4.1 picking 3D, 4.2 ortofoto da malha, 4.3 FEA
modal) estão **concluídas e pushadas em `main`**.

**Legenda de esforço:** P = ~1 sessão (até 4 h), M = 2–5 sessões, G = semana+.

---

## Visão geral e ordem sugerida

```
Fase 1 (GUI — integrar o que já existe) ......... itens 1a, 1b     [P, M]
Fase 2 (Escrita georreferenciada) .............. item 2           [M]
Fase 3 (Regiões/materiais interativos) ......... item 3           [M, G na parte ML]
Fase 4 (Tiling gigapixel + PDF/SVG) ............ item 4           [M, G]
Fase 5 (Evoluções da FEA modal) ................ item 5           [M/G]
Fase 6 (GPU) ................................... item 6           [P]
Fase 7 (Inversão térmica DTS) .................. item 7           [G] ✅ CONCLUÍDA em 2026-12-30
Fase 8 (Geomecânica acoplada) .................. item 8           [G] ✅ CONCLUÍDA em 2026-12-30 (MVP lumped)
Fase 9 (FIP + water breakthrough) .............. item 9           [M] ✅ CONCLUÍDA em 2026-12-30
Fase 10 (ML híbrido físico-guidado) ............ item 10          [M/G] ✅ CONCLUÍDA em 2026-12-30
Fase 11 (Notebooks de benchmark de campo) ...... item 11          [M] ✅ CONCLUÍDA em 2026-12-30
Fase 12 (CI/CD com build C++) .................. item 12          [P/M] ✅ CONCLUÍDA em 2026-12-30
Fase 13 (Validação de campo) ................... item 13          [não-código, contínuo]
Fase 14 (Interrogador próprio — open hardware) . opcional         [G, análise → protótipo]
Fase 15 (Empacotar PDAL para Debian 13) ........ opcional         [M/G]
Fase 16 (Publicar o Alakoro no PyPI) ........... opcional         [M]
```

As fases 1–6 são independentes entre si (podem ser feitas em qualquer ordem ou
em paralelo com subagentes); 7–10 compõem o eixo "física de poços" e têm
dependências internas (8 beneficia de 7; 10 casa com 9); 13 é contínua e
depende de 1 (GUI) e de dados reais. As fases **14–16 são opcionais** e
independentes do eixo principal — 16 casa naturalmente com a Fase 12 (CI/CD);
14 e 15 são autônomas.

---

## Fase 1 — GUI: integrar na interface o que já existe na API

### 1a. Ortofoto da malha na GUI (P) — ✅ CONCLUÍDA em 2026-12-29 (commit `9f131d5`)

**Contexto:** `gera_ortofoto_da_malha(cfg)` (`alakoro/heritage/fotogrametria.py`)
já gera ortofoto sem Docker a partir do `scene_dense_mesh_texture.ply`, mas a
ação 📷 (`_abrir_dialogo_geracao_ortofoto` em `alakoro/gui/heritage_planning.py`)
só oferece "auto/odm/colmap" — e "colmap" encerra com o `RuntimeError` de
assimetria que **mudou** (agora orienta usar `gera_ortofoto_da_malha`).

**Passos:**
1. ~~No diálogo de geração, adicionar opção de método "ortofoto da malha
   (sem Docker)" que: roda `gerar_reconstrucao_colmap(cfg, executar=True)`
   com `cfg.texturizar=True`, depois `gera_ortofoto_da_malha(cfg,
   resolucao_m_px=gsd_solicitado)`, e carrega o PNG via `_aplicar_ortofoto`.~~ ✅
2. ~~Atualizar o `RuntimeError` de assimetria em `gera_ortofoto` (texto já
   menciona a malha — conferir se a GUI traduz bem).~~ ✅ (mensagem agora
   cita a opção 'malha' da GUI como o caminho sem Docker)
3. ~~Mensagens PT bilíngues, mesmo padrão do `_WorkerHeritage`/progresso.~~ ✅

**Validação:** ✅ E2E real com `examples/gera_fotos_fachada_sintetica.py` +
`QT_QPA_PLATFORM=offscreen` nos testes + screenshot no display real (quirk 8 do
estado de sessão: esperar paint antes de `grabFramebuffer`).

**Testes:** ✅ `tests/test_heritage_gui.py` estendido (diálogo com método
malha, subprocess/executáveis externos mockados como
`test_heritage_geracao.py` já faz).

**Bugs reais encontrados na validação de execução (corrigidos no mesmo
commit):** (1) `colmap mapper` com `multiple_models=1` gravava o modelo BOM em
`sparse/1` e deixava um modelo degenerado (0 pontos) em `sparse/0`, quebrando o
`InterfaceCOLMAP` com `std::bad_alloc` → `--Mapper.multiple_models 0`; (2) o
exemplo sintético renderizava as câmeras sem rotação (translação pura) e o SfM
triangulava 0 pontos → câmeras com look-at para o centro da parede.

### 1b. OSP modal na GUI (M) — ✅ CONCLUÍDA em 2026-12-29 (commit `5acbf41`)

**Contexto:** `analise_modal_fachada()` (`alakoro/heritage/modal.py`) devolve
`pontos_otimos_xy` e `mascara_regioes_prioritarias()` rasteriza para
`combina_criticidade` — hoje só via API.

**Passos:**
1. ~~Painel "🧊 Modal/OSP" no `JanelaPlanejamentoHeritage` (dock lateral):
   parâmetros (espessura, material, apoios, nº de pontos, gauge) e botão
   "Calcular pontos ótimos".~~ ✅ (inclui também nº de modos — necessário:
   o default da API, 10, excedia n_sensores=8 e quebrava a primeira execução
   real)
2. ~~Exibir pontos ótimos como overlay no canvas 2D (scatter azul) e como
   marcadores na vista 3D (reutilizar o padrão dos marcadores de
   origem/destino existentes).~~ ✅
3. ~~Botão "Aplicar como regiões prioritárias" → roda
   `mascara_regioes_prioritarias` sobre a `transformacao` atual e recombina a
   criticidade (`_pesos_criticidade` + `combina_criticidade` com
   `regioes_prioritarias=`) — replaneja automaticamente (padrão existente
   `_replaneja_ao_mudar_parametro`).~~ ✅
4. ~~Extensões u/v da fachada: usar `self._imagem_nuvem["transformacao"]`
   quando há nuvem; senão dimensões informadas pelo usuário.~~ ✅
   (ortofoto 2D também fornece a transformação: umin=vmin=0, res=GSD)

**Validação:** ✅ E2E offscreen com análise modal real (pontos dentro do
domínio, replanejamento disparado) + screenshots no display real (quirk 8;
quirk 15 só offscreen).

**Testes:** ✅ 5 novos em `tests/test_heritage_gui.py` (mock de
`analise_modal_fachada` para rapidez).

---

## Fase 2 — Escrita georreferenciada (GDAL) (M) — ✅ CONCLUÍDA em 2026-12-29 (commit `89eec40`)

**Contexto:** leitura de GeoTIFF com GSD/CRS automáticos já existe
(`alakoro/heritage/io_ortofoto.py`, guard `HAS_GDAL`); a escrita é só GeoJSON
local. Falta gravar GeoTIFF/GeoPackage em SIRGAS 2000 (ex.: EPSG:31983).

**Passos:**
1. ~~Em `io_ortofoto.py` (ou novo `alakoro/heritage/georef.py`): função
   `grava_geotiff(imagem, transformacao, crs, caminho)` usando osarra/GDAL
   quando `HAS_GDAL` — criar de perfil GTiff com GeoTransform
   (origin = umin/vmax, pixel = res, −res) e CRS via EPSG.
   GeoPackage vectorial: `grava_geopackage(geojson, crs, caminho)` para a rota.~~ ✅
   (módulo novo `alakoro/heritage/georef.py` escolhido — par simétrico do
   `io_ortofoto`)
2. ~~GUI: nas exportações (GeoJSON 2D/3D), oferecer "GeoTIFF/GeoPackage (GDAL)"
   quando disponível; pedir CRS (default EPSG:31983) se a ortofoto não trouxe.~~ ✅
3. ~~Erro PT orientando instalar GDAL quando ausente (padrão `_MENSAGEM_GL`).~~ ✅

**Validação:** ✅ roundtrip real executado — GeoTIFF gravado e relido com
`carrega_ortofoto` (GSD/CRS conferidos) e GeoPackage da rota relido via OGR;
E2E na GUI com a ortofoto da Fase 1a (GDAL 3.10.3 ativo).

**Testes:** ✅ 19 novos (`tests/test_heritage_georef.py` + integração GUI em
`tests/test_heritage_gui.py`) — roundtrip, GeoTransform, uint8 exato,
GeoPackage, guard sem GDAL, validações.

---

## Fase 3 — Regiões prioritárias e mapa de materiais interativos (M; ML = G) — ✅ CONCLUÍDA em 2026-12-29

**Contexto:** a máscara de regiões entra só via API em `combina_criticidade`
e o mapa de material em `rota_para_geometria`; classificação automática
alvenaria-vs-madeira é aberta (Feng et al. 2026 alertam para falsos positivos
de textura/juntas/veios — semântica honesta necessária).

**Passos:**
1. ~~Ferramenta de desenho na GUI: polígono/lasso no canvas 2D
   (`pyqtgraph` ROI) → rasteriza em máscara 0/1 → `regioes_prioritarias`.
   Múltiplas regiões com pesos (0.5/1.0/2.0).~~ ✅ (cliques no canvas +
   ray casting em `alakoro/heritage/regioes.py`; pesos normalizados peso/2;
   **coexistem com as regiões do OSP modal** — soma com clip e replaneja)
2. ~~Mapa de material: paint brush que pinta células com material do catálogo
   (`alakoro/mse/materials.py`) → usado em `rota_para_geometria` e no
   `GeometriaEstrutura.material_em`.~~ ✅ (brush com raio [m] + overlay RGBA;
   entra em `rota_para_geometria(mapa_material=)` do cenário Lua)
3. ~~(G, pesquisa) Classificação automática: features de textura (GLCM/LBP,
   NumPy puro) + regras conservadoras com confiança e aviso de falso
   positivo — **não** promover a automática sem revisão do usuário
   (documentar limitação).~~ ✅ (`alakoro/heritage/classificacao.py`;
   confiança = separação × evidência com piso mínimo; a GUI exige "Aceitar";
   heurística com priors — não é modelo treinado, limitação documentada)

**Validação:** ✅ E2E offscreen + display real com a ortofoto da Fase 1a
(região + replanejamento, classificação real → alvenaria 52%, roundtrip de
máscara, screenshots em `/var/tmp/fase3_e2e/`).

**Testes:** ✅ 27 novos — `tests/test_heritage_regioes.py` (13),
`tests/test_heritage_classificacao.py` (8) e 6 GUI em
`tests/test_heritage_gui.py`.

---

## Fase 4 — Tiling gigapixel + exportação PDF/SVG (M; deep = G) — ✅ CONCLUÍDA em 2026-12-29

**Passos:**
1. ~~Tiling: pirâmide de tiles (zoom levels) com cache em disco para ortofotos
   grandes; o canvas só decodifica os tiles visíveis; fallback para o caminho
   atual em imagens pequenas (ex.: < 4096 px no maior lado).~~ ✅
   (`alakoro/heritage/tiling.py` — NumPy/PIL puro; tiles 256² PNG em
   `$XDG_CACHE_HOME/alakoro/piramides`; `_ItemOrtofotoTiled` no GUI pinta só
   os tiles da câmera, LRU 64; imagens ≤ 4096 px seguem o `ImageItem` direto,
   sem regressão)
2. ~~Exportação do projeto: relatório PDF/SVG (ortofoto + rota + legenda +
   parâmetros + métricas) — SVG manual (XML puro) + PNGs embutidos; PDF via
   Qt (`QPdfWriter`, sem dep nova).~~ ✅ (`alakoro/heritage/relatorio.py` —
   SVG puro testável sem Qt; `QPdfWriter` A4 150 dpi; ação "📄 Exportar
   relatório..." na toolbar)

**Validação:** ✅ E2E offscreen com a ortofoto da Fase 1a: SVG 218 KB / PDF
90 KB com a rota de 4,00 m; pirâmide de 21 MPix em 1,5 s (16 tiles visíveis
no canto); screenshots em `/var/tmp/fase4_e2e/`.

**Testes:** ✅ 26 novos — tiling (13), relatório SVG (9) e GUI (4: SVG/PDF
gerados, imagem grande usa tiling + regressão do caminho pequeno, aviso sem
cena).

---

## Fase 5 — Evoluções da FEA modal (M/G) — itens 1–3 ✅ CONCLUÍDOS em 2026-12-29 (item 4 PENDENTE)

Em `alakoro/heritage/modal.py`, em ordem de valor:

1. ~~**Geometria não retangular (M):** extrudar a malha OpenMVS
   (`scene_dense_mesh.ply`) para o modelo — manter a montagem da placa mas com
   domínio mascarado (furos de janelas/aberturas, contorno real da fachada);
   nós fora da malha são eliminados (mapa de máscara do raster
   `imagem_de_profundidade["valida"]`).~~ ✅ (`mascara_dominio` +
   `mascara_dominio_da_valida`; nós fora eliminados como GDL prescritos;
   frequências sobem com o contorno do furo — sanidade conferida)
2. ~~**EffI sobre curvatura (M):** para DAS puro o observável é a resposta à
   curvatura da fibra (derivada segunda da forma modal ao longo de x):
   candidatos passam a ser ‖κ‖ dos modos; validar que pontos mudam de
   antinós (deslocamento) para regiões de maior curvatura.~~ ✅
   (`criterio="deslocamento"|"curvatura"`, ‖κx‖ por dif. finitas centrais;
   pontos mudam dos antinós para as regiões de maior curvatura — testado)
3. ~~**BC de contato real (M):** apoios a partir da geometria (contato com
   vigas de amarração/tirantes na nuvem) em vez de borda reta.~~ ✅
   (`mascara_apoio` fixa w=0 nos nós marcados; apoio central vertical
   confere com a teoria de duas placas a/2×b < 15%)
4. **Solvers externos (G): PENDENTE — fora da sessão de 2026-12-29.**
   Code_Aster/CalculiX como extras opcionais (padrão ODM/COLMAP: executáveis
   externos, não embutidos) — manter no plano.

**Validação:** ✅ Navier segue verde (regressão do caso retangular); furo
sobe frequências; curvatura muda pontos; apoio central vs teoria da metade.
E2E real com a nuvem densa da Fase 1a (74/475 nós eliminados pelo contorno,
f1 41,1 → 74,7 Hz). GUI: combo critério + checkbox "usar contorno da nuvem".

---

## Fase 6 — GPU (P) — ✅ CONCLUÍDA em 2026-12-29

**Contexto:** RTX 4050 Laptop parada; COLMAP é CPU-only e ODM roda sem GPU.

**Passos:**
1. ~~`nvidia-container-toolkit` → ODM com `--gpus all` (flag `usar_gpu` já
   existe em `ConfigFotogrametria`).~~ ✅ (toolkit 1.20.3 do repo NVIDIA —
   o trixie não o empacota; `signed-by=` obrigatório no `.list` do repo;
   runtime `nvidia` registrado e `docker run --gpus all` validado; teste do
   flag no runner, commit `d683c66`)
2. ~~COLMAP com CUDA: build do COLMAP com CUDA (o apt do Debian é
   CPU-only).~~ ✅ build 3.10 com `-DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES=89`
   (`GUI_ENABLED=OFF`); binário instalado como `colmap-cuda` e preferido por
   `escolhe_binario_colmap()`; **quirks do build no estado de sessão** (nvcc
   12.4 só aceita gcc≤13; OOM do cc1plus com -j12 concorrendo com a suíte;
   repo NVIDIA sem signed-by é rejeitado).
3. ~~Validar com o dataset sintético e medir speedup; documentar no estado
   de sessão.~~ ✅ benchmark C++20 + Lua (`benchmark_fotogrametria.py`,
   `examples/benchmark_fotogrametria.lua`, `benchmark.hpp`); speedup medido
   em E2E — ver `docs/estado_sessao_2026-12-29.md`.

**Código:** `d683c66` (itens 1 e 3) + `6701488` (item 2).

---

## Fase 7 — Inversão térmica DTS (G) — ✅ CONCLUÍDA em 2026-12-30

**Contexto (auditoria, longo prazo):** modelo direto 1D com termo fonte por
intervalo perfurado + regularização Tikhonov.

**Passos:**
1. ~~Módulo novo `alakoro/processing/dts_inversion.py`: forward model
   (condução 1D + transientes) matricial; inversão
   `min ‖Gm − d‖² + λ²‖Lm‖²` com escolha de λ por curva L.~~ ✅
   (núcleo C++20 novo `alakoro/cpp/include/alakoro/dts_inversion.hpp` —
   namespace `alakoro::dts_inversion`: `FatoracaoTridiagonal` move-only,
   forward 1D Euler implícito com Neumann espelhado e fatoração única
   reaproveitada entre fontes/passos, montagem de G por colunas,
   Tikhonov por normal equations com Cholesky denso e `if constexpr` por
   ordem de diferença (0/1/2), curva L com curvatura de Hansen —
   `inverte_perfil_termico`; wrapper Python com fallback NumPy espelhado
   e guard `ImportError` padrão do projeto; bindings `_d` +
   re-export em `alakoro_core`)
2. ~~Reusar padrões da CL-01 (guards `np.isfinite`, `quality_flags`) e CL-10
   (Tikhonov já existe em `gauge_length_deconvolve_tikhonov` — estudar reuso
   do solver em `alakoro/cpp/include/alakoro/adaptive.hpp`).~~ ✅
   (CL-01 aplicado; o solver CL-10 é FFT espectral e NÃO serve para o
   problema denso — solver Cholesky denso escrito do zero, documentado)
3. ~~Integrar ao `DTSThermalProcessor` como etapa opcional (`inverter=True`).~~ ✅
   (`inverter`, `inversion_intervalos`, `inversion_cfg`; sanitização NaN
   por interpolação antes de inverter; saída ganha `flow_profile` e
   `metadata["inversion_enabled"]`; config Lua
   `examples/inversao_dts.lua` + `carrega_config_inversao`, padrão
   benchmark_fotogrametria)

**Validação:** ✅ sintético com fonte conhecida (G montado, m_verdade
recuperado com erro relativo 0,004% sem ruído; com ruído σ=1% recupera
qualitativamente com λ da curva L; paridade C++ vs NumPy ~4e-16; E2E real
via `examples/inversao_dts.lua` — backend cpp, erro 3,7e-5).
+43 testes (`tests/test_dts_inversion.py`, `TestDocstringsProcessing`).
Suíte: 1298/10 → **1341 passed / 10 skipped**.

**Notas reais da implementação:** (1) a matriz do sistema implícito precisa
ser simétrica com coeficiente da subdiagonal dobrado nas DUAS extremidades —
no fallback NumPy a versão assimétrica divergia ~1% em 120 passos (o C++ já
usava um único vetor off-diagonal para ambos os lados); (2) a curva L é
degenerada quando λ não regulariza nada na faixa dada — problema
bem-condicionado tem "piso de ruído" plano; grades de λ devem ser
dimensionadas pela norma das colunas de G; (3) monotonicidade clássica:
ρ=‖Gmλ−d‖ não-decresce e η=‖Lmλ‖ não-cresce com λ (Hansen 1992).

## Fase 8 — Geomecânica acoplada fluxo-geomecânica (G) — ✅ CONCLUÍDA em 2026-12-30 (MVP lumped)

Validação contra soluções analíticas KGD/Sneddon para fraturas hidráulicas;
acoplamento com as assinaturas de fraturamento da CL-09. É o item mais pesado
da lista — só depois das Fases 7 e 9 estarem estáveis.

**Entregue (MVP lumped pseudo-3D; solver PDE de lubrificação = stretch
pós-MVP registrado):**
- **Núcleo C++20** `alakoro/cpp/include/alakoro/geomecanica.hpp`
  (`alakoro::geomecanica`): propagador KGD com altura constante e duas
  asas — Sneddon (`w = 4p̄√(L²−x²)/E′`, `K_I = p̄√(πL)`), dois vértices
  de regime (`FractureRegimeTraits` constexpr + `if constexpr`:
  Tenacidade p̄ = K_IC/√(πL) → L ∝ t^{2/3}; Viscosidade com Δp_lub →
  L ∝ t^{4/5}), leakoff Carter opcional (Euler explícito; sem analítica),
  `ResultadoGeomec` move-only com static_asserts, `valida_kgd`
  (volume/tenacidade/expoente log-log). Bindings `_d` com dict validado
  em C++. **Caveat físico documentado:** o vértice viscoso usa a escala
  t^{4/5} (família PKN/radial) — KGD plano-deformação puro com K_IC=0
  dá t^{2/3} (Detournay 2004); constante lumped de K confere com a
  solução clássica em ~0,3%.
- **Validação analítica:** Sneddon ~1e-12; regime K expoente 2/3 exato
  (r²=1,0), erro de volume 1,2e-13, erro de tenacidade 0,0; regime M
  expoente 4/5 exato; determinismo bit a bit.
- **Wrapper Python** `alakoro/processing/geomecanica.py` — fallback NumPy
  réplica exata (paridade bit a bit — aprendizado Fase 7), config Lua
  `examples/calibracao_geomecanica.lua` + `carrega_config_geomecanica`.
- **Motor de inferência (padrão aditivo):** 20º evento
  `HydraulicFractureGrowth` (enum preservado), campos aditivos em
  `InferenceResult` (`frac_half_length_m`, `frac_net_pressure_pa`,
  `frac_max_width_m`, `frac_regime`), `GeomecModelRule` (try/catch
  interno — quirk 21), kwarg `geomec=` em `infer`/`infer_events`;
  ontologia `HydraulicFractureGrowthEvent` (4 datatype properties,
  conversões Pa→MPa/m→mm no wrapper).
- **Acoplamento CL-09 (MVP):** regras são corrotinas sem visibilidade
  mútua — a recommendation carrega o L modelado e orienta a comparação
  com a morfologia; acoplamento quantitativo (modelo prever o instante
  do heart_shape) = melhoria futura registrada.
- **Gerador** `generate_hydraulic_fracture_kgd` (banda DAS com frente
  seguindo L(t); 18º membro do `EventSignatureType`).
- **+46 testes** (`tests/test_geomecanica*.py`). Suíte: 1387/10 →
  **1432 passed / 10 skipped** (45 novos + 1 contagem reutilizada).
- **Stretch pós-MVP (não feito):** solver FV implícito da equação de
  lubrificação com elasticidade integral densa (justificaria solver
  denso novo); regime misto M-K; correção do vértice viscoso para
  t^{2/3} caso se adote KGD estrito.

## Fase 9 — FIP + water breakthrough (M) — ✅ CONCLUÍDA em 2026-12-30

Integrar `detect_fip` e `delta_T_over_xf` (já referenciados na auditoria) ao
`MotorInferenciaMSE`/`CanonicalInferenceEngine` como regras ontológicas
(eventos novos ou campos aditivos — padrão aditivo das CL-09/CL-12), com
calibração Lua e testes sintéticos determinísticos.

**Entregue (fecha F-03 e F-04 da auditoria):**
- ~~`detect_fip`~~ ✅ (não existia — criado): header C++20
  `alakoro/cpp/include/alakoro/fracture_pressure.hpp`,
  `alakoro::frac_pressure::detect_fip` — ajuste piecewise de 2 segmentos
  P×Q por somas prefixo (O(n)), joelho de menor SSE, confiança = redução
  relativa de SSE vs linha única; binding `detect_fip_d`.
- ~~`delta_T_over_xf`~~ ✅ portado de `alakoro/ml/features.py:389` para a
  regra `WaterBreakthroughRule` (cluster contíguo ≥ 50% do pico, X_f =
  largura×Δz, persistência ≥ 50% dos instantes) — o `MotorInferenciaMSE`
  é de edifícios/SHM; o motor correto para poços é o
  `CanonicalInferenceEngine` (19 eventos, valores do enum preservados).
- **Padrão aditivo CL-09/CL-12:** campos novos AO FINAL de
  `InferenceResult` (`fip_pressure_mpa`, `fip_flow_m3_min`,
  `delta_t_over_xf`, `cluster_width_m` — NaN default); vetores
  `pressao_mpa`/`vazao_m3_min` em `InferenceMetadata` (vazios = regra
  silenciosa, molde `FractureMorphologyRule`); eventos ontológicos
  `FractureInitiationPressureEvent`/`WaterBreakthroughEvent` (6 datatype
  properties; `cluster_depth_range_m` derivado de depth_md ∓ largura/2 no
  wrapper — campo inexistente no C++, documentado).
- **Calibração Lua** ✅ `examples/calibracao_fip_water_breakthrough.lua`
  (`thresholds.limiar_delta_t_xf`, `fip_confianca_minima`,
  `min_pontos_segmento` — aplicados via `aplica_calibracao` por
  introspecção de atributos de classe).
- **Geradores sintéticos determinísticos** ✅
  `generate_water_breakthrough` / `generate_fip_pressurization` em
  `alakoro/simulation/signature_generator.py` (seeds fixas).
- **Validação:** FIP sem ruído joelho exato (Q=3,995 de 4,0; r²=1,0), com
  ruído σ=0,3 MPa confiança 0,96; breakthrough δT/X_f ≈ 0,2 °C/m, centro
  ±2 m, severity High; paridade C++ vs fallback NumPy bit a bit.
  **+46 testes** (`tests/test_fip_water_breakthrough.py`).
  Suíte: 1341/10 → **1387 passed / 10 skipped**.
- **Quirk 21:** corrotinas de regra não propagam exceção (try/catch
  interno no `FIPRule`); regra de breakthrough tem critério de desvio
  positivo puro (anomalia fria pura não dispara — ver estado de sessão).

## Fase 10 — ML híbrido físico-guidado (M/G) — ✅ CONCLUÍDA em 2026-12-30

Camada de regras físicas pós-modelo no `alakoro/ml` (rejeitar predições que
violem restrições físicas: velocidade aparente ≤ velocidade do som na fibra,
assinaturas térmicas sem gradiente plausível etc.); métricas de falsos
positivos antes/depois no `SignatureValidator`.

**Entregue (fecha D-04 da auditoria):**
- **Núcleo C++20** `alakoro/cpp/include/alakoro/ml_physics.hpp`
  (`alakoro::ml_physics`): `avalia_predicao<T>` sobre o patch da predição —
  velocidade aparente por correlação cruzada das colunas vizinhas
  (rejeição absoluta > som na fibra 5000 m/s; plausibilidade > 1500 m/s;
  indeterminado = NaN sem violação), gradiente térmico local na faixa
  [0,015, 0,045] °C/m, contraste local ≥ 2σ (MAD robusto excluindo o pico);
  `VereditoFisico<T>` move-only; binding `avalia_predicao_fisica_d`.
  **2 bugs reais pegos na sanidade:** OOB em lag negativo (cast size_t) e
  indexação de motivos (segfault quando a 1ª violação ≠ índice 0).
- **Camada Python** `alakoro/ml/physics_guard.py`: `GuardaFisica`
  (atributos de classe calibráveis — via `aplica_calibracao`/Lua,
  `examples/calibracao_ml_hibrido.lua`), `avalia()` e `filtrar()`
  (aceitas/rejeitadas não-destrutivo), fallback NumPy réplica exata
  (paridade C++/NumPy em 9 cenários).
- **Integração não-destrutiva**: `predict_event`/`predict_flow` ganham
  `guarda=` + `sample_rate_hz=` — anexam `"veredito_fisico"` sem alterar
  `"event"` (quem decide é o consumidor).
- **Métricas antes/depois no `SignatureValidator`**:
  `medir_falsos_positivos` (predições vs ground truth de
  `sig_data["parameters"]` com tolerância em metros) e
  `comparar_guarda_fisica` (taxa de FP e recall antes/depois da guarda,
  redução %).
- **+42 testes** (`tests/test_ml_physics_guard.py`). Suíte: 1432/10 →
  **1474 passed / 10 skipped**.

## Fase 11 — Notebooks de benchmark de campo (M) — ✅ CONCLUÍDA em 2026-12-30

Notebooks em `docs/`/`examples/` reproduzindo os cenários da auditoria
(Culzean, White Tiger, Neuquén, Trident, Montney) sobre o simulador — sem
dados reais ainda, padronizando os casos para quando os dados chegarem.

**Entregue (fecha H-03 da auditoria):**
- **Subpacote `alakoro/benchmarks/`** (`casos_campo.py`): 5 `CasoCampo`
  dataclasses com parâmetros realistas das fontes SPE (traço DTS 10 min do
  Culzean, LF-DAS 2 s do White Tiger, gauge 5 m do Neuquén, leak a
  1914,0 m do Trident, E=38,6 GPa/ν=0,22 do Montney), fases dos surveys,
  nota do que cada campo real detectou (ground truth de comparação para a
  Fase 13) e `gera_caso()` determinístico (seed `SEMENTE_PADRAO`).
  Escalas reduzidas honestas, documentadas.
- **5 notebooks executáveis** `docs/benchmark_*.ipynb` (H1 bilíngue,
  disclaimer de dados 100% sintéticos, troca futura só na fonte):
  culzean → inversão térmica (Fase 7); white_tiger → guarda física
  (Fase 10); neuquen → gradiente térmico por fase; trident → FIP
  (Fase 9); montney → morfologia frac + KGD/Sneddon (Fase 8). Todos
  encadeiam: gerar → validar (SignatureValidator) → inferir
  (InferenceEngine, 20 eventos) → métricas. Taxas de validação nos
  notebooks: 91–100 %.
- **Testes com execução real** (`tests/test_benchmarks_campo.py`, 13) —
  os 5 notebooks rodados de ponta a ponta via nbclient no pytest
  (~21 s total); notebooks versionados sem outputs.
- Sem C++ nesta fase (orquestração/notebooks — decisão documentada) e
  sem deps novas (nbclient/nbformat/matplotlib já no venv).
- Suíte: 1474/10 → **1487 passed / 10 skipped**. README atualizado.

## Fase 12 — CI/CD com build C++ (P/M) — ✅ CONCLUÍDA em 2026-12-30

GitHub Actions: job que compila o núcleo C++ (CMake) e roda a suíte completa
(ubuntu-latest, Python 3.13), bloqueando merge com teste vermelho. Até hoje o
build C++ é só local — a suíte roda com o `.so` do venv editável.

**Entregue:**
- **Diagnóstico real:** o CI estava TODO VERMELHO (5+ runs falhos desde
  2026-12-28) — não era o build C++ (que passava), e sim o
  `import alakoro.gui` do step de validação quebrado por `libEGL.so.1`
  ausente no runner Ubuntu. Corrigido com as libs de runtime Qt
  (libegl1, libgl1, libxkbcommon0, libdbus-1-3, libfontconfig1,
  libxcb-cursor0) no job de teste.
- **Job `cpp` novo:** build CMake standalone do núcleo (`cmake -S
  alakoro/cpp -G Ninja` + pybind11 do pip, fora do scikit-build-core) com
  verificação do `.so` — validado localmente com os comandos exatos.
- **Matrix Python 3.9–3.13** (3.13 era a lacuna; venv local é 3.13) e
  cobertura/Codecov migrados para 3.13.
- **Job lint ao verde:** commit de style dedicado (black 25.1.0 nos 155
  arquivos fora de conformidade + 245 violações flake8 corrigidas) —
  estava vermelho por F401s/E741s pré-existentes.
- **Gating:** job `build` (pacote) passa a exigir `test` E `cpp`; push em
  main/PR dispara tudo. Proteção de branch (require status checks) fica
  como configuração do repositório, a aplicar no GitHub.

## Fase 13 — Validação de campo (contínuo, não-código)

1. **Heritage:** contato com igreja piloto (autorização IPHAN/órgão local,
   engenheiro responsável); captura real de fachada (drone/câmera com EXIF;
   considerar GCP para ancorar escala — quirk 12 do estado de sessão); rodar o
   pipeline completo (ortofoto → fissuras → criticidade → rota 3D → OSP) e
   confrontar com laudo do engenheiro.
2. **Poços:** dados reais de um poço parceiro para os notebooks da Fase 11.
3. Registrar resultados e limitações reais nos docs (semântica honesta é
   requisito do projeto, não opcional).

---

## Fase 14 (OPCIONAL) — Interrogador/interrogator DFOS próprio (open hardware) (G)

**Pergunta a responder:** o Alakoro (hoje 100% software de aquisição
processada) pode ter um **interrogador próprio de baixo custo**, em hardware
aberto — quebrando a dependência dos interrogadores comerciais (Silixa, Luna,
AP Sensing, Bandweaver — dezenas de milhares de USD) para piloto de campo
(Fase 13) e para o lado patrimônio (fibras curtas, orçamento de laboratório).

**Contexto técnico (por ordem de dificuldade crescente):**
- **DTS (Raman OTDR)** — o mais acessível: laser pulsado + fotodiodo APD +
  TDC/ADC de velocidade modesta + processamento Stokes/Anti-Stokes. Já existe
  hardware COTS barato (lasers pulsados de fibra, SOTAs USB).
- **DSS/BOTDA** — exige RF intensa (~GHz) e bomba/sinal contínuos — complexo.
- **DAS (φ-OTDR coerente)** — o mais difícil: laser de linha estreita
  (kHz), modulador AOM/EOM, circulador, detector balanceado, ADC de alta
  taxa (≥ 100 MSPS) e FPGA/SoC para cross-correlação em tempo real.

**Passos (fase de ANÁLISE primeiro, decisão de protótipo depois):**
1. Levantamento bibliográfico/projetos abertos: interrogadores DAS/DTS de
   baixo custo descritos em literatura e projetos open hardware existentes
   (ex.: φ-OTDR didáticos, sistemas Raman COTS); licenças e reuso.
2. Documento de viabilidade `docs/interrogador_open_hardware.md`:
   - arquitetura de referência por modalidade (blocos: fonte óptica,
     modulação/acoplamento, fotodetecção, digitalização, firmware);
   - BOM estimado por modalidade (faixa de custo) e fornecedores;
   - firmware (FPGA/SoC — correlação cruzada para DAS; curvas Raman para
     DTS) e software embarcado;
   - **segurança e regulamentação**: laser classe 1M/3R, normas (IEC 60825),
     aterramento em campo;
   - formato de saída → integração nativa com o Alakoro (`AlakoroPatch`,
     `AcquisitionMetadata`, `alakoro_core` bindings) — o software de leitura
     já existe (ProdML/WITSML/DASCore/xdas).
3. Decisão go/no-go e, se go, protótipo em nível DTS primeiro (risco menor),
   com meta de captura real em bancada (fibra em carretel) alimentando o
   pipeline do Alakoro de ponta a ponta.

**Critério de pronto da análise:** documento de viabilidade com BOM, riscos
(técnicos/regulatórios) e recomendação fundamentada; nenhum compromisso de
hardware antes desse documento ser revisado.

**Riscos:** custo real de um DAS decente (FPGA + ADC rápidos) pode inviabilizar
"baixo custo"; segurança laser em campo; calibração vs. interrogador
comercial de referência. Tratar como pesquisa, não como produto.

## Fase 15 (OPCIONAL) — Empacotar o PDAL para o Debian 13 (M/G)

**Pergunta a responder:** o PDAL (https://pdal.io) pode ser empacotado
(instalação gerenciada) no Debian 13 (trixie), dado que **não há pacote apt**
(avaliado em 2026-12-28: `apt search pdal` vazio) e o wheel do PyPI falha no
build por ausência do `libPDAL`?

**Caminhos, em ordem de custo:**
1. **Build local + .deb próprio** (recomendado): em container/VM limpa de
   trixie, compilar o PDAL do source com drivers mínimos (LAS/LAZ via LASzip,
   XYZ readers.text, E57) sobre as deps já empacotadas do Debian (GDAL, GEOS,
   libxml2, curl, jsoncpp, libgeotiff) e empacotar com `debhelper`/`checkinstall`
   → `.deb` instalável na máquina do usuário (e reproduzível por terceiros).
2. **RFP/ITP no Debian** (contribuição upstream): abrir bug "Request For
   Package"/"Intent To Package" — processo longo, exige compromisso de
   manutenção; documentar como etapa posterior, não como bloqueio.
3. **Ponte temporária:** conda-forge (`conda install -c conda-forge pdal
   python-pdal`) já funciona hoje — mencionar no doc de avaliação.

**Passos:**
1. Inventariar deps do PDAL x. disponíveis no trixie (`apt-cache policy`);
2. Build em `podman/docker debian:trixie` com CMake, drivers mínimos
   (`-DBUILD_PLUGIN_E57=ON` se viável, LASzip interno);
3. Gerar `.deb` (`cpack -G DEB` do próprio CMake do PDAL, ou debhelper);
4. Instalar na máquina do usuário, `pip install pdal`, e **reativar os testes
   pulados** de `tests/test_heritage_modal.py::TestPdlaOpcional` (remover o
   skip quando `HAS_PDAL` ficar True);
5. Documentar em `docs/estado_sessao_*.md` (como o `.deb` foi gerado e como
   reproduzir) e, se desejado, publicar o `.deb` nas Releases do GitHub.

**Critério de pronto:** `carrega_nuvem_pdal` funcionando com um `.las/.laz`
real (ou um `.xyz` quando não houver dados) e suíte verde com
`HAS_PDAL=True` no ambiente do usuário.

## Fase 16 (OPCIONAL) — Publicar o Alakoro no PyPI (M)

**Pergunta a responder:** o que falta para `pip install alakoro-fibersense`
vir de PyPI oficial, em vez do venv editável local?

**Inventário inicial (conferir antes de começar):**
- `pyproject.toml` já tem: `name = alakoro-fibersense`, versão 2.11.0,
  license MIT, build via scikit-build-core (compila o C++ no install —
  exige compilador no ambiente do usuário, o que é barreira real);
- extras opcionais já existem (`gui`, `heritage`, `heritage3d`, `mse`, …) —
  verificar se estão todos declarados e consistentes com os guards `HAS_*`;
- pendências típicas: limpar artefatos do repo (o `dist/` versionado e
  quaisquer binários — o `.so` copiado já foi removido em 2026-12-28);
  `readme` renderizando no PyPI; classifiers/project URLs/authors.

**Passos:**
1. **Higiene do pacote:** remover `dist/` do git (adicionar ao `.gitignore`);
   garantir que o sdist inclui as fontes C++ (`alakoro/cpp/`) e que o wheel
   não carrega artefatos de build; `twine check` no sdist/wheel.
2. **manylinux:** build de wheel pré-compilada em container manylinux
   (alatriedade: GCC + auditwheel para `manylinux_2_28_x86_64`) — sem isso,
   o install exige toolchain no cliente (inviável para a maioria). macOS
   (universal2) e Windows como etapa posterior (o C++ é portável em
   princípio — validar).
3. **Metadados PyPI:** classifiers, `project.urls` (repo, docs, changelog),
  `authors` com e-mail, descrição longa (= README), `license-files`.
4. **Automação de release (casa com a Fase 12):** GitHub Actions com
   **Trusted Publishing** (OIDC, sem token no repositório): tag `v*` →
   build manylinux → upload para PyPI (e TestPyPI no push para main).
5. **Validação em ambiente limpo:** venv fresco → `pip install
   alakoro-fibersense[gui,heritage,heritage3d]` do **TestPyPI** → importar e
   rodar um smoke test (bindings C++, GUI offscreen, heritage 3D com a nuvem
   sintética do exemplo) → só então promover ao PyPI de produção.
6. **Pós-publicação:** badge no README, pin da versão no `CHANGELOG.md`
   (`[2.12.0]` em vez de `[Unreleased]`), instrução de install no README
   atualizada (hoje orienta o checkout local).

**Critério de pronto:** `pip install alakoro-fibersense` em máquina sem
compilador instala wheel manylinux e roda o smoke test; release automatizada
por tag; estado de sessão atualizado (o venv editável local continua sendo o
fluxo de desenvolvimento).

---

## Convenções de trabalho (valem para todas as fases)

- Commits em PT, estilo `feat(escopo): resumo`; **sempre** rodar
  `.venv/bin/python -m pytest tests/ -q` da raiz antes de commitar
  (baseline no topo deste plano; atualize-a após cada fase).
- Código novo: nomes PT, docstrings bilíngues com Parameters NumPy + unidades,
  mensagens de erro PT, extras opcionais com guard `HAS_X`, sem deps novas no
  núcleo C++ (STL puro).
- GUI: `QT_QPA_PLATFORM=offscreen` nos testes; validação visual em display
  real quando tocar renderização (quirks 6–8 do estado de sessão).
- Fotogrametria/visão 3D: **sempre** validar execução real, não só mocks
  (quirk histórico: mocks pegaram 4 bugs a menos que a execução real).
- Ao concluir cada fase: atualizar `CHANGELOG.md` (Adições/Correções),
  `docs/estado_sessao_*.md` (renomear para a data) e este plano (riscar o
  item e registrar o commit).
