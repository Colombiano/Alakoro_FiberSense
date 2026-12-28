# Plano de Implementação — Pendências do Alakoro FiberSense

**Data do plano:** 2026-12-28 (noite)
**Propósito:** mapa de retomada para as pendências listadas a partir de
`docs/planejamento_heritage_ortofotos.md` (§7), `docs/technical_audit_das_dts_dss.md`
(§7) e `docs/estado_sessao_2026-12-28.md`. **Ao retomar qualquer item, leia
primeiro `docs/estado_sessao_2026-12-28.md`** (quirks do ambiente e convenções)
e este plano.

**Estado atual da base:** suíte 1176 passed / 9 skipped; venv editável
(`pip install -e . --no-deps` — nunca mais cópia manual de `.so`); as três
frentes de retomada (4.1 picking 3D, 4.2 ortofoto da malha, 4.3 FEA modal)
estão **concluídas e pushadas em `main`**.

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
Fase 7 (Inversão térmica DTS) .................. item 7           [G]
Fase 8 (Geomecânica acoplada) .................. item 8           [G]
Fase 9 (FIP + water breakthrough) .............. item 9           [M]
Fase 10 (ML híbrido físico-guidado) ............ item 10          [M/G]
Fase 11 (Notebooks de benchmark de campo) ...... item 11          [M]
Fase 12 (CI/CD com build C++) .................. item 12          [P/M]
Fase 13 (Validação de campo) ................... item 13          [não-código, contínuo]
```

As fases 1–6 são independentes entre si (podem ser feitas em qualquer ordem ou
em paralelo com subagentes); 7–10 compõem o eixo "física de poços" e têm
dependências internas (8 beneficia de 7; 10 casa com 9); 13 é contínua e
depende de 1 (GUI) e de dados reais.

---

## Fase 1 — GUI: integrar na interface o que já existe na API

### 1a. Ortofoto da malha na GUI (P)

**Contexto:** `gera_ortofoto_da_malha(cfg)` (`alakoro/heritage/fotogrametria.py`)
já gera ortofoto sem Docker a partir do `scene_dense_mesh_texture.ply`, mas a
ação 📷 (`_abrir_dialogo_geracao_ortofoto` em `alakoro/gui/heritage_planning.py`)
só oferece "auto/odm/colmap" — e "colmap" encerra com o `RuntimeError` de
assimetria que **mudou** (agora orienta usar `gera_ortofoto_da_malha`).

**Passos:**
1. No diálogo de geração, adicionar opção de método "ortofoto da malha
   (sem Docker)" que: roda `gerar_reconstrucao_colmap(cfg, executar=True)`
   com `cfg.texturizar=True`, depois `gera_ortofoto_da_malha(cfg,
   resolucao_m_px=gsd_solicitado)`, e carrega o PNG via `_aplicar_ortofoto`.
2. Atualizar o `RuntimeError` de assimetria em `gera_ortofoto` (texto já
   menciona a malha — conferir se a GUI traduz bem).
3. Mensagens PT bilíngues, mesmo padrão do `_WorkerHeritage`/progresso.

**Validação:** E2E real com `examples/gera_fotos_fachada_sintetica.py` +
`QT_QPA_PLATFORM=offscreen` nos testes + screenshot no display real (quirk 8 do
estado de sessão: esperar paint antes de `grabFramebuffer`).

**Testes:** estender `tests/test_heritage_gui.py` (diálogo com método malha,
subprocess mockado como `test_heritage_geracao.py` já faz).

### 1b. OSP modal na GUI (M)

**Contexto:** `analise_modal_fachada()` (`alakoro/heritage/modal.py`) devolve
`pontos_otimos_xy` e `mascara_regioes_prioritarias()` rasteriza para
`combina_criticidade` — hoje só via API.

**Passos:**
1. Painel "🧊 Modal/OSP" no `JanelaPlanejamentoHeritage` (dock lateral):
   parâmetros (espessura, material, apoios, nº de pontos, gauge) e botão
   "Calcular pontos ótimos".
2. Exibir pontos ótimos como overlay no canvas 2D (scatter azul) e como
   marcadores na vista 3D (reutilizar `_origem_gl`-like items).
3. Botão "Aplicar como regiões prioritárias" → roda
   `mascara_regioes_prioritarias` sobre a `transformacao` atual e recombina a
   criticidade (`_pesos_criticidade` + `combina_criticidade` com
   `regioes_prioritarias=`) — replaneja automaticamente (padrão existente
   `_replaneja_ao_mudar_parametro`).
4. Extensões u/v da fachada: usar `self._imagem_nuvem["transformacao"]` quando
   há nuvem; senão dimensões informadas pelo usuário.

**Validação:** E2E offscreen (pontos dentro do domínio, replanejamento
disparado) + manual no display real.

**Testes:** `tests/test_heritage_modal.py` cobre a matemática; adicionar 3–4
testes GUI em `tests/test_heritage_gui.py` (mock de `modos_placa` para
rapidez).

---

## Fase 2 — Escrita georreferenciada (GDAL) (M)

**Contexto:** leitura de GeoTIFF com GSD/CRS automáticos já existe
(`alakoro/heritage/io_ortofoto.py`, guard `HAS_GDAL`); a escrita é só GeoJSON
local. Falta gravar GeoTIFF/GeoPackage em SIRGAS 2000 (ex.: EPSG:31983).

**Passos:**
1. Em `io_ortofoto.py` (ou novo `alakoro/heritage/georef.py`): função
   `grava_geotiff(imagem, transformacao, crs, caminho)` usando osarra/GDAL
   quando `HAS_GDAL` — criar de perfil GTiff com GeoTransform
   (origin = umin/vmax, pixel = res, −res) e CRS via EPSG.
   GeoPackage vectorial: `grava_geopackage(geojson, crs, caminho)` para a rota.
2. GUI: nas exportações (GeoJSON 2D/3D), oferecer "GeoTIFF/GeoPackage (GDAL)"
   quando disponível; pedir CRS (default EPSG:31983) se a ortofoto não trouxe.
3. Erro PT orientando instalar GDAL quando ausente (padrão `_MENSAGEM_GL`).

**Validação:** roundtrip — gravar GeoTIFF e reler com `carrega_ortofoto`,
conferindo GSD/CRS (teste de integração, pula sem GDAL).

**Testes:** ≥ 6 (roundtrip, transform, CRS, guard sem GDAL, validações).

---

## Fase 3 — Regiões prioritárias e mapa de materiais interativos (M; ML = G)

**Contexto:** a máscara de regiões entra só via API em `combina_criticidade`
e o mapa de material em `rota_para_geometria`; classificação automática
alvenaria-vs-madeira é aberta (Feng et al. 2026 alertam para falsos positivos
de textura/juntas/veios — semântica honesta necessária).

**Passos:**
1. Ferramenta de desenho na GUI: polígono/lasso no canvas 2D
   (`pyqtgraph` ROI) → rasteriza em máscara 0/1 → `regioes_prioritarias`.
   Múltiplas regiões com pesos (0.5/1.0/2.0).
2. Mapa de material: paint brush que pinta células com material do catálogo
   (`alakoro/mse/materials.py`) → usado em `rota_para_geometria` e no
   `GeometriaEstrutura.material_em`.
3. (G, pesquisa) Classificação automática: features de textura (GLCM/LBP via
   OpenCV já dependente do extra `heritage`) + regras conservadoras com
   confiança e aviso de falso positivo — **não** promover a automática sem
   revisão do usuário (documentar limitação).

**Testes:** rasterização de ROI, persistência (salvar/carregar máscaras como
PNG/GeoTIFF), integração com `combina_criticidade`.

---

## Fase 4 — Tiling gigapixel + exportação PDF/SVG (M; deep = G)

**Passos:**
1. Tiling: pirâmide de tiles (zoom levels) em `QGraphicsView` com cache em
   disco para ortofotos grandes; hoje o canvas carrega a imagem inteira em
   memória (limite prático ~50–100 MPix).
2. Exportação do projeto: relatório PDF/SVG (ortofoto + rota + legenda +
   parâmetros + métricas) — reportlab/svgwrite seriam deps novas: preferir
   gerar SVG manual (XML puro) + PNGs embutidos; PDF via Qt
   (`QPrinter`/`QPdfWriter`, já disponível com PySide6 — sem dep nova).

**Testes:** geração de SVG com rota/cores corretas; PDF não vazio; tiling com
ortofoto sintética grande (montar pirâmide e conferir zoom levels).

---

## Fase 5 — Evoluções da FEA modal (M/G)

Em `alakoro/heritage/modal.py`, em ordem de valor:

1. **Geometria não retangular (M):** extrudar a malha OpenMVS
   (`scene_dense_mesh.ply`) para o modelo — manter a montagem da placa mas com
   domínio mascarado (furos de janelas/aberturas, contorno real da fachada);
   nós fora da malha são eliminados (mapa de máscara do raster
   `imagem_de_profundidade["valida"]`).
2. **EffI sobre curvatura (M):** para DAS puro o observável é a resposta à
   curvatura da fibra (derivada segunda da forma modal ao longo de x):
   candidatos passam a ser ‖κ‖ dos modos; validar que pontos mudam de
   antinós (deslocamento) para regiões de maior curvatura.
3. **BC de contato real (M):** apoios a partir da geometria (contato com
   vigas de amarração/tirantes na nuvem) em vez de borda reta.
4. **Solvers externos (G):** Code_Aster/CalculiX como extras opcionais
   (padrão ODM/COLMAP: executáveis externos, não embutidos).

**Validação:** manter Navier como teste de regressão do caso retangular; cada
extensão com caso analítico ou de referência próprio.

---

## Fase 6 — GPU (P)

**Contexto:** RTX 4050 Laptop parada; COLMAP é CPU-only e ODM roda sem GPU.

**Passos:**
1. `nvidia-container-toolkit` → ODM com `--gpus all` (flag `usar_gpu` já
   existe em `ConfigFotogrametria`).
2. COLMAP com CUDA: o apt do Debian é CPU-only; opções: build do COLMAP com
   CUDA (M) ou paciência com CPU (já é rápido em 16 cores para datasets de
   fachada).
3. Validar com o dataset sintético e medir speedup; documentar no estado de
   sessão.

---

## Fase 7 — Inversão térmica DTS (G)

**Contexto (auditoria, longo prazo):** modelo direto 1D com termo fonte por
intervalo perfurado + regularização Tikhonov.

**Passos:**
1. Módulo novo `alakoro/processing/dts_inversion.py`: forward model
   (condução 1D + transientes) matricial; inversão
   `min ‖Gm − d‖² + λ²‖Lm‖²` com escolha de λ por curva L.
2. Reusar padrões da CL-01 (guards `np.isfinite`, `quality_flags`) e CL-10
   (Tikhonov já existe em `gauge_length_deconvolve_tikhonov` — estudar reuso
   do solver em `alakoro/cpp/include/alakoro/adaptive.hpp`).
3. Integrar ao `DTSThermalProcessor` como etapa opcional (`inverter=True`).

**Validação:** sintético com fonte conhecida (o gerador MSE já produz
anomalias térmicas) — erro de inversão < limiar no caso sem ruído.

## Fase 8 — Geomecânica acoplada fluxo-geomecânica (G)

Validação contra soluções analíticas KGD/Sneddon para fraturas hidráulicas;
acoplamento com as assinaturas de fraturamento da CL-09. É o item mais pesado
da lista — só depois das Fases 7 e 9 estarem estáveis.

## Fase 9 — FIP + water breakthrough (M)

Integrar `detect_fip` e `delta_T_over_xf` (já referenciados na auditoria) ao
`MotorInferenciaMSE`/`CanonicalInferenceEngine` como regras ontológicas
(eventos novos ou campos aditivos — padrão aditivo das CL-09/CL-12), com
calibração Lua e testes sintéticos determinísticos.

## Fase 10 — ML híbrido físico-guidado (M/G)

Camada de regras físicas pós-modelo no `alakoro/ml` (rejeitar predições que
violem restrições físicas: velocidade aparente ≤ velocidade do som na fibra,
assinaturas térmicas sem gradiente plausível etc.); métricas de falsos
positivos antes/depois no `SignatureValidator`.

## Fase 11 — Notebooks de benchmark de campo (M)

Notebooks em `docs/`/`examples/` reproduzindo os cenários da auditoria
(Culzean, White Tiger, Neuquén, Trident, Montney) sobre o simulador — sem
dados reais ainda, padronizando os casos para quando os dados chegarem.

## Fase 12 — CI/CD com build C++ (P/M)

GitHub Actions: job que compila o núcleo C++ (CMake) e roda a suíte completa
(ubuntu-latest, Python 3.13), bloqueando merge com teste vermelho. Até hoje o
build C++ é só local — a suíte roda com o `.so` do venv editável.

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
