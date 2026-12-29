# Estado da Sessão — 2026-12-29 (fim de dia)

**Propósito:** retomar o trabalho no Alakoro FiberSense exatamente de onde paramos.
Ao voltar, ler este arquivo antes de qualquer outra coisa — ele registra o que está
pronto, o estado do ambiente e as frentes pendentes.

---

## 0. Ponto de parada — fim da sessão de 2026-12-29

**Encerramos o dia aqui. Amanhã (2026-12-30): começar pela Fase 7 do plano**
(inversão térmica DTS, esforço G — eixo física de poços).

**Balanço do dia:** Fases **1a, 1b, 2, 3, 4, 5 (itens 1–3) e 6 (GPU completa,
incl. COLMAP+CUDA)** entregues — 15 commits em `main`, da baseline
**1176 → 1298 passed / 10 skipped**. Pendências do plano: item 4 da Fase 5
(solvers externos) e Fases 7–13 (14–16 opcionais).

**Estado da máquina ao fim do dia (importante):**
- Driver GPU: install `.run` 580.76.05 é o driver real (módulo carregado). O
  acidente apt da Fase 6 foi **totalmente recuperado**: compute CUDA validado,
  Docker `--gpus all` validado, `nvidia-smi` restaurado (extraído do `.run`
  oficial, versão exata). Instalador guardado em
  `/var/tmp/NVIDIA-Linux-x86_64-580.76.05.run` (~400 MB, apagar se quiser).
- **Regra crítica (quirk 18):** NUNCA apt install/remove em pacotes
  nvidia/driver/libcuda nesta máquina — sempre `apt-get install -s` antes.
- Toolchain GPU: nvcc 12.4 (apt), COLMAP+CUDA em `/usr/local/colmap-cuda/bin/`,
  nvidia-container-toolkit 1.20.3.
- COLMAP CPU (apt) e OpenMVS 2.4.0 intactos para o caminho sem GPU.

---

## 1. Onde paramos

**Fases 1a e 1b do plano de pendências CONCLUÍDAS** (commits `9f131d5` e
`5acbf41`, ver §2): a GUI do planejamento heritage gera ortofoto **pela malha
texturizada, sem Docker** (diálogo 📷, método "malha") **e** faz
**posicionamento ótimo de sensores (OSP modal MAC/EffI)** no fluxo visual —
dock "🧊 Modal/OSP" calcula os pontos ótimos, exibe no canvas 2D e na vista
3D e aplica como regiões prioritárias que recombem a criticidade e replanejam
a rota da fibra automaticamente.

Pipeline completo hoje: **fotos → (ODM ou COLMAP+OpenMVS ou COLMAP+OpenMVS→malha)
→ ortofoto/nuvem → detecção + térmica + regiões OSP → criticidade → rota 2D
ou 3D → GeoJSON + cenário Lua MSE**, com editor Qt, picking 3D e OSP modal.

**Suíte de testes:** 1298 passed / 10 skipped (10 skips = protobuf indisponível
no build local + docker/colmap presentes + PDAL não instalado + cenário "sem
GDAL" que pula por design com GDAL ativo, por design). Zero falhas.

## 2. O que foi entregue nesta sessão (2026-12-29)

1. **Fase 1a — método "malha" no diálogo de geração de ortofoto** (commit
   `9f131d5`): combo de métodos com "auto/odm/colmap/**malha**"; a tarefa do
   worker (`_tarefa_ortofoto_da_malha`) roda a reconstrução texturizada e
   projeta a malha no plano PCA (progresso 0–0,7 / 0,7–1,0); o PNG entra no
   canvas via `_carregar_ortofoto`/`_aplicar_ortofoto` com GSD = resolução
   solicitada (sem diálogo extra). O `RuntimeError` de assimetria do método
   "colmap" agora cita a opção 'malha' da GUI como o caminho sem Docker.
   +4 testes GUI (`tests/test_heritage_gui.py`) e +1 fotogrametria.
2. **Dois bugs reais pegos só na execução de verdade** (o plano previa: mocks
   pegam menos):
   - **`colmap mapper` com `multiple_models=1`** (default): quando há
     reinicializações (cena quase planar), o mapper grava `sparse/0..N` e o
     `sparse/0` — único consumido pelo `image_undistorter` — pode ser um
     modelo degenerado (4–5 imagens, **0 pontos**); o modelo bom fica órfão
     em `sparse/1`. Downstream o `InterfaceCOLMAP` aborta com
     `std::bad_alloc` em nuvem vazia. **Correção:** `--Mapper.multiple_models 0`
     em `comandos_colmap` (reinicializações descartam o modelo ruim; o último
     bem-sucedido permanece em `sparse/0`).
   - **Exemplo sintético com geometria SfM degenerada:**
     `examples/gera_fotos_fachada_sintetica.py` renderizava as 8 câmeras
     **sem rotação nenhuma** (raios paralelos ao eixo z, translação pura) — o
     COLMAP registrava imagens no mapper mas a triangulação degenerava (focal
     explodindo para ~28k px) e o modelo final saía com 0 pontos. O dataset
     "bom" de 2026-12-28 veio de um gerador anterior. **Correção:** cada
     câmera agora aponta para o centro da parede (look-at com base ortonormal
     frente/direita/baixo e interseção raio-plano) — SfM estável e
     determinístico: **8/8 imagens, 11.844 pontos esparsos** (era 4–5
     imagens, 0 pontos).
3. **Validação E2E real** (offscreen, `QT_QPA_PLATFORM=offscreen`): 8 fotos
   sintéticas → COLMAP 3.10 + OpenMVS 2.4.0 texturizado (**~70 s** total:
   SfM+undistort ~20 s, MVS denso+malha+textura ~40 s, projeção ~7 s) →
   `ortofoto_da_malha.png` (1927×1447 @ 0,01 m/px, ~2,4 MB) → carregada no
   canvas da `JanelaPlanejamentoHeritage` (mesmo caminho do `_aplicar_ortofoto`;
   GSD efetivo 0,0100 m/px no painel) → detecção de fissuras rodou sobre ela.
   Zero avisos de erro. Screenshots em `/var/tmp/fase1a_e2e/`
   (`screenshot_gui_offscreen.png` e `screenshot_display_real.png` no :0 —
   tijolos, janela e rachaduras visíveis).
4. **Suíte:** 1175/10 (baseline GDAL ativo) → **1180 passed / 10 skipped**.
5. **Fase 1b — OSP modal na GUI** (mesma madrugada): dock "🧊 Modal/OSP" no
   `JanelaPlanejamentoHeritage` — parâmetros da placa (espessura, material,
   apoios, nº de pontos, **nº de modos**, gauge, raio de influência), dimensões
   u/v da transformação da cena (ortofoto ou nuvem) ou dos spins; "Calcular
   pontos ótimos" roda `analise_modal_fachada` no `_WorkerHeritage`; pontos
   como scatter azul no canvas 2D e marcadores 3D colados na nuvem
   (`cola_na_superficie`); "Aplicar como regiões prioritárias" rasteriza
   `mascara_regioes_prioritarias` e recombina `combina_criticidade`
   replanejando automaticamente. +5 testes GUI.
   - **Bug real de primeira execução:** o painel não passava `n_modos` e o
     default da API (10) excedia n_sensores (8) → `ValueError`. Painel ganhou
     o spin "nº modos" (default 6).
   - **Validação E2E real:** análise modal verdadeira em ~0,2 s (8 pontos,
     1º modo 36–41 Hz conforme o domínio u/v da cena), replanejamento pós-OSP
     em ~0,9 s, screenshots offscreen e no display :0 com marcadores 2D e 3D
     visíveis (artefatos em `/var/tmp/fase1b_e2e/`).
   - **Suíte:** 1180/10 → **1185 passed / 10 skipped**.
5. **Fase 2 — escrita georreferenciada GDAL** (mesma madrugada): módulo novo
   `alakoro/heritage/georef.py` — `grava_geotiff` (GeoTransform origin =
   (umin, vmin + H·res), pixel (res, −res), CRS via `osr.SetFromUserInput`,
   uint8 preservado byte-a-byte) e `grava_geopackage` (rota como camada
   `rota_fibra`, LineString XY/Z, campos tipados); ação "🌐 Exportar
   georreferenciado (GDAL)..." na toolbar (diálogo conteúdo + CRS, default
   EPSG:31983). Semântica honesta documentada: sem GCP o sistema local u/v é
   exportado assumindo coincidência com o CRS (não é posicionamento absoluto).
   +19 testes (roundtrip real relido por `carrega_ortofoto`/OGR, guards sem
   GDAL, validações, integração GUI). **Validação E2E real:** GeoTIFF da
   ortofoto da Fase 1a relido (GSD 0,0100, EPSG:31983) + GeoPackage da rota
   (81 vértices, EPSG:31983) em < 0,1 s cada. Artefatos em `/var/tmp/fase2_e2e/`.
   - **Suíte:** 1185/10 → **1204 passed / 10 skipped**.
6. **Fase 3 — regiões desenhadas + mapa de materiais + classificação ML**
   (mesma madrugada): dock "🎨 Regiões & Materiais" — (3a) polígono por
   cliques rasterizado em `alakoro/heritage/regioes.py` (ray casting NumPy,
   pesos 0,5/1,0/2,0 normalizados peso/2, persistência PNG/GeoTIFF),
   **coexistente com o OSP modal** (soma com clip via
   `_recalcula_regioes_prioritarias`); (3b) paint brush de material do
   catálogo → `rota_para_geometria(mapa_material=)` no cenário Lua;
   (3c) classificação alvenaria/madeira em
   `alakoro/heritage/classificacao.py` (GLCM + LBP NumPy puro, regras com
   confiança = separação × evidência com piso mínimo) — **nunca promove
   sem revisão** ("Aceitar" após diálogo de confiança + aviso Feng 2026;
   heurística com priors, NÃO modelo treinado — limitação documentada).
   +27 testes. **Validação E2E real:** região + replanejamento 0,9 s,
   classificação da ortofoto real → alvenaria (52%), máscara PNG roundtrip,
   screenshots offscreen e display :0 (`/var/tmp/fase3_e2e/`).
   - **Suíte:** 1204/10 → **1231 passed / 10 skipped**.
7. **Fase 4 — tiling gigapixel + relatório PDF/SVG** (mesma madrugada):
   `alakoro/heritage/tiling.py` (pirâmide 256² PNG no cache em disco,
   ~4/3 de n em tiles; `_ItemOrtofotoTiled` pinta só os tiles da câmera,
   LRU 64; imagens ≤ 4096 px seguem o ImageItem direto), `relatorio.py`
   (SVG XML puro com ortofoto base64 + rota + legenda; PDF via QPdfWriter
   A4 150 dpi) e ação "📄 Exportar relatório..." na toolbar. +26 testes.
   **Validação E2E real:** SVG 218 KB / PDF 90 KB (rota 4,00 m da ortofoto
   da Fase 1a), pirâmide 21 MPix em 1,5 s, 16 tiles visíveis no canto
   (`/var/tmp/fase4_e2e/`).
   - **Suíte:** 1231/10 → **1257 passed / 10 skipped**.
8. **Fase 5 (itens 1–3) — evoluções da FEA modal** (mesma madrugada):
   `ConfigModalPlaca.mascara_dominio` (domínio não retangular: nós fora
   eliminados; `mascara_dominio_da_valida` reamostra a 'valida' da projeção
   da nuvem), `criterio="curvatura"` (EffI sobre ‖κx‖ — observável DAS puro;
   pontos saem dos antinós para regiões de maior curvatura) e
   `mascara_apoio` (BC de contato por linha de apoio; apoio central confere
   com a teoria de duas placas a/2×b < 15%). GUI: combo critério + checkbox
   "usar contorno da nuvem". Item 4 (solvers externos) PENDENTE no plano.
   +15 testes. **Validação E2E real:** nuvem densa da Fase 1a — 74/475 nós
   eliminados pelo contorno real, f1 41,1 → 74,7 Hz, pontos deslocamento ≠
   curvatura (`/var/tmp/fase5_e2e/`).
   - **Suíte:** 1257/10 → **1272 passed / 10 skipped**.
9. **Fase 6 — GPU completa** (mesma madrugada): **(item 1)** nvidia-
   container-toolkit 1.20.3 (repo NVIDIA) + runtime `nvidia` no Docker +
   `docker run --gpus all` validado; **(item 2)** build COLMAP 3.10-dev com
   CUDA (sm_89) instalado em `/usr/local/colmap-cuda/bin/colmap` (fora do
   PATH), preferido pelo runner — speedup real: **6,1× na extração SIFT**
   (4,45→0,73 s) e **~1,2–1,3× no pipeline completo** (SfM/BA dominam no
   dataset pequeno); **(item 3)** cronômetro C++20 move-only
   (`benchmark.hpp`, unidades por `std::ratio`), config Lua do benchmark e
   módulo `benchmark_fotogrametria.py`. **Acidente recuperado (quirk 18):**
   `apt-get install nvidia-cuda-toolkit` removeu 3 pacotes do driver
   (580.65.06, inexistentes nos repos) — contornado com o driver .run
   580.76.05; regra: nunca apt em pacotes nvidia nesta máquina.
   +23 testes. Artefatos em `/var/tmp/fase6_e2e/`.
   - **Suíte:** 1272/10 → **1295+ passed / 10 skipped** (ver relatório).

## 3. Estado do ambiente (máquina do usuário) — herda 2026-12-28

- **OS:** Debian 13 (trixie), amd64. DISPLAY :0 (Xorg) disponível para testes
  GUI reais com screenshot; `QT_QPA_PLATFORM=offscreen` nos testes.
- **COLMAP 3.10 (CPU) + OpenMVS 2.4.0** instalados e funcionando; venv
  EDITÁVEL (`pip install -e . --no-deps`); ambiente FULL com GDAL 3.10.3
  (`HAS_GDAL=True`), torch CPU, lupa, cv2, PyOpenGL. Faltam só: PDAL
  (Fase 15 — libPDAL não empacotado no Debian 13).
- Artefatos da validação da Fase 1a em `/var/tmp/fase1a_e2e/` (fotos, saida/
  com `mvs/scene_dense_mesh_texture.ply` + `ortofoto_da_malha.png`, e2e.log,
  scripts `e2e_fase1a.py` e `screenshot_display.py`) — `/var/tmp` sobrevive
  reboot, mas tudo é regenerável pelo exemplo do repo.

## 4. Quirks reais documentados (não re-descobrir!) — herda 2026-12-28 + novos

1. a 12. — ver `git show 82bf3f8:docs/estado_sessao_2026-12-28.md` (mapper
   exige `sparse/` pré-existente; OpenMVS não lê COLMAP (InterfaceCOLMAP no
   meio); utilitários OpenMVS resolvem imagens contra o CWD (`--working-folder`
   obrigatório); binário Linux OpenMVS v2.4.0 não grava `scene_dense_mesh.mvs`
   sem `--archive-type != -1`; `scene_dense.ply` declara lists de visibilidade
   no vertex (parser PLY schema-driven tolera); `QMatrix4x4.data()` é
   column-major; `setCameraPosition` exige `pyqtgraph.Vector`; screenshot de
   `GLViewWidget` exige esperar o paint (timer + processEvents); com
   `--archive-type 2` o `-p scene_dense.ply` é obrigatório; seam leveling do
   TextureMesh colapsa em cenas planares (desligar global E local);
   `--orthographic-image-resolution` é top-down e segfaulta em fachadas;
   escala do SfM instável em cenas sintéticas quase planares (GSD nominal
   agnóstico; âncoras reais vêm de EXIF/GCP)).
13. **(novo, 2026-12-29)** `colmap mapper` com o default
    `Mapper.multiple_models=1` grava **vários** modelos em `sparse/0..N`
    quando há reinicializações — e o `sparse/0` (único consumido pelo
    `image_undistorter` no pipeline) pode ser degenerado (0 pontos), com o
    modelo bom órfão em `sparse/1` → `InterfaceCOLMAP` aborta com
    `std::bad_alloc`. Pipeline roda com `--Mapper.multiple_models 0`.
14. **(novo, 2026-12-29)** Câmeras sintéticas **sem rotação** (translação pura,
    raios paralelos) degeneram o SfM: matches abundantes, mas a triangulação
    colapsa (focal explode, 0 pontos 3D). Fotos sintéticas precisam de
    look-at convergente (exemplo corrigido; fotos reais naturalmente apontam
    para o alvo).
15. **(novo, 2026-12-29)** Screenshot offscreen com vista 3D (PyOpenGL):
    `QWidget.grab()` dispara o paint do `GLViewWidget` via
    `sigPrepareForPaint` global do pyqtgraph, e o initializeGL falha no
    platform offscreen (`ctx.format() < 2.1`). Para screenshotar a vista 2D
    offscreen, remova a vista 3D antes (`setParent(None)` + `deleteLater()`);
    no display real basta esperar o paint (quirk 8).
16. **(novo, 2026-12-29)** `grabFramebuffer` do `GLViewWidget` falha com
    "Framebuffer incomplete attachment / Failed to create wrapper texture"
    quando o dock 3D está esmagado (altura ≈ 0 — FBO inválido); além disso
    `QWidget.grab()` da janela renderiza a área de `QOpenGLWidget` PRETA
    (não compõe o backbuffer). Para capturar a vista 3D: dock flutuante com
    altura real (`setFloating(True)` + `resize()`) + esperar o paint
    (quirk 8) + `grabFramebuffer()`.
17. **(novo, 2026-12-29, Fase 6)** Build do COLMAP com CUDA no Debian 13:
    (1) `nvidia-container-toolkit` não é empacotado no trixie — instalar do
    repo da NVIDIA (`nvidia.github.io/libnvidia-container`); o `.list` do
    repo PRECISA de `[signed-by=/usr/share/keyrings/nvidia-container-
    toolkit-keyring.gpg]`, senão o apt rejeita por assinatura; (2) nvcc
    12.4 (apt) não suporta gcc-14 como host (`-allow-unsupported-compiler`
    não basta — os headers C++23 do gcc-14 quebram o cudafe++) nem linka
    contra o Boost do Debian (compilado com gcc-14, exige
    `__cxa_call_terminate@CXXABI_1.3.15`): a combinação que funciona é
    **C++ com g++-14 + `CMAKE_CUDA_HOST_COMPILER=g++-13` +
    `-static-libstdc++` no link**; (3) `cc1plus` do COLMAP usa ~1,5 GB —
    com 7 GB de RAM, `-j12`/`‑j4` com a suíte de testes rodando mata o
    compilador (OOM "Morto signal") — use `-j3` sem concorrência; (4) tag
    do COLMAP no GitHub é `3.10` (não `3.10.0`); (5) heurística de detecção
    de build CUDA por strings "CUDA" dá FALSO POSITIVO no binário CPU do
    apt (libicu) — usar `ldd | grep libcudart`; (6) build CUDA vai em
    `/usr/local/colmap-cuda/bin/colmap` (FORA do PATH, convivendo com o
    `colmap` CPU do apt) — o runner o prefere via `escolhe_binario_colmap()`.
18. **(CRÍTICO, acidente recuperado, 2026-12-29)** `apt-get install
    nvidia-cuda-toolkit` no trixie REMOVE pacotes do driver (o metapacote
    `nvidia-cuda-toolkit` conflita com `nvidia-open`/`nvidia-driver-cuda`
    580.65.06 — versões que não existem mais nos repos). Perdeu-se
    `/usr/bin/nvidia-smi` e 3 pacotes do driver. **Recuperação:** o driver
    real é um install `.run` 580.76.05 (módulo do kernel carregado,
    `libcuda.so.580.76.05`, libnvidia-ml/opencl presentes) — compute CUDA e
    Docker GPU seguiram funcionando sem os pacotes apt. **Regra para sempre
    nesta máquina:** NUNCA rodar apt install/remove em pacotes
    nvidia/driver/libcuda — antes de qualquer apt que possa tocá-los, rodar
    `apt-get install -s <pacote>` e inspecionar se a resolução remove algo
    nvidia; se sim, PARAR.
    "Framebuffer incomplete attachment / Failed to create wrapper texture"
    quando o dock 3D está esmagado (altura ≈ 0 — FBO inválido); além disso
    `QWidget.grab()` da janela renderiza a área de `QOpenGLWidget` PRETA
    (não compõe o backbuffer). Para capturar a vista 3D: dock flutuante com
    altura real (`setFloating(True)` + `resize()`) + esperar o paint
    (quirk 8) + `grabFramebuffer()`.

## 5. Ao retornar: frentes restantes

1. **Plano de pendências (`docs/plano_implementacao_pendencias.md`):**
   Fases 1a, 1b, 2, 3, 4, 5 (itens 1–3) e **6 (GPU completa)** concluídas —
   restam no plano: item 4 da Fase 5 (solvers externos) e as Fases 7–13
   (7 inversão térmica DTS, G, é a próxima da fila; 8 geomecânica; 9 FIP;
   10 ML físico-guidado; 11 notebooks; 12 CI/CD; 13 validação de campo;
   14–16 opcionais).
2. **Etapas futuras da linha modal** (conforme 2026-12-28): geometria não
   retangular/extrusão da malha OpenMVS; EffI sobre curvatura (observável DAS
   direto); solvers externos (Code_Aster/CalculiX) como extras.

## 6. Convenções de trabalho (manter)

- Commits em PT no estilo `feat(escopo): resumo` — histórico em `git log`.
- Todo código novo: nomes PT, docstrings bilíngues com Parameters NumPy + unidades
  (teste `tests/test_docstrings_units.py` valida os módulos simulation/validation/ml;
  heritage segue o mesmo padrão por consistência), mensagens de erro PT, extras
  opcionais com guard `HAS_X`, sem novas deps no núcleo C++ (STL puro).
- Rodar `.venv/bin/python -m pytest tests/ -q` da raiz antes de commitar
  (baseline: 1298 passed / 10 skipped). GUI: `QT_QPA_PLATFORM=offscreen` nos testes.
- Subagentes codificadores fazem o trabalho pesado com briefs precisos; validação
  de execução real (não só testes mockados) pegou 2 bugs nesta sessão (multiple
  models + look-at) — **fotogrametria e GUI 3D sempre validadas de verdade com
  display e dados reais**.
