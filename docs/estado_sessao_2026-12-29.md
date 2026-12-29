# Estado da Sessão — 2026-12-29 (madrugada)

**Propósito:** retomar o trabalho no Alakoro FiberSense exatamente de onde paramos.
Ao voltar, ler este arquivo antes de qualquer outra coisa — ele registra o que está
pronto, o estado do ambiente e as frentes pendentes.

---

## 1. Onde paramos

**Fase 1a do plano de pendências CONCLUÍDA** (commit `9f131d5`): a GUI do
planejamento heritage agora gera ortofoto **pela malha texturizada, sem
Docker** — o diálogo "📷 Gerar ortofoto das fotos" ganhou o método "malha"
(`gerar_reconstrucao_colmap` com `texturizar=True` + `gera_ortofoto_da_malha`
na resolução solicitada, 0 = 0,02 m/px), no `_WorkerHeritage` com progresso
por sinal, carregando o PNG no canvas pelo mesmo caminho do ODM.

Pipeline completo hoje: **fotos → (ODM ou COLMAP+OpenMVS ou COLMAP+OpenMVS→malha)
→ ortofoto/nuvem → detecção + térmica → criticidade → rota 2D ou 3D → GeoJSON +
cenário Lua MSE**, com editor Qt (`Ferramentas → 🏛️ Planejamento Heritage`),
picking 3D e, agora, geração de ortofoto sem Docker ponta-a-ponta na GUI.

**Suíte de testes:** 1180 passed / 10 skipped (10 skips = protobuf indisponível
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

## 5. Ao retornar: frentes restantes

1. **Plano de pendências (`docs/plano_implementacao_pendencias.md`):**
   Fase **1b (OSP modal na GUI, M)** é a próxima da fila — API pronta
   (`analise_modal_fachada` / `mascara_regioes_prioritarias`), falta o painel
   🧊 Modal/OSP no `JanelaPlanejamentoHeritage`. Depois Fases 2–13 conforme o
   plano (14–16 opcionais).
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
  (baseline: 1180 passed / 10 skipped). GUI: `QT_QPA_PLATFORM=offscreen` nos testes.
- Subagentes codificadores fazem o trabalho pesado com briefs precisos; validação
  de execução real (não só testes mockados) pegou 2 bugs nesta sessão (multiple
  models + look-at) — **fotogrametria e GUI 3D sempre validadas de verdade com
  display e dados reais**.
