# Estado da Sessão — 2026-12-28 (fim de tarde)

**Propósito:** retomar o trabalho no Alakoro FiberSense exatamente de onde paramos.
Ao voltar, ler este arquivo antes de qualquer outra coisa — ele registra o que está
pronto, o estado do ambiente e as frentes pendentes.

---

## 1. Onde paramos

Módulo **Heritage Planning** completo, incluindo a **frente 4.1 (visão 3D)** que
avaliávamos: a vista OpenGL agora tem **picking 3D** — clique esquerdo na nuvem
define origem/destino (mesmo ciclo do clique 2D), com marcadores 3D e câmera
auto-enquadrada. Commitado em `main` (ver `git log`).

Pipeline completo hoje: **fotos → (ODM ou COLMAP+OpenMVS) → ortofoto/nuvem →
detecção + térmica → criticidade → rota 2D ou 3D → GeoJSON + cenário Lua MSE**,
com editor Qt (`Ferramentas → 🏛️ Planejamento Heritage`), agora com picking 3D.

**Suíte de testes:** 1176 passed / 9 skipped (9 skips = protobuf indisponível no
build local + docker/colmap presentes + PDAL não instalado, por design). Zero
falhas.

## 2. O que foi entregue nesta sessão (2026-12-28)

1. **Diagnóstico da vista 3D "vazia"** (achado central): o GL renderiza bem no
   desktop (RTX 4050, Xorg :0, mesa/OpenGL), mas a câmera padrão do
   `GLViewWidget` mira a origem do sistema de coordenadas — e a nuvem reconstruída
   fica fora dali. **Correção:** `_atualizar_vista_3d` auto-enquadra
   (`setCameraPosition(pos=Vector(centroide), distance=2×extensão)`) na primeira
   nuvem carregada (`_camera_3d_enquadrada`).
2. **Picking 3D** (`alakoro/heritage/rota3d.py`): `raio_a_partir_do_pixel`
   (unproject NDC near/far por `(P·V)^-1`, row-major com `.T` do
   `QMatrix4x4.data()` column-major) + `ponto_mais_proximo_do_raio`
   (perpendicular ao raio, penalidade para pontos atrás da câmera). GUI:
   `_Vista3D(GLViewWidget)` emite `ponto_escolhido`; `_ao_ponto_3d_escolhido`
   mapeia o ponto → uv → célula e reutiliza `_definir_origem_destino` (lógica do
   clique 2D extraída para método compartilhado). Marcadores azul/vermelho na
   nuvem; "Limpar rota" reseta.
3. **Validação E2E real** (display :0, `QTest.mouseClick`): nuvem densa de
   **213.603 pontos** (regenerada nesta sessão — ver §3) → detecção → pick
   origem (67, 3) → pick destino (8, 94) → rota 3D de 92 vértices / 2,32 m
   colada na superfície. Screenshots em `/var/tmp/alakoro_3d_test/`.
4. **Exemplo preservado:** `examples/gera_fotos_fachada_sintetica.py` — o
   gerador de fotos sintéticas da fachada agora é parte do repo (antes vivia em
   `/tmp` e se perdeu). **Nota:** as câmeras devem ser centradas no CENTRO da
   parede (4, 3) — centrar na origem do muro foi o bug da primeira regeneração
   (SfM registrou só 4/8 imagens e nuvem de 8,4k pontos num canto).
5. **Testes:** +12 (8 de matemática do picking + 4 de GUI). Suíte: 1141/7.
6. **Frente 4.2 (ortofoto da malha, noite):** flag `--orthographic-image-
   resolution` **descartada** (top-down + segfault). Entregue
   `alakoro/heritage/ortofoto.py` (parser PLY de malha + rasterização
   ortográfica própria no plano PCA com z-buffer) + `gera_ortofoto_da_malha(cfg)`
   em `fotogrametria.py`; 3 quirks do OpenMVS corrigidos em `comandos_colmap`
   (`--archive-type 2`, `-p` explícito, seam leveling desligado — A/B real:
   textura 99% preta → 0,2%). COLMAP+OpenMVS virou caminho completo de ortofoto
   sem Docker, validado ponta-a-ponta (8 fotos → ortofoto com tijolos/janela/
   rachaduras). +15 testes. Suíte: 1156/7.
7. **Frente 4.3 (FEA modal MAC/EffI + PDAL, noite):** `alakoro/heritage/modal.py`
   — placa fina de Kirchhoff (elemento ACM, K e M consistentes por Gauss 4×4),
   apoios simples/engastado, eigsh, catálogo mecânico homogeneizado próprio;
   validada contra a solução analítica de Navier (≤ 2,3% nas frequências,
   pares (m,n) exatos, MAC identidade); MAC + EffI (Kammer) +
   detectabilidade por gauge length com `mse_gauge_sinc_d` (calibrado contra
   |sinc(L/λ)|); `analise_modal_fachada()` + `mascara_regioes_prioritarias()`
   (alimenta `combina_criticidade`). E2E: 8×6 m tijolo 40 cm → 1º modo 12,6 Hz,
   8 sensores nos antinós, detecção ≥ 0,81 c/ gauge 2 m. PDAL: **não há pacote
   no Debian 13** e o wheel do PyPI falha sem libPDAL → módulo
   `alakoro/heritage/io_pdal.py` pronto atrás do guard `HAS_PDAL` (parser PLY
   próprio continua zero-dep). +20 testes. Suíte: 1176/9.

## 3. Estado do ambiente (máquina do usuário) — ATUALIZADO

- **OS:** Debian 13 (trixie), amd64. DISPLAY :0 (Xorg) disponível para testes
  GUI reais com screenshot; `QT_QPA_PLATFORM=offscreen` nos testes.
- **Fotogrametria real validada de novo hoje:** COLMAP 3.10 (CPU) + OpenMVS
  2.4.0; 8 fotos sintéticas (exemplo do repo) → nuvem densa 213.603 pontos.
  Quirk novo: com câmeras fronto-paralelas e alvo plano, o SfM tem liberdade
  de gauge na profundidade — a nuvem reconstruída cobre a parede inteira
  (aspecto 1,34 ≈ 8/6 do muro) mas com escala arbitrária e profundidade
  exagerada (~5×). Para o planejamento não importa (projeção no plano PCA).
- **✅ RESOLVIDO — venv agora é EDITÁVEL:** `pip install -e . --no-deps`
  (scikit-build-core) feito em 2026-12-28. O `alakoro` importa direto do repo e
  o `_alakoro_core*.so` é o build fresco em site-packages (142 bindings
  verificados, da raiz do repo e de fora dela). A cópia stale do `.so` no
  workaround `alakoro_core/` foi **removida** — se rebuildar o C++ de propósito,
  basta `pip install -e . --no-deps` de novo (nada de `cp` manual).
  Sintoma que isto causava antes: scripts de fora da raiz importavam código velho
  (faltou `_abrir_nuvem`, faltou o fix do `sparse/`).
- **✅ AMBIENTE FULL (2026-12-28, noite):** `pip install -e ".[gui,ml,streaming,
  mse,calibration,heritage,heritage3d,dev,docs]"` + `libgdal-dev` (apt) +
  `GDAL==3.10.3` no venv → todos os extras ativos (`HAS_GDAL=True`,
  `HAS_GL=True`, torch CPU 2.13, lupa 2.8, cv2 5.1, onnxruntime 1.32,
  fastavro, kafka-python, PyOpenGL). Suíte com GDAL ativo: 1175 passed /
  10 skipped (o skip extra é o cenário "sem GDAL" que agora pula por design).
  **Faltam só:** PDAL (Fase 15 — libPDAL não empacotado no Debian 13).
- Artefatos de validação de hoje em `/var/tmp/alakoro_3d_test/` (nuvem
  `saida/mvs/scene_dense.ply`, fotos, screenshots, script e2e) — `/var/tmp`
  sobrevive reboot, mas regenerável via exemplo do repo.

## 4. Quirks reais documentados (não re-descobrir!)

1. `colmap mapper` (≥3.9) exige `--output_path` pré-existente → o runner cria `sparse/`.
2. OpenMVS **não lê** formato COLMAP → etapa `InterfaceCOLMAP` no meio do pipeline
   (`--input-file` = **raiz** do undistort; ele mesmo procura o subdiretório `sparse`).
3. Utilitários OpenMVS resolvem imagens relativas contra o CWD → sempre passar
   `--working-folder`.
4. Binário Linux do OpenMVS v2.4.0 **não grava `scene_dense_mesh.mvs`** (só PLY da
   malha) → `TextureMesh` opcional (`texturizar=False` default). Bloqueia a
   frente 4.2 (ortofoto via `--orthographic-image-resolution`) — ver §5.
5. `scene_dense.ply` declara `property list uint8 uint32 view_indices/view_weights`
   no vertex → parser PLY do Alakoro é schema-driven e tolera isso.
6. **(novo)** `QMatrix4x4.data()` é **column-major** → transpor com
   `.reshape(4, 4).T` antes de usar com NumPy row-major (picking 3D).
7. **(novo)** `GLViewWidget.setCameraPosition(pos=...)` exige `pyqtgraph.Vector`
   (ou outro objeto com `.x()/.y()/.z()`) — tupla/plano NumPy quebra em
   `paintGL`.
8. **(novo)** Screenshot de `GLViewWidget` com `grabFramebuffer()` logo após
   `show()` falha (FBO incompleto) — esperar o paint (timer + `processEvents`).
9. **(novo, OpenMVS v2.4.0)** `ReconstructMesh` só grava o projeto
   `scene_dense_mesh.mvs` com `--archive-type != -1` (ex.: `--archive-type 2`);
   com archive explícito o `--pointcloud-file` PERDE o default → `-p
   scene_dense.ply` obrigatório (sem ele: malha vazia, 0 vértices).
10. **(novo, OpenMVS v2.4.0)** Seam leveling do `TextureMesh` colapsa em cenas
    quase planares: default = textura ~99% preta; `--local-seam-leveling 0`
    sozinho ainda estraga (34%); precisa AMBOS `--global-seam-leveling 0
    --local-seam-leveling 0` (0,04% preto). Trade-off: emendas de vista visíveis.
11. **(novo, OpenMVS v2.4.0)** `--orthographic-image-resolution` do TextureMesh
    é **top-down** (terreno de drone) e **segfaulta** com fachadas verticais.
    Usar `alakoro/heritage/ortofoto.py` (projeção ortográfica própria no plano
    PCA com z-buffer). Atlas OpenMVS tem UV com origem embaixo (OpenGL) →
    inverter v ao amostrar com PIL.
12. **(novo)** Escala do SfM é instável em cenas sintéticas quase planares
    (gauge de profundidade): reconstruções repetidas do mesmo dataset podem
    sair em escalas arbitrárias (ex.: 2 m vs 4 mm de extensão). A ortofoto da
    malha é agnóstica (GSD nominal); âncoras reais vêm de EXIF/GCP em fotos de
    verdade.

## 5. Ao retornar: frentes restantes

### 5.1 ~~Ortofoto direto da malha~~ — **CONCLUÍDA em 2026-12-28 (noite)**
A flag `--orthographic-image-resolution` foi **descartada** (top-down = terreno;
segfaulta no binário Linux v2.4.0 com fachadas). Solução entregue:
`alakoro/heritage/ortofoto.py` (parser PLY de malha + rasterização ortográfica
própria no plano PCA com z-buffer) + `gera_ortofoto_da_malha(cfg)` em
`fotogrametria.py`. COLMAP+OpenMVS agora é caminho completo de ortofoto sem
Docker. 3 quirks do OpenMVS v2.4.0 corrigidos em `comandos_colmap` (ver §4
itens 9-11). Validado ponta-a-ponta com fotos sintéticas; 15 testes novos.

### 5.2 ~~Análise modal FEA para OSP (MAC/EffI) + PDAL~~ — **CONCLUÍDA em 2026-12-28 (noite)**
Modelo reduzido próprio em `alakoro/heritage/modal.py` (placa de Kirchhoff,
validada contra Navier; MAC/EffI; detectabilidade com `mse_gauge_sinc_d`;
pontos ótimos → `combina_criticidade`). PDAL avaliado: sem pacote no Debian 13
(wheel exige libPDAL) → módulo `io_pdal.py` guardado em `HAS_PDAL`, parser PLY
próprio permanece zero-dep. **Etapas futuras desta linha:** geometria não
retangular/extrusão da malha OpenMVS; EffI sobre curvatura (observável DAS
direto); solvers externos (Code_Aster/CalculiX) como extras.

## 6. Convenções de trabalho (manter)

- Commits em PT no estilo `feat(escopo): resumo` — histórico em `git log`.
- Todo código novo: nomes PT, docstrings bilíngues com Parameters NumPy + unidades
  (teste `tests/test_docstrings_units.py` valida os módulos simulation/validation/ml;
  heritage segue o mesmo padrão por consistência), mensagens de erro PT, extras
  opcionais com guard `HAS_X`, sem novas deps no núcleo C++ (STL puro).
- Rodar `.venv/bin/python -m pytest tests/ -q` da raiz antes de commitar
  (baseline: 1141 passed / 7 skipped). GUI: `QT_QPA_PLATFORM=offscreen` nos testes.
- Subagentes codificadores fazem o trabalho pesado com briefs precisos; validação
  de execução real (não só testes mockados) pegou 4 bugs na sessão anterior — 
  **fotogrametria e GUI 3D sempre validadas de verdade com display e dados reais**.
