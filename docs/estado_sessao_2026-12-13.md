# Estado da Sessão — 2026-12-13 (fim de noite)

**Propósito:** retomar o trabalho no Alakoro FiberSense exatamente de onde paramos.
Ao voltar, ler este arquivo antes de qualquer outra coisa — ele registra o que está
pronto, o estado do ambiente e as 3 frentes de avaliação acordadas.

---

## 1. Onde paramos

Módulo **Heritage Planning** (fibra óptica distribuída em patrimônio histórico)
está completo em 3 entregas, todas commitadas e pushadas em `main`:

| Commit | Conteúdo |
|---|---|
| `1b2e661` | MVP: ortofoto+térmica → detecção de fissuras → criticidade SHM → roteamento C++20 (raio de curvatura, gauge length) → GeometriaEstrutura + Lua MSE → editor Qt |
| `a191552` | Geração executável de ortofotos: `valida_fotos`/`escolhe_metodo`/`gera_ortofoto` (ODM via Docker ou COLMAP+OpenMVS), ação 📷 na GUI |
| `6e3c247` | **Extensão 3D** (nuvem densa → fibra em fachada não planar) + validação real da toolchain fotogramétrica |

Pipeline completo hoje: **fotos → (ODM ou COLMAP+OpenMVS) → ortofoto/nuvem →
detecção + térmica → criticidade → rota 2D ou 3D → GeoJSON + cenário Lua MSE**, com
editor Qt (`Ferramentas → 🏛️ Planejamento Heritage`).

**Suíte de testes:** 1129 passed / 7 skipped (7 skips = protobuf indisponível no
build local + docker/colmap presentes no ambiente, por design). Zero falhas.

## 2. Estado do ambiente (máquina do usuário)

- **OS:** Debian 13 (trixie), amd64 — **não é Ubuntu**.
- **Instalados e funcionando:** Docker 26.1.5 (serviço ativo, usuário no grupo
  `docker` — **requer re-login para valer sem sudo nas sessões novas**),
  COLMAP 3.10 (apt, **CPU-only, sem CUDA**), OpenMVS 2.4.0 (binários oficiais
  GitHub em `/usr/local/bin`), imagem `opendronemap/odm:latest` (1,66 GB) no Docker.
- **GPU:** RTX 4050 Laptop presente, mas ainda não aproveitada (COLMAP sem CUDA;
  ODM sem `nvidia-container-toolkit`). Melhoria futura opcional.
- **Atenção:** `/tmp` é **tmpfs de 3,6 GB** (RAM). Trabalhos fotogramétricos
  grandes → usar `/var/tmp` (disco tem ~386 GB livres). Nuvem de 139k pontos +
  depth maps couberam, mas datasets reais de drone não caberão.
- **Venv do projeto:** `.venv/` com numpy/scipy/PySide6/lupa/torch/opencv-headless/
  onnxruntime/onnx/PyOpenGL(4.0.0, extra `heritage3d`). O `_alakoro_core*.so` está
  **copiado** em `alakoro_core/` (workaround do install não-editável; **repetir o
  `cp` após qualquer rebuild do C++**: `cp .venv/lib/python3.13/site-packages/
  alakoro_core/_alakoro_core*.so alakoro_core/`).
- **Validação real já feita:** 8 fotos sintéticas de uma fachada 8×6 m
  (homografias pinhole) → COLMAP+OpenMVS **reais** → nuvem densa de 139.012
  pontos em 29 s → `planeja_fibra_3d` colou a rota na superfície (desnível de
  16 mm detectado, 69 fixações estimadas). Scripts de geração das fotos estavam
  em `/tmp` (apagados ao reiniciar); se necessário, regenerar com o mesmo
  procedimento (parede texturizada de alto contraste — textura rica é
  **essencial**: com textura pobre o SfM falha com ~20 matches/par).

### Quirks reais documentados (não re-descobrir!)
1. `colmap mapper` (≥3.9) exige `--output_path` pré-existente → o runner cria `sparse/`.
2. OpenMVS **não lê** formato COLMAP → etapa `InterfaceCOLMAP` no meio do pipeline
   (`--input-file` = **raiz** do undistort; ele mesmo procura o subdiretório `sparse`).
3. Utilitários OpenMVS resolvem imagens relativas contra o CWD → sempre passar
   `--working-folder`.
4. O binário Linux do OpenMVS v2.4.0 **não grava o projeto `scene_dense_mesh.mvs`**
   (só o PLY da malha) → `TextureMesh` é etapa opcional (`texturizar=False` default).
   Isso **bloqueia parcialmente** a frente 5.2 (ortofoto via TextureMesh) — ver §4.
5. `scene_dense.ply` do OpenMVS declara `property list uint8 uint32 view_indices/
   view_weights` no vertex → o parser PLY do Alakoro é schema-driven e tolera isso.

## 3. Documentação e onde está cada coisa

- Doc mestre do módulo: `docs/planejamento_heritage_ortofotos.md` (MVP implementado,
  quirks da validação real na seção 6 item 5, etapas futuras na seção 7).
- CHANGELOG.md registra as 3 entregas em `[Unreleased]` (Adições + Correções).
- READMEs ×4 idiomas (PT/EN/ES/ZH) têm a seção do módulo.
- Código: `alakoro/heritage/` (io_ortofoto, deteccao, termografia, criticidade,
  planejamento, mse_integracao, fotogrametria, inferencia, **nuvem**, **rota3d**),
  núcleo C++ `alakoro/cpp/include/alakoro/heritage_survey.hpp`, GUI
  `alakoro/gui/heritage_planning.py`. Extras pip: `heritage` (cv2/onnxruntime),
  `heritage3d` (PyOpenGL).
- **Faltou commitar nada** — working tree limpo na hora de dormir.

## 4. Ao retornar: 3 frentes de avaliação (acordadas)

### 4.1 Visão 3D — `heritage3d` (PyOpenGL) — *prioridade provável*
Hoje: a janela tem ação "🧊 Abrir nuvem de pontos (PLY)" + "⤴️ Reerguer para 3D",
e um `GLViewWidget` (pyqtgraph.opengl) **atrás de guard `HAS_GL`** — instalado, mas
**nunca visto rodar com display** (os testes rodam offscreen e só garantem que a
janela não quebra). Avaliar:
- Renderização real no desktop do usuário (mesa/OpenGL do sistema; PyQtGraph GL
  pode falhar em alguns drivers — ter fallback pronto: degradação para o painel 2D
  já existe, garantir mensagem clara).
- Performance com nuvens reais (139k pontos): subamostragem adaptativa no widget
  (já há subsample; verificar limite confortável e LOD).
- Interação: girar/zoom é trivial; **definir origem/destino com clique em 3D**
  (unproject do pixel no ray mais próximo da nuvem) seria o salto de UX.
- Alternativas se PyOpenGL/pyqtgraph-GL não renderizar bem: `pyvista`(vtk, pesado),
  ou render próprio via `matplotlib` 3D (leve, lento). Avaliar custo/benefício.

### 4.2 Ortofoto direto da malha — flag `--orthographic-image-resolution` do TextureMesh
Achado da validação real: o `TextureMesh --help` (v2.4.0) expõe
`--orthographic-image-resolution arg (=0)` — *"orthographic image resolution to be
generated from the textured mesh — the mesh is expected to be already geo-referenced
or at least properly oriented"*. Caminho promissor para **ortofoto sem ODM/Docker**.
**Bloqueio conhecido (quirk 4):** o pipeline precisa do `scene_dense_mesh.mvs` que o
binário Linux não grava. Opções a avaliar, em ordem de custo:
1. Verificar se há flag/opção do ReconstructMesh v2.4.0 que force o save do projeto
   (investigar source do OpenMVS; possível bug do build Ubuntu);
2. Compilar o OpenMVS do source nesta máquina (16 cores; deps via apt: Boost, CGAL,
   Eigen, OpenCV, Ceres — ~30-60 min) e validar o save;
3. Testar a flag em malha texturizada obtida de outro caminho (ex.: importar PLY da
   malha no OpenMVS via InterfaceCOLMAP + ReconstructMesh em build que salve).
Se funcionar: adicionar método `gera_ortofoto_da_malha()` em `fotogrametria.py`
(COLMAP+OpenMVS vira caminho completo de ortofoto sem Docker) + testes.

### 4.3 Análise modal FEA para OSP (MAC/EffI) + PDAL — *atenção: não é OpenFOAM*
O usuário sugeriu OpenFOAM — **esclarecimento técnico registrado:** OpenFOAM é
**CFD (fluidos)**, não serve para análise modal estrutural de alvenaria. Para
MAC (Modal Assurance Criterion) / EffI (Effective Independence) de posicionamento
ótimo de sensores (literatura: Chaves et al. 2023/2025, já citada no doc mestre)
o que se precisa são **matrizes M/K e autovetores modais** de um modelo estrutural.
Candidatos a avaliar:
1. **Modelo reduzido próprio (recomendado para MVP):** vigas/cascas de alvenaria
   (Euler-Bernoulli / placa de Kirchhoff) discretizados → `scipy.sparse.linalg.eigsh`
   (autovalores de k~10-20 modos) → MAC/EffI puros NumPy/SciPy. Zero deps novas,
   totalmente testável, coerente com o estilo do repositório. A malha do OpenMVS
   (simplificada/voxelizada) pode fornecer a geometria e as condições de contorno
   (apoios nos contatos com o solo/vigas de amarração).
2. **Code_Aster** (open-source, francês — referência em modal de estruturas
   históricas) ou **CalculiX**/`Elmer FEM`: mais rigorosos, mas acoplam dependência
   pesada externa (estilo ODM/COLMAP — executar como extras opcionais, não
   embutir).
3. Entrada: nuvem densa já é consumida (`nuvem.py`); a FEA simplificada se beneficia
   da `scene_dense_mesh.ply` (malha) que o pipeline COLMAP já produz.
Saída desejada: pontos ótimos de instalação (pós-fibra/DAS) alimentando o
`combina_criticidade` (regiões prioritárias) e validação da detectabilidade dos
modos com o gauge length (`mse.hpp` já tem `filtra_gauge_sinc` — conectar).

**PDAL para formatos além de PLY:** avaliar `apt install pdal` (Debian 13 tem) ou
`pip install pdal` (wheels com libpdal embutida). Manter como extra opcional
(`HAS_PDAL`, mesmo padrão de GDAL): LAS/LAZ/XYZ/E57 → DataFrame de pontos →
`voxeliza`/`ajusta_plano` existentes. Parser PLY próprio permanece (zero-dep).

## 5. Convenções de trabalho (manter)

- Commits em PT no estilo `feat(escopo): resumo` — histórico em `git log`.
- Todo código novo: nomes PT, docstrings bilíngues com Parameters NumPy + unidades
  (teste `tests/test_docstrings_units.py` valida), mensagens de erro PT,
  extras opcionais com guard `HAS_X` (padrão GDAL/Lua), sem novas deps no núcleo
  C++ (STL puro).
- Rodar `.venv/bin/python -m pytest tests/ -q` da raiz antes de commitar
  (baseline: 1129 passed / 7 skipped). GUI: `QT_QPA_PLATFORM=offscreen` nos testes.
- Subagentes codificadores fazem o trabalho pesado com briefs precisos; verificação
  de execução real (não só testes mockados) pegou 4 bugs nesta sessão — **sempre
  validar fotogrametria de verdade quando tocar nela**.
