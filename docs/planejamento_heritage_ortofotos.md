# Módulo de Planejamento de Instrumentação Heritage por Ortofotos (MSE / SHM)

**Data de registro:** 2026-12-11
**Última atualização:** 2026-12-28 (6ª revisão, noite) — **análise modal FEA simplificada para OSP (MAC/EffI)** em `alakoro/heritage/modal.py` (placa de Kirchhoff validada contra a solução de Navier ≤ 2,3%, EffI de Kammer, detectabilidade com o filtro `mse_gauge_sinc_d`) + PDAL avaliado e entregue como extra opcional `HAS_PDAL` (sem pacote no Debian 13; wheel exige libPDAL) + 20 testes. (5ª) — **ortofoto da malha texturizada sem Docker** (`ortofoto.py` + `gera_ortofoto_da_malha`; flag `--orthographic-image-resolution` descartada — top-down e segfaulta em fachadas; 3 quirks do OpenMVS v2.4.0 corrigidos) + 15 testes. (4ª) — **interação 3D na vista OpenGL**: picking com o mouse, câmera auto-enquadrada, marcadores 3D; E2E com nuvem de 213.603 pontos + 11 testes.
**Status:** **MVP implementado (2026-12-13).** Disponível em `alakoro/heritage/` (Python), `alakoro/cpp/include/alakoro/heritage_survey.hpp` (núcleo C++20 header-only) e `alakoro/gui/heritage_planning.py` (editor Qt, menu Ferramentas da janela principal).
**Contexto:** registrado *ipsi litteris* a partir da avaliação técnica e científica sobre a viabilidade de processar ortofotos de igrejas e ruínas históricas para gerar automaticamente mapas com os pontos e percursos recomendados de instalação da fibra óptica distribuída (DTS/DSS/DAS) em Monitoramento da Saúde Estrutural (SHM).

---

## 1. Motivação e opinião técnica

Sim — esse seria um dos módulos mais valiosos que o Alakoro poderia ganhar. Ele atacaria uma lacuna real que hoje existe no próprio código: o MSE (`alakoro/mse/structures.py:79`) já simula e interpreta a saúde de igrejas coloniais mistas (alvenaria + madeira), **mas parte do pressuposto de que a fibra já está instalada** (`GeometriaEstrutura` com `trechos`, `exposicao`, `material` e `orientacao`, além de `profundidade_posicoes`). A ontologia já prevê `InstalacaoFibra` (`alakoro/ontology/estruturas.py:339`, com `comprimento_m` e `tecnica`: `"colada" | "embutida_junta" | "ranhura"`).

Um módulo de planejamento por ortofotos responderia à pergunta anterior à instalação: **"onde instalar a fibra para capturar o máximo de informação estrutural com o mínimo de intervenção no patrimônio?"**

## 2. Fundamentação científica

Essa abordagem já tem respaldo na literatura de patrimônio:

- **Fibra óptica guiada por fotogrametria:** Bellagamba, Caponero & Mongelli (2019) monitoraram a propagação de fissuras em uma torre das **Muralhas Aurelianas, em Roma**, combinando reconstrução fotogramétrica 3D (que mapeou as fissuras e alimentou um modelo de elementos finitos para análise modal) com sensores de fibra óptica (FBG) posicionados exatamente nas fissuras principais — caso descrito na revisão de [Rossi et al., 2023, *Applied Sciences* 13(11):6450](https://www.mdpi.com/2076-3417/13/11/6450) (referência 162: Bellagamba, I.; Caponero, M.; Mongelli, M. *Using Fiber-Optic Sensors and 3D Photogrammetric Reconstruction for Crack Pattern Monitoring of Masonry Structures at the Aurelian Walls in Rome, Italy*. WIT Trans. Built Environ. 2019, 191, 457–465).
- **Posicionamento ótimo de sensores (OSP) em igrejas:** Chaves et al. aplicaram e compararam métricas formais de OSP (como *Modal Assurance Criterion* — MAC — e *Effective Independence*) na **Igreja de Santa Ana, em Sevilha (Espanha)**, mostrando que a escolha dos pontos de medição muda drasticamente a capacidade de identificar os modos de vibração e o dano, bem como a influência dos dados de entrada ([Chaves et al., 2025, *Sensors* 25(13):4212](https://www.mdpi.com/1424-8220/25/13/4212) e [Chaves et al., 2023, *Sensors* 23(22)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10708342/); ver também a versão de conferência em IOMAC 2025, *Optimal Sensor Placement in Heritage Buildings: A Comparative Study of Optimal Sensor Placement Metrics*).
- **Detecção de fissuras em ortofotos de estruturas históricas:** a revisão sistemática de [Feng et al., 2026, *npj Heritage Science* 14:556](https://www.nature.com/articles/s40494-026-02744-9) (158 estudos, incluindo Preciado et al., 2022, sobre igrejas coloniais e edificações antigas de alvenaria) mostra que a combinação de fotogrametria UAV, segmentação por imagem/deep learning (U-Net, YOLO, CrackFormer, Mamba) e esqueletização de fissuras (comprimento por distância euclidiana / cadeia de Freeman, largura por círculo tangente máximo) é o estado da arte. O trabalho alerta para um ponto crucial no caso luso-brasileiro: **alvenaria com cal e madeira exigem tratamento diferenciado**, porque juntas de argamassa, textura de tijolo/pedra e veios da madeira geram falsos positivos se o algoritmo não distinguir material e padrão de fissura.
- **Base física já incorporada ao MSE do Alakoro:** Glass & Zelinka (2021, USDA FPL-GTR-282), Chudnoff (1984), Anaf et al. (2020, *Sensors* 20:305), O'Ceallaigh et al. (2018, WCTE), Eurocode 5, Tu et al. (2022, *Forests* 13:631), Zhu et al. (2022, *Sensors* 22:7550), Brincker et al. (2001, FDD), Baraccani et al. (2020) e Lopez et al. (2019), além de Dean, Cuny & Hartog (2017) e Shragge et al. (2022) para o efeito de *gauge length*.

## 3. Como o módulo funcionaria no Alakoro

Em vez de apenas "marcar pontos", o diferencial seria **rotear a fibra como um caminho contínuo**, respeitando a física do DFOS que já implementamos:

1. **Leitura da ortofoto e escala real:** carregar GeoTIFF (ou imagem com GSD em cm/pixel informado), convertendo pixels em metros.
2. **Mapa de danos e materiais:** segmentar fissuras (métodos clássicos de visão computacional e, opcionalmente, redes neurais), medir comprimento e orientação por esqueletização, e classificar regiões de alvenaria vs. madeira, cantos de vergas/arcos, base de torres e fachadas com maior exposição solar/umidade.
3. **Mapa de criticidade SHM:** cruzar intensidade/orientação das fissuras com a vulnerabilidade de cada elemento (ex.: fissura diagonal em pé-direito pesa mais que uma junta horizontal; torre sineira pesa mais que muro de fechamento).
4. **Roteamento ótimo da fibra (otimização em grafo):** calcular o percurso que maximiza a cobertura das zonas críticas respeitando:
   - **Gauge length ($L_G$):** trechos de medição cruzando fissuras preferencialmente na perpendicular, com comprimento de ancoragem compatível com $L_G$;
   - **Raio mínimo de curvatura** da fibra (evitar curvas fechadas que causam perda óptica);
   - **Comprimento máximo** do carretel e perdas por atenuação;
   - **Mínima intervenção** (princípio do ICOMOS, citado por Rossi et al., 2023): priorizar juntas de argamassa, rodapés e coroamentos, desviando de pinturas, azulejos e talhas.
5. **Saída integrada ao Alakoro:** mapa exportado (GeoJSON/PDF/SVG) + geração automática de `TrechoExposicao`/`GeometriaEstrutura` e um script Lua para **simular antes da obra** quais fissuras, recalques e modos de vibração aquela instalação conseguiria detectar.

## 4. Viabilidade com C++, Qt e bibliotecas open source

Sim, integralmente. Boa parte do caminho já está disponível no ambiente de desenvolvimento e no repositório:

| Camada | Tecnologia open source | Papel no módulo |
|---|---|---|
| **Núcleo C++20** | C++20 (`std::span`, concepts, resultado move-only) | Roteamento em grafo de grade (Dijkstra com estado de rumo, restrição de curvatura, bônus de perpendicularidade) — **MVP entregue** em `heritage_survey.hpp`, sem dependência de Boost.Graph/Eigen3 |
| **Visão computacional** | **OpenCV** (acelerador) + **ONNX Runtime** para redes U-Net/YOLO exportadas do PyTorch | Realce de contraste (CLAHE), tiling da ortofoto, morfologia pós-inferência e inferência neural sem acoplar PyTorch ao pipeline de campo — **MVP entregue**: detecção clássica em NumPy/SciPy puro + ONNX/OpenCV como extra `heritage` |
| **Georreferenciamento** | **GDAL/OGR** | Leitura de GeoTIFF com GSD/CRS automáticos **implementada** (GDAL opcional); escrita nativa de GeoTIFF/GeoPackage em SIRGAS 2000 = *etapa futura* (a exportação GeoJSON já é feita em coordenadas locais) |
| **Fotogrametria** | **OpenDroneMap (ODM)** / **COLMAP + OpenMVS** | Gerar a própria ortofoto e nuvem de pontos 3D caso o usuário forneça apenas fotos de drone/fachada — **MVP entregue** (`fotogrametria.py`: construtores de comando; executáveis externos não embutidos) |
| **Interface Qt6** | **Qt 6.8.2** — `QGraphicsView`/`QGraphicsScene` com *tiling* | Visualizar ortofotos de alta resolução, sobrepor fissuras, editar a rota da fibra manualmente e exportar PDF/SVG — **MVP entregue** (`JanelaPlanejamentoHeritage` + `HeritagePlanningView`, PySide6 + PyQtGraph); *tiling* gigapixel e exportação PDF/SVG = *etapas futuras* |
| **Integração Alakoro** | `alakoro_core` (pybind11) + `alakoro/mse/` + `JanelaVisualizacaoMSE` | Exposto como módulo Python + extra opcional `heritage` (sem quebrar quem compila o núcleo sem OpenCV/GDAL, como já fazemos com Lua e Protobuf) — **MVP entregue** |

## 5. Limitações que precisamos deixar claras desde o início

- **Resolução manda:** para medir largura de fissuras finas (< 1 mm), o GSD da ortofoto precisa ser da ordem de 0,2–0,5 mm/pixel (voo baixo ou câmera de fachada). Ortofotos de voo alto (2–5 cm/pixel) servem para mapear o padrão geral de danos e planejar macro-rotas, não para medir micro-fissuras.
- **Ortofoto vê só a superfície:** fissuras sob reboco espesso, infiltrações internas ou deterioração oculta em vigas de madeira não aparecem na imagem — por isso a térmica **entrou no escopo do MVP** (overlay de radiometria 16-bit → anomalia ΔT robusta, `alakoro/heritage/termografia.py`); inspeções complementares (GPR, endoscopia) seguem fora do escopo (Rossi et al., 2023).
- **Decisão assistida, não automática:** a saída é um **projeto preliminar de instrumentação** para validação de um engenheiro, e qualquer instalação em igreja tombada depende de autorização do IPHAN/órgão de preservação local.

## 6. MVP — o que foi implementado (2026-12-13)

Recorte do MVP **entregue**. A imagem térmica entrou no escopo (overlay opcional que
revela dano oculto); fotogrametria e inferência ONNX foram implementadas como etapas
opcionais (dependências externas/extra `heritage`); o pipeline clássico
ortofoto → detecção → criticidade → roteamento → MSE roda só com NumPy/SciPy/Pillow.

1. **Entrada — ortofoto + GSD (`alakoro/heritage/io_ortofoto.py`) — IMPLEMENTADO:**
   `carrega_ortofoto` lê PNG/TIFF/JPG (8/16-bit, RGB → luminância Rec.601) e
   GeoTIFF georreferenciado, do qual deriva **GSD [m/px] e CRS automaticamente quando
   GDAL está instalado** (`HAS_GDAL`); `gsd_m_px` explícito cobre imagens sem
   georreferência (drone ou câmera fotográfica, via ortofoto pronta).
2. **Termografia (`alakoro/heritage/termografia.py`) — IMPLEMENTADA (entrou no
   escopo do MVP):** `carrega_termal` converte radiometria 16-bit (FLIR-type, DN → °C
   com escala/offset) e `mapa_anomalia_termal` normaliza os desvios por estatística
   robusta (mediana + percentil) em anomalia [0,1] — infiltração/umidade e
   desagregações internas = dano oculto invisível na superfície da ortofoto.
3. **Detecção clássica (`alakoro/heritage/deteccao.py`) — IMPLEMENTADA:** blackhat
   morfológico (raio físico em mm convertido via GSD) + limiar de Otsu combinado com
   contraste mínimo (protege imagens SEM fissuras, nas quais o Otsu degenera) +
   remoção de objetos pequenos (área mínima em mm²) + esqueletização Zhang-Suen +
   tensor de estrutura → máscara, esqueleto, orientação da tangente [rad], densidade
   [0,1], comprimento total [m] e largura média [m]. Puro NumPy/SciPy, sem extras.
4. **Inferência ONNX (`alakoro/heritage/inferencia.py`) — IMPLEMENTADA (extra
   `heritage`):** segmentação de fissuras com redes U-Net/YOLO exportadas do PyTorch,
   executadas em **onnxruntime**, com **OpenCV como acelerador** de pré/pós-
   processamento (CLAHE, tiling, morfologia). Deriva os MESMOS mapas de orientação
   [rad] e densidade [0,1] da detecção clássica — contrato idêntico ao roteador.
   Ambos entram como extra opcional `heritage` (`opencv-python-headless>=4.8.0`,
   `onnxruntime>=1.16.0`), sem tocar o build do núcleo C++.
5. **Fotogrametria (`alakoro/heritage/fotogrametria.py`) — IMPLEMENTADA e EXECUTÁVEL:**
   gerar a própria ortofoto quando o usuário fornece apenas fotos de drone/fachada —
   **OpenDroneMap (ODM)** via Docker (ortofoto + DSM diretamente) ou **COLMAP +
   OpenMVS** (nuvem de pontos densa/malha — base da extensão 3D). API de geração:
   `valida_fotos` (≥ 3 imagens `.jpg/.jpeg/.tif/.tiff/.png` — mínimo fotogramétrico
   para SfM estável — e orientação sobre `gcp_list.txt` quando há CRS),
   `escolhe_metodo` ("auto" → ODM se Docker, senão COLMAP; preferência explícita
   validada contra as dependências, com erro PT dizendo exatamente o que instalar)
   e `gera_ortofoto(cfg, metodo, progresso)` — executa as etapas sequencialmente
   com progresso `(fração 0..1, mensagem PT)`; em falha, o `RuntimeError` inclui o
   comando, o código de retorno e as últimas ~20 linhas de stderr/stdout. Após o
   ODM, valida `odm_orthophoto.tif`/`.png` e deriva GSD/CRS via GDAL quando
   instalado. **Assimetria documentada:** COLMAP+OpenMVS não gera ortofoto — o
   método "colmap" conclui a nuvem densa em `<saida>/mvs/scene_dense.ply` e encerra
   com `RuntimeError` orientado (ortofoto exige ODM/Docker ou exportação externa da
   malha texturizada). Construtores de comando (`comandos_odm`/`comandos_colmap`)
   seguem puros e testáveis; wrappers legados mantidos como aliases deprecados.
   **Validada em execução real** (Debian 13: COLMAP 3.10 + OpenMVS 2.4.0 + Docker
   26.1.5 com `opendronemap/odm`): 8 fotos sintéticas → nuvem densa de 139.012
   pontos em 29 s. Quatro *quirks* reais endereçados no pipeline: `colmap mapper`
   (≥ 3.9) exige `--output_path` pré-existente; o OpenMVS exige a conversão
   `InterfaceCOLMAP` (não lê o formato COLMAP); os utilitários OpenMVS precisam de
   `--working-folder` explícito; e o binário Linux v2.4.0 **não grava o projeto
   `scene_dense_mesh.mvs`** (só o PLY) — por isso o `TextureMesh` é etapa opcional
   (`texturizar=False` default) e a nuvem densa é o entregável do método COLMAP.
6. **Criticidade (`alakoro/heritage/criticidade.py`) — IMPLEMENTADA:** `PesosCriticidade`
   + `combina_criticidade` — modelo aditivo com regra multiplicativa de orientação
   (`fator_diagonal` ≥ 1: fissuras a ~45° pesam mais que juntas horizontais/verticais
   de argamassa) + anomalia térmica + regiões prioritárias (máscara 0/1 de base de
   torre, vergas, arcos — hoje via API), com clip em [0,1] e guard de finitude.
7. **Núcleo C++20 (`alakoro/cpp/include/alakoro/heritage_survey.hpp`) — IMPLEMENTADO:**
   roteamento em grafo de grade 8-conectivo com estado (célula × setor de rumo, 8 setores)
   que impõe o **raio mínimo de curvatura** fisicamente (dθ = dx/R por passo, saída livre
   da origem), atrai a rota pela **criticidade normalizada [0,1]** e aplica **bônus de
   perpendicularidade às fissuras** (|sin(rumo − tangente)|; gauge length do DAS/DSS —
   fibra perpendicular à fissura maximiza a sensibilidade). Dois modos: destino fixo
   (Dijkstra) e máxima cobertura sem destino (melhor prefixo por criticidade acumulada
   por metro). Struct de parâmetros validado (CL-01: guards `std::isfinite`), resultado
   move-only, concepts C++20 (`FuncaoCustoAresta`) e spans zero-copy. Exposto via
   `alakoro_core.planeja_rota_heranca` / `comprimento_polilinha`.
8. **Planejamento e exportação (`alakoro/heritage/planejamento.py`) — IMPLEMENTADO:**
   `ConfigPlanejamentoHeranca` (espelha os parâmetros do núcleo; calibrável por Lua),
   `planejar_instalacao` (polilinha da rota em metros + comprimento + métricas) e
   `rota_para_geojson` (LineString em metros, preparada para SIRGAS 2000/UTM quando a
   ortofoto é georreferenciada via GDAL).
9. **Integração MSE (`alakoro/heritage/mse_integracao.py`) — IMPLEMENTADA:**
   `rota_para_geometria` converte a polilinha em `TrechoExposicao`/`GeometriaEstrutura`
   (trechos por material/orientação, exposição ponderada pela criticidade, mapa de
   material opcional indexado por pixel) e `gera_cenario_lua` emite o cenário pronto
   para `alakoro.mse.cenarios.carrega_cenario_lua` — **simulação pré-obra** da
   instalação proposta (quais fissuras, recalques e modos aquela rota detectaria).
10. **Editor Qt6 (`alakoro/gui/heritage_planning.py`) — IMPLEMENTADO:**
    `JanelaPlanejamentoHeritage` (menu Ferramentas da janela principal) com
    `HeritagePlanningView` (PySide6 + PyQtGraph): abre ortofoto (qualquer origem:
    drone ou câmera fotográfica) + GSD m/px, overlay de câmera térmica opcional,
    **geração de ortofoto a partir das fotos** (ação na toolbar: diálogo de opções
    GSD/qualidade/GPU/método, execução em thread com progresso por sinal, GSD
    solicitado ao usuário quando não derivável do GeoTIFF), detecção e
    planejamento em thread, cliques definem origem/destino, overlays de
    fissuras/criticidade/térmica, export GeoJSON e geração de cenário Lua MSE.
11. **Calibração Lua:** `examples/calibracao_heritage_planning.lua` — mesma mecânica
    dos demais calibráveis da plataforma (`aplica_calibracao` sobre
    `ConfigPlanejamentoHeranca`), com passo_m/comprimento/raio/pesos documentados.
12. **Limitações do MVP (erros orientados):** grade de planejamento muito fina para o
    raio mínimo de curvatura gera `ValueError` orientado (aumente `passo_m` — teto do
    contador em 64 passos retos); destino inalcançável sob o orçamento de curvatura
    lança exceção em vez de rota degenerada; `orientacao_fissuras` exige valores
    finitos (use `np.nan_to_num(..., nan=0.0)` fora do esqueleto, como na GUI).
13. **Testes:** 144 novos (39 survey C++, 40 detecção/térmica, 13 fotogrametria,
    23 geração executável/GUI — subprocess e `gera_ortofoto` mockados,
    20 integração MSE, 9 GUI Qt) — suíte completa 1100 passed / 5 skipped.
14. **Extensão 3D (`alakoro/heritage/nuvem.py` + `alakoro/heritage/rota3d.py`) —
    IMPLEMENTADA:** planejamento em **fachadas não planares** (torres, absides,
    cantos) na estratégia "achatar para planejar, reerguer para instalar":
    parser PLY limitado e documentado (`carrega_ply`: ascii + binary_little_endian,
    só `vertex` com x/y/z + rgb/normais opcionais; big-endian/faces recusados
    com PT; < 100 pontos recusados), `voxeliza` (downsampling por voxel),
    `ajusta_plano` (PCA com convenções de sinal e `explica_variancia` — nuvem
    volumétrica demais, > 30% fora do plano, é rejeitada com erro orientado
    de recorte), `imagem_de_profundidade` (raster [m/px] com preenchimento por
    vizinho mais próximo e máscara `valida`), `cola_na_superficie` (rota 2D →
    polilinha 3D "colada" no relevo real) e `planeja_fibra_3d` (criticidade
    geométrica — proxy honesto: gradiente de profundidade alto = ressalto/
    descontinuidade, não trinca; roteador C++20 reutilizado sem mudanças;
    métricas: comprimento 3D real, desnível máximo, nº de fixações
    `ceil(comprimento/distancia_fixacao_m)`), GeoJSON Z (`rota_para_geojson_3d`)
    e cenário Lua com `profundidade_posicoes` = afastamento constante de
    fixação (`geometria_3d_para_lua`). GUI: "🧊 Abrir nuvem de pontos (PLY)"
    projeta como "ortofoto" (GSD = resolução), "⤴️ Reerguer para 3D" cola a
    rota na superfície e habilita GeoJSON-Z/Lua 3D; vista OpenGL opcional
    (extra `heritage3d` = PyOpenGL — sem ele tudo funciona sem o painel 3D)
    com **picking 3D**: clique esquerdo na nuvem define origem/destino
    direto em 3D (raio por inversa de `P·V` em `raio_a_partir_do_pixel` +
    vizinho mais próximo do raio em `ponto_mais_proximo_do_raio`, ambos em
    `rota3d.py`), câmera auto-enquadrada no centro/extensão da nuvem e
    marcadores 3D de origem/destino — validado em desktop real (Debian 13,
    Xorg) com nuvem densa de 213.603 pontos e E2E por `QTest.mouseClick`.
    **Ortofoto da malha texturizada (sem Docker):** a flag
    `--orthographic-image-resolution` do TextureMesh é top-down (terreno) e
    segfaulta em fachadas — o Alakoro projeta a própria malha
    (`scene_dense_mesh_texture.ply` + atlas) no plano PCA com z-buffer
    (`alakoro/heritage/ortofoto.py` + `gera_ortofoto_da_malha` em
    `fotogrametria.py`); o `texturizar=True` agora entrega malha texturizada
    funcional (3 quirks do OpenMVS v2.4.0 corrigidos nos comandos:
    `--archive-type 2`, `-p scene_dense.ply`, seam leveling desligado) —
    validado ponta-a-ponta com ortofoto real (tijolos/janela/rachaduras).

## 7. Etapas futuras (fora do MVP)

- **Tiling para ortofotos gigapixel** na GUI (visualização por pirâmides de tiles,
  `QGraphicsView` com cache) e **exportação PDF/SVG** do projeto de instrumentação;
- **Regiões prioritárias e mapa de materiais interativos** na GUI — hoje a máscara 0/1
  de regiões entra via API em `combina_criticidade` e o mapa de material em
  `rota_para_geometria`; a classificação automática alvenaria-vs-madeira segue em
  aberto (Feng et al., 2026, alerta para falsos positivos de textura/juntas de
  argamassa e veios de madeira);
- **Georreferenciamento GDAL/OGR completo** — a leitura de GeoTIFF (GSD/CRS
  automáticos) já funciona com GDAL opcional; falta a escrita nativa de
  GeoTIFF/GeoPackage em SIRGAS 2000 (a exportação GeoJSON atual usa coordenadas
  locais em metros);
- **Análise modal FEA simplificada para OSP (MAC/EffI)** com métricas formais
  (Chaves et al., 2025) — **implementada em 2026-12-28** como modelo reduzido
  próprio em `alakoro/heritage/modal.py` (placa de Kirchhoff, Gauss 4×4,
  validada contra Navier ≤ 2,3%; pontos ótimos alimentam
  `combina_criticidade`; detectabilidade com `mse_gauge_sinc_d`). Etapas
  futuras desta linha: geometria não retangular/extrusão da malha OpenMVS,
  EffI sobre curvatura (observável DAS direto) em vez de deslocamento, e
  acoplamento com solvers externos (Code_Aster/CalculiX) como extras
  opcionais;
- **PDAL para formatos de nuvem além de PLY** (LAS/LAZ, E57) — avaliado em
  2026-12-28: sem pacote no Debian 13 e wheel exige libPDal; módulo
  `alakoro/heritage/io_pdal.py` pronto atrás do guard `HAS_PDAL`, parser PLY
  próprio permanece (zero-dep);
- **Validação de campo** em igreja piloto (sempre com autorização do IPHAN/órgão
  local e validação de engenheiro — a saída do módulo é projeto preliminar).
