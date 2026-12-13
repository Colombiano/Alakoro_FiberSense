"""
Alakoro FiberSense — Módulo Heritage Planning (planejamento de instrumentação
de fibra óptica em patrimônio a partir de ortofotos).

Pipeline completo (etapa 1 + etapa 2):
  1. `fotogrametria` — gerar a ortofoto/nuvem de pontos a partir de fotos de
     drone ou fachada (OpenDroneMap via Docker, ou COLMAP + OpenMVS);
  2. `io_ortofoto` — carregar a ortofoto (Pillow: 8/16-bit, RGB→luminância;
     GDAL opcional para GeoTIFF: GSD [m/pixel] e CRS automáticos);
  3. `deteccao` (clássica: blackhat + Otsu + Zhang-Suen, NumPy/SciPy, sem
     extras) | `inferencia` (ONNX/OpenCV, extra `heritage`) — máscara,
     tangente [rad] e densidade [0,1] das fissuras, com o MESMO contrato dos
     mapas esperados por `alakoro_core.planeja_rota_heranca`;
  4. `termografia` — radiometria térmica 16-bit → mapa de anomalia ΔT [0,1]
     (infiltração/umidade e desagregações = dano oculto, invisível na
     superfície da ortofoto);
  5. `criticidade` — combinar densidade/orientação (diagonais pesam mais que
     juntas de argamassa), anomalia térmica e regiões prioritárias (bases de
     torre, vergas, arcos) no mapa SHM [0,1];
  6. `planejamento` — rotear a fibra no mapa de criticidade com o núcleo
     C++20, respeitando raio mínimo de curvatura, comprimento máximo e bônus
     de perpendicularidade (gauge length do DAS/DSS), e exportar a rota em
     metros / GeoJSON;
  7. `mse_integracao` — converter a rota em `GeometriaEstrutura` do módulo
     MSE (trechos por material/orientação, exposição ponderada pela
     criticidade) e gerar o cenário Lua para `carrega_cenario_lua`.

Dependências opcionais (extra `heritage`): opencv-python-headless (OpenCV),
onnxruntime (inferência), osgeo/GDAL (GeoTIFF), docker/Colmap/OpenMVS apenas
para a fotogrametria. `deteccao`, `termografia`, `criticidade`,
`io_ortofoto` (sem GDAL) e `mse_integracao` rodam só com NumPy/SciPy/Pillow
(deps obrigatórias). O núcleo de roteamento é puro STL C++20.
"""

from .criticidade import PesosCriticidade, combina_criticidade
from .deteccao import detecta_fissuras, limiar_otsu
from .io_ortofoto import HAS_GDAL, carrega_ortofoto
from .mse_integracao import gera_cenario_lua, rota_para_geometria
from .planejamento import ConfigPlanejamentoHeranca, planejar_instalacao, rota_para_geojson
from .termografia import carrega_termal, mapa_anomalia_termal

__all__ = [
    # io + detecção clássica
    "HAS_GDAL",
    "carrega_ortofoto",
    "detecta_fissuras",
    "limiar_otsu",
    # térmica + criticidade
    "carrega_termal",
    "mapa_anomalia_termal",
    "PesosCriticidade",
    "combina_criticidade",
    # planejamento (etapa 1)
    "ConfigPlanejamentoHeranca",
    "planejar_instalacao",
    "rota_para_geojson",
    # integração MSE
    "rota_para_geometria",
    "gera_cenario_lua",
]
