"""
Alakoro FiberSense — Planejamento de instalação de fibra em patrimônio.

Camada de integração entre os mapas de criticidade/fissuras (da ortofoto
processada por `alakoro.heritage.inferencia`) e o roteador C++20
(`alakoro_core.planeja_rota_heranca`), com exportação da rota em metros e
GeoJSON para validação do engenheiro e para a GUI Qt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from alakoro_core import comprimento_polilinha, planeja_rota_heranca


@dataclass
class ConfigPlanejamentoHeranca:
    """Configuração calibrável do planejamento (aplicável via `aplica_calibracao`).

    Os atributos de classe espelham os parâmetros do núcleo C++20
    (`alakoro::heritage::ParametrosPlanejamentoHeranca`), permitindo calibrar
    a instalação por script Lua (extra `calibration`, ver
    `examples/calibracao_heritage_planning.lua`).

    Unidades: comprimentos [m], pesos adimensionais (ver `para_parametros`).
    """

    passo_m: float = 1.0
    comprimento_max_m: float = 1000.0
    raio_minimo_curvatura_m: float = 0.35
    peso_criticidade: float = 0.8
    peso_perpendicularidade: float = 0.5
    max_iteracoes: int = 2_000_000

    def para_parametros(self) -> Dict[str, Any]:
        """Converte em kwargs de `planeja_rota_heranca` (nomes idênticos)."""
        return {
            "passo_m": float(self.passo_m),
            "comprimento_max_m": float(self.comprimento_max_m),
            "raio_minimo_curvatura_m": float(self.raio_minimo_curvatura_m),
            "peso_criticidade": float(self.peso_criticidade),
            "peso_perpendicularidade": float(self.peso_perpendicularidade),
            "max_iteracoes": int(self.max_iteracoes),
        }


def rota_para_pontos_m(
    rota: Sequence[Tuple[int, int]], passo_m: float
) -> np.ndarray:
    """Converte células (linha, coluna) em vértices (x, y) [m] da polilinha."""
    return np.array(
        [(float(c) * passo_m, float(l) * passo_m) for (l, c) in rota], dtype=float
    ).reshape(-1, 2)


def planejar_instalacao(
    criticidade: np.ndarray,
    origem: Tuple[int, int],
    destino: Optional[Tuple[int, int]] = None,
    config: Optional[ConfigPlanejamentoHeranca] = None,
    orientacao_fissuras: Optional[np.ndarray] = None,
    densidade_fissuras: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Planeja a rota da fibra e devolve a polilinha em metros + métricas.

    Parameters
    ----------
    criticidade : np.ndarray
        Mapa 2D row-major de criticidade SHM (qualquer escala finita; o núcleo
        normaliza internamente para [0,1]).
    origem : (linha, coluna)
        Célula de início da fibra (ex.: posição do interrogador).
    destino : (linha, coluna) ou None
        Célula final; None ativa o modo máxima cobertura (melhor prefixo por
        criticidade acumulada por metro dentro de `comprimento_max_m`).
    config : ConfigPlanejamentoHeranca, opcional
        Parâmetros físicos/ponderação (padrão: valores do dataclass).
    orientacao_fissuras, densidade_fissuras : np.ndarray, opcional
        Mapas [rad] e [0,1] da tangente e densidade de fissuras (mesma shape),
        para o bônus de perpendicularidade (gauge length). Forneça os dois.

    Returns
    -------
    dict
        ``rota`` (lista de células), ``pontos_m`` ((N, 2) em metros),
        ``comprimento_m``, ``n_passos`` e ``config`` efetiva.
    """
    cfg = config or ConfigPlanejamentoHeranca()
    grade = np.asarray(criticidade, dtype=float)
    if grade.ndim != 2 or grade.size == 0:
        raise ValueError("criticidade deve ser um array 2D não vazio")
    rota = planeja_rota_heranca(
        grade,
        origem=origem,
        destino=destino,
        orientacao_fissuras=orientacao_fissuras,
        densidade_fissuras=densidade_fissuras,
        **cfg.para_parametros(),
    )
    pontos_m = rota_para_pontos_m(rota, cfg.passo_m)
    return {
        "rota": rota,
        "pontos_m": pontos_m,
        "comprimento_m": float(comprimento_polilinha(pontos_m)),
        "n_passos": len(rota) - 1,
        "config": cfg,
    }


def rota_para_geojson(
    pontos_m: np.ndarray, sistema_referencia: str = "local"
) -> Dict[str, Any]:
    """Exporta a polilinha da rota como GeoJSON (LineString em metros).

    ``sistema_referencia`` descreve o CRS dos vértices (ex.: "EPSG:31983" para
    SIRGAS 2000 / UTM 23S quando a ortofoto é georreferenciada via GDAL; o
    padrão "local" assume coordenadas arbitrárias da fachada/planta).
    """
    pontos = np.asarray(pontos_m, dtype=float).reshape(-1, 2)
    if pontos.shape[0] < 2:
        raise ValueError("rota precisa de ao menos 2 vértices para exportação")
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": sistema_referencia}},
        "features": [
            {
                "type": "Feature",
                "properties": {"tipo": "rota_fibra", "comprimento_m": None},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[float(x), float(y)] for x, y in pontos],
                },
            }
        ],
    }


__all__ = [
    "ConfigPlanejamentoHeranca",
    "planejar_instalacao",
    "rota_para_pontos_m",
    "rota_para_geojson",
]
