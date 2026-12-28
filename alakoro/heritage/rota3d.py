"""
Alakoro FiberSense — Planejamento 3D de fibra em fachadas não planares.
3D fiber planning for non-planar façades (point clouds).

Orquestra a estratégia do MVP "achatar para planejar, reerguer para instalar"
(ver `alakoro/heritage/nuvem.py`):

1. nuvem PLY → voxelização → plano PCA → imagem de profundidade/densidade
   [m/px] ("ortofoto" geométrica);
2. criticidade 2D: **proxy geométrico** — gradiente de profundidade alto =
   ressalto/descontinuidade/desagregação (NÃO é trinca de argamassa: isso
   exige a ortofoto/fotos; quando o ODM entrega a ortofoto com cor, o pipeline
   2D completo — `detecta_fissuras` — se aplica a ela);
3. roteamento C++20 via `planejar_instalacao` (sem mudanças no núcleo);
4. retro-projeção "colando" a rota na superfície → polilinha 3D;
5. saídas: GeoJSON 3D (LineString Z, metros), métricas (comprimento 3D real,
   desnível máximo, nº de fixações estimado) e cenário Lua MSE com
   `profundidade_posicoes`.

Convenção de `profundidade_posicoes` no cenário Lua: afastamento CONSTANTE de
fixação da fibra à superfície (`ConfigRota3D.distancia_fixacao_m`, ex.: 0.03 m
= 3 cm de distância do ponto de fixação à parede) — não a profundidade real do
ponto (que é ~0, pois a rota cola na nuvem). É o mesmo contrato de
`GeometriaEstrutura.profundidade_posicoes`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

from .criticidade import PesosCriticidade, combina_criticidade
from .nuvem import (
    ajusta_plano,
    carrega_ply,
    cola_na_superficie,
    imagem_de_profundidade,
    projeta_para_plano,
    voxeliza,
)
from .planejamento import ConfigPlanejamentoHeranca, planejar_instalacao
from .mse_integracao import gera_cenario_lua, rota_para_geometria

# Fração máxima de variância fora do plano aceita no MVP (nuvem ~plana).
_MAX_VARIANCIA_FORA_PADRAO = 0.30


@dataclass
class ConfigRota3D:
    """Configuração do planejamento 3D (nuvem de pontos → rota de fibra).

    Parameters
    ----------
    resolucao_m_px : float
        Resolução da imagem projetada [m/pixel] (> 0); vira o ``passo_m`` do
        roteador (1 célula = 1 passo [m]).
    resolucao_voxel_m : float
        Lado do voxel de downsampling da nuvem [m] (> 0).
    distancia_fixacao_m : float
        Afastamento de fixação da fibra à superfície [m] (> 0) — valor
        CONSTANTE de `profundidade_posicoes` no cenário Lua.
    max_variancia_fora_plano : float
        Teto da fração de variância fora do plano (0..1); acima, a nuvem é
        tratada como volumétrica demais para o MVP e o planejamento é
        rejeitado com `RuntimeError` orientado (recorte a fachada).
    planejamento : ConfigPlanejamentoHeranca
        Parâmetros do roteador 2D (raio mínimo de curvatura [m], comprimento
        máximo [m], pesos…); ``passo_m`` é sobrescrito por
        ``resolucao_m_px``.
    pesos : PesosCriticidade
        Pesos da combinação de criticidade do proxy geométrico.
    """

    resolucao_m_px: float = 0.02
    resolucao_voxel_m: float = 0.01
    distancia_fixacao_m: float = 0.03
    max_variancia_fora_plano: float = _MAX_VARIANCIA_FORA_PADRAO
    planejamento: ConfigPlanejamentoHeranca = field(default_factory=ConfigPlanejamentoHeranca)
    pesos: PesosCriticidade = field(default_factory=PesosCriticidade)

    def valida(self) -> None:
        """Guards CL-01: resoluções/distâncias finitas e > 0, teto em (0, 1)."""
        for nome, valor, unidade in (
            ("resolucao_m_px", self.resolucao_m_px, "[m/pixel]"),
            ("resolucao_voxel_m", self.resolucao_voxel_m, "[m]"),
            ("distancia_fixacao_m", self.distancia_fixacao_m, "[m]"),
        ):
            if not np.isfinite(valor) or valor <= 0.0:
                raise ValueError(f"{nome} deve ser finito e > 0 {unidade}")
        if not np.isfinite(self.max_variancia_fora_plano) or not (
            0.0 < self.max_variancia_fora_plano < 1.0
        ):
            raise ValueError("max_variancia_fora_plano deve estar em (0, 1)")


def rota_para_geojson_3d(
    pontos_3d: np.ndarray, sistema_referencia: str = "local"
) -> Dict[str, Any]:
    """Exporta a polilinha 3D como GeoJSON (LineString Z, metros).

    Parameters
    ----------
    pontos_3d : np.ndarray
        Vértices (N>=2, 3) [m] (x, y, z) — saída de `cola_na_superficie`.
    sistema_referencia : str
        CRS dos vértices; "local" (padrão) assume sistema arbitrário da
        fachada (use "EPSG:31983" quando georreferenciado via GDAL).

    Returns
    -------
    dict
        FeatureCollection com um LineString de coordenadas [x, y, z].
    """
    pontos = np.asarray(pontos_3d, dtype=float)
    if pontos.ndim != 2 or pontos.shape[0] < 2 or pontos.shape[1] != 3:
        raise ValueError("pontos_3d deve ter shape (N>=2, 3) [m]")
    if not np.all(np.isfinite(pontos)):
        raise ValueError("pontos_3d contém valores não finitos (NaN/inf)")
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": sistema_referencia}},
        "features": [
            {
                "type": "Feature",
                "properties": {"tipo": "rota_fibra_3d"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[float(x), float(y), float(z)] for x, y, z in pontos],
                },
            }
        ],
    }


def _criticidade_geometrica(
    imagem_prof: np.ndarray, densidade_nuvem: np.ndarray,
    pesos: PesosCriticidade, resolucao_m_px: float,
) -> Dict[str, np.ndarray]:
    """Proxy de criticidade do MVP 3D: anomalias de profundidade na nuvem.

    **Semântica honesta:** sem fotos, não há trinca de argamassa — o gradiente
    de profundidade alto marca ressalto, descontinuidade ou desagregação da
    superfície (onde a fibra ganha informação estrutural). A orientação do
    gradiente (componente dominante) alimenta a regra de orientação da
    criticidade (fissura "diagonal" pesa mais).

    Returns
    -------
    dict
        ``criticidade`` ((H, W) [0,1]), ``anomalia`` (|∇profundidade| [adim.])
        e ``densidade`` (cobertura da nuvem [0,1]).
    """
    profundidade = np.nan_to_num(np.asarray(imagem_prof, dtype=float), nan=0.0)
    gy, gx = np.gradient(profundidade, resolucao_m_px)  # [m/m] = adimensional
    anomalia = np.hypot(gx, gy)
    amax = float(anomalia.max())
    if amax > 0.0:
        anomalia = anomalia / amax
    orientacao = np.mod(np.arctan2(gy, gx), np.pi)  # tangente da "fissura" [rad]
    densidade = np.clip(np.asarray(densidade_nuvem, dtype=float), 0.0, 1.0)
    criticidade = combina_criticidade(
        densidade=anomalia,
        orientacao_rad=orientacao,
        regioes_prioritarias=densidade,
        pesos=pesos,
    )
    return {"criticidade": criticidade, "anomalia": anomalia, "densidade": densidade}


def _celulas_para_uv(
    rota: np.ndarray, transformacao: Dict[str, Any]
) -> np.ndarray:
    """Converte células (linha, coluna) da grade em uv [m] (centros)."""
    umin = float(transformacao["umin"])
    vmin = float(transformacao["vmin"])
    res = float(transformacao["resolucao_m_px"])
    uv = np.empty((len(rota), 2), dtype=float)
    for i, (linha, coluna) in enumerate(rota):
        uv[i, 0] = umin + (float(coluna) + 0.5) * res
        uv[i, 1] = vmin + (float(linha) + 0.5) * res
    return uv


def planeja_fibra_3d(
    ply_ou_pontos: Union[str, Path, np.ndarray],
    origem_uv: Optional[tuple] = None,
    destino_uv: Optional[tuple] = None,
    config: Optional[ConfigRota3D] = None,
    progresso: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Planeja a fibra em uma nuvem de pontos 3D (fachada não planar).

    Parameters
    ----------
    ply_ou_pontos : str | Path | np.ndarray
        Nuvem: caminho PLY (de `gera_ortofoto(metodo="colmap")` /
        `<saida>/mvs/scene_dense.ply`, ODM ou laser) ou pontos (N, 3)/(N, 6)
        [m] (+ cores nas colunas 3..5).
    origem_uv, destino_uv : (u, v) [m], opcional
        Origem/destino da rota em coordenadas do plano de projeção — sistema
        centrado no centróide da nuvem, na base PCA (u, v) de
        `projeta_para_plano` (i.e. o centro da fachada é ~(0, 0)); None
        ativa o modo máxima cobertura (origem obrigatória nesse modo —
        forneça ao menos ``origem_uv``).
    config : ConfigRota3D, opcional
        Resoluções [m/pixel, m], distância de fixação [m] e parâmetros 2D.
    progresso : callable, opcional
        ``progresso(fracao, mensagem PT)`` com fração em [0, 1].

    Returns
    -------
    dict
        ``pontos_3d`` ((N, 3) [m] — rota colada na superfície), ``rota_uv``
        (células da grade), ``pontos_m_plano`` ((N, 2) [m]), ``planejamento``
        (resposta de `planejar_instalacao`), ``imagem`` (profundidade,
        densidade, valida, transformação), ``plano`` (PCA), ``criticidade``,
        ``geojson`` (LineString Z), ``metricas`` (``comprimento_plano_m``,
        ``comprimento_3d_m``, ``desnivel_max_m``, ``n_fixacoes``) e
        ``config``.

    Raises
    ------
    ValueError
        Entrada inválida (arquivo ausente, nuvem esparsa < 100 pontos).
    RuntimeError
        Nuvem volumétrica demais para o MVP — fração de variância fora do
        plano acima do teto; recorte a fachada (ex.: selecione a região da
        torre/abside na nuvem) e tente novamente.
    """
    cfg = config or ConfigRota3D()
    cfg.valida()

    def _reporta(fracao: float, mensagem: str) -> None:
        if progresso is not None:
            progresso(fracao, mensagem)

    _reporta(0.05, "Carregando nuvem de pontos")
    if isinstance(ply_ou_pontos, (str, Path)):
        nuvem = carrega_ply(ply_ou_pontos)
        pontos, cores = nuvem["pontos"], nuvem["cores"]
    else:
        entrada = np.asarray(ply_ou_pontos, dtype=float)
        if entrada.ndim != 2 or entrada.shape[1] not in (3, 6) or len(entrada) < 100:
            raise ValueError(
                "pontos deve ter shape (N>=100, 3) ou (N>=100, 6) [m] (nuvem densa)"
            )
        if not np.all(np.isfinite(entrada)):
            raise ValueError("pontos contêm valores não finitos (NaN/inf)")
        pontos, cores = entrada[:, :3], (entrada[:, 3:6] if entrada.shape[1] == 6 else None)

    _reporta(0.2, f"Voxelizando {len(pontos)} pontos")
    dados = pontos if cores is None else np.column_stack([pontos, cores])
    voxel = voxeliza(dados, cfg.resolucao_voxel_m)
    pontos_v, cores_v = voxel[:, :3], (voxel[:, 3:6] if cores is not None else None)

    _reporta(0.35, "Ajustando plano da fachada (PCA)")
    plano = ajusta_plano(pontos_v)
    fora = float(plano["explica_variancia"]["fora_do_plano"])
    if fora > cfg.max_variancia_fora_plano:
        raise RuntimeError(
            f"nuvem volumétrica demais para o MVP 3D (variância fora do plano "
            f"{fora:.1%} > {cfg.max_variancia_fora_plano:.0%}); recorte a fachada "
            "(torre/abside/pano de muro) na nuvem — ex.: seleção por caixa em "
            "CloudCompare — e tente novamente"
        )

    _reporta(0.5, "Projetando imagem de profundidade")
    uv, profundidade = projeta_para_plano(pontos_v, plano)
    imagem = imagem_de_profundidade(uv, profundidade, cfg.resolucao_m_px, rgb=cores_v)

    _reporta(0.65, "Calculando criticidade geométrica (proxy de fissura 3D)")
    criticos = _criticidade_geometrica(
        imagem["profundidade"], imagem["densidade"], cfg.pesos, cfg.resolucao_m_px
    )

    _reporta(0.8, "Roteando fibra (núcleo C++20)")
    transformacao = imagem["transformacao"]
    res_2d = replace(cfg.planejamento, passo_m=cfg.resolucao_m_px)
    origem_cel = destino_cel = None
    if origem_uv is not None:
        origem_cel = (
            int(round((origem_uv[1] - transformacao["vmin"]) / cfg.resolucao_m_px - 0.5)),
            int(round((origem_uv[0] - transformacao["umin"]) / cfg.resolucao_m_px - 0.5)),
        )
    if destino_uv is not None:
        destino_cel = (
            int(round((destino_uv[1] - transformacao["vmin"]) / cfg.resolucao_m_px - 0.5)),
            int(round((destino_uv[0] - transformacao["umin"]) / cfg.resolucao_m_px - 0.5)),
        )
    if origem_cel is None:
        raise ValueError("forneça origem_uv (coordenadas (u, v) [m] do plano)")
    H, W = imagem["profundidade"].shape
    if not (0 <= origem_cel[0] < H and 0 <= origem_cel[1] < W):
        raise ValueError("origem_uv fora da extensão da projeção")
    if destino_cel is not None and not (0 <= destino_cel[0] < H and 0 <= destino_cel[1] < W):
        raise ValueError("destino_uv fora da extensão da projeção")

    resposta = planejar_instalacao(
        criticos["criticidade"],
        origem=origem_cel,
        destino=destino_cel,
        config=res_2d,
    )
    rota_uv = _celulas_para_uv(resposta["rota"], transformacao)

    _reporta(0.92, "Colando a rota na superfície 3D")
    pontos_3d = cola_na_superficie(rota_uv, pontos_v, uv)
    diferencas = np.diff(pontos_3d, axis=0)
    comprimento_3d = float(np.sum(np.linalg.norm(diferencas, axis=1)))
    desnivel_max = float(pontos_3d[:, 2].max() - pontos_3d[:, 2].min())
    n_fixacoes = int(np.ceil(comprimento_3d / cfg.distancia_fixacao_m))

    _reporta(1.0, "Rota 3D pronta")
    return {
        "pontos_3d": pontos_3d,
        "rota_uv": resposta["rota"],
        "pontos_m_plano": rota_uv,
        "planejamento": resposta,
        "imagem": imagem,
        "plano": plano,
        "criticidade": criticos,
        "geojson": rota_para_geojson_3d(pontos_3d),
        "metricas": {
            "comprimento_plano_m": float(resposta["comprimento_m"]),
            "comprimento_3d_m": comprimento_3d,
            "desnivel_max_m": desnivel_max,
            "n_fixacoes": n_fixacoes,
        },
        "config": cfg,
    }


def geometria_3d_para_lua(
    pontos_3d: np.ndarray,
    config: Optional[ConfigRota3D] = None,
    *,
    gsd_m_px: Optional[float] = None,
    mapa_criticidade: Optional[np.ndarray] = None,
    **kwargs: Any,
) -> str:
    """Gera o cenário Lua MSE da rota 3D (com `profundidade_posicoes`).

    Parameters
    ----------
    pontos_3d : np.ndarray
        Rota 3D (N>=2, 3) [m] — saída de `planeja_fibra_3d()["pontos_3d"]`.
    config : ConfigRota3D, opcional
        Usa ``distancia_fixacao_m`` (afastamento de fixação) e
        ``resolucao_m_px``/``planejamento.passo_m`` (amostragem).
    gsd_m_px : float, opcional
        Resolução para amostragem da criticidade [m/pixel]; padrão
        ``config.resolucao_m_px``.
    mapa_criticidade : np.ndarray, opcional
        Mapa 2D [0,1] da criticidade (projetada) para o ganho de exposição.
    kwargs : dict
        Demais blocos de `gera_cenario_lua` (``aquisicao``, ``materiais``,
        ``fissuras``, ``gerador``).

    Returns
    -------
    str
        Código Lua terminando em ``return { ... }` (carregável por
        `alakoro.mse.cenarios.carrega_cenario_lua`).

    Notes
    -----
    Convenção de `profundidade_posicoes`: afastamento CONSTANTE de fixação
    da fibra à superfície (`distancia_fixacao_m`, ex.: 0.03 m) — não a
    profundidade real do ponto (a rota cola na nuvem, ~0). O
    `comprimento_fibra_m` da geometria segue o contrato 1D do MSE
    (projeção no plano); o comprimento 3D real da polilinha está em
    `planeja_fibra_3d()["metricas"]["comprimento_3d_m"]`.
    """
    cfg = config or ConfigRota3D()
    cfg.valida()
    pontos = np.asarray(pontos_3d, dtype=float)
    if pontos.ndim != 2 or pontos.shape[0] < 2 or pontos.shape[1] != 3:
        raise ValueError("pontos_3d deve ter shape (N>=2, 3) [m]")
    gsd = float(gsd_m_px) if gsd_m_px is not None else float(cfg.resolucao_m_px)
    profundidades = np.full(len(pontos), float(cfg.distancia_fixacao_m))
    geometria = rota_para_geometria(
        pontos[:, :2],  # projeção no plano (u, v) [m]
        gsd_m_px=gsd,
        passo_m=max(float(cfg.planejamento.passo_m), cfg.resolucao_m_px),
        mapa_criticidade=mapa_criticidade,
        profundidade_posicoes=profundidades,
    )
    return gera_cenario_lua(geometria, **kwargs)


def raio_a_partir_do_pixel(
    x_px: float,
    y_px: float,
    largura_px: int,
    altura_px: int,
    projecao: np.ndarray,
    visualizacao: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Converte um pixel da viewport 3D em um raio (origem + direção) [m].

    Matematicamente idêntica ao pipeline gráfico: NDC z = -1 (plano near) e
    z = +1 (plano far) retro-projetados por ``(P · V)^-1``. Usada pelo
    picking com o mouse na vista 3D (pyqtgraph ``GLViewWidget``): expõe as
    matrizes de projeção/visualização e este helper faz o resto sem OpenGL.

    Parameters
    ----------
    x_px, y_px : float
        Coordenadas do pixel na viewport [px], origem no canto superior
        esquerdo (convenção de eventos de mouse Qt).
    largura_px, altura_px : int
        Tamanho da viewport [px].
    projecao : np.ndarray
        Matriz de projeção 4x4 **row-major** (espaço da câmera → clip). Atenção:
        ``QMatrix4x4.data()`` do Qt é *column-major* — use
        ``numpy.asarray(m.data()).reshape(4, 4).T``.
    visualizacao : np.ndarray
        Matriz de visualização (cena → câmera) 4x4 row-major, mesmo formato.

    Returns
    -------
    origem : np.ndarray
        Ponto (3,) [m] do raio **no plano near** (não no olho da câmera:
        NDC z = -1); para picking é equivalente, pois origem e direção
        definem a mesma reta.
    direcao : np.ndarray
        Vetor unitário (3,) [adimensional] apontando do near para o far.

    Raises
    ------
    ValueError
        Se as matrizes não forem 4x4 finitas ou a composição for singular.
    """
    if largura_px <= 0 or altura_px <= 0:
        raise ValueError("viewport deve ter largura/altura positivas [px]")
    ndc_x = 2.0 * float(x_px) / float(largura_px) - 1.0
    ndc_y = 1.0 - 2.0 * float(y_px) / float(altura_px)
    proj = np.asarray(projecao, dtype=float)
    view = np.asarray(visualizacao, dtype=float)
    if proj.shape != (4, 4) or view.shape != (4, 4):
        raise ValueError("projecao e visualizacao devem ser matrizes 4x4")
    if not (np.all(np.isfinite(proj)) and np.all(np.isfinite(view))):
        raise ValueError("projecao/visualizacao contêm valores não finitos")
    clip_para_cena = np.linalg.inv(proj @ view)
    near = clip_para_cena @ np.array([ndc_x, ndc_y, -1.0, 1.0])
    far = clip_para_cena @ np.array([ndc_x, ndc_y, 1.0, 1.0])
    origem = near[:3] / max(near[3], 1.0e-12)
    alvo = far[:3] / max(far[3], 1.0e-12)
    direcao = alvo - origem
    norma = float(np.linalg.norm(direcao))
    if norma <= 0.0 or not np.isfinite(norma):
        raise ValueError("raio degenerado (matrizes near/far coincidentes?)")
    return origem, direcao / norma


def ponto_mais_proximo_do_raio(
    pontos: np.ndarray, origem: np.ndarray, direcao: np.ndarray
) -> int:
    """Índice do ponto da nuvem mais próximo do raio (picking 3D).

    Distância pontual ao raio (perpendicular), com penalidade leve para
    pontos atrás da origem — evita escolher pontos fora da tela quando o
    raio tangencia a nuvem.

    Parameters
    ----------
    pontos : np.ndarray
        Nuvem (N, 3) [m].
    origem : np.ndarray
        Origem do raio (3,) [m] — saída de `raio_a_partir_do_pixel`.
    direcao : np.ndarray
        Direção unitária (3,) [adimensional] — saída de `raio_a_partir_do_pixel`.

    Returns
    -------
    int
        Índice do ponto vencedor em ``pontos``.
    """
    nuvem = np.asarray(pontos, dtype=float)
    if nuvem.ndim != 2 or nuvem.shape[1] != 3 or len(nuvem) == 0:
        raise ValueError("pontos deve ter shape (N>0, 3) [m]")
    o = np.asarray(origem, dtype=float).reshape(3)
    d = np.asarray(direcao, dtype=float).reshape(3)
    if not (np.all(np.isfinite(nuvem)) and np.all(np.isfinite(o)) and np.all(np.isfinite(d))):
        raise ValueError("pontos/origem/direcao contêm valores não finitos")
    rel = nuvem - o
    along = rel @ d  # projeção no raio [m]; negativo = atrás da câmera
    perpendicular2 = np.einsum("ij,ij->i", rel, rel) - along * along
    custo = perpendicular2 + np.where(along < 0.0, along * along, 0.0)
    return int(np.argmin(custo))


__all__ = [
    "ConfigRota3D",
    "planeja_fibra_3d",
    "raio_a_partir_do_pixel",
    "ponto_mais_proximo_do_raio",
    "rota_para_geojson_3d",
    "geometria_3d_para_lua",
]
