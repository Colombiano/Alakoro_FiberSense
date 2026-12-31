"""
Alakoro FiberSense — Inferência ONNX de fissuras em ortofotos (heritage).

Segmentação de fissuras com redes exportadas do PyTorch para ONNX
(U-Net/CrackFormer/YOLO de segmentação), usando:

- **OpenCV** como acelerador de pré-processamento (CLAHE para realce de
  contraste local, tiling da ortofoto em patches, morfologia pós-inferência);
- **onnxruntime** como motor de inferência (CPU/GPU), sem acoplar o PyTorch
  ao pipeline de produção.

Além da máscara de fissuras, deriva os mapas que alimentam o roteador C++20:
- `mapa_orientacao_densidade`: orientação da TANGENTE da fissura [rad] e
  densidade [0,1] por pixel, via tensor de estrutura (structure tensor) da
  máscara de probabilidade. A orientação da tangente (não do gradiente) é a
  convenção esperada por `alakoro_core.planeja_rota_heranca`.

Avaliação da decisão OpenCV/ONNX (documentada em
`docs/planejamento_heritage_ortofotos.md`): OpenCV é pertinente JÁ nesta
etapa como acelerador de pré/tpós-processamento (CLAHE é custoso em NumPy
puro) e onnxruntime executa o modelo exportado sem dependência de torch
(em produção/edifício). Ambos são extras opcionais (`heritage`); sem eles,
este módulo informa como instalar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np

_MENSAGEM_CV2 = (
    "OpenCV é necessário para o pré-processamento da ortofoto. Instale-o com: "
    "pip install 'alakoro-fibersense[heritage]'   (ou: pip install opencv-python-headless)"
)
_MENSAGEM_ORT = (
    "onnxruntime é necessário para a inferência do modelo de fissuras. "
    "Instale-o com: pip install 'alakoro-fibersense[heritage]'   (ou: pip install onnxruntime)"
)


def _import_cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(_MENSAGEM_CV2) from exc
    return cv2


def _import_onnxruntime():
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(_MENSAGEM_ORT) from exc
    return ort


def preprocessar_tiles(
    imagem: np.ndarray,
    tamanho_tile: Tuple[int, int] = (512, 512),
    clahe: bool = True,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Divide a ortofoto em tiles (H_t, W_t, 1) com realce CLAHE opcional.

    OpenCV acelera o CLAHE (equalização de contraste local) e a conversão
    para escala de cinza. A imagem é zeropad na borda inferior/direita para
    cobertura completa; o shape original é retornado para recorte na
    remontagem (`InferenciaFissurasONNX.prever`).

    Returns
    -------
    (tiles, (H, W)) : tiles float32 [0,1] com shape (n_tiles, H_t, W_t, 1)
    """
    cv2 = _import_cv2()
    if imagem.ndim == 3:
        cinza = cv2.cvtColor(imagem, cv2.COLOR_RGB2GRAY)
    elif imagem.ndim == 2:
        cinza = imagem
    else:
        raise ValueError("imagem deve ser 2D (cinza) ou 3D (RGB)")
    if clahe:
        realce = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cinza = realce.apply(cinza)
    h, w = cinza.shape
    th, tw = tamanho_tile
    pad_h = (th - h % th) % th
    pad_w = (tw - w % tw) % tw
    padded = np.pad(cinza, ((0, pad_h), (0, pad_w)), mode="reflect").astype(np.float32) / 255.0
    tiles = [
        padded[y : y + th, x : x + tw]  # noqa: E203
        for y in range(0, padded.shape[0], th)
        for x in range(0, padded.shape[1], tw)
    ]
    return np.stack(tiles)[..., None], (h, w)


class InferenciaFissurasONNX:
    """Inferência de máscara de fissuras com onnxruntime (tiling + remontagem).

    Parameters
    ----------
    caminho_modelo : str | Path
        Modelo ONNX de segmentação (entrada (1, 1, H, W), saída (1, 1, H, W)
        ou (1, 2, H, W) com logits de fundo/fissura).
    tamanho_tile : (H, W)
        Resolução dos tiles (deve casar com a entrada do modelo).
    usa_clahe : bool
        Aplica CLAHE (OpenCV) antes do tiling.
    provedores : list, opcional
        Provedores onnxruntime (padrão: CPU; use ["CUDAExecutionProvider"]
        para GPU).
    """

    def __init__(
        self,
        caminho_modelo: str | Path,
        tamanho_tile: Tuple[int, int] = (512, 512),
        usa_clahe: bool = True,
        provedores: Optional[List[str]] = None,
    ) -> None:
        ort = _import_onnxruntime()
        self.tamanho_tile = tamanho_tile
        self.usa_clahe = usa_clahe
        opcoes = ort.SessionOptions()
        opcoes.log_severity_level = 3
        self.sessao = ort.InferenceSession(
            str(caminho_modelo),
            sess_options=opcoes,
            providers=provedores or ["CPUExecutionProvider"],
        )
        self.entrada = self.sessao.get_inputs()[0].name

    def prever(self, imagem: np.ndarray) -> np.ndarray:
        """Retorna o mapa de probabilidade de fissura [0,1] (H, W), mesmo shape da entrada."""
        tiles, (h, w) = preprocessar_tiles(imagem, self.tamanho_tile, self.usa_clahe)
        th, tw = self.tamanho_tile
        saida = np.zeros((h, w), dtype=np.float32)
        colunas = (w + tw - 1) // tw
        for i, tile in enumerate(tiles):
            y = (i // colunas) * th
            x = (i % colunas) * tw
            # Modelo ONNX (N, C, H, W) ⇄ tiles (H, W, C) do preprocessamento.
            entrada = np.ascontiguousarray(tile.transpose(2, 0, 1)[None, ...])
            logits = self.sessao.run(None, {self.entrada: entrada})[0]
            prob = 1.0 / (1.0 + np.exp(-logits[0, 0]))
            y1, x1 = min(y + th, h), min(x + tw, w)
            saida[y:y1, x:x1] = prob[: y1 - y, : x1 - x]
        return saida

    def prever_mascara(self, imagem: np.ndarray, limiar: float = 0.5) -> np.ndarray:
        """Binariza `prever` no `limiar` e aplica abertura morfológica (OpenCV)."""
        cv2 = _import_cv2()
        prob = self.prever(imagem)
        mascara = (prob >= limiar).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)


def exportar_unet_torch_para_onnx(
    modelo: Any,
    caminho_saida: str | Path,
    tamanho_entrada: Tuple[int, int, int, int] = (1, 1, 512, 512),
) -> Path:
    """Exporta um modelo PyTorch (U-Net etc.) para ONNX com saída de logits.

    Requer `torch` (extra `ml`). O modelo deve devolver logits (N, 1, H, W).
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch é necessário para exportar o modelo (extra 'ml'): pip install torch") from exc
    caminho = Path(caminho_saida)
    exemplo = torch.randn(*tamanho_entrada)
    torch.onnx.export(
        modelo,
        exemplo,
        str(caminho),
        input_names=["entrada"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    return caminho


def mapa_orientacao_densidade(
    mascara_prob: np.ndarray,
    sigma_tensor: float = 3.0,
    sigma_densidade: float = 3.0,
    eps: float = 1.0e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deriva orientação da tangente [rad] e densidade [0,1] das fissuras.

    O tensor de estrutura da máscara (J = suavização([∇x∇xᵀ])) tem seu
    autovetor dominante ao longo do gradiente (⊥ à fissura); a tangente é
    obtida girando 90°: orientacao = 0.5·atan2(2·Jxy, Jxx − Jyy) + π/2 (mod π).
    A densidade é a máscara de probabilidade suavizada (Gaussiana) e
    normalizada para [0,1] — valor alto sobre a fissura, zero longe.

    Parameters
    ----------
    mascara_prob : np.ndarray
        Mapa (H, W) de probabilidade de fissura em [0,1] (saída de `prever`).
    sigma_tensor, sigma_densidade : float
        Larguras da suavização Gaussiana [pixel] do tensor e da densidade.

    Returns
    -------
    (orientacao_rad, densidade) : ambos (H, W); orientação em [0, π).
    """
    from scipy.ndimage import gaussian_filter

    prob = np.clip(np.asarray(mascara_prob, dtype=float), 0.0, 1.0)
    gy, gx = np.gradient(prob)
    jxx = gaussian_filter(gx * gx, sigma_tensor)
    jxy = gaussian_filter(gx * gy, sigma_tensor)
    jyy = gaussian_filter(gy * gy, sigma_tensor)
    # Direção do gradiente dominante (mod π):
    orientacao = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy + eps)
    # Tangente da fissura = gradiente + 90°:
    orientacao = (orientacao + np.pi / 2.0) % np.pi
    densidade = gaussian_filter(prob, sigma_densidade)
    dmax = float(densidade.max())
    if dmax > eps:
        densidade = densidade / dmax
    return orientacao, np.clip(densidade, 0.0, 1.0)


__all__ = [
    "preprocessar_tiles",
    "InferenciaFissurasONNX",
    "exportar_unet_torch_para_onnx",
    "mapa_orientacao_densidade",
]
