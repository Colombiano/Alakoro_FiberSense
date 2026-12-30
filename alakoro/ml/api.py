"""
Alakoro FiberSense — API de inferência ML (CL-15 / ML:I-03)

Funções de alto nível para predição com modelos PyTorch treinados (extra `[ml]`).
Todos os patches de entrada são 2D `(n_times, n_channels)` em tempo [s] e
distância/profundidade [m] (DAS em µε/s ou unidade sintética; DTS em °C).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.ml.models import EventCNN, FlowRegressor, UNet2D
from alakoro.ml.physics_guard import GuardaFisica


def predict_event(model: nn.Module,
                  patch: Union[AlakoroPatch, np.ndarray],
                  device: Optional[torch.device] = None,
                  threshold: float = 0.5,
                  guarda: Optional[GuardaFisica] = None,
                  sample_rate_hz: Optional[float] = None) -> Dict[str, Union[bool, float, Tuple, Dict]]:
    """Prediz se um patch 2D contém um evento (classificação binária).

    Converte o patch para `float32` em `(1, 1, n_times, n_channels)`, aplica
    `softmax` sobre os 2 logits do `EventCNN` e localiza o evento no ponto de
    máxima amplitude `|x|`.

    Parameters
    ----------
    model : torch.nn.Module
        Modelo treinado com saída `(batch, 2)` (ex.: `EventCNN`).
    patch : AlakoroPatch ou np.ndarray
        Array 2D `(n_times, n_channels)` compatível com `model.input_shape`.
    device : torch.device, opcional
        Dispositivo de inferência. Se `None`, usa `"cuda"` quando disponível,
        senão `"cpu"`.
    threshold : float, opcional
        Limiar de decisão em `[0.0, 1.0]` sobre `probs[0, 1]` (padrão `0.5`;
        usa comparação `>=`).
    guarda : GuardaFisica, opcional
        Gate físico pós-modelo (Fase 10). Quando informado e `event=True`,
        avalia a predição contra o patch e anexa `"veredito_fisico"` ao
        resultado — **sem alterar** `"event"` (a guarda informa; quem decide
        é o consumidor). Requer `sample_rate_hz`.
    sample_rate_hz : float, opcional
        Taxa de amostragem temporal do patch [Hz] (> 0), usada para derivar
        `dt_s = 1 / sample_rate_hz` da guarda (o espaçamento espacial é
        tratado em amostras, `dz_m = 1.0`). Obrigatória quando `guarda` é
        informada.

    Returns
    -------
    dict
        `{"event": bool, "confidence": float em [0, 1]}` e, quando
        `event=True`, `"location": (t_index, d_index)` em índices de amostra
        `(tempo, distância)` e, quando `guarda` é informada,
        `"veredito_fisico"` com o dict da guarda (`aprovada`,
        `velocidade_aparente_m_s`, `contraste_sigma`, `violacoes`, ...).

    Raises
    ------
    ValueError
        Se `guarda` é informada sem `sample_rate_hz` (ou com valor não
        positivo).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    if isinstance(patch, AlakoroPatch):
        data = patch.data
    else:
        data = patch

    tensor = torch.from_numpy(data.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    tensor = tensor.to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        confidence = float(probs[0, 1].cpu().numpy())
        event = confidence >= threshold

    result: Dict[str, Union[bool, float, Tuple]] = {
        "event": event,
        "confidence": confidence,
    }

    if event:
        # Localização aproximada: ponto de máxima amplitude
        t_idx, d_idx = np.unravel_index(np.argmax(np.abs(data)), data.shape)
        result["location"] = (int(t_idx), int(d_idx))

    if guarda is not None and event:
        if sample_rate_hz is None or float(sample_rate_hz) <= 0.0:
            raise ValueError(
                "predict_event com guarda exige sample_rate_hz (> 0) [Hz] para "
                "derivar dt_s da guarda física (a localização é em amostras)"
            )
        result["veredito_fisico"] = guarda.avalia(
            result, data, 1.0 / float(sample_rate_hz), 1.0, e_termica=False
        )

    return result


def predict_segmentation(model: nn.Module,
                         patch: Union[AlakoroPatch, np.ndarray],
                         device: Optional[torch.device] = None,
                         threshold: float = 0.5) -> np.ndarray:
    """Prediz máscara binária de segmentação espacial-temporal para um patch.

    Converte o patch para `float32` em `(1, 1, n_times, n_channels)` e aplica
    `sigmoid` sobre o logit de saída do `UNet2D` (`n_classes=1`).

    Parameters
    ----------
    model : torch.nn.Module
        Modelo de segmentação treinado (ex.: `UNet2D` com `n_classes=1`).
    patch : AlakoroPatch ou np.ndarray
        Array 2D `(n_times, n_channels)` com dimensões múltiplas de 8.
    device : torch.device, opcional
        Dispositivo de inferência (`None` → `"cuda"` se disponível, senão `"cpu"`).
    threshold : float, opcional
        Limiar de binarização em `[0.0, 1.0]` (padrão `0.5`; usa `> threshold`).

    Returns
    -------
    np.ndarray
        Máscara 2D `float32` de shape `(n_times, n_channels)` com valores
        `{0.0, 1.0}`.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    if isinstance(patch, AlakoroPatch):
        data = patch.data
    else:
        data = patch

    tensor = torch.from_numpy(data.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    tensor = tensor.to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.sigmoid(output)
        mask = (probs > threshold).float()

    return mask.squeeze().cpu().numpy()


def _extract_grids(patch) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extrai `(time_s, distance_m)` de um `AlakoroPatch`; retorna `None` para `ndarray` puro.

    As coordenadas `'time'` do DASCore (`timedelta64[ns]`) são convertidas para
    segundos `float64` [s], e `'distance'` para metros `float64` [m].
    """
    if not isinstance(patch, AlakoroPatch):
        return None
    try:
        time = np.asarray(patch.coords.get_array("time"))
        distance = np.asarray(patch.coords.get_array("distance"))
    except (KeyError, AttributeError):
        return None
    if np.issubdtype(time.dtype, np.timedelta64):
        time = time.astype("timedelta64[ns]").astype(np.float64) / 1e9
    return time.astype(np.float64), distance.astype(np.float64)


def _align_for_fusion(das: np.ndarray,
                      dts: np.ndarray,
                      das_patch: Union[AlakoroPatch, np.ndarray],
                      dts_patch: Union[AlakoroPatch, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Alinha as grades temporais [s] e espaciais [m] de DAS e DTS antes do stack.

    Se as grades divergirem, realinha ambas por interpolação linear na grade
    mais grosseira de cada eixo (`align_lfdas_dts`). Shapes iguais sem
    coordenadas são assumidos alinhados (legado); shapes diferentes sem
    coordenadas levantam `ValueError`.
    """
    das_grid = _extract_grids(das_patch)
    dts_grid = _extract_grids(dts_patch)

    if das.shape == dts.shape:
        if das_grid is None or dts_grid is None:
            # Sem coordenadas para comparar: assume grades idênticas
            # (comportamento legado para arrays puros).
            return das, dts
        das_time, das_dist = das_grid
        dts_time, dts_dist = dts_grid
        if np.array_equal(das_time, dts_time) and np.array_equal(das_dist, dts_dist):
            return das, dts  # grades idênticas: no-op
    elif das_grid is None or dts_grid is None:
        raise ValueError(
            f"DAS shape {das.shape} and DTS shape {dts.shape} differ and no "
            "coordinate grids are available to align them. Pass AlakoroPatch "
            "objects (with time/distance coords) so the grids can be resampled."
        )

    das_time, das_dist = das_grid
    dts_time, dts_dist = dts_grid

    from alakoro.processing.multimodal_alignment import align_lfdas_dts

    def _units(patch):
        units = getattr(patch.attrs, "data_units", "")
        return str(units) if units is not None else ""

    aligned = align_lfdas_dts(
        {"data": das, "time": das_time, "depth": das_dist, "units": _units(das_patch)},
        {"data": dts, "time": dts_time, "depth": dts_dist, "units": _units(dts_patch)},
    )
    return aligned.data["lfdas"], aligned.data["dts"]


def predict_flow(model: nn.Module,
                 das_patch: Union[AlakoroPatch, np.ndarray],
                 dts_patch: Union[AlakoroPatch, np.ndarray],
                 device: Optional[torch.device] = None,
                 apply_decoupling: bool = False,
                 decoupling_kwargs: Optional[dict] = None,
                 guarda: Optional[GuardaFisica] = None,
                 sample_rate_hz: Optional[float] = None) -> Dict[str, list]:
    """Prediz taxa de fluxo por zona a partir de pares DAS + DTS alinhados.

    As grades temporais [s] e espaciais [m] das duas modalidades são alinhadas
    por interpolação linear (`_align_for_fusion`) antes do empilhamento em
    `(1, 2, n_time, n_distance)` `float32`. Quando `apply_decoupling=True`
    (ML:D-03), o canal DAS é desacoplado do termo térmico via
    `alakoro.ml.decoupling.decouple_for_pipeline` antes do stack.

    Parameters
    ----------
    model : torch.nn.Module
        Modelo de regressão treinado (ex.: `FlowRegressor`).
    das_patch : AlakoroPatch ou np.ndarray
        Dados DAS 2D `(n_times, n_channels)` em µε/s ou unidade sintética.
    dts_patch : AlakoroPatch ou np.ndarray
        Dados DTS 2D `(n_times, n_channels)` em °C. Deve ser do mesmo tipo
        (`AlakoroPatch` ou `ndarray`) e ter shape/grade compatível com `das_patch`.
    device : torch.device, opcional
        Dispositivo de inferência (`None` → `"cuda"` se disponível, senão `"cpu"`).
    apply_decoupling : bool, opcional
        Se `True`, remove a contribuição térmica do DAS antes da predição
        (padrão `False`).
    decoupling_kwargs : dict, opcional
        Argumentos extras repassados a `decouple_for_pipeline`.
    guarda : GuardaFisica, opcional
        Gate físico pós-modelo (Fase 10). Quando informado, avalia cada zona
        contra o patch DTS alinhado com `e_termica=True` (centro da zona
        espacial e meio do eixo temporal, em índices de amostra) e anexa
        `"veredito_fisico"` a cada item de `"zones"` — **sem alterar** o
        `"rate"` do modelo. Requer `sample_rate_hz`.
    sample_rate_hz : float, opcional
        Taxa de amostragem temporal efetiva do par alinhado [Hz] (> 0), usada
        para derivar `dt_s = 1 / sample_rate_hz` da guarda (o espaçamento
        espacial é tratado em amostras, `dz_m = 1.0`). Obrigatória quando
        `guarda` é informada.

    Returns
    -------
    dict
        `{"zones": [{"zone": int, "rate": float}, ...]}` onde `rate` está na
        **unidade do alvo de treinamento** do modelo (ex.: m³/s, bbl/d ou
        valor normalizado — não há conversão automática de unidade). Quando
        `apply_decoupling=True`, inclui `"decoupling"` com
        `global_coefficient`, `constrained` e `backend`. Quando `guarda` é
        informada, cada zona inclui `"veredito_fisico"`.

    Raises
    ------
    ValueError
        Se DAS e DTS tiverem shapes divergentes sem grades de coordenadas,
        tipos mistos (`AlakoroPatch` com `ndarray`), ou `guarda` informada
        sem `sample_rate_hz` (ou com valor não positivo).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    def _to_array(p):
        return p.data if isinstance(p, AlakoroPatch) else p

    das = _to_array(das_patch)
    dts = _to_array(dts_patch)

    das, dts = _align_for_fusion(das, dts, das_patch, dts_patch)

    decoupling_info = None
    if apply_decoupling:
        from alakoro.ml.decoupling import decouple_for_pipeline

        decoupling_info = decouple_for_pipeline(
            das, dts, **(decoupling_kwargs or {})
        )
        das = decoupling_info["decoupled"]

    # Empilha canais: (1, 2, time, distance)
    stacked = np.stack([das, dts], axis=0).astype(np.float32)
    tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        rates = output.squeeze().cpu().numpy()

    result: Dict[str, list] = {
        "zones": [
            {"zone": i, "rate": float(rate)}
            for i, rate in enumerate(np.atleast_1d(rates))
        ]
    }
    if decoupling_info is not None:
        result["decoupling"] = {
            "global_coefficient": decoupling_info["global_coefficient"],
            "constrained": decoupling_info["constrained"],
            "backend": decoupling_info["backend"],
        }

    if guarda is not None:
        if sample_rate_hz is None or float(sample_rate_hz) <= 0.0:
            raise ValueError(
                "predict_flow com guarda exige sample_rate_hz (> 0) [Hz] para "
                "derivar dt_s da guarda física (as zonas são centradas em índices de amostra)"
            )
        n_zones = len(result["zones"])
        n_t, n_z = dts.shape
        dt_s = 1.0 / float(sample_rate_hz)
        for i, zona in enumerate(result["zones"]):
            # Centro da zona espacial (fatias uniformes de canais) e meio do
            # eixo temporal, em índices de amostra do patch DTS alinhado.
            loc_z = min(n_z - 1, int((i + 0.5) * n_z / n_zones))
            pseudo_predicao = {"event": True, "location": (n_t // 2, loc_z)}
            zona["veredito_fisico"] = guarda.avalia(
                pseudo_predicao, dts, dt_s, 1.0, e_termica=True
            )
    return result


def load_model_for_inference(model_class: str,
                             checkpoint_path: str,
                             input_shape: Tuple[int, int] = (128, 32),
                             n_classes: int = 2,
                             n_zones: int = 4) -> nn.Module:
    """Carrega um checkpoint salvo pelo `Trainer` para inferência em CPU.

    Instancia a arquitetura com os mesmos hiperparâmetros de shape usados no
    treinamento, carrega `checkpoint["model_state_dict"]` via `torch.load`
    (`map_location="cpu"`) e coloca o modelo em modo `eval()`.

    Parameters
    ----------
    model_class : str
        Nome da arquitetura: `"EventCNN"`, `"UNet2D"` ou `"FlowRegressor"`.
    checkpoint_path : str
        Caminho para o arquivo `.pt`/`.pth` contendo `"model_state_dict"`.
    input_shape : tuple of int, opcional
        Shape `(n_time, n_distance)` do treinamento (padrão `(128, 32)`);
        deve ser idêntico ao do checkpoint para compatibilidade das camadas densas.
    n_classes : int, opcional
        Número de classes (`EventCNN`/`UNet2D`; padrão `2`).
    n_zones : int, opcional
        Número de zonas de saída (`FlowRegressor`; padrão `4`).

    Returns
    -------
    torch.nn.Module
        Modelo em modo de avaliação (`eval()`), alocado em CPU.

    Raises
    ------
    ValueError
        Se `model_class` não for uma das três arquiteturas suportadas.
    KeyError
        Se o checkpoint não contiver a chave `"model_state_dict"`.
    """
    if model_class == "EventCNN":
        model = EventCNN(input_shape=input_shape, n_classes=n_classes)
    elif model_class == "UNet2D":
        model = UNet2D(input_shape=input_shape, n_classes=n_classes)
    elif model_class == "FlowRegressor":
        model = FlowRegressor(input_shape=input_shape, n_zones=n_zones)
    else:
        raise ValueError(f"Unknown model class: {model_class}")

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model
