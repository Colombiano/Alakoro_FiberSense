"""
Alakoro FiberSense — Detecção de Assinaturas de Fraturamento em Strain (CL-09)

Adaptador Python do núcleo C++20 (`alakoro_core`) para cálculo da taxa temporal
de strain (dε/dt) e detecção de padrões morfológicos de fraturamento em dados
LF-DAS / DSS geomecânicos.

O campo de entrada é strain geomecânico arbitrário em unidades consistentes
(por exemplo, µε), com layout `(tempo, canal)`. NÃO se trata de temperatura nem
de fase óptica: nenhuma conversão térmica (como 0,0028 °C/rad) é aplicada aqui.

Este módulo não importa Lua (`lupa`) nem bibliotecas de interface gráfica (Qt,
PySide6, PyQtGraph) e não reimplementa os detectores em NumPy: todo o cálculo
numérico e morfológico é delegado à extensão C++20 `alakoro_core`.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

try:
    from alakoro_core import (
        FractureMorphologyConfig as _CppMorphologyConfig,
        InferenceMetadata as _CppInferenceMetadata,
        compute_strain_rate_d as _cpp_compute_strain_rate_d,
        detect_fracture_patterns_d as _cpp_detect_fracture_patterns_d,
    )
    _ERRO_IMPORT_CPP: Optional[ImportError] = None
except ImportError as exc:  # pragma: no cover - ambiente sem extensão compilada
    _CppMorphologyConfig = None
    _CppInferenceMetadata = None
    _cpp_compute_strain_rate_d = None
    _cpp_detect_fracture_patterns_d = None
    _ERRO_IMPORT_CPP = exc

#: Códigos canônicos dos seis padrões morfológicos suportados pelo núcleo C++20.
PADROES_FRATURAMENTO = (
    "convergence_band",
    "heart_shape",
    "blue_wings",
    "antenna",
    "break_line",
    "post_shutin_reversal",
)

_CAMPOS_NUMERICOS_DETECCAO = (
    "confidence",
    "depth_md",
    "time_s",
    "width_m",
    "height_m",
    "top_md",
    "bottom_md",
    "snr",
)

_MENSAGEM_CPP_AUSENTE = (
    "O núcleo C++20 da CL-09 (alakoro_core com compute_strain_rate_d e "
    "detect_fracture_patterns_d) não está disponível. Recompile e instale a "
    "extensão com: pip install -e . --no-build-isolation"
)


def _exige_nucleo_cpp() -> None:
    """Garante que a extensão C++20 com os símbolos da CL-09 está carregada."""
    if _cpp_detect_fracture_patterns_d is None or _cpp_compute_strain_rate_d is None:
        raise ImportError(_MENSAGEM_CPP_AUSENTE) from _ERRO_IMPORT_CPP


def _como_array_2d(valor: Any, nome: str) -> np.ndarray:
    """Converte para `float64` 2D contíguo e valida shape não vazio (tempo, canal)."""
    try:
        arr = np.asarray(valor, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nome} deve ser conversível para array float64 2D: {exc}") from exc
    if arr.ndim != 2:
        raise ValueError(
            f"{nome} deve ser um array 2D (tempo, canal); recebido ndim={arr.ndim}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{nome} não pode ter dimensão vazia (shape={arr.shape})")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validar_positivo_finito(valor: Any, nome: str) -> float:
    """Valida escalar real finito e estritamente positivo (rejeita bool e texto)."""
    if isinstance(valor, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{nome} deve ser um escalar real finito e > 0; recebido {valor!r}")
    try:
        v = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nome} deve ser um escalar real finito e > 0; recebido {valor!r}") from exc
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{nome} deve ser finito e > 0; recebido {valor!r}")
    return v


def _validar_shutin(shutin_time_s: Any) -> Optional[float]:
    """Valida `shutin_time_s`: `None` (não informado) ou escalar finito >= 0."""
    if shutin_time_s is None:
        return None
    if isinstance(shutin_time_s, (bool, np.bool_, str, bytes)):
        raise ValueError(
            f"shutin_time_s deve ser None ou finito >= 0; recebido {shutin_time_s!r}"
        )
    try:
        v = float(shutin_time_s)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"shutin_time_s deve ser None ou finito >= 0; recebido {shutin_time_s!r}"
        ) from exc
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"shutin_time_s deve ser None ou finito >= 0; recebido {shutin_time_s!r}")
    return v


def _validar_smoothing(smoothing: Any, *, permitir_float_inteiro: bool = False) -> int:
    """Valida raio de suavização inteiro >= 0 (rejeita bool e não inteiros).

    Quando `permitir_float_inteiro=True` (usado para atributos vindos de
    calibração externa, onde alguns runtimes representam inteiros como float),
    aceita floats de valor inteiro exato, como `2.0`.
    """
    if isinstance(smoothing, (bool, np.bool_)):
        raise TypeError(f"smoothing deve ser inteiro >= 0, não bool; recebido {smoothing!r}")
    if permitir_float_inteiro and isinstance(smoothing, (float, np.floating)):
        v = float(smoothing)
        if not math.isfinite(v) or not v.is_integer():
            raise ValueError(f"smoothing deve ser inteiro >= 0; recebido {smoothing!r}")
        n = int(v)
    else:
        try:
            n = int(operator.index(smoothing))
        except TypeError as exc:
            raise TypeError(
                f"smoothing deve ser inteiro >= 0; recebido {type(smoothing).__name__}"
            ) from exc
    if n < 0:
        raise ValueError(f"smoothing deve ser inteiro >= 0; recebido {n}")
    return n


def _para_tipo_nativo(valor: Any) -> Any:
    """Converte escalares NumPy em tipos nativos Python (int, float, bool, str)."""
    if isinstance(valor, np.generic):
        return valor.item()
    return valor


def _normalizar_deteccao(bruta: Mapping[str, Any]) -> dict[str, Any]:
    """Normaliza um dict vindo do C++ preservando suas chaves com tipos nativos."""
    det: dict[str, Any] = {str(chave): _para_tipo_nativo(valor) for chave, valor in bruta.items()}
    padrao = str(det["pattern"])
    det["pattern"] = padrao
    for campo in _CAMPOS_NUMERICOS_DETECCAO:
        det[campo] = float(det[campo])
    det["label_pt"] = str(det.get("label_pt", padrao))
    if not (0.0 <= det["confidence"] <= 1.0):
        raise ValueError(
            f"confiança fora do intervalo [0, 1] na detecção {padrao}: {det['confidence']}"
        )
    return det


def _campos_config_cpp() -> frozenset[str]:
    """Lista os campos públicos de `FractureMorphologyConfig` no núcleo C++."""
    _exige_nucleo_cpp()
    return frozenset(nome for nome in dir(_CppMorphologyConfig()) if not nome.startswith("_"))


def compute_strain_rate(
    strain: Any,
    dt_s: float,
    smoothing: int = 0,
) -> np.ndarray:
    """Calcula a taxa temporal de strain geomecânico dε/dt via núcleo C++20.

    Delega a `alakoro_core.compute_strain_rate_d`. Usa diferenças centrais no
    interior `(ε[t+1] - ε[t-1]) / (2·dt_s)` e diferenças unilaterais nas bordas.
    Amostras NaN/±Inf são ignoradas no estêncil; canais mortos/constantes ou
    com menos de duas amostras finitas produzem taxa `0.0`, sem propagar lixo.

    Parameters
    ----------
    strain : array-like 2D
        Campo de strain geomecânico `(n_times, n_channels)` em unidades
        consistentes (ex.: µε). NÃO é temperatura nem fase térmica.
    dt_s : float
        Intervalo real entre traces em segundos (`> 0`, finito). A unidade de
        saída é `unidade_de_strain / s` (ex.: µε/s).
    smoothing : int, opcional
        Raio da média móvel temporal (`>= 0`). `0` (padrão) não suaviza;
        `k > 0` usa janela centrada de `2·k + 1` amostras truncada nas bordas.

    Returns
    -------
    np.ndarray
        Array `float64` 2D com o mesmo shape de `strain`, contendo dε/dt.

    Raises
    ------
    ValueError
        Se `strain` não for 2D não vazio, `dt_s <= 0`/não finito ou `smoothing < 0`.
    TypeError
        Se `smoothing` não for inteiro (ex.: float, string, bool).
    ImportError
        Se a extensão C++20 da CL-09 não estiver compilada/disponível.
    """
    arr = _como_array_2d(strain, "strain")
    dt = _validar_positivo_finito(dt_s, "dt_s")
    raio = _validar_smoothing(smoothing)
    _exige_nucleo_cpp()
    taxa = _cpp_compute_strain_rate_d(arr, dt, raio)
    return np.asarray(taxa, dtype=np.float64)


class FractureSignatureDetector:
    """Detector de padrões morfológicos de fraturamento (CL-09) calibrável.

    Os atributos de classe abaixo são lidos a cada chamada de `detect` e
    convertidos para uma nova instância de `FractureMorphologyConfig` C++,
    permitindo calibração por `alakoro.processing.calibration.aplica_calibracao`
    sem mutar estado global do núcleo C++:

    - `min_confidence` (0.35): confiança mínima para emitir uma detecção;
    - `min_snr` (4.5): SNR mínimo sobre o piso de ruído robusto (MAD);
    - `convergence_width_min_ratio` (0.35): largura mínima da banda / `gauge_length_m`;
    - `convergence_width_max_ratio` (3.0): largura máxima da banda / `gauge_length_m`;
    - `antenna_max_rms_residual_m` (2.0): resíduo RMS máximo do ajuste da antena (m);
    - `shutin_reversal_min_snr` (3.5): SNR mínimo da reversão pós-shut-in;
    - `smoothing` (1): raio inteiro da suavização temporal de dε/dt (amostras).

    Parameters
    ----------
    config : mapping ou FractureMorphologyConfig, opcional
        Sobrescritas adicionais de campos do `FractureMorphologyConfig` C++
        (por exemplo `{"heart_min_corr": 0.8}`). Os sete atributos calibráveis
        acima têm prioridade sobre os valores fornecidos aqui.

    Raises
    ------
    TypeError
        Se `config` não for um mapeamento nem `FractureMorphologyConfig`.
    ValueError
        Se `config` contiver campo inexistente no `FractureMorphologyConfig`.
    """

    min_confidence = 0.35
    min_snr = 4.5
    convergence_width_min_ratio = 0.35
    convergence_width_max_ratio = 3.0
    antenna_max_rms_residual_m = 2.0
    shutin_reversal_min_snr = 3.5
    smoothing = 1

    def __init__(self, config: Optional[Any] = None) -> None:
        self._config_extra: dict[str, Any] = {}
        if config is None:
            return
        if _CppMorphologyConfig is not None and isinstance(config, _CppMorphologyConfig):
            for nome in _campos_config_cpp():
                self._config_extra[nome] = getattr(config, nome)
        elif isinstance(config, Mapping):
            validos = _campos_config_cpp()
            for nome, valor in config.items():
                if nome not in validos:
                    raise ValueError(
                        f"campo desconhecido em FractureMorphologyConfig: {nome!r}"
                    )
                self._config_extra[str(nome)] = valor
        else:
            raise TypeError(
                "config deve ser um mapeamento de limiares ou FractureMorphologyConfig"
            )

    def _montar_config(self, gauge_length_m: float, shutin_time_s: Optional[float]) -> Any:
        """Constrói um `FractureMorphologyConfig` C++ novo com os limiares efetivos."""
        _exige_nucleo_cpp()
        cfg = _CppMorphologyConfig()
        for nome, valor in self._config_extra.items():
            setattr(cfg, nome, valor)

        # Atributos calibráveis têm prioridade sobre o config base do construtor.
        min_conf = _validar_positivo_finito(self.min_confidence, "min_confidence")
        if min_conf > 1.0:
            raise ValueError(
                f"min_confidence deve estar em (0, 1]; recebido {self.min_confidence!r}"
            )
        min_snr = _validar_positivo_finito(self.min_snr, "min_snr")
        w_min = _validar_positivo_finito(
            self.convergence_width_min_ratio, "convergence_width_min_ratio"
        )
        w_max = _validar_positivo_finito(
            self.convergence_width_max_ratio, "convergence_width_max_ratio"
        )
        if w_max < w_min:
            raise ValueError(
                f"convergence_width_max_ratio ({w_max}) deve ser >= "
                f"convergence_width_min_ratio ({w_min})"
            )
        ant_rmse = _validar_positivo_finito(
            self.antenna_max_rms_residual_m, "antenna_max_rms_residual_m"
        )
        rev_snr = _validar_positivo_finito(
            self.shutin_reversal_min_snr, "shutin_reversal_min_snr"
        )
        raio = _validar_smoothing(self.smoothing, permitir_float_inteiro=True)

        cfg.min_confidence = min_conf
        cfg.min_snr = min_snr
        cfg.band_min_gauge_ratio = w_min
        cfg.band_max_gauge_ratio = w_max
        cfg.antenna_max_rmse_m = ant_rmse
        cfg.reversal_min_snr = rev_snr
        cfg.smoothing = raio
        cfg.gauge_length_m = float(gauge_length_m)
        cfg.shutin_time_s = float("nan") if shutin_time_s is None else float(shutin_time_s)
        return cfg

    @staticmethod
    def _thresholds_efetivos(cfg: Any) -> dict[str, Any]:
        """Retrato dos limiares calibráveis efetivamente enviados ao núcleo C++."""
        return {
            "min_confidence": float(cfg.min_confidence),
            "min_snr": float(cfg.min_snr),
            "convergence_width_min_ratio": float(cfg.band_min_gauge_ratio),
            "convergence_width_max_ratio": float(cfg.band_max_gauge_ratio),
            "antenna_max_rms_residual_m": float(cfg.antenna_max_rmse_m),
            "shutin_reversal_min_snr": float(cfg.reversal_min_snr),
            "smoothing": int(cfg.smoothing),
        }

    def detect(
        self,
        strain: Any,
        *,
        dt_s: float,
        dx_m: float,
        gauge_length_m: float = 5.0,
        shutin_time_s: Optional[float] = None,
    ) -> dict[str, Any]:
        """Detecta padrões morfológicos de fraturamento em um campo de strain.

        Converte `fs = 1 / dt_s` e chama `detect_fracture_patterns_d` do núcleo
        C++20 com um `FractureMorphologyConfig` novo contendo os atributos
        calibrados atuais.

        Parameters
        ----------
        strain : array-like 2D
            Campo de strain geomecânico `(n_times, n_channels)` não vazio.
        dt_s : float
            Intervalo real entre traces (s), finito e `> 0`.
        dx_m : float
            Espaçamento entre canais em metros, finito e `> 0`.
        gauge_length_m : float, opcional
            Comprimento gauge do interrogador em metros (padrão `5.0`, finito e `> 0`).
        shutin_time_s : float, opcional
            Instante de shut-in em segundos (`None` ou finito `>= 0`). Quando
            `None`, a reversão pós-shut-in não é avaliada.

        Returns
        -------
        dict
            Relatório com `patterns` (lista normalizada de detecções),
            `by_pattern` (código -> lista de detecções, incluindo listas vazias),
            `strain_rate` (`float64` 2D calculado com o `smoothing` efetivo),
            `metadata` (`dt_s`, `dx_m`, `gauge_length_m`, `shutin_time_s`,
            `smoothing`, `sampling_rate_hz`, `n_times`, `n_channels`) e
            `thresholds` (limiares calibráveis efetivos).

        Raises
        ------
        ValueError
            Se shapes ou parâmetros físicos/limiares forem inválidos.
        """
        arr = _como_array_2d(strain, "strain")
        dt = _validar_positivo_finito(dt_s, "dt_s")
        dx = _validar_positivo_finito(dx_m, "dx_m")
        gauge = _validar_positivo_finito(gauge_length_m, "gauge_length_m")
        shutin = _validar_shutin(shutin_time_s)
        cfg = self._montar_config(gauge, shutin)

        _exige_nucleo_cpp()
        meta = _CppInferenceMetadata()
        meta.sampling_rate_hz = 1.0 / dt
        meta.depth_step_m = dx
        meta.gauge_length_m = gauge
        meta.shutin_time_s = cfg.shutin_time_s

        brutas = _cpp_detect_fracture_patterns_d(arr, meta, cfg)
        padroes = [_normalizar_deteccao(d) for d in brutas]
        strain_rate = compute_strain_rate(arr, dt, smoothing=int(cfg.smoothing))
        return _montar_relatorio(
            padroes=padroes,
            strain_rate=strain_rate,
            dt_s=dt,
            dx_m=dx,
            gauge_length_m=gauge,
            shutin_time_s=shutin,
            smoothing=int(cfg.smoothing),
            thresholds=self._thresholds_efetivos(cfg),
        )


def _montar_relatorio(
    *,
    padroes: list[dict[str, Any]],
    strain_rate: np.ndarray,
    dt_s: float,
    dx_m: float,
    gauge_length_m: float,
    shutin_time_s: Optional[float],
    smoothing: int,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Monta o relatório padronizado para validação, GUI e camadas superiores."""
    por_padrao: dict[str, list[dict[str, Any]]] = {codigo: [] for codigo in PADROES_FRATURAMENTO}
    for det in padroes:
        por_padrao.setdefault(det["pattern"], []).append(det)
    n_t, n_z = strain_rate.shape
    return {
        "patterns": padroes,
        "by_pattern": por_padrao,
        "strain_rate": strain_rate,
        "metadata": {
            "dt_s": float(dt_s),
            "dx_m": float(dx_m),
            "gauge_length_m": float(gauge_length_m),
            "shutin_time_s": None if shutin_time_s is None else float(shutin_time_s),
            "smoothing": int(smoothing),
            "sampling_rate_hz": 1.0 / float(dt_s),
            "n_times": int(n_t),
            "n_channels": int(n_z),
        },
        "thresholds": dict(thresholds),
    }


def fracture_signature_detection(
    strain: Any,
    strain_rate: Optional[Any] = None,
    *,
    dt_s: float,
    dx_m: float,
    gauge_length_m: float = 5.0,
    shutin_time_s: Optional[float] = None,
    detector: Optional[FractureSignatureDetector] = None,
) -> dict[str, Any]:
    """Detecta assinaturas de fraturamento e devolve o relatório completo.

    Função de conveniência que valida as entradas, reutiliza um
    `FractureSignatureDetector` (ou cria um com os padrões) e aceita um campo
    `strain_rate` pré-calculado. Quando `strain_rate` é `None`, ele é calculado
    por `compute_strain_rate` com o `smoothing` efetivo do detector.

    Parameters
    ----------
    strain : array-like 2D
        Campo de strain geomecânico `(n_times, n_channels)` não vazio.
    strain_rate : array-like 2D, opcional
        Taxa de strain pré-calculada `(n_times, n_channels)` com o MESMO shape
        de `strain` e em `unidade_de_strain / s`. Se fornecida, é validada e
        devolvida em `relatorio["strain_rate"]` sem recalcular para exibição
        (a detecção morfológica em si permanece no núcleo C++20).
    dt_s : float
        Intervalo real entre traces (s), finito e `> 0`.
    dx_m : float
        Espaçamento entre canais (m), finito e `> 0`.
    gauge_length_m : float, opcional
        Comprimento gauge (m), finito e `> 0` (padrão `5.0`).
    shutin_time_s : float, opcional
        Instante de shut-in (s), `None` ou finito `>= 0`.
    detector : FractureSignatureDetector, opcional
        Instância com limiares (possivelmente calibrados via `aplica_calibracao`).

    Returns
    -------
    dict
        Relatório com `patterns`, `by_pattern`, `strain_rate`, `metadata` e
        `thresholds` (ver `FractureSignatureDetector.detect`).

    Raises
    ------
    ValueError
        Se `strain`/`strain_rate` tiverem ndim ou shape incompatíveis, ou se
        algum parâmetro físico for inválido.
    TypeError
        Se `detector` não for `FractureSignatureDetector` ou `smoothing` não
        for inteiro.
    """
    arr = _como_array_2d(strain, "strain")
    dt = _validar_positivo_finito(dt_s, "dt_s")
    if detector is None:
        det = FractureSignatureDetector()
    elif isinstance(detector, FractureSignatureDetector):
        det = detector
    else:
        raise TypeError("detector deve ser uma instância de FractureSignatureDetector ou None")

    taxa_fornecida: Optional[np.ndarray] = None
    if strain_rate is not None:
        taxa_fornecida = _como_array_2d(strain_rate, "strain_rate")
        if taxa_fornecida.shape != arr.shape:
            raise ValueError(
                f"strain_rate deve ter o mesmo shape de strain {arr.shape}; "
                f"recebido {taxa_fornecida.shape}"
            )

    relatorio = det.detect(
        arr,
        dt_s=dt,
        dx_m=dx_m,
        gauge_length_m=gauge_length_m,
        shutin_time_s=shutin_time_s,
    )
    if taxa_fornecida is not None:
        relatorio["strain_rate"] = taxa_fornecida
    return relatorio


__all__ = [
    "PADROES_FRATURAMENTO",
    "FractureSignatureDetector",
    "compute_strain_rate",
    "fracture_signature_detection",
]
