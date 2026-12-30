"""
Alakoro FiberSense — Detector de FIP (pressão de iniciação de fratura)
Fracture Initiation Pressure (FIP) detector

Detecção do "joelho" da quebra de inclinação da curva pressão downhole [MPa]
× vazão de injeção [m³/min] por ajuste de mínimos quadrados com 2 segmentos
retos independentes (varredura de todos os splits por somas prefixo, O(n) —
as séries de pressão de poço são curtas, sem problema de custo).

Delega ao binding C++20 ``alakoro_core.detect_fip_d`` quando disponível; em
builds antigos sem o binding, recai num fallback NumPy puro que replica o
algoritmo do núcleo (``alakoro/cpp/include/alakoro/fracture_pressure.hpp``),
com paridade numérica a ~1e-8 em dados sem ruído.

Auditoria F-03, Fase 9 / CL-12. Limiares expostos como atributos de classe
para calibração via ``aplica_calibracao`` (thresholds de scripts Lua, CL-12).
"""

from typing import Sequence

import numpy as np

try:  # Binding Fase 9/CL-12 pode estar ausente em builds antigos.
    from alakoro_core import detect_fip_d as _cpp_detect_fip
except ImportError:  # pragma: no cover - fallback NumPy puro / pure NumPy fallback
    _cpp_detect_fip = None

__all__ = ["DetectorFIP"]


def _ajustar_reta(m: int, sx: float, sy: float, sxx: float, sxy: float,
                  syy: float) -> tuple:
    """Ajusta y = a + b·x por mínimos quadrados sobre somas acumuladas.

    Réplica de ``frac_pressure::detail::ajustar_reta`` (núcleo C++20): se o
    denominador for quase nulo (segmento ~constante em x), assume b = 0 e
    a = ȳ. Retorna ``(a, b, sse)`` com sse >= 0.

    Parameters
    ----------
    m : int
        Número de pontos do segmento.
    sx, sy, sxx, sxy, syy : float
        Somas de x, y, x², x·y e y² do segmento.

    Returns
    -------
    tuple of float
        ``(a, b, sse)`` — intercepto, inclinação e soma dos erros².
    """
    fm = float(m)
    denom = fm * sxx - sx * sx
    escala = fm * sxx + sx * sx + 1e-30
    if abs(denom) < 1e-12 * escala:
        b = 0.0
        a = sy / fm
    else:
        b = (fm * sxy - sx * sy) / denom
        a = (sy - b * sx) / fm
    sse = (syy - 2.0 * a * sy - 2.0 * b * sxy
           + fm * a * a + 2.0 * a * b * sx + b * b * sxx)
    return a, b, max(float(sse), 0.0)


def _detectar_fip_numpy(pressao_mpa: np.ndarray, vazao_m3_min: np.ndarray,
                        min_pontos_segmento: int = 5) -> dict:
    """Fallback NumPy puro do ``detect_fip`` (paridade com o C++20, O(n)).

    Varre os splits s ∈ [min_pontos, n − min_pontos] e ajusta duas retas
    independentes via somas prefixo de x, y, x², x·y e y²; o joelho ótimo é o
    split de menor SSE total (primeiro mínimo, na ordem ascendente, como o
    C++). A ordenada do joelho [MPa] é a média das ordenadas das duas retas
    avaliadas em x_joelho; a abscissa [m³/min] é a média das vazões vizinhas
    ao split. Confiança = redução de SSE relativa ao ajuste de linha única,
    limitada a [0, 1].

    Parameters
    ----------
    pressao_mpa : np.ndarray
        Ordenadas y — pressão downhole [MPa], 1D, finitas.
    vazao_m3_min : np.ndarray
        Abscissas x — vazão de injeção [m³/min], 1D, mesmo tamanho, finitas.
    min_pontos_segmento : int
        Mínimo de pontos por segmento (>= 2; padrão 5).

    Returns
    -------
    dict
        Chaves ``fip_mpa`` [MPa], ``vazao_joelho_m3_min`` [m³/min],
        ``sse_total``, ``r2_ajuste`` e ``confianca`` (0..1).
    """
    x = np.asarray(vazao_m3_min, dtype=np.float64)
    y = np.asarray(pressao_mpa, dtype=np.float64)
    n = x.size
    min_pontos = int(min_pontos_segmento)

    pre_x = np.concatenate(([0.0], np.cumsum(x)))
    pre_y = np.concatenate(([0.0], np.cumsum(y)))
    pre_xx = np.concatenate(([0.0], np.cumsum(x * x)))
    pre_xy = np.concatenate(([0.0], np.cumsum(x * y)))
    pre_yy = np.concatenate(([0.0], np.cumsum(y * y)))

    melhor_sse = np.inf
    melhor_split = min_pontos
    reta1 = (0.0, 0.0, 0.0)
    reta2 = (0.0, 0.0, 0.0)
    for s in range(min_pontos, n - min_pontos + 1):
        r1 = _ajustar_reta(s, pre_x[s] - pre_x[0], pre_y[s] - pre_y[0],
                           pre_xx[s] - pre_xx[0], pre_xy[s] - pre_xy[0],
                           pre_yy[s] - pre_yy[0])
        r2 = _ajustar_reta(n - s, pre_x[n] - pre_x[s], pre_y[n] - pre_y[s],
                           pre_xx[n] - pre_xx[s], pre_xy[n] - pre_xy[s],
                           pre_yy[n] - pre_yy[s])
        sse = r1[2] + r2[2]
        if sse < melhor_sse:
            melhor_sse = sse
            melhor_split = s
            reta1, reta2 = r1, r2

    x_joelho = (x[melhor_split - 1] + x[melhor_split]) / 2.0
    fip = (reta1[0] + reta1[1] * x_joelho + reta2[0] + reta2[1] * x_joelho) / 2.0

    a1, b1, sse1 = _ajustar_reta(n, pre_x[n], pre_y[n], pre_xx[n],
                                 pre_xy[n], pre_yy[n])
    media_y = pre_y[n] / n
    sst = max(pre_yy[n] - n * media_y * media_y, 0.0)

    eps = np.finfo(np.float64).eps * 64.0
    if sst <= eps * max(pre_yy[n], 1.0):
        r2 = 1.0
    else:
        r2 = 1.0 - melhor_sse / sst

    if sse1 <= eps * max(pre_yy[n], 1.0):
        confianca = 1.0
    else:
        confianca = float(np.clip(1.0 - melhor_sse / sse1, 0.0, 1.0))

    return {
        "fip_mpa": float(fip),
        "vazao_joelho_m3_min": float(x_joelho),
        "sse_total": float(melhor_sse),
        "r2_ajuste": float(r2),
        "confianca": confianca,
    }


class DetectorFIP:
    """Detector de pressão de iniciação de fratura (FIP, Fase 9/CL-12, F-03).

    Estima a FIP como o joelho da quebra de inclinação da curva pressão
    downhole [MPa] × vazão de injeção [m³/min], delegando ao binding C++20
    ``alakoro_core.detect_fip_d`` quando disponível e recaindo num fallback
    NumPy puro com o mesmo algoritmo (paridade ~1e-8 em dados sem ruído).

    Limiares como atributos de classe — calibrável (inclusive via Lua, CL-12):
    os nomes correspondem às chaves ``thresholds.*`` dos scripts de
    calibração aplicados por ``aplica_calibracao``.

    Attributes
    ----------
    min_pontos_segmento : int
        Mínimo de pontos por segmento do ajuste de 2 retas (>= 2; padrão 5).
        calibrável (inclusive via Lua, CL-12).
    confianca_minima : float
        Confiança mínima [0, 1] do ajuste para considerar o joelho válido
        (padrão 0.3, espelhando ``FIPRule::confianca_minima`` do C++).
        calibrável (inclusive via Lua, CL-12).
    """

    min_pontos_segmento: int = 5
    confianca_minima: float = 0.3

    def detectar(self, pressao_mpa: Sequence[float],
                 vazao_m3_min: Sequence[float]) -> dict:
        """Detecta a FIP no joelho da curva pressão [MPa] × vazão [m³/min].

        Parameters
        ----------
        pressao_mpa : sequence of float
            Série 1D de pressão downhole [MPa]. Todos os valores devem ser
            finitos (validação CL-01, ``np.isfinite``).
        vazao_m3_min : sequence of float
            Série 1D de vazão de injeção [m³/min], mesmo tamanho de
            ``pressao_mpa``, valores finitos.

        Returns
        -------
        dict
            Chaves ``fip_mpa`` [MPa] (média das ordenadas das duas retas no
            joelho), ``vazao_joelho_m3_min`` [m³/min], ``sse_total``,
            ``r2_ajuste`` (1 − SSE₂ₛₑg/SST) e ``confianca`` (0..1, redução de
            SSE relativa à linha única).

        Raises
        ------
        ValueError
            Se as séries tiverem dimensões diferentes, não forem 1D, tiverem
            amostras não finitas (NaN/Inf), ``n < 2·min_pontos_segmento + 1``
            ou ``min_pontos_segmento < 2`` (validação CL-01).
        """
        pressao, vazao, min_pontos = self._validar(pressao_mpa, vazao_m3_min)

        if _cpp_detect_fip is not None:
            return _cpp_detect_fip(pressao, vazao, int(min_pontos))
        return _detectar_fip_numpy(pressao, vazao, int(min_pontos))

    def _validar(self, pressao_mpa: Sequence[float],
                 vazao_m3_min: Sequence[float]) -> tuple:
        """Valida as entradas (CL-01) e retorna arrays finitos + min_pontos."""
        pressao = np.asarray(pressao_mpa, dtype=np.float64)
        vazao = np.asarray(vazao_m3_min, dtype=np.float64)
        if pressao.ndim != 1 or vazao.ndim != 1:
            raise ValueError(
                f"pressao_mpa e vazao_m3_min devem ser sequências 1D; "
                f"recebidos ndim={pressao.ndim} e {vazao.ndim}"
            )
        if pressao.shape != vazao.shape:
            raise ValueError(
                "pressao_mpa e vazao_m3_min devem ter o mesmo tamanho; "
                f"recebidos {pressao.size} e {vazao.size}"
            )
        if not np.all(np.isfinite(pressao)) or not np.all(np.isfinite(vazao)):
            raise ValueError(
                "pressao_mpa e vazao_m3_min devem conter apenas valores "
                "finitos (sem NaN/Inf, validação CL-01)"
            )
        min_pontos = int(self.min_pontos_segmento)
        if min_pontos < 2:
            raise ValueError(
                f"min_pontos_segmento deve ser >= 2, recebido {self.min_pontos_segmento!r}"
            )
        if pressao.size < 2 * min_pontos + 1:
            raise ValueError(
                f"número de pontos insuficiente para a FIP: n = {pressao.size} "
                f"< 2*min_pontos_segmento + 1 = {2 * min_pontos + 1}"
            )
        return pressao, vazao, min_pontos
