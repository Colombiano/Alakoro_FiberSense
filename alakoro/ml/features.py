"""
Alakoro FiberSense — Extração de features para ML (CL-15 / ML:I-03)

Features estatísticas, espectrais, wavelet, DAS e térmicas para patches 2D
`(n_times, n_channels)`. Todas as saídas são vetores `np.float32` 1D.

Nota de dependência: importar `alakoro.ml` executa `alakoro/ml/__init__.py`,
que importa os modelos PyTorch; é necessário instalar o extra `[ml]` (`torch`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import signal, stats


class DASFeatureExtractor:
    """Extrator configurável de features para patches DAS (CL-15 / ML:I-03).

    A velocidade aparente (ML:D-04) é estimada **com sinal** por correlação de
    pico entre canais adjacentes — `v = Δz/Δt` — e é reportada em m/s quando
    `fs_hz` e `channel_spacing_m` são informados, ou em `1/atraso_em_amostras`
    (com sinal) caso contrário. / Signed apparent velocity via peak
    cross-correlation between adjacent channels (v = Δz/Δt), reported in m/s
    when fs_hz and channel_spacing_m are given.

    Notas
    -----
    O vetor de saída concatena, nesta ordem, os blocos habilitados:
    estatísticas (8), espectrais (4), wavelet (4, desabilitado por padrão) e
    específicas de DAS (4) — até 20 features `float32`. Quando `fs_hz` não é
    informado, o cálculo espectral usa `fs = 1.0` Hz por retrocompatibilidade:
    a frequência de pico só tem significado físico em Hz com `fs_hz` real.
    NaN/±Inf no patch propagam-se para as estatísticas; sanitize antes (CL-01).

    Ver também
    ----------
    DTSFeatureExtractor : Extrator equivalente para perfis de temperatura (°C).
    """

    def __init__(
        self,
        stats: bool = True,
        spectral: bool = True,
        wavelet: bool = False,
        das_specific: bool = True,
        fs_hz: Optional[float] = None,
        channel_spacing_m: Optional[float] = None,
    ):
        """Inicializa o extrator DAS.

        Parameters
        ----------
        stats : bool, opcional
            Inclui 8 estatísticas globais do patch (padrão `True`).
        spectral : bool, opcional
            Inclui 4 features da PSD de Welch temporal (padrão `True`).
        wavelet : bool, opcional
            Inclui 4 features de energia CWT Morlet do canal 0 (padrão `False`).
        das_specific : bool, opcional
            Inclui 4 features DAS: derivada temporal média, velocidade aparente,
            amplitude pico-a-pico e posição relativa do máximo (padrão `True`).
        fs_hz : float, opcional
            Taxa de amostragem temporal real [Hz] (> 0). Se `None`, usa
            `fs = 1.0` Hz no Welch e velocidade aparente em `1/amostras`.
        channel_spacing_m : float, opcional
            Espaçamento espacial entre canais Δz [m] (> 0). Necessário junto com
            `fs_hz` para reportar velocidade aparente em m/s.
        """
        self.stats = stats
        self.spectral = spectral
        self.wavelet = wavelet
        self.das_specific = das_specific
        self.fs_hz = fs_hz
        self.channel_spacing_m = channel_spacing_m

    def __call__(self, patch: np.ndarray) -> np.ndarray:
        """Extrai features de um patch DAS 2D `(n_times, n_channels)`.

        Parameters
        ----------
        patch : np.ndarray
            Array 2D `(n_times, n_channels)` em unidade de strain/rate DAS
            (ex.: µε/s ou amplitude sintética).

        Returns
        -------
        np.ndarray
            Vetor 1D `float32` com `8*stats + 4*spectral + 4*wavelet +
            4*das_specific` elementos (12 a 20 features).
        """
        features = []

        if self.stats:
            features.append(self._statistical_features(patch))

        if self.spectral:
            features.append(self._spectral_features(patch))

        if self.wavelet:
            features.append(self._wavelet_features(patch))

        if self.das_specific:
            features.append(self._das_features(patch))

        return np.concatenate(features)

    def _statistical_features(self, patch: np.ndarray) -> np.ndarray:
        """Retorna 8 estatísticas globais `[média, desvio, mediana, p25, p75, máx|x|, skew, kurtose]`."""
        return np.array(
            [
                patch.mean(),
                patch.std(),
                np.median(patch),
                np.percentile(patch, 25),
                np.percentile(patch, 75),
                np.max(np.abs(patch)),
                float(stats.skew(patch.ravel())),
                float(stats.kurtosis(patch.ravel())),
            ],
            dtype=np.float32,
        )

    def _spectral_features(self, patch: np.ndarray) -> np.ndarray:
        """Features espectrais via Welch ao longo do tempo (média por canal).

        Usa a taxa de amostragem real `fs_hz` (ML:I-03) quando informada no
        construtor; caso contrário assume `fs = 1.0` Hz (comportamento legado).

        Returns
        -------
        np.ndarray
            Vetor `float32` de 4 elementos: `[média_psd, desvio_psd, máx_psd,
            freq_pico]` com PSD em `(unidade_DAS²)/Hz` e `freq_pico` em Hz
            (fisicamente calibrada apenas se `fs_hz` for real). Retorna zeros
            quando `n_times < 8`.
        """
        n_t, n_c = patch.shape
        if n_t < 8:
            return np.zeros(4, dtype=np.float32)

        fs = float(self.fs_hz) if self.fs_hz else 1.0
        psd_per_channel = []
        for c in range(n_c):
            f, psd = signal.welch(patch[:, c], fs=fs, nperseg=min(64, n_t))
            psd_per_channel.append(psd)

        psd_mean = np.mean(psd_per_channel, axis=0)
        return np.array(
            [
                psd_mean.mean(),
                psd_mean.std(),
                psd_mean.max(),
                float(f[np.argmax(psd_mean)] if len(f) > 0 else 0.0),
            ],
            dtype=np.float32,
        )

    def _wavelet_features(self, patch: np.ndarray) -> np.ndarray:
        """Features wavelet simplificadas usando CWT Morlet no canal 0.

        Returns
        -------
        np.ndarray
            Vetor `float32` de 4 elementos: `[energia_média, desvio_energia,
            energia_máx, índice_da_escala_de_pico]` (energia em `unidade_DAS²`,
            índice de escala adimensional em `[0, len(widths) - 1]`).
            Limitação: utiliza apenas `patch[:, 0]` com `morlet2` (`w = 6`) e
            `widths = 1 .. min(16, n_times // 2) - 1`; retorna zeros se
            `n_times < 16` ou `n_channels < 2`.
        """
        from scipy.signal import morlet2, cwt

        n_t, n_c = patch.shape
        if n_t < 16 or n_c < 2:
            return np.zeros(4, dtype=np.float32)

        # Usa apenas o primeiro canal para simplificar
        widths = np.arange(1, min(16, n_t // 2))
        try:
            coef = cwt(patch[:, 0], lambda t, w: morlet2(t, w).imag, widths)
            energy = np.abs(coef) ** 2
            return np.array(
                [
                    energy.mean(),
                    energy.std(),
                    energy.max(),
                    float(np.unravel_index(np.argmax(energy), energy.shape)[0]),
                ],
                dtype=np.float32,
            )
        except Exception:
            return np.zeros(4, dtype=np.float32)

    def _apparent_velocity(self, patch: np.ndarray) -> float:
        """Velocidade aparente **com sinal** (ML:D-04) entre canais adjacentes.

        Estima `v = Δz/Δt` pelo pico da correlação cruzada completa entre pares
        adjacentes, retornando a mediana dos pares válidos. Eventos descendentes
        (atraso crescente com a profundidade) têm `v > 0`; ascendentes, `v < 0`.
        Pares com desvio-padrão `< 1e-12` são ignorados. / Signed apparent
        velocity via peak cross-correlation; downward events are positive.

        Parameters
        ----------
        patch : np.ndarray
            Array 2D `(n_times, n_channels)`.

        Returns
        -------
        float
            Velocidade em **m/s** quando `fs_hz` e `channel_spacing_m` são
            informados; caso contrário, `sinal(lag) / |lag|` em `1/amostra`.
            Retorna `0.0` se `n_times < 2`, `n_channels < 2` ou não houver pares válidos.
        """
        n_t, n_c = patch.shape
        if n_t < 2 or n_c < 2:
            return 0.0

        velocities = []
        for c in range(n_c - 1):
            x0 = patch[:, c]
            x1 = patch[:, c + 1]
            if x0.std() < 1e-12 or x1.std() < 1e-12:
                continue
            x0 = x0 - x0.mean()
            x1 = x1 - x1.mean()
            corr = np.correlate(x1, x0, mode="full")
            lag = int(np.argmax(corr)) - (n_t - 1)
            if lag == 0:
                velocities.append(0.0)
            elif self.fs_hz and self.channel_spacing_m:
                velocities.append(float(np.sign(lag) * self.channel_spacing_m * self.fs_hz / abs(lag)))
            else:
                velocities.append(float(np.sign(lag) / abs(lag)))
        return float(np.median(velocities)) if velocities else 0.0

    def _das_features(self, patch: np.ndarray) -> np.ndarray:
        """Features específicas de DAS: derivada temporal média e velocidade aparente.

        Returns
        -------
        np.ndarray
            Vetor `float32` de 4 elementos: `[derivada_temporal_média,
            velocidade_aparente, amplitude_pico_a_pico, posição_relativa_do_máx]`.

        Notas
        -----
        A primeira feature é `mean(|diff(patch, axis=0)|)`, em
        `unidade_DAS / amostra` — **não** é dividida por `dt`, portanto não
        representa taxa de deformação física em µε/s. Retorna zeros se
        `n_times < 2` ou `n_channels < 2`.
        """
        n_t, n_c = patch.shape
        if n_t < 2 or n_c < 2:
            return np.zeros(4, dtype=np.float32)

        # Strain rate aproximado: derivada temporal média
        strain_rate = np.mean(np.abs(np.diff(patch, axis=0)))

        # Velocidade aparente com sinal (substitui a correlação adjacente
        # sempre-positiva removida na Onda 2, ML:D-04)
        apparent_velocity = self._apparent_velocity(patch)

        return np.array(
            [
                strain_rate,
                apparent_velocity,
                np.max(patch) - np.min(patch),  # amplitude pico-a-pico
                float(np.argmax(np.abs(patch)) / max(patch.size, 1)),
            ],
            dtype=np.float32,
        )


class DTSFeatureExtractor:
    """Extrator configurável de features para patches DTS em °C (CL-15 / ML:I-03).

    Além de estatísticas e espectrais básicas, inclui features térmicas
    como gradiente geotérmico [°C/m], anomalias, dT/dz [°C/m] e
    `delta_T_over_xf` (ΔT do cluster térmico / comprimento de fratura
    estimado [°C/m], ML:E-05). / DTS feature extractor for temperature (°C).

    Notas
    -----
    O vetor de saída concatena, nesta ordem, os blocos habilitados:
    estatísticas (8), espectrais (4), térmicas (6) e anomalias (4) — até
    22 features `float32`. A taxa `fs_hz` real deve ser informada para que a
    frequência de pico espectral tenha unidade Hz física; o fallback `1.0` Hz
    preserva o comportamento legado.
    """

    def __init__(
        self,
        stats: bool = True,
        spectral: bool = True,
        thermal: bool = True,
        anomaly: bool = True,
        fs_hz: Optional[float] = None,
    ):
        """Inicializa o extrator DTS.

        Parameters
        ----------
        stats : bool, opcional
            Inclui 8 estatísticas globais de temperatura [°C] (padrão `True`).
        spectral : bool, opcional
            Inclui 4 features da PSD de Welch temporal [°C²/Hz] (padrão `True`).
        thermal : bool, opcional
            Inclui 6 features térmicas (gradiente geotérmico, dT/dz e ΔT/X_f
            em °C/m) (padrão `True`).
        anomaly : bool, opcional
            Inclui 4 features de outliers temporais (`|z| > 3.0`) (padrão `True`).
        fs_hz : float, opcional
            Taxa de amostragem temporal real [Hz] (> 0). Se `None`, usa
            `fs = 1.0` Hz no Welch (comportamento legado).
        """
        self.stats = stats
        self.spectral = spectral
        self.thermal = thermal
        self.anomaly = anomaly
        self.fs_hz = fs_hz

    def __call__(self, patch: np.ndarray, depth_step_m: float = 1.0) -> np.ndarray:
        """Extrai features de um patch DTS 2D `(n_times, n_channels)` em °C.

        Parameters
        ----------
        patch : np.ndarray
            Array 2D `(n_times, n_channels)` de temperatura em graus Celsius [°C].
        depth_step_m : float, opcional
            Espaçamento vertical entre canais Δz [m] (> 0, padrão `1.0` m).

        Returns
        -------
        np.ndarray
            Vetor 1D `float32` com `8*stats + 4*spectral + 6*thermal +
            4*anomaly` elementos (4 a 22 features).
        """
        features = []

        if self.stats:
            features.append(self._statistical_features(patch))

        if self.spectral:
            features.append(self._spectral_features(patch))

        if self.thermal:
            features.append(self._thermal_features(patch, depth_step_m))

        if self.anomaly:
            features.append(self._anomaly_features(patch))

        return np.concatenate(features)

    def _statistical_features(self, patch: np.ndarray) -> np.ndarray:
        """Retorna 8 estatísticas `[média, desvio, mediana, p25, p75, máx|x|]` em °C + skew/kurtose."""
        return np.array(
            [
                patch.mean(),
                patch.std(),
                np.median(patch),
                np.percentile(patch, 25),
                np.percentile(patch, 75),
                np.max(np.abs(patch)),
                float(stats.skew(patch.ravel())),
                float(stats.kurtosis(patch.ravel())),
            ],
            dtype=np.float32,
        )

    def _spectral_features(self, patch: np.ndarray) -> np.ndarray:
        """Features espectrais via Welch ao longo do tempo (média por canal).

        Usa a taxa de amostragem real `fs_hz` (ML:I-03) quando informada no
        construtor; caso contrário assume `fs = 1.0` Hz (comportamento legado).

        Returns
        -------
        np.ndarray
            Vetor `float32` de 4 elementos: `[média_psd, desvio_psd, máx_psd,
            freq_pico]` com PSD em `°C²/Hz` e `freq_pico` em Hz (fisicamente
            calibrada apenas se `fs_hz` for real). Retorna zeros se `n_times < 8`.
        """
        n_t, n_c = patch.shape
        if n_t < 8:
            return np.zeros(4, dtype=np.float32)

        fs = float(self.fs_hz) if self.fs_hz else 1.0
        psd_per_channel = []
        for c in range(n_c):
            f, psd = signal.welch(patch[:, c], fs=fs, nperseg=min(64, n_t))
            psd_per_channel.append(psd)

        psd_mean = np.mean(psd_per_channel, axis=0)
        return np.array(
            [
                psd_mean.mean(),
                psd_mean.std(),
                psd_mean.max(),
                float(f[np.argmax(psd_mean)] if len(f) > 0 else 0.0),
            ],
            dtype=np.float32,
        )

    def delta_T_over_xf(self, patch: np.ndarray, depth_step_m: float) -> float:
        """Razão ΔT do cluster térmico / extensão X_f em °C/m (ML:E-05).

        O desvio é medido contra o perfil espacial mediano em cada instante
        (robusto ao próprio cluster); o cluster é a faixa contígua de canais
        ao redor do pico cuja amplitude excede 50% da amplitude de pico.
        ΔT é a amplitude de pico do cluster [°C] e `X_f = (hi - lo + 1) * Δz`
        é a sua extensão em metros [m]. / Thermal-cluster ΔT over estimated
        fracture length [°C/m].

        Parameters
        ----------
        patch : np.ndarray
            Array 2D `(n_times, n_channels)` de temperatura em °C.
        depth_step_m : float
            Espaçamento espacial entre canais Δz [m] (> 0).

        Returns
        -------
        float
            Razão ΔT/X_f em **°C/m** (>= 0). Retorna `0.0` se `n_times < 2`,
            `n_channels < 3`, `depth_step_m <= 0` ou `ΔT_pico < 1e-9` °C.
        """
        n_t, n_c = patch.shape
        if n_t < 2 or n_c < 3:
            return 0.0

        deviation = patch - np.median(patch, axis=1, keepdims=True)
        channel_amp = np.max(np.abs(deviation), axis=0)
        peak_channel = int(np.argmax(channel_amp))
        peak_amp = float(channel_amp[peak_channel])
        if peak_amp < 1e-9:
            return 0.0

        half = 0.5 * peak_amp
        hot = channel_amp >= half
        lo = peak_channel
        while lo - 1 >= 0 and hot[lo - 1]:
            lo -= 1
        hi = peak_channel
        while hi + 1 < n_c and hot[hi + 1]:
            hi += 1

        xf = float((hi - lo + 1) * depth_step_m)
        return peak_amp / xf if xf > 0.0 else 0.0

    def _thermal_features(self, patch: np.ndarray, depth_step_m: float) -> np.ndarray:
        """Features térmicas espaciais e geotérmicas.

        Returns
        -------
        np.ndarray
            Vetor `float32` de 6 elementos, todos em **°C/m**:
            `[gradiente_geotérmico, dT/dz_médio, dT/dz_desvio, dT/dz_máx,
            dT/dz_mín, ΔT/X_f]`. O gradiente geotérmico ajusta `np.polyfit`
            no perfil médio temporal; `dT/dz` usa `np.gradient` por perfil.
            Retorna zeros se `n_channels < 2`.
        """
        n_t, n_c = patch.shape
        if n_c < 2:
            return np.zeros(6, dtype=np.float32)

        # Gradiente geotérmico médio no tempo (dT/dz)
        gradients = np.zeros((n_t, n_c - 1), dtype=np.float32)
        for t in range(n_t):
            gradients[t, :] = np.gradient(patch[t, :], depth_step_m)[: n_c - 1]

        mean_profile = np.mean(patch, axis=0)
        depth = np.arange(n_c) * depth_step_m
        geo_gradient = float(np.polyfit(depth, mean_profile, 1)[0])

        return np.array(
            [
                geo_gradient,
                gradients.mean(),
                gradients.std(),
                gradients.max(),
                gradients.min(),
                self.delta_T_over_xf(patch, depth_step_m),
            ],
            dtype=np.float32,
        )

    def _anomaly_features(self, patch: np.ndarray) -> np.ndarray:
        """Features de anomalia: outliers temporais por canal (`|z| > 3.0`).

        Returns
        -------
        np.ndarray
            Vetor `float32` de 4 elementos: `[fração_de_outliers (0..1),
            máximo_|z| (adimensional), contagem_de_outliers (amostras),
            desvio_dos_desvios_temporais (°C)]`. O z-score usa piso de
            `1e-12` °C no denominador para canais constantes.
        """
        mean_per_channel = patch.mean(axis=0)
        std_per_channel = patch.std(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            zscore = (patch - mean_per_channel) / (std_per_channel + 1e-12)

        anomaly_mask = np.abs(zscore) > 3.0
        anomaly_ratio = anomaly_mask.mean()
        max_zscore = np.max(np.abs(zscore))

        return np.array(
            [
                anomaly_ratio,
                max_zscore,
                np.sum(anomaly_mask),
                np.std(std_per_channel),
            ],
            dtype=np.float32,
        )


def extract_features_batch(patches: list, extractor: Optional[DASFeatureExtractor] = None) -> np.ndarray:
    """Extrai features de uma lista de patches NumPy 2D `(n_times, n_channels)`.

    Parameters
    ----------
    patches : list of np.ndarray
        Lista não vazia de arrays 2D com a mesma configuração de extração
        (mesmo comprimento de vetor de features).
    extractor : DASFeatureExtractor ou DTSFeatureExtractor, opcional
        Extrator a aplicar. Se `None`, usa `DASFeatureExtractor()` padrão
        (16 features: 8 estatísticas + 4 espectrais + 4 DAS).

    Returns
    -------
    np.ndarray
        Matriz 2D `float32` de shape `(len(patches), n_features)`.

    Raises
    ------
    ValueError
        Se `patches` estiver vazia ou os vetores de features tiverem tamanhos
        incompatíveis para `np.stack`.
    """
    if extractor is None:
        extractor = DASFeatureExtractor()
    return np.stack([extractor(p) for p in patches])
