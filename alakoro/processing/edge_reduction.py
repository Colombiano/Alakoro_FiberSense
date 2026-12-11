"""
Alakoro FiberSense — Pipeline de Redução Edge de Dados DAS (CL-14 / J-01)

Combina decimação anti-aliasing zero-phase (FIR sinc × Hann em C++20), extração
de energia espectral por bandas via STFT e detecção de eventos STA/LTA com
máscara de canais mortos, produzindo uma representação compacta (cubo de bandas
+ quicklook decimado + eventos) para monitoramento em borda e transmissão de
dados (S05, S08, S15), com metadados explícitos do fator de redução.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro_core import das_reduction_d_das, das_reduction_d_dts, sta_lta_d_das

_BandasHz = Tuple[Tuple[float, float], ...]


class DASReductionPipeline:
    """Pipeline calibrável de redução edge DAS/DTS (CL-14).

    Os atributos de classe podem ser calibrados via Lua com
    `alakoro.processing.calibration.aplica_calibracao` (ex.:
    `examples/calibracao_edge_reduction.lua`), sem dependência obrigatória de Lua.

    Parameters
    ----------
    bands_hz : sequência de pares (f_low, f_high)
        Bandas de frequência [Hz] para extração de energia STFT.
        Padrão: ((0, 1), (1, 10), (10, 100), (100, 500)).
    decimation_factor : int
        Fator de decimação anti-aliasing do quicklook (>= 1, padrão: 10).
    window_s, hop_s : float
        Duração da janela e do salto da STFT [s] (padrão: 2.0 s e 1.0 s).
    sta_lta_window_s : tuple (sta_s, lta_s), opcional
        Janelas STA e LTA [s] para detecção de eventos no quicklook
        (padrão: (0.2, 5.0); `None` desativa a detecção).
    sta_lta_threshold : float
        Razão STA/LTA mínima para registrar evento (padrão: 3.0).
    dead_channel_eps : float
        Desvio-padrão mínimo para não considerar um canal morto (padrão: 1e-12).
    """

    _DEFAULT_BANDS_HZ: _BandasHz = ((0.0, 1.0), (1.0, 10.0), (10.0, 100.0), (100.0, 500.0))
    decimation_factor: int = 10
    window_s: float = 2.0
    hop_s: float = 1.0
    sta_lta_window_s: Optional[Tuple[float, float]] = (0.2, 5.0)
    sta_lta_threshold: float = 3.0
    dead_channel_eps: float = 1e-12

    def __init__(self,
                 bands_hz: Optional[Sequence[Sequence[float]]] = None,
                 decimation_factor: int = 10,
                 window_s: float = 2.0,
                 hop_s: float = 1.0,
                 sta_lta_window_s: Optional[Sequence[float]] = (0.2, 5.0),
                 sta_lta_threshold: float = 3.0,
                 dead_channel_eps: float = 1e-12):
        self.bands_hz = bands_hz if bands_hz is not None else self._DEFAULT_BANDS_HZ
        self.decimation_factor = int(decimation_factor)
        self.window_s = float(window_s)
        self.hop_s = float(hop_s)
        self.sta_lta_window_s = (None if sta_lta_window_s is None or sta_lta_window_s is False
                                 else (float(sta_lta_window_s[0]), float(sta_lta_window_s[1])))
        self.sta_lta_threshold = float(sta_lta_threshold)
        self.dead_channel_eps = float(dead_channel_eps)
        self._validar_parametros()

    @property
    def bands_hz(self) -> _BandasHz:
        """Bandas de frequência `(f_low, f_high)` em Hz (normalizadas como tupla de tuplas)."""
        return self._bands_hz

    @bands_hz.setter
    def bands_hz(self, valor: Sequence[Sequence[float]]) -> None:
        self._bands_hz = self._normaliza_bandas(valor)

    @staticmethod
    def _normaliza_bandas(bandas: Sequence[Sequence[float]]) -> _BandasHz:
        if isinstance(bandas, (str, bytes)):
            raise ValueError("bands_hz deve ser uma sequência não vazia de pares (f_low, f_high)")
        try:
            pares = list(bandas)
        except TypeError as exc:
            raise ValueError("bands_hz deve ser uma sequência não vazia de pares (f_low, f_high)") from exc
        if not pares:
            raise ValueError("bands_hz não pode ser vazio")
        out = []
        for par in pares:
            if len(par) != 2:
                raise ValueError(f"cada banda deve ter (f_low, f_high); recebido {par!r}")
            out.append((float(par[0]), float(par[1])))
        return tuple(out)

    def _validar_parametros(self) -> None:
        if self.decimation_factor < 1:
            raise ValueError("decimation_factor deve ser inteiro >= 1")
        if not (np.isfinite(self.window_s) and self.window_s > 0.0):
            raise ValueError("window_s deve ser finito e > 0")
        if not (np.isfinite(self.hop_s) and self.hop_s > 0.0):
            raise ValueError("hop_s deve ser finito e > 0")
        if not (np.isfinite(self.sta_lta_threshold) and self.sta_lta_threshold > 0.0):
            raise ValueError("sta_lta_threshold deve ser finito e > 0")
        if not (np.isfinite(self.dead_channel_eps) and self.dead_channel_eps >= 0.0):
            raise ValueError("dead_channel_eps deve ser finito e >= 0")
        for lo, hi in self.bands_hz:
            if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo < hi):
                raise ValueError(f"banda inválida: ({lo}, {hi}); exige 0 <= f_low < f_high")

    @staticmethod
    def _resolver_fs(patch: AlakoroPatch, sampling_rate_hz: Optional[float]) -> float:
        if sampling_rate_hz is not None:
            fs = float(sampling_rate_hz)
        else:
            dt_s = float(patch.attrs.time_step / np.timedelta64(1, "s"))
            fs = float(patch.attrs.get("sampling_rate_hz", 0.0) or 0.0)
            if fs <= 0.0 and dt_s > 0.0:
                fs = 1.0 / dt_s
        if not np.isfinite(fs) or fs <= 0.0:
            raise ValueError("sampling_rate_hz deve ser finito e > 0 (argumento ou patch.attrs.time_step)")
        return fs

    def _detectar_eventos(self, quicklook: np.ndarray, fs_dec: float,
                          canais_mortos: np.ndarray) -> List[Dict[str, Any]]:
        if self.sta_lta_window_s is None:
            return []
        sta_s, lta_s = self.sta_lta_window_s
        if not (0.0 < sta_s < lta_s):
            raise ValueError("sta_lta_window_s deve satisfazer 0 < sta_s < lta_s")
        n_out, n_z = quicklook.shape
        n_sta = max(2, int(round(sta_s * fs_dec)))
        n_lta = max(n_sta + 1, int(round(lta_s * fs_dec)))
        if n_out < n_lta + n_sta:
            return []

        from alakoro_core import DASData

        limpo = np.where(canais_mortos[None, :], 0.0, np.nan_to_num(quicklook, nan=0.0))
        obj = DASData(n_times=n_out, n_channels=n_z)
        np.array(obj, copy=False)[:, :] = limpo
        razao = np.asarray(sta_lta_d_das(obj, n_sta, n_lta), dtype=np.float64).reshape(-1, n_z)

        eventos: List[Dict[str, Any]] = []
        for c in range(n_z):
            if canais_mortos[c]:
                continue
            col = razao[:, c]
            indices = np.where(col > self.sta_lta_threshold)[0]
            if indices.size == 0:
                continue
            cortes = np.where(np.diff(indices) > 1)[0] + 1
            for grupo in np.split(indices, cortes):
                i_pk = int(grupo[int(np.argmax(col[grupo]))])
                eventos.append({
                    "time_s": float((i_pk + n_lta) / fs_dec),
                    "channel": int(c),
                    "ratio": float(col[i_pk]),
                })
        eventos.sort(key=lambda ev: (ev["time_s"], ev["channel"]))
        return eventos

    def process(self, patch: AlakoroPatch, sampling_rate_hz: Optional[float] = None) -> Dict[str, Any]:
        """Executa a redução edge sobre um `AlakoroPatch` DAS ou DTS.

        Returns
        -------
        dict
            - `energy_cube`: `np.ndarray` float64 `(n_bands, n_frames, n_channels)`.
            - `band_centers_hz`: lista com a frequência central de cada banda [Hz].
            - `quicklook`: `AlakoroPatch` decimado com `time_step` e coordenadas atualizados.
            - `events`: lista de eventos STA/LTA (`time_s`, `channel`, `ratio`).
            - `quality_flags`: `dead_channel_mask` e `snr_db` por canal.
            - `metadata`: fator de redução total/em bytes, shapes, bandas e taxas.
        """
        self._validar_parametros()
        fs_hz = self._resolver_fs(patch, sampling_rate_hz)
        nyquist = 0.5 * fs_hz
        for lo, hi in self.bands_hz:
            if hi > nyquist + 1.0e-9:
                raise ValueError(f"banda ({lo}, {hi}) Hz excede Nyquist da aquisição ({nyquist:.3f} Hz)")
        fs_dec = fs_hz / self.decimation_factor
        maior_banda = max(hi for _, hi in self.bands_hz)
        if maior_banda > 0.5 * fs_dec + 1.0e-9:
            raise ValueError(
                f"decimation_factor={self.decimation_factor} reduz Nyquist para {0.5 * fs_dec:.3f} Hz, "
                f"abaixo da banda superior ({maior_banda} Hz); use fator menor para evitar aliasing"
            )

        n_times, n_z = patch.shape
        window_size = max(4, int(round(self.window_s * fs_hz)))
        hop_size = max(1, int(round(self.hop_s * fs_hz)))
        if n_times < window_size:
            raise ValueError(f"painel com {n_times} amostras é menor que window_s ({window_size} amostras)")
        n_fft = 1 << max(4, (window_size - 1).bit_length())

        from alakoro.processing.advanced_processors import _patch_to_sensingdata

        obj = _patch_to_sensingdata(patch)
        fn = das_reduction_d_dts if patch.modality.lower() == "dts" else das_reduction_d_das
        bruto = fn(obj, list(self.bands_hz), self.decimation_factor, window_size, hop_size, n_fft, fs_hz)
        energy_cube = np.asarray(bruto["energy_cube"], dtype=np.float64)
        quick_arr = np.asarray(bruto["quicklook"], dtype=np.float64)
        n_out = int(bruto["n_out"])
        band_centers = [float(v) for v in bruto["band_centers_hz"]]

        from dascore import Patch
        from dascore.core.attrs import PatchAttrs

        coords = {dim: np.asarray(patch.patch.coords.get_array(dim)) for dim in patch.dims}
        coords["time"] = coords["time"][:n_out * self.decimation_factor:self.decimation_factor]
        attrs_novos = PatchAttrs(**{
            **dict(patch.attrs),
            "time_step": patch.attrs.time_step * self.decimation_factor,
            "sampling_rate_hz": fs_dec,
        })
        quicklook = AlakoroPatch(
            Patch(data=quick_arr, coords=coords, dims=patch.dims, attrs=attrs_novos),
            well_id=patch.well_id, modality=patch.modality,
        )

        with np.errstate(invalid="ignore"):
            std_canais = np.nanstd(quick_arr, axis=0)
        canais_mortos = ~np.isfinite(std_canais) | (std_canais < self.dead_channel_eps)
        limpo = np.nan_to_num(quick_arr, nan=0.0)
        suave = gaussian_filter1d(limpo, sigma=2.0, axis=0)
        p_sinal = np.mean(suave ** 2, axis=0)
        p_ruido = np.mean((limpo - suave) ** 2, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr_db = 10.0 * np.log10(np.maximum(p_sinal, 1e-30) / np.maximum(p_ruido, 1e-30))
        snr_db[canais_mortos] = np.nan

        eventos = self._detectar_eventos(quick_arr, fs_dec, canais_mortos)
        original_samples = int(n_times * n_z)
        output_samples = int(energy_cube.size + quick_arr.size)
        original_bytes = int(original_samples * 8)
        output_bytes = int(energy_cube.nbytes + quick_arr.nbytes + len(eventos) * 24)

        metadata = {
            "original_shape": (int(n_times), int(n_z)),
            "output_samples": output_samples,
            "original_samples": original_samples,
            "sample_reduction_factor": float(original_samples / max(1, output_samples)),
            "reduction_factor_total": float(original_bytes / max(1, output_bytes)),
            "original_bytes": original_bytes,
            "output_bytes": output_bytes,
            "decimation_factor": int(self.decimation_factor),
            "bands_hz": self.bands_hz,
            "band_centers_hz": band_centers,
            "sampling_rate_hz": float(fs_hz),
            "quicklook_sampling_rate_hz": float(fs_dec),
            "window_s": float(self.window_s),
            "hop_s": float(self.hop_s),
            "n_frames": int(energy_cube.shape[1]),
            "n_fft": int(bruto["n_fft"]),
            "sta_lta_threshold": float(self.sta_lta_threshold),
        }
        return {
            "energy_cube": energy_cube,
            "band_centers_hz": band_centers,
            "quicklook": quicklook,
            "events": eventos,
            "quality_flags": {
                "dead_channel_mask": canais_mortos,
                "snr_db": snr_db,
            },
            "metadata": metadata,
        }


def das_reduction_pipeline(patch: AlakoroPatch,
                           bands_hz: Optional[Sequence[Sequence[float]]] = None,
                           decimation_factor: int = 10,
                           window_s: float = 2.0,
                           hop_s: float = 1.0,
                           sta_lta_window_s: Optional[Sequence[float]] = (0.2, 5.0),
                           sta_lta_threshold: float = 3.0,
                           sampling_rate_hz: Optional[float] = None) -> Dict[str, Any]:
    """Executa `DASReductionPipeline` em uma única chamada (CL-14)."""
    pipeline = DASReductionPipeline(
        bands_hz=bands_hz, decimation_factor=decimation_factor,
        window_s=window_s, hop_s=hop_s, sta_lta_window_s=sta_lta_window_s,
        sta_lta_threshold=sta_lta_threshold,
    )
    return pipeline.process(patch, sampling_rate_hz=sampling_rate_hz)


__all__ = ["DASReductionPipeline", "das_reduction_pipeline"]
