"""
Alakoro FiberSense — Pipeline Híbrido DASCore + C++20

Permite encadear métodos nativos do DASCore com processadores avançados
C++20 do alakoro_core de forma fluente, sempre retornando AlakoroPatch.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Union

import numpy as np
from dascore import Patch

from alakoro.io.alakoro_spool import AlakoroPatch, AlakoroSpool
from alakoro.io.dasdae import DASDAEAdapter
from alakoro.io.xdas_adapter import alakoro_to_xdas, xdas_to_alakoro


class HybridPipeline:
    """
    Pipeline fluente que combina operações DASCore e processadores C++20.

    Exemplo:
        result = (
            HybridPipeline(patch)
            .dascore("detrend", dim="time", type="linear")
            .dascore("pass_filter", time=(0.5, 25.0))
            .cpp("median_filter_1d", window_size=5)
            .cpp("wavelet_denoise", scales=[1.0, 2.0, 4.0],
                 sample_rate_hz=1000.0, threshold=0.5)
            .to_patch()
        )
    """

    def __init__(
        self,
        data: Union[AlakoroPatch, Patch, np.ndarray],
        well_id: Optional[str] = None,
        modality: str = "das",
    ):
        """
        Args:
            data: AlakoroPatch, Patch DASCore ou array NumPy 2D (time, distance).
            well_id: identificador do poço.
            modality: modalidade dos dados (das, dts, dss).
        """
        self._well_id = well_id
        self._modality = modality.lower()
        self._patch = self._ensure_patch(data)
        self._history: List[str] = []
        self.quality_flags: Dict[str, Dict[str, Any]] = {}

    def _ensure_patch(self, data: Union[AlakoroPatch, Patch, np.ndarray]) -> AlakoroPatch:
        """Garante que o dado interno seja AlakoroPatch."""
        if isinstance(data, AlakoroPatch):
            if self._well_id is None:
                self._well_id = data.well_id
            if data.modality:
                self._modality = data.modality
            return data

        if isinstance(data, Patch):
            modality = self._modality or (data.attrs.data_category or "das")
            return AlakoroPatch(data, well_id=self._well_id, modality=modality)

        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("HybridPipeline expects 2D NumPy array (time, distance)")
            patch = DASDAEAdapter.array_to_patch(data, modality=self._modality)
            return AlakoroPatch(patch, well_id=self._well_id, modality=self._modality)

        raise TypeError(
            f"HybridPipeline expects AlakoroPatch, dascore.Patch or np.ndarray, "
            f"got {type(data)}"
        )

    def dascore(self, method: str, *args: Any, **kwargs: Any) -> "HybridPipeline":
        """
        Aplica um método nativo do Patch DASCore.

        Args:
            method: nome do método do Patch (ex: 'detrend', 'pass_filter',
                    'decimate', 'taper', 'select', 'convert_units').
            *args, **kwargs: argumentos do método.
        """
        if not hasattr(self._patch.patch, method):
            raise AttributeError(
                f"dascore.Patch has no method '{method}'. "
                f"Available: detrend, pass_filter, decimate, taper, select, convert_units, ..."
            )

        try:
            new_patch = getattr(self._patch.patch, method)(*args, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"DASCore method '{method}' failed: {exc}") from exc

        if np.asarray(new_patch.data).ndim != 2:
            raise ValueError(
                f"DASCore method '{method}' changed dimensionality to "
                f"{np.asarray(new_patch.data).ndim}D. "
                "HybridPipeline requires 2D (time, distance) output."
            )

        self._patch = AlakoroPatch(
            new_patch, well_id=self._patch.well_id, modality=self._patch.modality
        )
        self._history.append(f"dascore.{method}")
        return self

    def cpp(self, processor: str, *args: Any, **kwargs: Any) -> "HybridPipeline":
        """
        Aplica um processador avançado C++20 do alakoro_core.

        Args:
            processor: nome da função em alakoro.processing.advanced_processors
                       (ex: 'median_filter_1d', 'butterworth_lowpass', 'psd', 'cwt').
            *args, **kwargs: argumentos do processador.
        """
        from alakoro.processing import advanced_processors as adv

        if not hasattr(adv, processor):
            raise AttributeError(
                f"advanced_processors has no function '{processor}'. "
                f"See alakoro.processing.advanced_processors.__all__ for available names."
            )

        func = getattr(adv, processor)
        suporta_quality = "return_quality" in inspect.signature(func).parameters
        if suporta_quality:
            kwargs["return_quality"] = True
        try:
            if suporta_quality:
                result, flags = func(self._patch, *args, **kwargs)
                self.quality_flags[processor] = dict(flags)
            else:
                result = func(self._patch, *args, **kwargs)
                flags = getattr(result, "quality_flags", None)
                if flags is not None:
                    self.quality_flags[processor] = dict(flags)
        except Exception as exc:
            raise RuntimeError(f"C++ processor '{processor}' failed: {exc}") from exc

        if isinstance(result, AlakoroPatch):
            if result.data.ndim != 2:
                raise ValueError(
                    f"C++ processor '{processor}' changed dimensionality to "
                    f"{result.data.ndim}D. HybridPipeline requires 2D (time, distance) output."
                )
            self._patch = result
        elif isinstance(result, Patch):
            if np.asarray(result.data).ndim != 2:
                raise ValueError(
                    f"C++ processor '{processor}' changed dimensionality to "
                    f"{np.asarray(result.data).ndim}D. "
                    "HybridPipeline requires 2D (time, distance) output."
                )
            self._patch = AlakoroPatch(
                result, well_id=self._patch.well_id, modality=self._patch.modality
            )
        elif isinstance(result, np.ndarray):
            # Processadores que retornam arrays (psd, cwt, etc.) não podem ser
            # encadeados como patch. Guardamos o array e encerramos o pipeline.
            raise TypeError(
                f"Processor '{processor}' returns np.ndarray and cannot be chained "
                f"as a patch. Use .apply_array('{processor}', ...) to capture the output."
            )
        else:
            raise TypeError(
                f"Processor '{processor}' returned unexpected type {type(result)}"
            )

        self._history.append(f"cpp.{processor}")
        return self

    def apply_array(
        self, processor: str, *args: Any, **kwargs: Any
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Executa um processador C++20 que retorna array(s) e retorna o resultado
        bruto, encerrando o pipeline.

        Útil para: psd, cwt, magnitude_spectrum, spectrogram, sta_lta,
        hilbert_envelope, teager_kaiser, cross_correlation_channels,
        coherence_channels, emd, eemd, nmf.
        """
        from alakoro.processing import advanced_processors as adv

        if not hasattr(adv, processor):
            raise AttributeError(f"advanced_processors has no function '{processor}'")

        func = getattr(adv, processor)
        try:
            return func(self._patch, *args, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"C++ processor '{processor}' failed: {exc}") from exc

    def xdas(self, processor: str, *args: Any, **kwargs: Any) -> "HybridPipeline":
        """
        Aplica um processador do ecossistema Xdas (xdas.signal, xdas.fft)
        ou um método do xdas.DataArray.

        Args:
            processor: nome da função (ex: 'detrend', 'filter', 'hilbert',
                       'decimate', 'resample', 'rfft').
            *args, **kwargs: argumentos do processador.
        """
        import xdas
        import xdas.signal as xs
        import xdas.fft as xf

        da = alakoro_to_xdas(self._patch)

        # Métodos do próprio DataArray
        if hasattr(da, processor):
            func = getattr(da, processor)
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                raise RuntimeError(f"Xdas DataArray method '{processor}' failed: {exc}") from exc
        # Módulos signal / fft
        elif hasattr(xs, processor):
            func = getattr(xs, processor)
            try:
                result = func(da, *args, **kwargs)
            except Exception as exc:
                raise RuntimeError(f"Xdas signal function '{processor}' failed: {exc}") from exc
        elif hasattr(xf, processor):
            func = getattr(xf, processor)
            try:
                result = func(da, *args, **kwargs)
            except Exception as exc:
                raise RuntimeError(f"Xdas fft function '{processor}' failed: {exc}") from exc
        else:
            raise AttributeError(
                f"Xdas has no method/function '{processor}'. "
                f"Available in xdas.signal: detrend, filter, filtfilt, decimate, "
                f"resample, hilbert, stft. Available in xdas.fft: rfft, fft, irfft."
            )

        if isinstance(result, xdas.DataArray):
            # Garante que o resultado tenha dims (time, distance) para manter AlakoroPatch
            if result.ndim != 2:
                raise ValueError(
                    f"Xdas processor '{processor}' changed dimensionality to {result.ndim}D. "
                    f"HybridPipeline requires 2D (time, distance) output."
                )
            self._patch = xdas_to_alakoro(
                result, well_id=self._patch.well_id, modality=self._patch.modality
            )
        else:
            raise TypeError(
                f"Xdas processor '{processor}' returned unexpected type {type(result)}. "
                f"Use .apply_array_xdas('{processor}', ...) for array outputs."
            )

        self._history.append(f"xdas.{processor}")
        return self

    def apply_array_xdas(
        self, processor: str, *args: Any, **kwargs: Any
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Executa um processador Xdas que retorna array(s) e retorna o resultado
        bruto, encerrando o pipeline.

        Útil para: stft, rfft, etc.
        """
        import xdas.signal as xs
        import xdas.fft as xf

        da = alakoro_to_xdas(self._patch)

        if hasattr(xs, processor):
            func = getattr(xs, processor)
        elif hasattr(xf, processor):
            func = getattr(xf, processor)
        else:
            raise AttributeError(f"Xdas has no function '{processor}'")

        try:
            return func(da, *args, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"Xdas processor '{processor}' failed: {exc}") from exc

    def to_patch(self) -> AlakoroPatch:
        """Retorna o AlakoroPatch resultante."""
        return self._patch

    def to_numpy(self) -> np.ndarray:
        """Retorna array NumPy 2D (time, distance)."""
        return self._patch.data

    def to_spool(self) -> AlakoroSpool:
        """Retorna AlakoroSpool contendo o patch atual."""
        return AlakoroSpool([self._patch])

    def clone(self) -> "HybridPipeline":
        """Cria uma cópia do pipeline no estado atual."""
        new = HybridPipeline(self._patch)
        new._history = list(self._history)
        new.quality_flags = {k: dict(v) for k, v in self.quality_flags.items()}
        return new

    @property
    def history(self) -> List[str]:
        """Lista de passos executados no pipeline."""
        return list(self._history)

    def __repr__(self) -> str:
        steps = " -> ".join(self._history) if self._history else "empty"
        return f"HybridPipeline(shape={self._patch.shape}, steps=[{steps}])"


__all__ = ["HybridPipeline"]
