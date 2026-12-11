"""
Alakoro FiberSense — AlakoroSpool e AlakoroPatch

Interfaces compatíveis com DASCore para integração nativa ao ecossistema
DASDAE. Usamos DASCore Patch/Spool como backend, mas adicionamos
metadados Alakoro e métodos específicos do domínio de petróleo.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

import dascore as dc
from dascore import Patch
from dascore.core.attrs import PatchAttrs


def _valor_positivo_finito(valor: Any) -> Optional[float]:
    """Converte para float finito e > 0, retornando None quando invalido."""
    if valor is None or isinstance(valor, bool):
        return None
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    if np.isfinite(numero) and numero > 0:
        return numero
    return None


def _metadados_aquisicao_attrs(
    attrs: Any,
    meta_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Extrai metadados de aquisicao finitos e > 0 para construcao de PatchAttrs.

    Prioriza `meta_dict` quando informado e faz fallback para `attrs`.
    Quando `sampling_rate_hz` ou `spatial_resolution_m` estao ausentes ou
    <= 0, deriva de `time_step` (em segundos) e `distance_step`,
    respectivamente. Omite valores nulos, nao finitos ou <= 0 para nao
    poluir o PatchAttrs com atributos extras inexistentes.
    """
    def _obter(campo: str) -> Any:
        if meta_dict is not None:
            valor = meta_dict.get(campo)
            if valor is not None:
                return valor
        if attrs is None:
            return None
        if hasattr(attrs, "get"):
            return attrs.get(campo, None)
        return getattr(attrs, campo, None)

    out: Dict[str, Any] = {}

    gauge_length_m = _valor_positivo_finito(_obter("gauge_length_m"))
    if gauge_length_m is not None:
        out["gauge_length_m"] = gauge_length_m

    sampling_rate_hz = _valor_positivo_finito(_obter("sampling_rate_hz"))
    if sampling_rate_hz is None:
        time_step = _obter("time_step")
        if time_step is not None:
            try:
                dt_s = float(time_step / np.timedelta64(1, "s"))
            except (TypeError, ValueError, OverflowError):
                dt_s = 0.0
            if np.isfinite(dt_s) and dt_s > 0:
                sampling_rate_hz = 1.0 / dt_s
    if sampling_rate_hz is not None:
        out["sampling_rate_hz"] = sampling_rate_hz

    spatial_resolution_m = _valor_positivo_finito(_obter("spatial_resolution_m"))
    if spatial_resolution_m is None:
        spatial_resolution_m = _valor_positivo_finito(_obter("distance_step"))
    if spatial_resolution_m is not None:
        out["spatial_resolution_m"] = spatial_resolution_m

    return out


class AlakoroPatch:
    """
    Wrapper compatível com DASCore Patch.

    Mantém um Patch DASCore interno e expõe métodos comuns
    (decimate, detrend, pass_filter, taper, select, convert_units)
    mais metadados do domínio Alakoro.
    """

    def __init__(self, patch: Patch, well_id: Optional[str] = None,
                 modality: str = "das", source_path: Optional[str] = None):
        self._patch = patch
        self.well_id = well_id
        self.modality = modality.lower()
        self.source_path = source_path
        self.quality_flags: Dict[str, Any] = {}

    # ─── Propriedades de acesso ───

    @property
    def patch(self) -> Patch:
        """Acesso ao Patch DASCore subjacente."""
        return self._patch

    @property
    def data(self) -> np.ndarray:
        return np.asarray(self._patch.data)

    @property
    def coords(self):
        return self._patch.coords

    @property
    def attrs(self) -> PatchAttrs:
        return self._patch.attrs

    @property
    def shape(self) -> tuple:
        return self.data.shape

    @property
    def dims(self) -> tuple:
        return self._patch.dims

    # ─── Métodos compatíveis com DASCore Patch ───

    def decimate(self, factor: int, dimension: str = "time") -> "AlakoroPatch":
        """Reduz a amostragem ao longo de uma dimensão."""
        # DASCore espera kwargs nomeados, e.g. time=factor
        new_patch = self._patch.decimate(**{dimension: factor})
        return AlakoroPatch(new_patch, self.well_id, self.modality, self.source_path)

    def detrend(self, dimension: str = "time", type_: str = "linear") -> "AlakoroPatch":
        """Remove tendência linear ou constante."""
        new_patch = self._patch.detrend(dim=dimension, type=type_)
        return AlakoroPatch(new_patch, self.well_id, self.modality, self.source_path)

    def pass_filter(self, corner_hz: tuple, dimension: str = "time") -> "AlakoroPatch":
        """Filtro passa-banda (tupla com freq baixa e alta)."""
        new_patch = self._patch.pass_filter(**{dimension: (corner_hz[0], corner_hz[1])})
        return AlakoroPatch(new_patch, self.well_id, self.modality, self.source_path)

    def taper(self, dimension: str = "time", type_: str = "cosine",
              alpha: float = 0.0) -> "AlakoroPatch":
        """Aplica janela de taper."""
        new_patch = self._patch.taper(**{dimension: alpha})
        return AlakoroPatch(new_patch, self.well_id, self.modality, self.source_path)

    def select(self, **kwargs) -> "AlakoroPatch":
        """Seleciona sub-região do patch."""
        new_patch = self._patch.select(**kwargs)
        return AlakoroPatch(new_patch, self.well_id, self.modality, self.source_path)

    def convert_units(self, units: str, dimension: Optional[str] = None) -> "AlakoroPatch":
        """Converte unidades dos dados ou de uma coordenada."""
        new_patch = self._patch.convert_units_to(units, dimension=dimension)
        return AlakoroPatch(new_patch, self.well_id, self.modality, self.source_path)

    # ─── Escape hatches ───

    def to_numpy(self) -> np.ndarray:
        return self.data

    @classmethod
    def from_array(
        cls,
        data: np.ndarray,
        modality: str = "das",
        dt_s: float = 1.0,
        dx_m: float = 1.0,
        well_id: Optional[str] = None,
        source_path: Optional[str] = None,
        units: str = "1/s",
    ) -> "AlakoroPatch":
        """Cria AlakoroPatch a partir de array NumPy 2D."""
        from .dasdae import DASDAEAdapter

        dc_patch = DASDAEAdapter.array_to_patch(
            data.astype(np.float64),
            modality=modality,
            dt_s=dt_s,
            dx_m=dx_m,
            units=units,
        )
        return cls(dc_patch, well_id=well_id, modality=modality, source_path=source_path)

    def to_dataframe(self):
        """Converte para pandas DataFrame (time x distance)."""
        import pandas as pd
        time = np.asarray(self.coords.get_array("time"))
        distance = np.asarray(self.coords.get_array("distance"))
        return pd.DataFrame(
            self.data,
            index=pd.Index(time, name="time"),
            columns=pd.Index(distance, name="distance"),
        )

    def to_xarray(self):
        """Converte para xarray DataArray."""
        import xarray as xr
        time = np.asarray(self.coords.get_array("time"))
        distance = np.asarray(self.coords.get_array("distance"))
        return xr.DataArray(
            self.data,
            dims=("time", "distance"),
            coords={"time": time, "distance": distance},
            attrs=dict(self.attrs),
        )

    def to_obspy(self):
        """Converte para Stream Obspy (uma trace por canal)."""
        from obspy.core import Stream, Trace
        from obspy.core import UTCDateTime

        time = np.asarray(self.coords.get_array("time"))
        distance = np.asarray(self.coords.get_array("distance"))
        dt_s = float(self.attrs.time_step / np.timedelta64(1, "s"))
        start_time = UTCDateTime(str(time[0]))

        stream = Stream()
        for i, dist in enumerate(distance):
            trace = Trace(data=self.data[:, i].astype(np.float32))
            trace.stats.starttime = start_time
            trace.stats.delta = dt_s
            trace.stats.station = f"D{dist:.1f}"
            stream.append(trace)
        return stream

    # ─── Serializacao Avro ───

    def to_avro_bytes(self, metadata: Optional[dict] = None) -> bytes:
        """Serializa patch para bytes Avro (fastavro)."""
        from .avro_format import serialize_avro

        return serialize_avro(self, modality=self.modality, metadata=metadata)

    @classmethod
    def from_avro_bytes(cls, data: bytes, well_id: Optional[str] = None) -> "AlakoroPatch":
        """Desserializa bytes Avro em AlakoroPatch."""
        from .avro_format import deserialize_avro
        from dascore import Patch
        from dascore.core.attrs import PatchAttrs

        record = deserialize_avro(data)
        arr = record["array"]
        modality = record["modality"].lower()
        meta = record["metadata"]

        n_t, n_c = arr.shape
        dt_s = 1.0 / meta["sampling_rate_hz"] if meta["sampling_rate_hz"] > 0 else 1.0
        dx_m = meta["spatial_resolution_m"] if meta["spatial_resolution_m"] > 0 else 1.0

        time_step = np.timedelta64(int(dt_s * 1e9), "ns")
        acq_attrs = _metadados_aquisicao_attrs(
            {"time_step": time_step, "distance_step": dx_m},
            meta_dict=meta,
        )

        patch = Patch(
            data=arr,
            coords={
                "time": (np.arange(n_t) * dt_s * 1e9).astype("timedelta64[ns]"),
                "distance": np.arange(n_c) * dx_m,
            },
            dims=("time", "distance"),
            attrs=PatchAttrs(
                data_category=modality,
                data_units=meta["units"],
                time_step=time_step,
                distance_step=dx_m,
                **acq_attrs,
            ),
        )
        # O well_id embutido no registro Avro tem precedencia baixa: so e
        # usado quando o chamador nao informa um explicitamente.
        out = cls(patch, well_id=well_id or record.get("well_id"), modality=modality)
        if record.get("wellbore_id"):
            out.wellbore_id = record["wellbore_id"]
        return out

    # ─── Serializacao Protobuf (via C++ core) ───

    def to_protobuf_bytes(self) -> bytes:
        """Serializa patch para bytes Protobuf via C++ core."""
        import alakoro_core

        modality = self.modality.upper()
        cls_name = f"{modality}Data_d"
        ctor = getattr(alakoro_core, cls_name)
        data_obj = ctor(self.shape[0], self.shape[1])

        arr = np.asarray(self.data, dtype=np.float64)
        np_arr = np.array(data_obj, copy=False)
        np_arr[:] = arr

        acq_attrs = _metadados_aquisicao_attrs(self.attrs)
        data_obj.metadata.sampling_rate_hz = acq_attrs.get("sampling_rate_hz", 0.0)
        data_obj.metadata.spatial_resolution_m = acq_attrs.get("spatial_resolution_m", 0.0)
        data_obj.metadata.gauge_length_m = acq_attrs.get("gauge_length_m", 0.0)
        data_obj.metadata.units = str(self.attrs.get("data_units", "") or "")

        return data_obj.to_protobuf_bytes()

    @classmethod
    def from_protobuf_bytes(cls, data: bytes, modality: str = "das", well_id: Optional[str] = None) -> "AlakoroPatch":
        """Desserializa bytes Protobuf em AlakoroPatch via C++ core."""
        import alakoro_core
        from dascore import Patch
        from dascore.core.attrs import PatchAttrs

        modality = modality.upper()
        cls_name = f"{modality}Data_d"
        ctor = getattr(alakoro_core, cls_name)
        data_obj = ctor.from_protobuf_bytes(data)

        arr = np.array(data_obj, copy=False)
        n_t, n_c = arr.shape
        meta = data_obj.metadata

        dt_s = 1.0 / meta.sampling_rate_hz if meta.sampling_rate_hz > 0 else 1.0
        dx_m = meta.spatial_resolution_m if meta.spatial_resolution_m > 0 else 1.0

        time_step = np.timedelta64(int(dt_s * 1e9), "ns")
        acq_attrs = _metadados_aquisicao_attrs(
            {"time_step": time_step, "distance_step": dx_m},
            meta_dict={
                "gauge_length_m": meta.gauge_length_m,
                "sampling_rate_hz": meta.sampling_rate_hz,
                "spatial_resolution_m": meta.spatial_resolution_m,
            },
        )

        patch = Patch(
            data=arr.copy(),
            coords={
                "time": (np.arange(n_t) * dt_s * 1e9).astype("timedelta64[ns]"),
                "distance": np.arange(n_c) * dx_m,
            },
            dims=("time", "distance"),
            attrs=PatchAttrs(
                data_category=modality.lower(),
                data_units=meta.units,
                time_step=time_step,
                distance_step=dx_m,
                **acq_attrs,
            ),
        )
        return cls(patch, well_id=well_id, modality=modality.lower())

    def __repr__(self) -> str:
        return f"AlakoroPatch(shape={self.shape}, modality={self.modality}, well_id={self.well_id})"


class AlakoroSpool:
    """
    Wrapper compatível com DASCore Spool.

    Permite iterar, indexar, selecionar e aplicar operações map/chunk
    sobre uma sequência de AlakoroPatch.
    """

    def __init__(self, patches: Sequence[AlakoroPatch]):
        self._patches = list(patches)

    @classmethod
    def from_dascore(cls, spool: Spool, well_id: Optional[str] = None,
                     modality: str = "das") -> "AlakoroSpool":
        """Cria AlakoroSpool a partir de um Spool DASCore."""
        patches = [AlakoroPatch(p, well_id, modality) for p in spool]
        return cls(patches)

    @classmethod
    def from_directory(cls, path: str, modality: str = "das") -> "AlakoroSpool":
        """Carrega arquivos de um diretório via DASCore."""
        spool = dc.spool(path)
        return cls.from_dascore(spool, modality=modality)

    @classmethod
    def from_patch(cls, patch: AlakoroPatch) -> "AlakoroSpool":
        return cls([patch])

    # ─── Métodos compatíveis com DASCore Spool ───

    def __len__(self) -> int:
        return len(self._patches)

    def __iter__(self) -> Iterator[AlakoroPatch]:
        return iter(self._patches)

    def __getitem__(self, index: int) -> AlakoroPatch:
        return self._patches[index]

    def __repr__(self) -> str:
        return f"AlakoroSpool(n_patches={len(self._patches)})"

    def select(self, **kwargs) -> "AlakoroSpool":
        """Seleciona sub-região em cada patch."""
        return AlakoroSpool([p.select(**kwargs) for p in self._patches])

    def chunk(self, time: Optional[float] = None,
              overlap: float = 0.0,
              dt_s: Optional[float] = None,
              **kwargs) -> "AlakoroSpool":
        """
        Divide cada patch em janelas temporais.

        Args:
            time: duração da janela. Em segundos quando `dt_s` e informado;
                caso contrario, interpretado como numero de amostras
                (comportamento historico).
            overlap: sobreposição entre janelas, nas mesmas unidades de `time`.
            dt_s: passo temporal em segundos. Quando fornecido, converte
                `time` e `overlap` de segundos para amostras
                (chunk_len_em_segundos / dt_s).
        """
        if time is None:
            return self

        if dt_s is not None and dt_s > 0:
            window = max(int(round(time / dt_s)), 1)
            overlap_samples = max(int(round(overlap / dt_s)), 0)
        else:
            window = time
            overlap_samples = overlap

        new_patches: List[AlakoroPatch] = []
        for patch in self._patches:
            pts = _chunk_patch(patch.patch, window, overlap_samples)
            new_patches.extend([AlakoroPatch(p, patch.well_id, patch.modality) for p in pts])
        return AlakoroSpool(new_patches)

    def map(self, func: Callable[[AlakoroPatch], AlakoroPatch],
            parallel: bool = False,
            max_workers: Optional[int] = None,
            use_processes: bool = False) -> "AlakoroSpool":
        """
        Aplica uma função a cada patch.

        Args:
            func: função que recebe e retorna AlakoroPatch
            parallel: se True, usa ProcessPoolExecutor/ThreadPoolExecutor
            max_workers: número de workers
            use_processes: se True, usa processos; senão threads
        """
        if not parallel:
            return AlakoroSpool([func(p) for p in self._patches])

        Executor = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
        with Executor(max_workers=max_workers) as executor:
            results = list(executor.map(func, self._patches))
        return AlakoroSpool(results)

    def update(self, new_patches: Sequence[AlakoroPatch]) -> "AlakoroSpool":
        """Retorna um novo spool concatenando novos patches."""
        return AlakoroSpool(list(self._patches) + list(new_patches))

    def to_dascore(self) -> Spool:
        """Retorna um Spool DASCore puro."""
        return dc.spool([p.patch for p in self._patches])

    def get_contents(self) -> dict:
        """Resumo do conteúdo do spool."""
        return {
            "n_patches": len(self._patches),
            "modalities": list(set(p.modality for p in self._patches)),
            "well_ids": list(set(p.well_id for p in self._patches if p.well_id)),
            "total_samples": sum(p.shape[0] for p in self._patches),
            "n_channels": self._patches[0].shape[1] if self._patches else 0,
        }


def _chunk_patch(patch: Patch, window_s: float, overlap_s: float) -> List[Patch]:
    """Divide um Patch DASCore em janelas temporais (por amostras)."""
    n_t = patch.data.shape[0]
    if n_t < 2:
        return [patch]

    # Aqui window_s é interpretado como número de amostras por chunk
    window = max(int(window_s), 1)
    overlap = max(int(overlap_s), 0)
    step = max(window - overlap, 1)

    chunks = []
    start = 0
    while start < n_t:
        end = min(start + window, n_t)
        try:
            sub = patch.select(time=(start, end), samples=True)
            chunks.append(sub)
        except Exception as exc:
            warnings.warn(f"chunk select failed: {exc}")
            break
        start += step

    return chunks if chunks else [patch]


# ─── Metadados de deploy (IN:J-04) ───

# Tipos de deploy de fibra aceitos (tubagem/instalacao em poco)
VALID_DEPLOYMENT_TYPES = ("slickline", "e-line", "coiled_tubing", "permanent")


def validate_deployment_metadata(
    deployment_type: Optional[str] = None,
    max_tension_kn: Optional[float] = None,
    min_bend_radius_m: Optional[float] = None,
    fiber_limits: Optional[dict] = None,
) -> Dict[str, Any]:
    """
    Valida metadados opcionais de deploy de fibra e retorna um dict limpo.

    Args:
        deployment_type: "slickline", "e-line", "coiled_tubing" ou "permanent".
        max_tension_kn: tensao maxima admitida na instalacao, em kN.
        min_bend_radius_m: raio minimo de curvatura, em metros.
        fiber_limits: dict opcional com limites adicionais da fibra.

    Raises:
        ValueError: se deployment_type for invalido.

    Returns:
        Dict contendo apenas os campos efetivamente fornecidos.
    """
    out: Dict[str, Any] = {}
    if deployment_type is not None:
        normalized = str(deployment_type).strip().lower()
        if normalized not in VALID_DEPLOYMENT_TYPES:
            raise ValueError(
                f"Invalid deployment_type: {deployment_type!r}. "
                f"Expected one of {list(VALID_DEPLOYMENT_TYPES)}."
            )
        out["deployment_type"] = normalized
    if max_tension_kn is not None:
        out["max_tension_kn"] = float(max_tension_kn)
    if min_bend_radius_m is not None:
        out["min_bend_radius_m"] = float(min_bend_radius_m)
    if fiber_limits is not None:
        if not isinstance(fiber_limits, dict):
            raise ValueError(f"fiber_limits must be a dict, got {type(fiber_limits).__name__}")
        out["fiber_limits"] = dict(fiber_limits)
    return out
