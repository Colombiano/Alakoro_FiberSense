"""
Alakoro FiberSense — Testes de paridade de gauge_length_m em round-trips de I/O

Cobre IN:B-03 (CL-10): preservacao de gauge_length_m e derivacao de
sampling_rate_hz / spatial_resolution_m em Avro, Protobuf, xDAS (memoria e
NetCDF), WITSML e ProdML.
"""

from pathlib import Path
from typing import Optional

import dascore as dc
import numpy as np
import pytest
from dascore.core.attrs import PatchAttrs

from alakoro.io import prodml, witsml
from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.io.avro_format import deserialize_avro
from alakoro.io.xdas_adapter import alakoro_to_xdas, xdas_to_alakoro
from alakoro.io.xdas_formats import read_xdas, write_xdas

try:
    import fastavro  # noqa: F401

    HAS_FASTAVRO = True
except ImportError:
    HAS_FASTAVRO = False


def _protobuf_available() -> bool:
    """Verifica se a extensao C++ foi compilada com Protobuf habilitado."""
    try:
        import alakoro_core

        if not hasattr(alakoro_core.DASData_d, "to_protobuf_bytes"):
            return False
        data = alakoro_core.DASData_d(2, 2)
        data.to_protobuf_bytes()
        return True
    except Exception:
        return False


HAS_PROTOBUF = _protobuf_available()
SKIP_AVRO = pytest.mark.skipif(not HAS_FASTAVRO, reason="fastavro not installed")
SKIP_PROTOBUF = pytest.mark.skipif(
    not HAS_PROTOBUF,
    reason="Protobuf not available (build with -DALAKORO_WITH_PROTOBUF=ON)",
)


def _make_patch(
    n_t: int = 12,
    n_c: int = 4,
    modality: str = "das",
    dt_s: float = 0.5,
    dx_m: float = 2.0,
    gauge_length_m: Optional[float] = None,
    sampling_rate_hz: Optional[float] = None,
    spatial_resolution_m: Optional[float] = None,
) -> AlakoroPatch:
    """Cria AlakoroPatch com time_step/distance_step e extras opcionais."""
    data = np.random.default_rng(42).standard_normal((n_t, n_c))
    extra_attrs = {}
    if gauge_length_m is not None:
        extra_attrs["gauge_length_m"] = gauge_length_m
    if sampling_rate_hz is not None:
        extra_attrs["sampling_rate_hz"] = sampling_rate_hz
    if spatial_resolution_m is not None:
        extra_attrs["spatial_resolution_m"] = spatial_resolution_m

    attrs = PatchAttrs(
        data_category=modality,
        data_units="1/s" if modality == "das" else "degC",
        time_step=np.timedelta64(int(dt_s * 1e9), "ns"),
        distance_step=dx_m,
        **extra_attrs,
    )
    dc_patch = dc.Patch(
        data=data,
        coords={
            "time": (np.arange(n_t) * dt_s * 1e9).astype("timedelta64[ns]"),
            "distance": np.arange(n_c) * dx_m,
        },
        dims=("time", "distance"),
        attrs=attrs,
    )
    return AlakoroPatch(dc_patch, well_id="W-01", modality=modality)


# ─── Avro ───


@SKIP_AVRO
def test_avro_roundtrip_preserva_gauge_length_e_deriva_passos():
    patch = _make_patch(gauge_length_m=10.0)

    payload = patch.to_avro_bytes()
    record = deserialize_avro(payload)
    assert record["metadata"]["sampling_rate_hz"] == pytest.approx(2.0)
    assert record["metadata"]["spatial_resolution_m"] == pytest.approx(2.0)
    assert record["metadata"]["gauge_length_m"] == pytest.approx(10.0)

    restored = AlakoroPatch.from_avro_bytes(payload)
    assert restored.attrs.gauge_length_m == pytest.approx(10.0)
    assert restored.attrs.sampling_rate_hz == pytest.approx(2.0)
    assert restored.attrs.spatial_resolution_m == pytest.approx(2.0)
    assert restored.attrs.time_step == np.timedelta64(500_000_000, "ns")
    assert restored.attrs.distance_step == pytest.approx(2.0)
    np.testing.assert_allclose(restored.data, patch.data)


@SKIP_AVRO
def test_avro_roundtrip_sem_gauge_length_nao_polui_attrs():
    patch = _make_patch()

    restored = AlakoroPatch.from_avro_bytes(patch.to_avro_bytes())

    assert "gauge_length_m" not in dict(restored.attrs)
    assert not hasattr(restored.attrs, "gauge_length_m")
    assert restored.attrs.sampling_rate_hz == pytest.approx(2.0)
    assert restored.attrs.spatial_resolution_m == pytest.approx(2.0)


@SKIP_AVRO
def test_avro_extras_explicitos_tem_precedencia_sobre_passos():
    patch = _make_patch(
        gauge_length_m=10.0,
        sampling_rate_hz=500.0,
        spatial_resolution_m=1.25,
    )

    restored = AlakoroPatch.from_avro_bytes(patch.to_avro_bytes())

    assert restored.attrs.gauge_length_m == pytest.approx(10.0)
    assert restored.attrs.sampling_rate_hz == pytest.approx(500.0)
    assert restored.attrs.spatial_resolution_m == pytest.approx(1.25)


@SKIP_AVRO
def test_avro_metadata_explicito_sobrescreve_derivacao():
    patch = _make_patch(gauge_length_m=10.0)

    payload = patch.to_avro_bytes(
        metadata={"sampling_rate_hz": 1000.0, "spatial_resolution_m": 1.0}
    )
    restored = AlakoroPatch.from_avro_bytes(payload)

    assert restored.attrs.gauge_length_m == pytest.approx(10.0)
    assert restored.attrs.sampling_rate_hz == pytest.approx(1000.0)
    assert restored.attrs.spatial_resolution_m == pytest.approx(1.0)


@SKIP_AVRO
def test_avro_ignora_extras_nao_finitos_ou_nao_positivos():
    patch = _make_patch(
        gauge_length_m=float("nan"),
        sampling_rate_hz=0.0,
        spatial_resolution_m=-1.0,
    )

    restored = AlakoroPatch.from_avro_bytes(patch.to_avro_bytes())

    assert "gauge_length_m" not in dict(restored.attrs)
    assert restored.attrs.sampling_rate_hz == pytest.approx(2.0)
    assert restored.attrs.spatial_resolution_m == pytest.approx(2.0)


# ─── xDAS (memoria e NetCDF) ───


def test_xdas_memoria_preserva_gauge_length_e_metadados():
    patch = _make_patch(
        gauge_length_m=7.5,
        sampling_rate_hz=2.0,
        spatial_resolution_m=2.0,
    )

    back = xdas_to_alakoro(alakoro_to_xdas(patch))

    assert back.attrs.gauge_length_m == pytest.approx(7.5)
    assert back.attrs.sampling_rate_hz == pytest.approx(2.0)
    assert back.attrs.spatial_resolution_m == pytest.approx(2.0)
    assert back.well_id == "W-01"
    np.testing.assert_allclose(back.data, patch.data)


def test_xdas_memoria_preserva_apenas_gauge_length_quando_demais_ausentes():
    patch = _make_patch(gauge_length_m=7.5)

    da = alakoro_to_xdas(patch)
    assert "sampling_rate_hz" not in da.attrs
    assert "spatial_resolution_m" not in da.attrs

    back = xdas_to_alakoro(da)
    assert back.attrs.gauge_length_m == pytest.approx(7.5)
    assert "sampling_rate_hz" not in dict(back.attrs)
    assert "spatial_resolution_m" not in dict(back.attrs)


def test_xdas_netcdf_preserva_gauge_length_e_metadados(tmp_path: Path):
    patch = _make_patch(
        gauge_length_m=7.5,
        sampling_rate_hz=2.0,
        spatial_resolution_m=2.0,
    )
    path = tmp_path / "gauge.nc"

    write_xdas(patch, path)
    back = read_xdas(path)

    assert isinstance(back, AlakoroPatch)
    assert back.attrs.gauge_length_m == pytest.approx(7.5)
    assert back.attrs.sampling_rate_hz == pytest.approx(2.0)
    assert back.attrs.spatial_resolution_m == pytest.approx(2.0)
    assert back.well_id == "W-01"
    np.testing.assert_allclose(back.data, patch.data)


def test_xdas_netcdf_sem_gauge_length_nao_polui_attrs(tmp_path: Path):
    patch = _make_patch()
    path = tmp_path / "sem_gauge.nc"

    write_xdas(patch, path)
    back = read_xdas(path)

    assert "gauge_length_m" not in dict(back.attrs)


# ─── Protobuf ───


@SKIP_PROTOBUF
def test_protobuf_roundtrip_preserva_gauge_length_e_deriva_passos():
    patch = _make_patch(gauge_length_m=6.0)

    restored = AlakoroPatch.from_protobuf_bytes(patch.to_protobuf_bytes(), modality="das")

    assert restored.attrs.gauge_length_m == pytest.approx(6.0)
    assert restored.attrs.sampling_rate_hz == pytest.approx(2.0)
    assert restored.attrs.spatial_resolution_m == pytest.approx(2.0)
    np.testing.assert_allclose(restored.data, patch.data)


@SKIP_PROTOBUF
def test_protobuf_roundtrip_sem_gauge_length_nao_polui_attrs():
    patch = _make_patch()

    restored = AlakoroPatch.from_protobuf_bytes(patch.to_protobuf_bytes(), modality="das")

    assert "gauge_length_m" not in dict(restored.attrs)
    assert restored.attrs.sampling_rate_hz == pytest.approx(2.0)
    assert restored.attrs.spatial_resolution_m == pytest.approx(2.0)


# ─── WITSML e ProdML ───


def test_witsml_roundtrip_preserva_gauge_length(tmp_path: Path):
    patch = _make_patch(gauge_length_m=8.5)
    path = tmp_path / "gauge.witsml"

    witsml.write_log(patch, path, units=["m/s"] * patch.shape[1])
    back = witsml.read_log(path)

    assert back.modality == "das"
    assert back.attrs.gauge_length_m == pytest.approx(8.5)


def test_prodml_roundtrip_preserva_gauge_length(tmp_path: Path):
    patch = _make_patch(gauge_length_m=12.5)
    path = tmp_path / "gauge.prodml"

    prodml.write(patch, path)
    back = prodml.read(path)

    assert back.attrs.gauge_length_m == pytest.approx(12.5, abs=1e-6)
