/**
 * @file bindings.cpp
 * @brief Bindings pybind11 da camada C++20 do Alakoro.
 *
 * Expomos DASData, DTSData, DSSData e processadores para Python.
 * Usamos buffer_protocol para que np.array(obj) retorne uma view
 * zero-copy (quando possível) dos dados internos.
 */

#include "alakoro/adaptive.hpp"
#include "alakoro/benchmark.hpp"
#include "alakoro/core.hpp"
#include "alakoro/decomposition.hpp"
#include "alakoro/decoupling.hpp"
#include "alakoro/denoising.hpp"
#include "alakoro/dts_inversion.hpp"
#include "alakoro/edge_reduction.hpp"
#include "alakoro/event_detection.hpp"
#include "alakoro/filters.hpp"
#include "alakoro/fk_filter.hpp"
#include "alakoro/fft.hpp"
#include "alakoro/fracture_morphology.hpp"
#include "alakoro/geomecanica.hpp"
#include "alakoro/heritage_survey.hpp"
#include "alakoro/inference_engine.hpp"
#include "alakoro/ml_physics.hpp"
#include "alakoro/mse.hpp"
#include "alakoro/processors.hpp"
#include "alakoro/serialization.hpp"
#include "alakoro/thermal.hpp"
#include "alakoro/time_frequency.hpp"
#include "alakoro/wavelet.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>

namespace py = pybind11;
using namespace alakoro;

/**
 * @brief Converte std::vector<T> para numpy array 1D sem cópia.
 *
 * O vetor é movido para um py::capsule com deleter customizado,
 * garantindo que o array NumPy mantenha os dados vivos.
 */
template <typename T>
py::array_t<T> vector_to_numpy(std::vector<T> vec) {
    const std::size_t size = vec.size();
    T* data = vec.data();
    auto* owned = new std::vector<T>(std::move(vec));
    py::capsule capsule(owned, [](void* p) { delete static_cast<std::vector<T>*>(p); });
    return py::array_t<T>({size}, {sizeof(T)}, data, capsule);
}

/**
 * @brief Converte std::vector<std::vector<T>> para numpy array 2D.
 */
template <typename T>
py::array_t<T> matrix_to_numpy(const std::vector<std::vector<T>>& mat) {
    if (mat.empty()) {
        return py::array_t<T>({0, 0}, static_cast<T*>(nullptr));
    }
    const std::size_t rows = mat.size();
    const std::size_t cols = mat[0].size();
    std::vector<T> flat;
    flat.reserve(rows * cols);
    for (const auto& row : mat) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return vector_to_numpy(std::move(flat)).reshape({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});
}

/**
 * @brief Registra uma classe SensingData<T, M> no módulo Python.
 */
template <NumericScalar T, SensingModality M>
void bind_sensing_data(py::module& m, const char* class_name) {
    using DataT = SensingData<T, M>;

    py::class_<DataT>(m, class_name, py::buffer_protocol())
        .def(py::init<std::size_t, std::size_t>(),
             py::arg("n_times"), py::arg("n_channels"),
             ("Construct " + std::string(class_name) + " with shape (n_times, n_channels)").c_str())
        .def_buffer([](DataT& d) -> py::buffer_info {
            return py::buffer_info(
                d.data().data(),
                sizeof(T),
                py::format_descriptor<T>::format(),
                2,
                {d.n_times(), d.n_channels()},
                {sizeof(T) * d.n_channels(), sizeof(T)}
            );
        })
        .def("__getitem__",
             [](DataT& d, std::pair<std::size_t, std::size_t> idx) -> T {
                 return d(idx.first, idx.second);
             },
             py::arg("idx"), "Access data[t, c]")
        .def("__setitem__",
             [](DataT& d, std::pair<std::size_t, std::size_t> idx, T value) {
                 d(idx.first, idx.second) = value;
             },
             py::arg("idx"), py::arg("value"), "Set data[t, c]")
        .def_property_readonly("n_times", &DataT::n_times, "Number of time samples")
        .def_property_readonly("n_channels", &DataT::n_channels, "Number of channels")
        .def_property_readonly("shape",
             [](const DataT& d) { return std::make_pair(d.n_times(), d.n_channels()); },
             "Shape as (n_times, n_channels)")
        .def_property_readonly("modality",
             [](const DataT& d) { return std::string(d.modality_str()); },
             "Modality string")
        .def_property("metadata",
             [](DataT& d) -> AcquisitionMetadata& { return d.metadata(); },
             [](DataT& d, const AcquisitionMetadata& meta) { d.metadata() = meta; },
             py::return_value_policy::reference_internal,
             "Acquisition metadata")
        .def("to_jsonld", &serialization::to_jsonld<T, M>, "Serialize to JSON-LD string")
        .def("to_protobuf_bytes",
             [](const DataT& d) -> py::bytes {
                 return py::bytes(serialization::to_protobuf<T, M>(d));
             },
             "Serialize to Protobuf bytes")
        .def_static("from_protobuf_bytes",
             [](const py::bytes& b) {
                 std::string s = b;
#ifdef ALAKORO_WITH_PROTOBUF
                 return protobuf::from_protobuf<T, M>(s);
#else
                 (void)s;
                 throw std::runtime_error("Protobuf not available");
#endif
             },
             py::arg("data"), "Deserialize from Protobuf bytes");
}

void bind_metadata(py::module& m) {
    py::class_<AcquisitionMetadata>(m, "AcquisitionMetadata")
        .def(py::init<>())
        .def_readwrite("sampling_rate_hz", &AcquisitionMetadata::sampling_rate_hz)
        .def_readwrite("spatial_resolution_m", &AcquisitionMetadata::spatial_resolution_m)
        .def_readwrite("gauge_length_m", &AcquisitionMetadata::gauge_length_m)
        .def_readwrite("units", &AcquisitionMetadata::units)
        .def_readwrite("start_time", &AcquisitionMetadata::start_time)
        .def_readwrite("brillouin_c11_mhz_per_ustrain",
                       &AcquisitionMetadata::brillouin_c11_mhz_per_ustrain,
                       "Brillouin strain sensitivity at 1550 nm (MHz per microstrain)")
        .def_readwrite("brillouin_c12_mhz_per_c",
                       &AcquisitionMetadata::brillouin_c12_mhz_per_c,
                       "Brillouin temperature sensitivity at 1550 nm (MHz per degC)")
        .def_readwrite("thermal_reference_modality",
                       &AcquisitionMetadata::thermal_reference_modality,
                       "Thermal reference modality for cross-compensation ('dts'|'das'|'none')")
        .def_readwrite("dual_fiber_config", &AcquisitionMetadata::dual_fiber_config,
                       "Dual-fiber (double-ended loop) configuration flag")
        .def("__repr__", [](const AcquisitionMetadata& meta) {
            std::ostringstream oss;
            oss << "AcquisitionMetadata(sampling_rate_hz=" << meta.sampling_rate_hz
                << ", spatial_resolution_m=" << meta.spatial_resolution_m
                << ", gauge_length_m=" << meta.gauge_length_m
                << ", units=" << meta.units
                << ", start_time=" << meta.start_time
                << ", brillouin_c11_mhz_per_ustrain=" << meta.brillouin_c11_mhz_per_ustrain
                << ", brillouin_c12_mhz_per_c=" << meta.brillouin_c12_mhz_per_c
                << ", thermal_reference_modality=" << meta.thermal_reference_modality
                << ", dual_fiber_config=" << meta.dual_fiber_config << ")";
            return oss.str();
        });
}

// Funções auxiliares para converter lista de vetores em lista de arrays 2D
py::list vector_of_matrix_to_list(const std::vector<std::vector<std::vector<double>>>& data) {
    py::list result;
    for (const auto& mat : data) {
        result.append(matrix_to_numpy(mat));
    }
    return result;
}

py::list vector_of_vector_to_list(const std::vector<std::vector<double>>& data) {
    py::list result;
    for (const auto& row : data) {
        result.append(vector_to_numpy(row));
    }
    return result;
}

/**
 * @brief Converte std::vector<T> flat 2D de volta para numpy array 2D.
 */
template <typename T>
py::array_t<T> vector_to_numpy_2d(std::vector<T> vec, std::size_t n_times, std::size_t n_channels) {
    auto* owned = new std::vector<T>(std::move(vec));
    T* data = owned->data();
    py::capsule capsule(owned, [](void* p) { delete static_cast<std::vector<T>*>(p); });
    return py::array_t<T>(
        {static_cast<py::ssize_t>(n_times), static_cast<py::ssize_t>(n_channels)},
        {sizeof(T) * n_channels, sizeof(T)},
        data,
        capsule
    );
}

/**
 * @brief Dispacha o nome de um material (string) para uma função template.
 *
 * Cada branch passa um std::integral_constant<MaterialAlvenaria, M>, assim o
 * corpo da lambda pode usar `constexpr auto M = decltype(c)::value` com
 * if constexpr — dispatch em tempo de compilação a partir de runtime.
 *
 * @throws std::invalid_argument Se o material não for um dos quatro conhecidos.
 */
template <typename F>
decltype(auto) dispatch_mse_material(const std::string& material, F&& fn) {
    namespace mse = alakoro::mse;
    if (material == "tijolo") {
        return fn(std::integral_constant<mse::MaterialAlvenaria, mse::MaterialAlvenaria::Tijolo>{});
    }
    if (material == "pedra") {
        return fn(std::integral_constant<mse::MaterialAlvenaria, mse::MaterialAlvenaria::Pedra>{});
    }
    if (material == "argamassa") {
        return fn(std::integral_constant<mse::MaterialAlvenaria, mse::MaterialAlvenaria::Argamassa>{});
    }
    if (material == "concreto") {
        return fn(std::integral_constant<mse::MaterialAlvenaria, mse::MaterialAlvenaria::Concreto>{});
    }
    if (material == "madeira_conifera" || material == "madeira") {
        return fn(std::integral_constant<mse::MaterialAlvenaria, mse::MaterialAlvenaria::MadeiraConifera>{});
    }
    if (material == "madeira_tropical") {
        return fn(std::integral_constant<mse::MaterialAlvenaria, mse::MaterialAlvenaria::MadeiraTropicalDensa>{});
    }
    throw std::invalid_argument(
        "dispatch_mse_material: unknown material '" + material +
        "' (expected: tijolo, pedra, argamassa, concreto, madeira_conifera, madeira_tropical)");
}

PYBIND11_MODULE(_alakoro_core, m) {
    m.doc() = "Alakoro FiberSense — C++20 core extension";

    bind_metadata(m);

    // Modalidades
    bind_sensing_data<float,  SensingModality::DAS>(m, "DASData_f");
    bind_sensing_data<double, SensingModality::DAS>(m, "DASData_d");
    bind_sensing_data<float,  SensingModality::DTS>(m, "DTSData_f");
    bind_sensing_data<double, SensingModality::DTS>(m, "DTSData_d");
    bind_sensing_data<float,  SensingModality::DSS>(m, "DSSData_f");
    bind_sensing_data<double, SensingModality::DSS>(m, "DSSData_d");

    // Processadores básicos — DAS/DTS/DSS
    m.def("detrend_f_das", [](SensingData<float, SensingModality::DAS>& d) { detrend(d); }, "Detrend DAS float");
    m.def("detrend_d_das", [](SensingData<double, SensingModality::DAS>& d) { detrend(d); }, "Detrend DAS double");
    m.def("detrend_f_dts", [](SensingData<float, SensingModality::DTS>& d) { detrend(d); }, "Detrend DTS float");
    m.def("detrend_d_dts", [](SensingData<double, SensingModality::DTS>& d) { detrend(d); }, "Detrend DTS double");
    m.def("detrend_f_dss", [](SensingData<float, SensingModality::DSS>& d) { detrend(d); }, "Detrend DSS float");
    m.def("detrend_d_dss", [](SensingData<double, SensingModality::DSS>& d) { detrend(d); }, "Detrend DSS double");
    m.attr("detrend_f") = m.attr("detrend_f_das");
    m.attr("detrend_d") = m.attr("detrend_d_das");

    m.def("demean_f_das", [](SensingData<float, SensingModality::DAS>& d) { demean(d); }, "Demean DAS float");
    m.def("demean_d_das", [](SensingData<double, SensingModality::DAS>& d) { demean(d); }, "Demean DAS double");
    m.def("demean_f_dts", [](SensingData<float, SensingModality::DTS>& d) { demean(d); }, "Demean DTS float");
    m.def("demean_d_dts", [](SensingData<double, SensingModality::DTS>& d) { demean(d); }, "Demean DTS double");
    m.def("demean_f_dss", [](SensingData<float, SensingModality::DSS>& d) { demean(d); }, "Demean DSS float");
    m.def("demean_d_dss", [](SensingData<double, SensingModality::DSS>& d) { demean(d); }, "Demean DSS double");
    m.attr("demean_f") = m.attr("demean_f_das");
    m.attr("demean_d") = m.attr("demean_d_das");

    m.def("taper_f_das", [](SensingData<float, SensingModality::DAS>& d, double alpha) { taper(d, alpha); },
          py::arg("data"), py::arg("alpha") = 0.0, "Taper DAS float");
    m.def("taper_d_das", [](SensingData<double, SensingModality::DAS>& d, double alpha) { taper(d, alpha); },
          py::arg("data"), py::arg("alpha") = 0.0, "Taper DAS double");
    m.def("taper_f_dts", [](SensingData<float, SensingModality::DTS>& d, double alpha) { taper(d, alpha); },
          py::arg("data"), py::arg("alpha") = 0.0, "Taper DTS float");
    m.def("taper_d_dts", [](SensingData<double, SensingModality::DTS>& d, double alpha) { taper(d, alpha); },
          py::arg("data"), py::arg("alpha") = 0.0, "Taper DTS double");
    m.attr("taper_f") = m.attr("taper_f_das");
    m.attr("taper_d") = m.attr("taper_d_das");

    m.def("decimate_f_das", [](const SensingData<float, SensingModality::DAS>& d, std::size_t factor) {
              auto out = decimate(d.data(), d.n_times(), d.n_channels(), factor);
              return SensingData<float, SensingModality::DAS>(out.size() / d.n_channels(), d.n_channels(), std::span<const float>(out));
          }, py::arg("data"), py::arg("factor"), "Decimate DAS float");
    m.def("decimate_d_das", [](const SensingData<double, SensingModality::DAS>& d, std::size_t factor) {
              auto out = decimate(d.data(), d.n_times(), d.n_channels(), factor);
              return SensingData<double, SensingModality::DAS>(out.size() / d.n_channels(), d.n_channels(), std::span<const double>(out));
          }, py::arg("data"), py::arg("factor"), "Decimate DAS double");
    m.def("decimate_f_dts", [](const SensingData<float, SensingModality::DTS>& d, std::size_t factor) {
              auto out = decimate(d.data(), d.n_times(), d.n_channels(), factor);
              return SensingData<float, SensingModality::DTS>(out.size() / d.n_channels(), d.n_channels(), std::span<const float>(out));
          }, py::arg("data"), py::arg("factor"), "Decimate DTS float");
    m.def("decimate_d_dts", [](const SensingData<double, SensingModality::DTS>& d, std::size_t factor) {
              auto out = decimate(d.data(), d.n_times(), d.n_channels(), factor);
              return SensingData<double, SensingModality::DTS>(out.size() / d.n_channels(), d.n_channels(), std::span<const double>(out));
          }, py::arg("data"), py::arg("factor"), "Decimate DTS double");
    m.attr("decimate_f") = m.attr("decimate_f_das");
    m.attr("decimate_d") = m.attr("decimate_d_das");

    // Filtros Butterworth — DAS e DTS
    auto bw_lowpass_d_das = [](SensingData<double, SensingModality::DAS>& d, double fs, double fc) {
        alakoro::filters::butterworth_lowpass<double, 2>(d.data(), d.n_times(), d.n_channels(), fs, fc);
    };
    auto bw_lowpass_d_dts = [](SensingData<double, SensingModality::DTS>& d, double fs, double fc) {
        alakoro::filters::butterworth_lowpass<double, 2>(d.data(), d.n_times(), d.n_channels(), fs, fc);
    };
    m.def("butterworth_lowpass_d", bw_lowpass_d_das,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth lowpass filter (double, DAS/DTS)");
    m.def("butterworth_lowpass_d_das", bw_lowpass_d_das,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth lowpass filter (double, DAS)");
    m.def("butterworth_lowpass_d_dts", bw_lowpass_d_dts,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth lowpass filter (double, DTS)");

    auto bw_highpass_d_das = [](SensingData<double, SensingModality::DAS>& d, double fs, double fc) {
        alakoro::filters::butterworth_highpass<double, 2>(d.data(), d.n_times(), d.n_channels(), fs, fc);
    };
    auto bw_highpass_d_dts = [](SensingData<double, SensingModality::DTS>& d, double fs, double fc) {
        alakoro::filters::butterworth_highpass<double, 2>(d.data(), d.n_times(), d.n_channels(), fs, fc);
    };
    m.def("butterworth_highpass_d", bw_highpass_d_das,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth highpass filter (double, DAS/DTS)");
    m.def("butterworth_highpass_d_das", bw_highpass_d_das,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth highpass filter (double, DAS)");
    m.def("butterworth_highpass_d_dts", bw_highpass_d_dts,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth highpass filter (double, DTS)");

    auto bw_bandpass_d_das = [](SensingData<double, SensingModality::DAS>& d, double fs, double f1, double f2) {
        alakoro::filters::butterworth_bandpass<double, 2>(d.data(), d.n_times(), d.n_channels(), fs, f1, f2);
    };
    auto bw_bandpass_d_dts = [](SensingData<double, SensingModality::DTS>& d, double fs, double f1, double f2) {
        alakoro::filters::butterworth_bandpass<double, 2>(d.data(), d.n_times(), d.n_channels(), fs, f1, f2);
    };
    m.def("butterworth_bandpass_d", bw_bandpass_d_das,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("low_hz"), py::arg("high_hz"),
          "Apply 2nd-order Butterworth bandpass filter (double, DAS/DTS)");
    m.def("butterworth_bandpass_d_das", bw_bandpass_d_das,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("low_hz"), py::arg("high_hz"),
          "Apply 2nd-order Butterworth bandpass filter (double, DAS)");
    m.def("butterworth_bandpass_d_dts", bw_bandpass_d_dts,
          py::arg("data"), py::arg("sample_rate_hz"), py::arg("low_hz"), py::arg("high_hz"),
          "Apply 2nd-order Butterworth bandpass filter (double, DTS)");

    // Manter aliases float antigos (DAS) para compatibilidade
    m.def("butterworth_lowpass_f",
          [](SensingData<float, SensingModality::DAS>& d, double fs, double fc) {
              alakoro::filters::butterworth_lowpass<float, 2>(d.data(), d.n_times(), d.n_channels(), fs, fc);
          }, py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth lowpass filter (float, DAS)");
    m.def("butterworth_highpass_f",
          [](SensingData<float, SensingModality::DAS>& d, double fs, double fc) {
              alakoro::filters::butterworth_highpass<float, 2>(d.data(), d.n_times(), d.n_channels(), fs, fc);
          }, py::arg("data"), py::arg("sample_rate_hz"), py::arg("cutoff_hz"),
          "Apply 2nd-order Butterworth highpass filter (float, DAS)");
    m.def("butterworth_bandpass_f",
          [](SensingData<float, SensingModality::DAS>& d, double fs, double f1, double f2) {
              alakoro::filters::butterworth_bandpass<float, 2>(d.data(), d.n_times(), d.n_channels(), fs, f1, f2);
          }, py::arg("data"), py::arg("sample_rate_hz"), py::arg("low_hz"), py::arg("high_hz"),
          "Apply 2nd-order Butterworth bandpass filter (float, DAS)");

    // FFT / PSD
    auto mag_spec_d_das = [](const SensingData<double, SensingModality::DAS>& d) {
        return vector_to_numpy(alakoro::fft::magnitude_spectrum<double>(d.data(), d.n_times(), d.n_channels()));
    };
    auto mag_spec_d_dts = [](const SensingData<double, SensingModality::DTS>& d) {
        return vector_to_numpy(alakoro::fft::magnitude_spectrum<double>(d.data(), d.n_times(), d.n_channels()));
    };
    m.def("magnitude_spectrum_d", mag_spec_d_das, py::arg("data"), "Compute magnitude spectrum per channel (double, DAS)");
    m.def("magnitude_spectrum_d_das", mag_spec_d_das, py::arg("data"), "Compute magnitude spectrum per channel (double, DAS)");
    m.def("magnitude_spectrum_d_dts", mag_spec_d_dts, py::arg("data"), "Compute magnitude spectrum per channel (double, DTS)");

    auto psd_d_das = [](const SensingData<double, SensingModality::DAS>& d, double fs) {
        return vector_to_numpy(alakoro::fft::psd<double>(d.data(), d.n_times(), d.n_channels(), fs));
    };
    auto psd_d_dts = [](const SensingData<double, SensingModality::DTS>& d, double fs) {
        return vector_to_numpy(alakoro::fft::psd<double>(d.data(), d.n_times(), d.n_channels(), fs));
    };
    m.def("psd_d", psd_d_das, py::arg("data"), py::arg("sample_rate_hz"), "Compute power spectral density per channel (double, DAS)");
    m.def("psd_d_das", psd_d_das, py::arg("data"), py::arg("sample_rate_hz"), "Compute power spectral density per channel (double, DAS)");
    m.def("psd_d_dts", psd_d_dts, py::arg("data"), py::arg("sample_rate_hz"), "Compute power spectral density per channel (double, DTS)");

    // Wavelet CWT
    auto cwt_d_das = [](const SensingData<double, SensingModality::DAS>& d,
                        const std::vector<double>& scales, double sample_rate_hz, const std::string& wavelet_name) -> py::list {
        auto type = (wavelet_name == "ricker") ? alakoro::wavelet::WaveletType::Ricker : alakoro::wavelet::WaveletType::Morlet;
        auto coefs = alakoro::wavelet::cwt_2d<double>(d.data(), d.n_times(), d.n_channels(), scales, sample_rate_hz, type);
        return vector_of_matrix_to_list(coefs);
    };
    auto cwt_d_dts = [](const SensingData<double, SensingModality::DTS>& d,
                        const std::vector<double>& scales, double sample_rate_hz, const std::string& wavelet_name) -> py::list {
        auto type = (wavelet_name == "ricker") ? alakoro::wavelet::WaveletType::Ricker : alakoro::wavelet::WaveletType::Morlet;
        auto coefs = alakoro::wavelet::cwt_2d<double>(d.data(), d.n_times(), d.n_channels(), scales, sample_rate_hz, type);
        return vector_of_matrix_to_list(coefs);
    };
    m.def("cwt_d", cwt_d_das,
          py::arg("data"), py::arg("scales"), py::arg("sample_rate_hz"), py::arg("wavelet") = "morlet",
          "Compute CWT per channel (double, DAS)");
    m.def("cwt_d_das", cwt_d_das,
          py::arg("data"), py::arg("scales"), py::arg("sample_rate_hz"), py::arg("wavelet") = "morlet",
          "Compute CWT per channel (double, DAS)");
    m.def("cwt_d_dts", cwt_d_dts,
          py::arg("data"), py::arg("scales"), py::arg("sample_rate_hz"), py::arg("wavelet") = "morlet",
          "Compute CWT per channel (double, DTS)");

    // Detecção de eventos
    auto sta_lta_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t n_sta, std::size_t n_lta) {
        return vector_to_numpy(alakoro::event_detection::sta_lta_2d<double>(d.data(), d.n_times(), d.n_channels(), n_sta, n_lta));
    };
    auto sta_lta_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t n_sta, std::size_t n_lta) {
        return vector_to_numpy(alakoro::event_detection::sta_lta_2d<double>(d.data(), d.n_times(), d.n_channels(), n_sta, n_lta));
    };
    m.def("sta_lta_d", sta_lta_d_das, py::arg("data"), py::arg("n_sta"), py::arg("n_lta"), "Compute STA/LTA ratio per channel (double, DAS)");
    m.def("sta_lta_d_das", sta_lta_d_das, py::arg("data"), py::arg("n_sta"), py::arg("n_lta"), "Compute STA/LTA ratio per channel (double, DAS)");
    m.def("sta_lta_d_dts", sta_lta_d_dts, py::arg("data"), py::arg("n_sta"), py::arg("n_lta"), "Compute STA/LTA ratio per channel (double, DTS)");

    auto hilbert_d_das = [](const SensingData<double, SensingModality::DAS>& d) {
        return vector_to_numpy(alakoro::event_detection::hilbert_envelope_2d<double>(d.data(), d.n_times(), d.n_channels()));
    };
    auto hilbert_d_dts = [](const SensingData<double, SensingModality::DTS>& d) {
        return vector_to_numpy(alakoro::event_detection::hilbert_envelope_2d<double>(d.data(), d.n_times(), d.n_channels()));
    };
    m.def("hilbert_envelope_d", hilbert_d_das, py::arg("data"), "Compute Hilbert envelope per channel (double, DAS)");
    m.def("hilbert_envelope_d_das", hilbert_d_das, py::arg("data"), "Compute Hilbert envelope per channel (double, DAS)");
    m.def("hilbert_envelope_d_dts", hilbert_d_dts, py::arg("data"), "Compute Hilbert envelope per channel (double, DTS)");

    auto teager_d_das = [](const SensingData<double, SensingModality::DAS>& d) {
        return vector_to_numpy(alakoro::event_detection::teager_kaiser_2d<double>(d.data(), d.n_times(), d.n_channels()));
    };
    auto teager_d_dts = [](const SensingData<double, SensingModality::DTS>& d) {
        return vector_to_numpy(alakoro::event_detection::teager_kaiser_2d<double>(d.data(), d.n_times(), d.n_channels()));
    };
    m.def("teager_kaiser_d", teager_d_das, py::arg("data"), "Compute Teager-Kaiser energy operator per channel (double, DAS)");
    m.def("teager_kaiser_d_das", teager_d_das, py::arg("data"), "Compute Teager-Kaiser energy operator per channel (double, DAS)");
    m.def("teager_kaiser_d_dts", teager_d_dts, py::arg("data"), "Compute Teager-Kaiser energy operator per channel (double, DTS)");

    // Denoising
    auto median1d_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t window_size) {
        return vector_to_numpy(alakoro::denoising::median_filter_1d_2d<double>(d.data(), d.n_times(), d.n_channels(), window_size));
    };
    auto median1d_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t window_size) {
        return vector_to_numpy(alakoro::denoising::median_filter_1d_2d<double>(d.data(), d.n_times(), d.n_channels(), window_size));
    };
    m.def("median_filter_1d_d", median1d_d_das, py::arg("data"), py::arg("window_size"), "Apply 1D median filter per channel (double, DAS)");
    m.def("median_filter_1d_d_das", median1d_d_das, py::arg("data"), py::arg("window_size"), "Apply 1D median filter per channel (double, DAS)");
    m.def("median_filter_1d_d_dts", median1d_d_dts, py::arg("data"), py::arg("window_size"), "Apply 1D median filter per channel (double, DTS)");

    auto median2d_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t window_t, std::size_t window_c) {
        return vector_to_numpy(alakoro::denoising::median_filter_2d<double>(d.data(), d.n_times(), d.n_channels(), window_t, window_c));
    };
    auto median2d_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t window_t, std::size_t window_c) {
        return vector_to_numpy(alakoro::denoising::median_filter_2d<double>(d.data(), d.n_times(), d.n_channels(), window_t, window_c));
    };
    m.def("median_filter_2d_d", median2d_d_das, py::arg("data"), py::arg("window_t"), py::arg("window_c"), "Apply 2D median filter (double, DAS)");
    m.def("median_filter_2d_d_das", median2d_d_das, py::arg("data"), py::arg("window_t"), py::arg("window_c"), "Apply 2D median filter (double, DAS)");
    m.def("median_filter_2d_d_dts", median2d_d_dts, py::arg("data"), py::arg("window_t"), py::arg("window_c"), "Apply 2D median filter (double, DTS)");

    auto svd_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t n_components) {
        return vector_to_numpy(alakoro::denoising::svd_denoise<double>(d.data(), d.n_times(), d.n_channels(), n_components));
    };
    auto svd_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t n_components) {
        return vector_to_numpy(alakoro::denoising::svd_denoise<double>(d.data(), d.n_times(), d.n_channels(), n_components));
    };
    m.def("svd_denoise_d", svd_d_das, py::arg("data"), py::arg("n_components"), "Denoise using SVD/PCA (double, DAS)");
    m.def("svd_denoise_d_das", svd_d_das, py::arg("data"), py::arg("n_components"), "Denoise using SVD/PCA (double, DAS)");
    m.def("svd_denoise_d_dts", svd_d_dts, py::arg("data"), py::arg("n_components"), "Denoise using SVD/PCA (double, DTS)");

    auto wdn_d_das = [](const SensingData<double, SensingModality::DAS>& d,
                        const std::vector<double>& scales, double sample_rate_hz, double threshold, const std::string& rule) {
        return vector_to_numpy(alakoro::denoising::wavelet_denoise_2d<double>(d.data(), d.n_times(), d.n_channels(), scales, sample_rate_hz, threshold, rule));
    };
    auto wdn_d_dts = [](const SensingData<double, SensingModality::DTS>& d,
                        const std::vector<double>& scales, double sample_rate_hz, double threshold, const std::string& rule) {
        return vector_to_numpy(alakoro::denoising::wavelet_denoise_2d<double>(d.data(), d.n_times(), d.n_channels(), scales, sample_rate_hz, threshold, rule));
    };
    m.def("wavelet_denoise_d", wdn_d_das,
          py::arg("data"), py::arg("scales"), py::arg("sample_rate_hz"), py::arg("threshold"), py::arg("rule") = "soft",
          "Wavelet thresholding denoising per channel (double, DAS)");
    m.def("wavelet_denoise_d_das", wdn_d_das,
          py::arg("data"), py::arg("scales"), py::arg("sample_rate_hz"), py::arg("threshold"), py::arg("rule") = "soft",
          "Wavelet thresholding denoising per channel (double, DAS)");
    m.def("wavelet_denoise_d_dts", wdn_d_dts,
          py::arg("data"), py::arg("scales"), py::arg("sample_rate_hz"), py::arg("threshold"), py::arg("rule") = "soft",
          "Wavelet thresholding denoising per channel (double, DTS)");

    // Análise tempo-frequência
    auto spec_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t window_size, std::size_t hop_size, std::size_t n_fft) -> py::list {
        return vector_of_matrix_to_list(alakoro::time_frequency::spectrogram_2d<double>(d.data(), d.n_times(), d.n_channels(), window_size, hop_size, n_fft));
    };
    auto spec_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t window_size, std::size_t hop_size, std::size_t n_fft) -> py::list {
        return vector_of_matrix_to_list(alakoro::time_frequency::spectrogram_2d<double>(d.data(), d.n_times(), d.n_channels(), window_size, hop_size, n_fft));
    };
    m.def("spectrogram_d", spec_d_das,
          py::arg("data"), py::arg("window_size"), py::arg("hop_size"), py::arg("n_fft"),
          "Compute spectrogram per channel (double, DAS)");
    m.def("spectrogram_d_das", spec_d_das,
          py::arg("data"), py::arg("window_size"), py::arg("hop_size"), py::arg("n_fft"),
          "Compute spectrogram per channel (double, DAS)");
    m.def("spectrogram_d_dts", spec_d_dts,
          py::arg("data"), py::arg("window_size"), py::arg("hop_size"), py::arg("n_fft"),
          "Compute spectrogram per channel (double, DTS)");

    auto xcorr_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t max_lag) {
        return vector_to_numpy(alakoro::time_frequency::cross_correlation_channels<double>(d.data(), d.n_times(), d.n_channels(), max_lag));
    };
    auto xcorr_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t max_lag) {
        return vector_to_numpy(alakoro::time_frequency::cross_correlation_channels<double>(d.data(), d.n_times(), d.n_channels(), max_lag));
    };
    m.def("cross_correlation_d", xcorr_d_das, py::arg("data"), py::arg("max_lag"), "Cross-correlation between adjacent channels (double, DAS)");
    m.def("cross_correlation_d_das", xcorr_d_das, py::arg("data"), py::arg("max_lag"), "Cross-correlation between adjacent channels (double, DAS)");
    m.def("cross_correlation_d_dts", xcorr_d_dts, py::arg("data"), py::arg("max_lag"), "Cross-correlation between adjacent channels (double, DTS)");

    auto coh_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t window_size, std::size_t hop_size, std::size_t n_fft) {
        return vector_to_numpy(alakoro::time_frequency::coherence_channels<double>(d.data(), d.n_times(), d.n_channels(), window_size, hop_size, n_fft));
    };
    auto coh_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t window_size, std::size_t hop_size, std::size_t n_fft) {
        return vector_to_numpy(alakoro::time_frequency::coherence_channels<double>(d.data(), d.n_times(), d.n_channels(), window_size, hop_size, n_fft));
    };
    m.def("coherence_d", coh_d_das, py::arg("data"), py::arg("window_size"), py::arg("hop_size"), py::arg("n_fft"),
          "Magnitude squared coherence between adjacent channels (double, DAS)");
    m.def("coherence_d_das", coh_d_das, py::arg("data"), py::arg("window_size"), py::arg("hop_size"), py::arg("n_fft"),
          "Magnitude squared coherence between adjacent channels (double, DAS)");
    m.def("coherence_d_dts", coh_d_dts, py::arg("data"), py::arg("window_size"), py::arg("hop_size"), py::arg("n_fft"),
          "Magnitude squared coherence between adjacent channels (double, DTS)");

    // Filtros adaptativos — CL-10: deconvolução de Tikhonov com fallback para AcquisitionMetadata
    const double nan_g = std::numeric_limits<double>::quiet_NaN();
    auto resolver_gauge_meta = [](double gauge_m, double dz_m, const AcquisitionMetadata& meta) {
        const double g = (std::isnan(gauge_m) && meta.gauge_length_m > 0.0) ? meta.gauge_length_m : gauge_m;
        const double dz = (std::isnan(dz_m) && meta.spatial_resolution_m > 0.0) ? meta.spatial_resolution_m : dz_m;
        if (std::isnan(g) || std::isnan(dz)) {
            throw std::invalid_argument(
                "gauge_length_compensation: informe gauge_length_m e channel_spacing_m "
                "ou preencha metadata.gauge_length_m / metadata.spatial_resolution_m");
        }
        return std::make_pair(g, dz);
    };
    auto glc_d_das = [resolver_gauge_meta](const SensingData<double, SensingModality::DAS>& d,
                                           double gauge_length_m, double channel_spacing_m,
                                           double regularization, const std::string& method, int diff_order) {
        auto [g, dz] = resolver_gauge_meta(gauge_length_m, channel_spacing_m, d.metadata());
        return vector_to_numpy(alakoro::adaptive::gauge_length_compensation<double>(
            d.data(), d.n_times(), d.n_channels(), g, dz, regularization,
            alakoro::adaptive::gauge_method_from_string(method), diff_order));
    };
    auto glc_d_dts = [resolver_gauge_meta](const SensingData<double, SensingModality::DTS>& d,
                                           double gauge_length_m, double channel_spacing_m,
                                           double regularization, const std::string& method, int diff_order) {
        auto [g, dz] = resolver_gauge_meta(gauge_length_m, channel_spacing_m, d.metadata());
        return vector_to_numpy(alakoro::adaptive::gauge_length_compensation<double>(
            d.data(), d.n_times(), d.n_channels(), g, dz, regularization,
            alakoro::adaptive::gauge_method_from_string(method), diff_order));
    };
    m.def("gauge_length_compensation_d", glc_d_das,
          py::arg("data"), py::arg("gauge_length_m") = nan_g, py::arg("channel_spacing_m") = nan_g,
          py::arg("regularization") = 0.3, py::arg("method") = "tikhonov", py::arg("diff_order") = 1,
          "Compensação de gauge length por deconvolução de Tikhonov (double, DAS; method='tikhonov'|'unsharp')");
    m.def("gauge_length_compensation_d_das", glc_d_das,
          py::arg("data"), py::arg("gauge_length_m") = nan_g, py::arg("channel_spacing_m") = nan_g,
          py::arg("regularization") = 0.3, py::arg("method") = "tikhonov", py::arg("diff_order") = 1,
          "Compensação de gauge length por deconvolução de Tikhonov (double, DAS; method='tikhonov'|'unsharp')");
    m.def("gauge_length_compensation_d_dts", glc_d_dts,
          py::arg("data"), py::arg("gauge_length_m") = nan_g, py::arg("channel_spacing_m") = nan_g,
          py::arg("regularization") = 0.3, py::arg("method") = "tikhonov", py::arg("diff_order") = 1,
          "Compensação de gauge length por deconvolução de Tikhonov (double, DTS; method='tikhonov'|'unsharp')");

    using CContigGaugeArrayD = py::array_t<double, py::array::c_style | py::array::forcecast>;
    m.def("gauge_length_deconvolve_tikhonov_d",
          [](CContigGaugeArrayD sinal_2d, double gauge_length_m, double channel_spacing_m,
             double regularization, int diff_order) {
              auto buf = sinal_2d.request();
              if (buf.ndim != 2 || buf.shape[0] == 0 || buf.shape[1] < 3) {
                  throw std::invalid_argument(
                      "gauge_length_deconvolve_tikhonov_d: sinal_2d deve ser 2D (tempo, canal >= 3) não vazio");
              }
              const auto n_t = static_cast<std::size_t>(buf.shape[0]);
              const auto n_z = static_cast<std::size_t>(buf.shape[1]);
              return vector_to_numpy_2d(
                  alakoro::adaptive::gauge_length_deconvolve_tikhonov<double>(
                      std::span<const double>(static_cast<const double*>(buf.ptr), n_t * n_z),
                      n_t, n_z, gauge_length_m, channel_spacing_m, regularization, diff_order),
                  n_t, n_z);
          },
          py::arg("sinal_2d"), py::arg("gauge_length_m"), py::arg("channel_spacing_m"),
          py::arg("regularization") = 0.3, py::arg("diff_order") = 1,
          "Deconvolução espacial de Tikhonov do filtro boxcar de gauge length "
          "(min ||Ax - y||² + λ||D_p x||²; limite de resolução ≈ gauge_length_m).");

    // ─── Fase 7 (F-01): Inversão térmica DTS — modelo direto 1D + Tikhonov + curva L ───
    using CContigArrayI64 = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
    // Lê um array 1D double contíguo, exigindo tamanho mínimo `minimo`.
    auto le_vetor_1d = [](const py::buffer& arr, const char* nome, std::size_t minimo) {
        auto buf = arr.request();
        if (buf.ndim != 1 || static_cast<std::size_t>(buf.shape[0]) < minimo) {
            throw std::invalid_argument(
                std::string(nome) + ": deve ser um array 1D com pelo menos " +
                std::to_string(minimo) + " elemento(s)");
        }
        return std::span<const double>(static_cast<const double*>(buf.ptr),
                                       static_cast<std::size_t>(buf.shape[0]));
    };
    // Lê índices int64 1D e converte para std::size_t validando não-negatividade.
    auto le_indices_i64 = [](CContigArrayI64 arr, const char* nome) {
        auto buf = arr.request();
        if (buf.ndim != 1 || buf.shape[0] < 1) {
            throw std::invalid_argument(std::string(nome) + ": deve ser um array 1D não vazio");
        }
        const auto* ptr = static_cast<const int64_t*>(buf.ptr);
        std::vector<std::size_t> idx(static_cast<std::size_t>(buf.shape[0]));
        for (py::ssize_t i = 0; i < buf.shape[0]; ++i) {
            if (ptr[i] < 0) {
                throw std::invalid_argument(std::string(nome) + ": índices devem ser >= 0");
            }
            idx[static_cast<std::size_t>(i)] = static_cast<std::size_t>(ptr[i]);
        }
        return idx;
    };
    // Lê G 2D (n_obs_total × n_fontes) e devolve (span, n_obs_total, n_fontes).
    auto le_g_2d = [](CContigGaugeArrayD G_2d, const char* nome) {
        auto buf = G_2d.request();
        if (buf.ndim != 2 || buf.shape[0] < 1 || buf.shape[1] < 1) {
            throw std::invalid_argument(
                std::string(nome) + ": G_2d deve ser 2D não vazio (n_obs_total, n_fontes)");
        }
        const auto n_obs_total = static_cast<std::size_t>(buf.shape[0]);
        const auto n_fontes = static_cast<std::size_t>(buf.shape[1]);
        return std::make_tuple(
            std::span<const double>(static_cast<const double*>(buf.ptr),
                                    n_obs_total * n_fontes),
            n_obs_total, n_fontes);
    };

    m.def("dts_forward_model_1d_d",
          [le_vetor_1d, le_indices_i64](double z0, std::size_t n_z, double dz, double alpha,
                                        double dt, std::size_t n_passos,
                                        CContigGaugeArrayD fonte_centros,
                                        CContigGaugeArrayD fonte_meias_larguras,
                                        CContigGaugeArrayD forcas,
                                        CContigArrayI64 indices_observacao) {
              auto centros = le_vetor_1d(fonte_centros, "fonte_centros", 1);
              auto larguras = le_vetor_1d(fonte_meias_larguras, "fonte_meias_larguras", 1);
              auto forcas_span = le_vetor_1d(forcas, "forcas", 1);
              if (larguras.size() != centros.size() || forcas_span.size() != centros.size()) {
                  throw std::invalid_argument(
                      "dts_forward_model_1d_d: fonte_centros, fonte_meias_larguras e forcas "
                      "devem ter o mesmo tamanho");
              }
              auto idx = le_indices_i64(indices_observacao, "indices_observacao");
              const std::size_t n_obs = idx.size();
              auto T = alakoro::dts_inversion::forward_model_1d<double>(
                  z0, n_z, dz, alpha, dt, n_passos, centros, larguras, forcas_span,
                  std::span<const std::size_t>(idx));
              return vector_to_numpy_2d(std::move(T), n_obs, n_z);
          },
          py::arg("z0"), py::arg("n_z"), py::arg("dz"), py::arg("alpha"), py::arg("dt"),
          py::arg("n_passos"), py::arg("fonte_centros"), py::arg("fonte_meias_larguras"),
          py::arg("forcas"), py::arg("indices_observacao"),
          "Modelo direto 1D transiente (Euler implícito, Neumann) com fontes boxcar; "
          "retorna T com shape (n_obs, n_z).");

    m.def("monta_operador_g_d",
          [le_vetor_1d, le_indices_i64](double z0, std::size_t n_z, double dz, double alpha,
                                        double dt, std::size_t n_passos,
                                        CContigGaugeArrayD fonte_centros,
                                        CContigGaugeArrayD fonte_meias_larguras,
                                        CContigArrayI64 indices_observacao) {
              auto centros = le_vetor_1d(fonte_centros, "fonte_centros", 1);
              auto larguras = le_vetor_1d(fonte_meias_larguras, "fonte_meias_larguras", 1);
              if (larguras.size() != centros.size()) {
                  throw std::invalid_argument(
                      "monta_operador_g_d: fonte_centros e fonte_meias_larguras devem ter o mesmo tamanho");
              }
              auto idx = le_indices_i64(indices_observacao, "indices_observacao");
              const std::size_t n_obs = idx.size();
              auto G = alakoro::dts_inversion::monta_operador_g<double>(
                  z0, n_z, dz, alpha, dt, n_passos, centros, larguras,
                  std::span<const std::size_t>(idx));
              return vector_to_numpy_2d(std::move(G), n_obs * n_z, centros.size());
          },
          py::arg("z0"), py::arg("n_z"), py::arg("dz"), py::arg("alpha"), py::arg("dt"),
          py::arg("n_passos"), py::arg("fonte_centros"), py::arg("fonte_meias_larguras"),
          py::arg("indices_observacao"),
          "Monta o operador direto G (respostas a fontes unitárias), shape "
          "(n_obs*n_z, n_fontes); tridiagonal fatorada uma única vez.");

    m.def("aplica_operador_g_d",
          [le_vetor_1d, le_g_2d](CContigGaugeArrayD G_2d, CContigGaugeArrayD forcas) {
              auto [G, n_obs_total, n_fontes] = le_g_2d(G_2d, "aplica_operador_g_d");
              auto m_vec = le_vetor_1d(forcas, "forcas", 1);
              return vector_to_numpy(alakoro::dts_inversion::aplica_operador_g<double>(
                  G, n_obs_total, n_fontes, m_vec));
          },
          py::arg("G_2d"), py::arg("forcas"),
          "Aplica G às forças (d = G·m); G_2d com shape (n_obs_total, n_fontes).");

    m.def("inversao_tikhonov_d",
          [le_vetor_1d, le_g_2d](CContigGaugeArrayD G_2d, CContigGaugeArrayD d,
                                 double lambda, int diff_order) {
              auto [G, n_obs_total, n_fontes] = le_g_2d(G_2d, "inversao_tikhonov_d");
              auto d_span = le_vetor_1d(d, "d", 1);
              if (d_span.size() != n_obs_total) {
                  throw std::invalid_argument(
                      "inversao_tikhonov_d: d deve ter tamanho n_obs_total (= n_obs * n_z)");
              }
              return vector_to_numpy(alakoro::dts_inversion::inversao_tikhonov_dispatch<double>(
                  G, n_obs_total, n_fontes, d_span, lambda, diff_order));
          },
          py::arg("G_2d"), py::arg("d"), py::arg("lambda"), py::arg("diff_order") = 1,
          "Inversão de Tikhonov por equações normais (Cholesky denso): resolve "
          "(GᵀG + λ²LᵀL) m = Gᵀd; diff_order 0, 1 ou 2.");

    m.def("curva_l_d",
          [le_vetor_1d, le_g_2d](CContigGaugeArrayD G_2d, CContigGaugeArrayD d,
                                 CContigGaugeArrayD lambdas, int diff_order) {
              auto [G, n_obs_total, n_fontes] = le_g_2d(G_2d, "curva_l_d");
              auto d_span = le_vetor_1d(d, "d", 1);
              auto lambdas_span = le_vetor_1d(lambdas, "lambdas", 3);
              if (d_span.size() != n_obs_total) {
                  throw std::invalid_argument(
                      "curva_l_d: d deve ter tamanho n_obs_total (= n_obs * n_z)");
              }
              auto cl = alakoro::dts_inversion::curva_l<double>(
                  G, n_obs_total, n_fontes, d_span, lambdas_span, diff_order);
              py::dict saida;
              saida["lambdas"] = vector_to_numpy(std::move(cl.lambdas));
              saida["rho"] = vector_to_numpy(std::move(cl.rho));
              saida["eta"] = vector_to_numpy(std::move(cl.eta));
              saida["curvaturas"] = vector_to_numpy(std::move(cl.curvaturas));
              saida["indice_otimo"] = cl.indice_otimo;
              return saida;
          },
          py::arg("G_2d"), py::arg("d"), py::arg("lambdas"), py::arg("diff_order") = 1,
          "Curva L: ρ=‖Gmλ−d‖₂, η=‖Lmλ‖₂ e curvatura log-log por λ (> 0, crescentes, >= 3); "
          "retorna dict com lambdas, rho, eta, curvaturas e indice_otimo (argmax).");

    m.def("inverte_perfil_termico_d",
          [le_vetor_1d, le_g_2d](CContigGaugeArrayD G_2d, CContigGaugeArrayD d,
                                 int diff_order,
                                 std::optional<std::pair<double, double>> faixa_lambda,
                                 std::size_t n_lambdas) {
              auto [G, n_obs_total, n_fontes] = le_g_2d(G_2d, "inverte_perfil_termico_d");
              auto d_span = le_vetor_1d(d, "d", 1);
              if (d_span.size() != n_obs_total) {
                  throw std::invalid_argument(
                      "inverte_perfil_termico_d: d deve ter tamanho n_obs_total (= n_obs * n_z)");
              }
              std::optional<std::pair<double, double>> faixa;
              if (faixa_lambda.has_value()) {
                  faixa = *faixa_lambda;
              }
              auto res = alakoro::dts_inversion::inverte_perfil_termico<double>(
                  G, n_obs_total, n_fontes, d_span, diff_order, faixa, n_lambdas);
              py::dict saida;
              saida["forcas"] = vector_to_numpy(std::move(res.forcas));
              saida["lambda_otimo"] = res.lambda_otimo;
              saida["indice_lambda_otimo"] = res.indice_lambda_otimo;
              saida["lambdas"] = vector_to_numpy(std::move(res.lambdas));
              saida["rho"] = vector_to_numpy(std::move(res.rho));
              saida["eta"] = vector_to_numpy(std::move(res.eta));
              return saida;
          },
          py::arg("G_2d"), py::arg("d"), py::arg("diff_order") = 1,
          py::arg("faixa_lambda") = py::none(), py::arg("n_lambdas") = 40,
          "Inversão térmica completa: grade log de λ (default [1e-4, 1e2], 40 pontos), "
          "λ ótimo pela curva L; retorna dict com forcas, lambda_otimo, indice_lambda_otimo, "
          "lambdas, rho e eta.");

    // ─── CL-14 (C-02): Filtro 2D f-k / dip-velocity ───
    auto resolver_fs_dz = [](double fs_hz, double dz_m, const AcquisitionMetadata& meta) {
        const double fs = (std::isnan(fs_hz) && meta.sampling_rate_hz > 0.0) ? meta.sampling_rate_hz : fs_hz;
        const double dz = (std::isnan(dz_m) && meta.spatial_resolution_m > 0.0) ? meta.spatial_resolution_m : dz_m;
        if (std::isnan(fs) || std::isnan(dz)) {
            throw std::invalid_argument(
                "fk_filter: informe sampling_rate_hz e channel_spacing_m "
                "ou preencha metadata.sampling_rate_hz / metadata.spatial_resolution_m");
        }
        return std::make_pair(fs, dz);
    };
    auto fk_d_das = [resolver_fs_dz](const SensingData<double, SensingModality::DAS>& d,
                                     double v_min, double v_max, double fs_hz, double dz_m,
                                     const std::string& direction, double velocity_taper_ms, bool edge_taper) {
        auto [fs, dz] = resolver_fs_dz(fs_hz, dz_m, d.metadata());
        return vector_to_numpy_2d(
            alakoro::filters::dip_velocity_filter_2d<double>(
                d.data(), d.n_times(), d.n_channels(), fs, dz, v_min, v_max,
                alakoro::filters::direction_from_string(direction), velocity_taper_ms, edge_taper),
            d.n_times(), d.n_channels());
    };
    auto fk_d_dts = [resolver_fs_dz](const SensingData<double, SensingModality::DTS>& d,
                                     double v_min, double v_max, double fs_hz, double dz_m,
                                     const std::string& direction, double velocity_taper_ms, bool edge_taper) {
        auto [fs, dz] = resolver_fs_dz(fs_hz, dz_m, d.metadata());
        return vector_to_numpy_2d(
            alakoro::filters::dip_velocity_filter_2d<double>(
                d.data(), d.n_times(), d.n_channels(), fs, dz, v_min, v_max,
                alakoro::filters::direction_from_string(direction), velocity_taper_ms, edge_taper),
            d.n_times(), d.n_channels());
    };
    const char* fk_doc =
        "Filtro 2D f-k / dip-velocity (Shragge et al., 2022): preserva |v| em [v_min, v_max] "
        "com rampa de cosseno, sem notches periódicos de número de onda.";
    for (const char* nome : {"fk_filter_d", "fk_filter_d_das", "dip_velocity_filter_d", "dip_velocity_filter_d_das"}) {
        m.def(nome, fk_d_das,
              py::arg("data"), py::arg("v_min"), py::arg("v_max") = std::numeric_limits<double>::infinity(),
              py::arg("sampling_rate_hz") = nan_g, py::arg("channel_spacing_m") = nan_g,
              py::arg("direction") = "both", py::arg("velocity_taper_ms") = 50.0, py::arg("edge_taper") = true,
              fk_doc);
    }
    for (const char* nome : {"fk_filter_d_dts", "dip_velocity_filter_d_dts"}) {
        m.def(nome, fk_d_dts,
              py::arg("data"), py::arg("v_min"), py::arg("v_max") = std::numeric_limits<double>::infinity(),
              py::arg("sampling_rate_hz") = nan_g, py::arg("channel_spacing_m") = nan_g,
              py::arg("direction") = "both", py::arg("velocity_taper_ms") = 50.0, py::arg("edge_taper") = true,
              fk_doc);
    }

    // ─── CL-14 (J-01): Redução edge (quicklook decimado + cubo de energia por bandas) ───
    auto reducao_d_das = [resolver_fs_dz](const SensingData<double, SensingModality::DAS>& d,
                                          const std::vector<std::pair<double, double>>& bands_hz,
                                          std::size_t decimation_factor, std::size_t window_size,
                                          std::size_t hop_size, std::size_t n_fft, double fs_hz) {
        const double fs = std::isnan(fs_hz) ? d.metadata().sampling_rate_hz : fs_hz;
        auto cubo = alakoro::reduction::band_energy_cube<double>(
            d.data(), d.n_times(), d.n_channels(), fs, bands_hz, window_size, hop_size, n_fft);
        auto quick = alakoro::reduction::decimate_zero_phase<double>(
            d.data(), d.n_times(), d.n_channels(), decimation_factor);
        const auto n_out = std::max<std::size_t>(1, d.n_times() / decimation_factor);
        py::dict saida;
        saida["energy_cube"] = vector_to_numpy(std::move(cubo.cube)).reshape(
            {static_cast<py::ssize_t>(cubo.n_bands), static_cast<py::ssize_t>(cubo.n_frames),
             static_cast<py::ssize_t>(cubo.n_channels)});
        saida["quicklook"] = vector_to_numpy_2d(std::move(quick), n_out, d.n_channels());
        saida["band_centers_hz"] = cubo.band_centers_hz;
        saida["n_frames"] = cubo.n_frames;
        saida["n_out"] = n_out;
        saida["n_fft"] = cubo.n_fft;
        return saida;
    };
    auto reducao_d_dts = [resolver_fs_dz](const SensingData<double, SensingModality::DTS>& d,
                                          const std::vector<std::pair<double, double>>& bands_hz,
                                          std::size_t decimation_factor, std::size_t window_size,
                                          std::size_t hop_size, std::size_t n_fft, double fs_hz) {
        const double fs = std::isnan(fs_hz) ? d.metadata().sampling_rate_hz : fs_hz;
        auto cubo = alakoro::reduction::band_energy_cube<double>(
            d.data(), d.n_times(), d.n_channels(), fs, bands_hz, window_size, hop_size, n_fft);
        auto quick = alakoro::reduction::decimate_zero_phase<double>(
            d.data(), d.n_times(), d.n_channels(), decimation_factor);
        const auto n_out = std::max<std::size_t>(1, d.n_times() / decimation_factor);
        py::dict saida;
        saida["energy_cube"] = vector_to_numpy(std::move(cubo.cube)).reshape(
            {static_cast<py::ssize_t>(cubo.n_bands), static_cast<py::ssize_t>(cubo.n_frames),
             static_cast<py::ssize_t>(cubo.n_channels)});
        saida["quicklook"] = vector_to_numpy_2d(std::move(quick), n_out, d.n_channels());
        saida["band_centers_hz"] = cubo.band_centers_hz;
        saida["n_frames"] = cubo.n_frames;
        saida["n_out"] = n_out;
        saida["n_fft"] = cubo.n_fft;
        return saida;
    };
    m.def("das_reduction_d_das", reducao_d_das,
          py::arg("data"), py::arg("bands_hz"), py::arg("decimation_factor") = 10,
          py::arg("window_size") = 1024, py::arg("hop_size") = 512, py::arg("n_fft") = 1024,
          py::arg("sampling_rate_hz") = nan_g,
          "Redução edge DAS: decimação FIR zero-phase + cubo de energia STFT por bandas (3D).");
    m.def("das_reduction_d_dts", reducao_d_dts,
          py::arg("data"), py::arg("bands_hz"), py::arg("decimation_factor") = 10,
          py::arg("window_size") = 1024, py::arg("hop_size") = 512, py::arg("n_fft") = 1024,
          py::arg("sampling_rate_hz") = nan_g,
          "Redução edge DTS: decimação FIR zero-phase + cubo de energia STFT por bandas (3D).");

    auto lms_d_das = [](const SensingData<double, SensingModality::DAS>& d, double mu, std::size_t filter_order) {
        return vector_to_numpy(alakoro::adaptive::lms_filter_2d<double>(d.data(), d.n_times(), d.n_channels(), mu, filter_order));
    };
    auto lms_d_dts = [](const SensingData<double, SensingModality::DTS>& d, double mu, std::size_t filter_order) {
        return vector_to_numpy(alakoro::adaptive::lms_filter_2d<double>(d.data(), d.n_times(), d.n_channels(), mu, filter_order));
    };
    m.def("lms_filter_d", lms_d_das, py::arg("data"), py::arg("mu"), py::arg("filter_order"), "LMS adaptive filter per channel (double, DAS)");
    m.def("lms_filter_d_das", lms_d_das, py::arg("data"), py::arg("mu"), py::arg("filter_order"), "LMS adaptive filter per channel (double, DAS)");
    m.def("lms_filter_d_dts", lms_d_dts, py::arg("data"), py::arg("mu"), py::arg("filter_order"), "LMS adaptive filter per channel (double, DTS)");

    auto rls_d_das = [](const SensingData<double, SensingModality::DAS>& d, double lambda_, double delta, std::size_t filter_order) {
        return vector_to_numpy(alakoro::adaptive::rls_filter_2d<double>(d.data(), d.n_times(), d.n_channels(), lambda_, delta, filter_order));
    };
    auto rls_d_dts = [](const SensingData<double, SensingModality::DTS>& d, double lambda_, double delta, std::size_t filter_order) {
        return vector_to_numpy(alakoro::adaptive::rls_filter_2d<double>(d.data(), d.n_times(), d.n_channels(), lambda_, delta, filter_order));
    };
    m.def("rls_filter_d", rls_d_das, py::arg("data"), py::arg("lambda_"), py::arg("delta"), py::arg("filter_order"), "RLS adaptive filter per channel (double, DAS)");
    m.def("rls_filter_d_das", rls_d_das, py::arg("data"), py::arg("lambda_"), py::arg("delta"), py::arg("filter_order"), "RLS adaptive filter per channel (double, DAS)");
    m.def("rls_filter_d_dts", rls_d_dts, py::arg("data"), py::arg("lambda_"), py::arg("delta"), py::arg("filter_order"), "RLS adaptive filter per channel (double, DTS)");

    // Decomposições
    auto emd_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t max_imfs) -> py::list {
        return vector_of_matrix_to_list(alakoro::decomposition::emd_2d<double>(d.data(), d.n_times(), d.n_channels(), max_imfs));
    };
    auto emd_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t max_imfs) -> py::list {
        return vector_of_matrix_to_list(alakoro::decomposition::emd_2d<double>(d.data(), d.n_times(), d.n_channels(), max_imfs));
    };
    m.def("emd_d", emd_d_das, py::arg("data"), py::arg("max_imfs") = 5, "EMD per channel (double, DAS)");
    m.def("emd_d_das", emd_d_das, py::arg("data"), py::arg("max_imfs") = 5, "EMD per channel (double, DAS)");
    m.def("emd_d_dts", emd_d_dts, py::arg("data"), py::arg("max_imfs") = 5, "EMD per channel (double, DTS)");

    auto eemd_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t n_ensembles, double noise_std, std::size_t max_imfs) -> py::list {
        return vector_of_matrix_to_list(alakoro::decomposition::eemd_2d<double>(d.data(), d.n_times(), d.n_channels(), n_ensembles, noise_std, max_imfs));
    };
    auto eemd_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t n_ensembles, double noise_std, std::size_t max_imfs) -> py::list {
        return vector_of_matrix_to_list(alakoro::decomposition::eemd_2d<double>(d.data(), d.n_times(), d.n_channels(), n_ensembles, noise_std, max_imfs));
    };
    m.def("eemd_d", eemd_d_das, py::arg("data"), py::arg("n_ensembles"), py::arg("noise_std"), py::arg("max_imfs") = 5, "EEMD per channel (double, DAS)");
    m.def("eemd_d_das", eemd_d_das, py::arg("data"), py::arg("n_ensembles"), py::arg("noise_std"), py::arg("max_imfs") = 5, "EEMD per channel (double, DAS)");
    m.def("eemd_d_dts", eemd_d_dts, py::arg("data"), py::arg("n_ensembles"), py::arg("noise_std"), py::arg("max_imfs") = 5, "EEMD per channel (double, DTS)");

    auto nmf_d_das = [](const SensingData<double, SensingModality::DAS>& d, std::size_t n_components, std::size_t max_iter) -> py::tuple {
        auto result_nmf = alakoro::decomposition::nmf<double>(d.data(), d.n_times(), d.n_channels(), n_components, max_iter);
        py::tuple result(2);
        result[0] = vector_to_numpy(result_nmf.first);
        result[1] = vector_to_numpy(result_nmf.second);
        return result;
    };
    auto nmf_d_dts = [](const SensingData<double, SensingModality::DTS>& d, std::size_t n_components, std::size_t max_iter) -> py::tuple {
        auto result_nmf = alakoro::decomposition::nmf<double>(d.data(), d.n_times(), d.n_channels(), n_components, max_iter);
        py::tuple result(2);
        result[0] = vector_to_numpy(result_nmf.first);
        result[1] = vector_to_numpy(result_nmf.second);
        return result;
    };
    m.def("nmf_d", nmf_d_das, py::arg("data"), py::arg("n_components"), py::arg("max_iter") = 100, "NMF factorization V = W * H (double, DAS)");
    m.def("nmf_d_das", nmf_d_das, py::arg("data"), py::arg("n_components"), py::arg("max_iter") = 100, "NMF factorization V = W * H (double, DAS)");
    m.def("nmf_d_dts", nmf_d_dts, py::arg("data"), py::arg("n_components"), py::arg("max_iter") = 100, "NMF factorization V = W * H (double, DTS)");

    // Processadores térmicos (DTS)
    auto thermal_grad_d = [](const SensingData<double, SensingModality::DTS>& d, double depth_step_m) {
        return vector_to_numpy_2d(
            alakoro::thermal::thermal_gradient<double>(d.data(), d.n_times(), d.n_channels(), depth_step_m),
            d.n_times(), d.n_channels());
    };
    m.def("thermal_gradient_d", thermal_grad_d, py::arg("data"), py::arg("depth_step_m"), "Compute thermal gradient dT/dz (double, DTS)");

    auto thermal_base_d = [](const SensingData<double, SensingModality::DTS>& d, double depth_step_m, double surface_temp, double gradient) {
        return vector_to_numpy_2d(
            alakoro::thermal::geothermal_baseline_correction<double>(d.data(), d.n_times(), d.n_channels(), depth_step_m, surface_temp, gradient),
            d.n_times(), d.n_channels());
    };
    m.def("geothermal_baseline_correction_d", thermal_base_d,
          py::arg("data"), py::arg("depth_step_m"), py::arg("surface_temp"), py::arg("gradient"),
          "Remove linear geothermal baseline (double, DTS)");

    auto thermal_anom_d = [](const SensingData<double, SensingModality::DTS>& d, double threshold_sigma) {
        return vector_to_numpy_2d(
            alakoro::thermal::thermal_anomaly_detection<double>(d.data(), d.n_times(), d.n_channels(), threshold_sigma),
            d.n_times(), d.n_channels());
    };
    m.def("thermal_anomaly_detection_d", thermal_anom_d,
          py::arg("data"), py::arg("threshold_sigma"),
          "Detect thermal anomalies per channel using temporal std (double, DTS)");

    auto spatial_median_d = [](const SensingData<double, SensingModality::DTS>& d, std::size_t window_size) {
        return vector_to_numpy_2d(
            alakoro::thermal::spatial_median_filter<double>(d.data(), d.n_times(), d.n_channels(), window_size),
            d.n_times(), d.n_channels());
    };
    m.def("spatial_median_filter_d", spatial_median_d,
          py::arg("data"), py::arg("window_size"),
          "Apply spatial median filter along depth (double, DTS)");

    // =============================================================================
    // Onda 2 — CL-03 desacoplamento tensão-temperatura / CL-07 máscara e atenuação
    // =============================================================================

    // Valida um par de arrays 2D com shapes idênticas; devolve (n_t, n_z).
    auto validate_pair_2d = [](py::array_t<double> a, py::array_t<double> b,
                               const char* name_a, const char* name_b) {
        auto buf_a = a.request();
        auto buf_b = b.request();
        if (buf_a.ndim != 2 || buf_b.ndim != 2) {
            throw std::invalid_argument(
                std::string(name_a) + " and " + name_b +
                " must be 2D arrays (time, channel)");
        }
        if (buf_a.shape[0] != buf_b.shape[0] || buf_a.shape[1] != buf_b.shape[1]) {
            throw std::invalid_argument(
                std::string(name_a) + " and " + name_b +
                " must have the same shape (time, channel)");
        }
        if (buf_a.shape[0] == 0 || buf_a.shape[1] == 0) {
            throw std::invalid_argument(
                std::string(name_a) + " and " + name_b + " must not be empty");
        }
        return std::make_pair(static_cast<std::size_t>(buf_a.shape[0]),
                              static_cast<std::size_t>(buf_a.shape[1]));
    };

    m.def("decouple_strain_temperature_d",
          [validate_pair_2d](py::array_t<double> strain, py::array_t<double> temp,
                             std::size_t win_t, std::size_t win_z, bool constrain_cs) {
              auto [n_t, n_z] = validate_pair_2d(strain, temp, "strain", "temp");
              auto strain_buf = strain.request();
              auto temp_buf = temp.request();
              std::span<const double> strain_span(
                  static_cast<const double*>(strain_buf.ptr), n_t * n_z);
              std::span<const double> temp_span(
                  static_cast<const double*>(temp_buf.ptr), n_t * n_z);

              alakoro::decoupling::DecouplingResult<double> result =
                  constrain_cs
                      ? alakoro::decoupling::decouple_windowed_2d<double, true>(
                            strain_span, temp_span, n_t, n_z, win_t, win_z)
                      : alakoro::decoupling::decouple_windowed_2d<double, false>(
                            strain_span, temp_span, n_t, n_z, win_t, win_z);

              py::dict out;
              out["decoupled"] = vector_to_numpy_2d(
                  std::move(result.decoupled), n_t, n_z);
              out["coefficient_map"] = vector_to_numpy(
                  std::move(result.coefficient_map));
              out["global_coefficient"] = result.global_coefficient;
              out["constrained"] = result.constrained;
              return out;
          },
          py::arg("strain"), py::arg("temp"), py::arg("win_t"), py::arg("win_z"),
          py::arg("constrain_cs") = true,
          "Windowed 2D strain-temperature decoupling (CL-03). strain/temp are "
          "2D (time, channel) float64 arrays with identical shapes. Returns a "
          "dict with keys: 'decoupled' (2D corrected field), 'coefficient_map' "
          "(1D per-position coupling coefficient C), 'global_coefficient' "
          "(Theil-Sen over the whole field) and 'constrained' (True when the "
          "physical constraint C <= 0 was enforced). Windows must be >= 8.");

    m.def("mask_trailing_meters_d",
          [](py::array_t<double> data, double step_m, double mask_m) {
              auto buf = data.request();
              if (buf.ndim != 2) {
                  throw std::invalid_argument(
                      "mask_trailing_meters_d: data must be a 2D array (time, channel)");
              }
              const std::size_t n_t = static_cast<std::size_t>(buf.shape[0]);
              const std::size_t n_z = static_cast<std::size_t>(buf.shape[1]);
              std::vector<double> work(n_t * n_z);
              const double* src = static_cast<const double*>(buf.ptr);
              std::copy(src, src + work.size(), work.begin());
              alakoro::thermal::mask_trailing_meters<double>(
                  std::span<double>(work), n_t, n_z, step_m, mask_m);
              return vector_to_numpy_2d(std::move(work), n_t, n_z);
          },
          py::arg("data"), py::arg("step_m"), py::arg("mask_m"),
          "Mask the trailing mask_m meters of every trace with NaN (CL-07, "
          "dead fiber zone). data is a 2D (time, channel) float64 array.");

    m.def("attenuation_correct_single_ended_d",
          [](py::array_t<double> data, double step_m,
             double ref_start_m, double ref_end_m) {
              auto buf = data.request();
              if (buf.ndim != 2) {
                  throw std::invalid_argument(
                      "attenuation_correct_single_ended_d: data must be a 2D array (time, channel)");
              }
              alakoro::validation::require_positive_finite(
                  step_m, "attenuation_correct_single_ended_d: step_m");
              alakoro::validation::require_nonnegative_finite(
                  ref_start_m, "attenuation_correct_single_ended_d: ref_start_m");
              alakoro::validation::require_nonnegative_finite(
                  ref_end_m, "attenuation_correct_single_ended_d: ref_end_m");
              const std::size_t n_t = static_cast<std::size_t>(buf.shape[0]);
              const std::size_t n_z = static_cast<std::size_t>(buf.shape[1]);
              const double start_canais = ref_start_m / step_m;
              const double end_canais = ref_end_m / step_m;
              if (!std::isfinite(start_canais) || !std::isfinite(end_canais) ||
                  start_canais > static_cast<double>(n_z) ||
                  end_canais > static_cast<double>(n_z)) {
                  throw std::invalid_argument(
                      "attenuation_correct_single_ended_d: reference zone out of range");
              }
              const std::size_t ref_start = static_cast<std::size_t>(
                  std::llround(start_canais));
              const std::size_t ref_end = static_cast<std::size_t>(
                  std::llround(end_canais));
              if (ref_start >= ref_end || ref_end > n_z) {
                  throw std::invalid_argument(
                      "attenuation_correct_single_ended_d: reference zone "
                      "[ref_start_m, ref_end_m) is out of range for the field");
              }
              std::span<const double> data_span(
                  static_cast<const double*>(buf.ptr), n_t * n_z);
              auto result = alakoro::thermal::attenuation_correct_single_ended<double>(
                  data_span, n_t, n_z, step_m, {ref_start, ref_end});
              const double slope = result.slope_per_m;
              const double intercept = result.intercept;
              py::dict out;
              out["corrected"] = vector_to_numpy_2d(std::move(result.corrected), n_t, n_z);
              out["slope_per_m"] = slope;
              out["intercept"] = intercept;
              return out;
          },
          py::arg("data"), py::arg("step_m"), py::arg("ref_start_m"), py::arg("ref_end_m"),
          "Single-ended differential attenuation correction (CL-07): fits a "
          "linear-in-distance drift of the thermal background on the temporal "
          "mean over the reference zone [ref_start_m, ref_end_m) and subtracts "
          "the extrapolated line from the whole field. Returns a dict with "
          "keys: 'corrected' (2D), 'slope_per_m', 'intercept'.");

    m.def("correct_attenuation_double_ended_d",
          [](py::array_t<double> data, double step_m, std::size_t switch_index) {
              auto buf = data.request();
              if (buf.ndim != 2) {
                  throw std::invalid_argument(
                      "correct_attenuation_double_ended_d: data must be a 2D array (time, channel)");
              }
              const std::size_t n_t = static_cast<std::size_t>(buf.shape[0]);
              const std::size_t n_z = static_cast<std::size_t>(buf.shape[1]);
              alakoro::thermal::DoubleEndedConfig config;
              config.switch_index = switch_index;
              config.step_m = step_m;
              config.reference_channel_set = true;
              std::span<const double> data_span(
                  static_cast<const double*>(buf.ptr), n_t * n_z);
              // Extension point documentado (CL-07): levanta std::invalid_argument
              // após validar a configuração.
              return alakoro::thermal::correct_attenuation_double_ended<double>(
                  data_span, n_t, n_z, config);
          },
          py::arg("data"), py::arg("step_m"), py::arg("switch_index"),
          "Documented extension point (CL-07): full double-ended attenuation "
          "correction requires real two-ended data and raises ValueError by design.");

    // Serializacao: metodos por modalidade estao nas classes SensingData.
    // Estes helpers globais permanecem para compatibilidade, orientando o usuario.
    m.def("serialize_avro", []() {
        throw std::runtime_error(
            "Avro serialization is provided by the Python layer (fastavro). "
            "Use AlakoroPatch.to_avro_bytes() or alakoro.io.avro_format.serialize_avro().");
    }, "Avro serialization entry point (Python implementation)");
    m.def("serialize_protobuf", []() {
        throw std::runtime_error(
            "Use DASData/DTSData/DSSData.to_protobuf_bytes() and from_protobuf_bytes(). "
            "Build with -DALAKORO_WITH_PROTOBUF=ON.");
    }, "Protobuf serialization entry point (per-modality methods)");

    // =============================================================================
    // InferenceEngine — motor de inferência com regras canônicas C++20
    // =============================================================================
    using namespace alakoro::inference;

    py::class_<InferenceResult>(m, "InferenceResult")
        .def_readonly("event_type", &InferenceResult::event_type)
        .def_readonly("event_label_pt", &InferenceResult::event_label_pt)
        .def_readonly("event_label_en", &InferenceResult::event_label_en)
        .def_readonly("confidence", &InferenceResult::confidence)
        .def_readonly("depth_md", &InferenceResult::depth_md)
        .def_readonly("severity", &InferenceResult::severity)
        .def_readonly("recommendation", &InferenceResult::recommendation)
        .def_readonly("apparent_velocity_ms", &InferenceResult::apparent_velocity_ms,
                      "Signed apparent velocity in m/s (+=descending); NaN=undetermined")
        .def_readonly("flow_direction", &InferenceResult::flow_direction,
                      "'up' | 'down' | 'undetermined'")
        .def_readonly("discrimination", &InferenceResult::discrimination,
                      "'hydraulic' | 'thermal' | 'inconclusive'; 'none' when not applicable")
        .def_readonly("morphology", &InferenceResult::morphology,
                      "CL-09: padrão morfológico ('none' quando não aplicável)")
        .def_readonly("morphology_time_s", &InferenceResult::morphology_time_s,
                      "CL-09: instante de referência do padrão (s); NaN = não aplicável")
        .def_readonly("convergence_width_m", &InferenceResult::convergence_width_m,
                      "CL-09: largura de convergência/banda (m); NaN = não aplicável")
        .def_readonly("affected_height_m", &InferenceResult::affected_height_m,
                      "CL-09: altura vertical afetada (m); NaN = não aplicável")
        .def_readonly("fip_pressure_mpa", &InferenceResult::fip_pressure_mpa,
                      "CL-12/Fase 9: pressão de iniciação de fratura (FIP) [MPa]; NaN = não aplicável")
        .def_readonly("fip_flow_m3_min", &InferenceResult::fip_flow_m3_min,
                      "CL-12/Fase 9: vazão no joelho da FIP [m³/min]; NaN = não aplicável")
        .def_readonly("delta_t_over_xf", &InferenceResult::delta_t_over_xf,
                      "CL-12/Fase 9: razão ΔT/X_f do cluster térmico [°C/m]; NaN = não aplicável")
        .def_readonly("cluster_width_m", &InferenceResult::cluster_width_m,
                      "CL-12/Fase 9: largura X_f do cluster térmico [m]; NaN = não aplicável")
        .def_readonly("frac_half_length_m", &InferenceResult::frac_half_length_m,
                      "Fase 8: half-length por asa da fratura KGD modelada L(t_f) [m]; "
                      "NaN = não aplicável")
        .def_readonly("frac_net_pressure_pa", &InferenceResult::frac_net_pressure_pa,
                      "Fase 8: pressão líquida de entrada modelada p̄(t_f) [Pa]; "
                      "NaN = não aplicável")
        .def_readonly("frac_max_width_m", &InferenceResult::frac_max_width_m,
                      "Fase 8: abertura máxima modelada w_max(t_f) [m]; NaN = não aplicável")
        .def_readonly("frac_regime", &InferenceResult::frac_regime,
                      "Fase 8: regime de propagação modelado "
                      "('tenacidade' | 'viscosidade'); 'none' = não aplicável")
        .def("__repr__", [](const InferenceResult& r) {
            std::ostringstream oss;
            oss << "InferenceResult(" << r.event_type
                << ", confidence=" << r.confidence
                << ", depth_md=" << r.depth_md
                << ", severity=" << r.severity << ")";
            return oss.str();
        });

    py::class_<InferenceMetadata>(m, "InferenceMetadata")
        .def(py::init<>())
        .def_readwrite("sampling_rate_hz", &InferenceMetadata::sampling_rate_hz)
        .def_readwrite("depth_step_m", &InferenceMetadata::depth_step_m)
        .def_readwrite("surface_temp_c", &InferenceMetadata::surface_temp_c)
        .def_readwrite("geo_gradient_cpm", &InferenceMetadata::geo_gradient_cpm)
        .def_readwrite("low_freq_band_hz", &InferenceMetadata::low_freq_band_hz,
                       "LF-DAS band lower edge (Hz); below ~0.05 Hz is quasi-static strain")
        .def_readwrite("high_freq_band_hz", &InferenceMetadata::high_freq_band_hz,
                       "LF-DAS band upper edge (Hz); above ~1 Hz is acoustic content")
        .def_readwrite("discrim_low_freq_hz", &InferenceMetadata::discrim_low_freq_hz,
                       "Hydraulic energy band lower edge (Hz) for flow discrimination")
        .def_readwrite("discrim_high_freq_hz", &InferenceMetadata::discrim_high_freq_hz,
                       "Hydraulic energy band upper edge (Hz)")
        .def_readwrite("apply_band_filter", &InferenceMetadata::apply_band_filter,
                       "Apply Butterworth bandpass (low..high freq band) to DAS before rules")
        .def_readwrite("gauge_length_m", &InferenceMetadata::gauge_length_m,
                       "CL-09: comprimento gauge do interrogador (m), padrão 5.0")
        .def_readwrite("shutin_time_s", &InferenceMetadata::shutin_time_s,
                       "CL-09: instante de shut-in (s); NaN = não informado")
        .def_readwrite("pressao_mpa", &InferenceMetadata::pressao_mpa,
                       "CL-12/Fase 9: pressão downhole [MPa] para a FIPRule (F-03); "
                       "vazio = regra silenciosa")
        .def_readwrite("vazao_m3_min", &InferenceMetadata::vazao_m3_min,
                       "CL-12/Fase 9: vazão de injeção [m³/min] pareada com pressao_mpa")
        .def_readwrite("tem_geomec", &InferenceMetadata::tem_geomec,
                       "Fase 8: true quando os parâmetros geomecânicos foram "
                       "fornecidos (kwarg geomec); false = GeomecModelRule silenciosa");

    // =============================================================================
    // CL-09 — Morfologia de fraturamento em strain geomecânico (LF-DAS / DSS)
    // =============================================================================
    namespace frac = alakoro::fracture;
    using CContigArrayD = py::array_t<double, py::array::c_style | py::array::forcecast>;

    // Extrai view 2D opcional validando ndim=2 e igualdade de shape com (n_t, n_z).
    auto optional_field_2d = [](const std::optional<CContigArrayD>& arr,
                                std::size_t n_t, std::size_t n_z,
                                const char* name) -> std::span<const double> {
        if (!arr.has_value()) return {};
        auto buf = arr->request();
        if (buf.size == 0) return {};
        if (buf.ndim != 2) {
            throw std::invalid_argument(
                std::string(name) + " deve ser um array 2D (time, channel)");
        }
        if (static_cast<std::size_t>(buf.shape[0]) != n_t ||
            static_cast<std::size_t>(buf.shape[1]) != n_z) {
            throw std::invalid_argument(
                std::string(name) + " deve ter o mesmo shape (time, channel) de dts");
        }
        return std::span<const double>(static_cast<const double*>(buf.ptr), n_t * n_z);
    };

    // Copia array 1D opcional para um vetor do metadata (kwargs FIP CL-12).
    auto optional_field_1d = [](const std::optional<CContigArrayD>& arr,
                                std::vector<double>& dst,
                                const char* name) {
        if (!arr.has_value()) return;
        auto buf = arr->request();
        if (buf.ndim != 1) {
            throw std::invalid_argument(
                std::string(name) + " deve ser um array 1D");
        }
        const auto n = static_cast<std::size_t>(buf.shape[0]);
        const double* p = static_cast<const double*>(buf.ptr);
        dst.assign(p, p + n);
    };

    namespace fpr = alakoro::frac_pressure;

    m.def("detect_fip_d",
          [](CContigArrayD pressao_mpa, CContigArrayD vazao_m3_min,
             std::size_t min_pontos_segmento) {
              auto p_buf = pressao_mpa.request();
              auto q_buf = vazao_m3_min.request();
              if (p_buf.ndim != 1 || q_buf.ndim != 1) {
                  throw std::invalid_argument(
                      "detect_fip_d: pressao_mpa e vazao_m3_min devem ser arrays 1D");
              }
              if (p_buf.shape[0] != q_buf.shape[0]) {
                  throw std::invalid_argument(
                      "detect_fip_d: pressao_mpa e vazao_m3_min devem ter o mesmo tamanho");
              }
              const auto n = static_cast<std::size_t>(p_buf.shape[0]);
              auto fip = fpr::detect_fip<double>(
                  std::span<const double>(static_cast<const double*>(p_buf.ptr), n),
                  std::span<const double>(static_cast<const double*>(q_buf.ptr), n),
                  min_pontos_segmento);
              py::dict out;
              out["fip_mpa"] = fip.fip_mpa;
              out["vazao_joelho_m3_min"] = fip.vazao_joelho_m3_min;
              out["sse_total"] = fip.sse_total;
              out["r2_ajuste"] = fip.r2_ajuste;
              out["confianca"] = fip.confianca;
              return out;
          },
          py::arg("pressao_mpa"), py::arg("vazao_m3_min"),
          py::arg("min_pontos_segmento") = 5,
          "Detecta a pressão de iniciação de fratura (FIP, auditoria F-03) como o "
          "joelho de uma quebra de inclinação da curva pressão × vazão, via ajuste "
          "de mínimos quadrados com 2 segmentos (somas prefixo, O(n)). Retorna dict "
          "com fip_mpa, vazao_joelho_m3_min, sse_total, r2_ajuste e confianca "
          "(redução de SSE relativa à linha única, 0..1).");

    py::class_<frac::FractureMorphologyConfig>(m, "FractureMorphologyConfig",
                                               "Limiares configuráveis dos detectores morfológicos (CL-09)")
        .def(py::init<>())
        .def_readwrite("gauge_length_m", &frac::FractureMorphologyConfig::gauge_length_m)
        .def_readwrite("shutin_time_s", &frac::FractureMorphologyConfig::shutin_time_s)
        .def_readwrite("min_snr", &frac::FractureMorphologyConfig::min_snr)
        .def_readwrite("min_confidence", &frac::FractureMorphologyConfig::min_confidence)
        .def_readwrite("smoothing", &frac::FractureMorphologyConfig::smoothing)
        .def_readwrite("min_track_points", &frac::FractureMorphologyConfig::min_track_points)
        .def_readwrite("band_min_gauge_ratio", &frac::FractureMorphologyConfig::band_min_gauge_ratio)
        .def_readwrite("band_max_gauge_ratio", &frac::FractureMorphologyConfig::band_max_gauge_ratio)
        .def_readwrite("band_min_persistence", &frac::FractureMorphologyConfig::band_min_persistence)
        .def_readwrite("band_min_abs_width_m", &frac::FractureMorphologyConfig::band_min_abs_width_m)
        .def_readwrite("band_max_abs_width_m", &frac::FractureMorphologyConfig::band_max_abs_width_m)
        .def_readwrite("heart_min_slope_ms", &frac::FractureMorphologyConfig::heart_min_slope_ms)
        .def_readwrite("heart_max_slope_ms", &frac::FractureMorphologyConfig::heart_max_slope_ms)
        .def_readwrite("heart_min_corr", &frac::FractureMorphologyConfig::heart_min_corr)
        .def_readwrite("heart_vertex_tol_s", &frac::FractureMorphologyConfig::heart_vertex_tol_s)
        .def_readwrite("heart_min_initial_sep_m", &frac::FractureMorphologyConfig::heart_min_initial_sep_m)
        .def_readwrite("heart_max_initial_sep_m", &frac::FractureMorphologyConfig::heart_max_initial_sep_m)
        .def_readwrite("wings_min_slope_ms", &frac::FractureMorphologyConfig::wings_min_slope_ms)
        .def_readwrite("wings_min_corr", &frac::FractureMorphologyConfig::wings_min_corr)
        .def_readwrite("wings_min_sep_m", &frac::FractureMorphologyConfig::wings_min_sep_m)
        .def_readwrite("wings_require_compressive", &frac::FractureMorphologyConfig::wings_require_compressive)
        .def_readwrite("antenna_min_slope_ms", &frac::FractureMorphologyConfig::antenna_min_slope_ms)
        .def_readwrite("antenna_min_corr", &frac::FractureMorphologyConfig::antenna_min_corr)
        .def_readwrite("antenna_max_rmse_m", &frac::FractureMorphologyConfig::antenna_max_rmse_m)
        .def_readwrite("break_min_snr", &frac::FractureMorphologyConfig::break_min_snr)
        .def_readwrite("break_max_width_gauge_ratio", &frac::FractureMorphologyConfig::break_max_width_gauge_ratio)
        .def_readwrite("reversal_min_snr", &frac::FractureMorphologyConfig::reversal_min_snr)
        .def_readwrite("reversal_min_channel_fraction", &frac::FractureMorphologyConfig::reversal_min_channel_fraction);

    m.def("compute_strain_rate_d",
          [](CContigArrayD strain, double dt_s, py::ssize_t smoothing) {
              auto buf = strain.request();
              if (buf.ndim != 2) {
                  throw std::invalid_argument(
                      "compute_strain_rate_d: strain deve ser um array 2D (time, channel)");
              }
              if (buf.shape[0] <= 0 || buf.shape[1] <= 0) {
                  throw std::invalid_argument(
                      "compute_strain_rate_d: strain não pode ter dimensão vazia");
              }
              if (!(dt_s > 0.0) || !std::isfinite(dt_s)) {
                  throw std::invalid_argument(
                      "compute_strain_rate_d: dt_s deve ser finito e > 0");
              }
              if (smoothing < 0) {
                  throw std::invalid_argument(
                      "compute_strain_rate_d: smoothing deve ser inteiro >= 0");
              }
              const auto n_t = static_cast<std::size_t>(buf.shape[0]);
              const auto n_z = static_cast<std::size_t>(buf.shape[1]);
              auto rate = frac::compute_strain_rate<double>(
                  std::span<const double>(static_cast<const double*>(buf.ptr), n_t * n_z),
                  n_t, n_z, dt_s, static_cast<std::size_t>(smoothing));
              return vector_to_numpy_2d(std::move(rate), n_t, n_z);
          },
          py::arg("strain"), py::arg("dt_s"), py::arg("smoothing") = 0,
          "Calcula dε/dt (unidade_de_strain/s) em array 2D (tempo, canal) float64. "
          "Diferenças centrais no interior e unilaterais nas bordas; NaN/Inf e "
          "canais mortos/constantes produzem taxa 0.0 sem propagar lixo. "
          "smoothing >= 0 é o raio da média móvel temporal (0 = sem suavização).");

    m.def("detect_fracture_patterns_d",
          [](CContigArrayD strain, const InferenceMetadata& meta,
             std::optional<frac::FractureMorphologyConfig> config_opt) {
              auto buf = strain.request();
              if (buf.ndim != 2) {
                  throw std::invalid_argument(
                      "detect_fracture_patterns_d: strain deve ser um array 2D (time, channel)");
              }
              if (buf.shape[0] <= 0 || buf.shape[1] <= 0) {
                  throw std::invalid_argument(
                      "detect_fracture_patterns_d: strain não pode ter dimensão vazia");
              }
              if (!(meta.sampling_rate_hz > 0.0) || !std::isfinite(meta.sampling_rate_hz)) {
                  throw std::invalid_argument(
                      "detect_fracture_patterns_d: sampling_rate_hz deve ser finito e > 0");
              }
              if (!(meta.depth_step_m > 0.0) || !std::isfinite(meta.depth_step_m)) {
                  throw std::invalid_argument(
                      "detect_fracture_patterns_d: depth_step_m deve ser finito e > 0");
              }
              if (!(meta.gauge_length_m > 0.0) || !std::isfinite(meta.gauge_length_m)) {
                  throw std::invalid_argument(
                      "detect_fracture_patterns_d: gauge_length_m deve ser finito e > 0");
              }
              if (std::isinf(meta.shutin_time_s) || meta.shutin_time_s < 0.0) {
                  throw std::invalid_argument(
                      "detect_fracture_patterns_d: shutin_time_s deve ser >= 0 ou NaN");
              }

              frac::FractureMorphologyConfig cfg =
                  config_opt.has_value() ? *config_opt : frac::FractureMorphologyConfig{};
              cfg.gauge_length_m = meta.gauge_length_m;
              cfg.shutin_time_s = meta.shutin_time_s;

              const auto n_t = static_cast<std::size_t>(buf.shape[0]);
              const auto n_z = static_cast<std::size_t>(buf.shape[1]);
              const double dt_s = 1.0 / meta.sampling_rate_hz;
              auto analysis = frac::detect_fracture_patterns<double>(
                  std::span<const double>(static_cast<const double*>(buf.ptr), n_t * n_z),
                  n_t, n_z, dt_s, meta.depth_step_m, cfg);

              py::list out;
              for (const auto& det : analysis.detections) {
                  py::dict d;
                  d["pattern"] = std::string(frac::fracture_pattern_name(det.pattern));
                  d["confidence"] = det.confidence;
                  d["depth_md"] = det.depth_md;
                  d["time_s"] = det.time_s;
                  d["width_m"] = det.width_m;
                  d["height_m"] = det.height_m;
                  d["top_md"] = det.top_md;
                  d["bottom_md"] = det.bottom_md;
                  d["snr"] = det.snr;
                  d["label_pt"] = std::string(frac::fracture_pattern_label_pt(det.pattern));
                  out.append(std::move(d));
              }
              return out;
          },
          py::arg("strain"), py::arg("metadata"), py::arg("config") = py::none(),
          "Detecta padrões morfológicos de fraturamento (CL-09) em strain geomecânico "
          "2D (tempo, canal). Usa sampling_rate_hz (dt real), depth_step_m, "
          "gauge_length_m e shutin_time_s de metadata. Retorna lista de dicts com "
          "pattern, confidence, depth_md, time_s, width_m, height_m, top_md, bottom_md.");

    // =============================================================================
    // Fase 8 — Geomecânica acoplada: propagador KGD lumped (fratura hidráulica)
    // =============================================================================
    namespace gmc = alakoro::geomecanica;

    // Extrai um double obrigatório do dict de parâmetros (erros PT).
    // `ctx` identifica o ponto de entrada nas mensagens ("propaga_kgd_d" |
    // "geomec") — o mesmo validador serve ao binding livre e ao kwarg `geomec`
    // da engine de inferência.
    auto dict_req_double = [](const py::dict& d, const char* chave,
                              const char* ctx) -> double {
        if (!d.contains(chave)) {
            throw std::invalid_argument(
                std::string(ctx) + ": chave obrigatoria '" + chave + "' ausente");
        }
        const py::handle v = d[chave];
        if (!py::isinstance<py::float_>(v) && !py::isinstance<py::int_>(v)) {
            throw std::invalid_argument(
                std::string(ctx) + ": '" + chave + "' deve ser um numero real");
        }
        const double x = py::cast<double>(v);
        if (!std::isfinite(x)) {
            throw std::invalid_argument(
                std::string(ctx) + ": '" + chave + "' deve ser finito (sem NaN/Inf)");
        }
        return x;
    };

    // Extrai um inteiro size_t obrigatório do dict de parâmetros (erros PT).
    auto dict_req_size = [](const py::dict& d, const char* chave,
                            const char* ctx) -> std::size_t {
        if (!d.contains(chave)) {
            throw std::invalid_argument(
                std::string(ctx) + ": chave obrigatoria '" + chave + "' ausente");
        }
        const py::handle v = d[chave];
        if (!py::isinstance<py::int_>(v)) {
            throw std::invalid_argument(
                std::string(ctx) + ": '" + chave + "' deve ser um inteiro");
        }
        const auto x = py::cast<long long>(v);
        if (x < 0) {
            throw std::invalid_argument(
                std::string(ctx) + ": '" + chave + "' deve ser >= 0");
        }
        return static_cast<std::size_t>(x);
    };

    // Monta ParametrosGeomec a partir do dict Python com validação PT em C++.
    auto parametros_from_dict = [&](const py::dict& d, gmc::RegimeFratura regime,
                                    gmc::Leakoff leakoff, const char* ctx) {
        if (!py::isinstance<py::dict>(d)) {
            throw std::invalid_argument(std::string(ctx) + ": parametros deve ser um dict");
        }
        gmc::ParametrosGeomec p;
        p.e_pascal = dict_req_double(d, "e_pascal", ctx);
        p.poisson = dict_req_double(d, "poisson", ctx);
        p.k1c_pam_sqrt = dict_req_double(d, "k1c_pam_sqrt", ctx);
        p.viscosidade_pa_s = dict_req_double(d, "viscosidade_pa_s", ctx);
        p.vazao_m3_s = dict_req_double(d, "vazao_m3_s", ctx);
        p.altura_m = dict_req_double(d, "altura_m", ctx);
        p.tempo_total_s = dict_req_double(d, "tempo_total_s", ctx);
        p.n_passos = dict_req_size(d, "n_passos", ctx);
        p.n_x = dict_req_size(d, "n_x", ctx);
        p.leakoff_m_s_sqrt = d.contains("leakoff_m_s_sqrt")
                                 ? dict_req_double(d, "leakoff_m_s_sqrt", ctx)
                                 : 0.0;
        p.regime = regime;
        p.leakoff = leakoff;
        return p;
    };

    // Extrai string opcional do dict de parâmetros geomecânicos (erros PT).
    auto dict_opt_str = [](const py::dict& d, const char* chave,
                           const char* ctx, std::string& dst) {
        if (!d.contains(chave)) return;
        const py::handle v = d[chave];
        if (!py::isinstance<py::str>(v)) {
            throw std::invalid_argument(
                std::string(ctx) + ": '" + chave + "' deve ser uma string");
        }
        dst = py::cast<std::string>(v);
    };

    // Preenche `meta_local.parametros_geomec`/`tem_geomec` a partir do kwarg
    // opcional `geomec` (dict) da engine de inferência. Ausente = silencioso
    // (tem_geomec false, resultado idêntico ao anterior à Fase 8).
    auto geomec_from_kwarg = [&](const std::optional<py::dict>& geomec,
                                 InferenceMetadata& meta_local) {
        if (!geomec.has_value()) return;
        constexpr const char* ctx = "geomec";
        const py::dict& d = *geomec;
        std::string regime_str = "tenacidade";
        std::string leakoff_str = "nenhum";
        dict_opt_str(d, "regime", ctx, regime_str);
        dict_opt_str(d, "leakoff", ctx, leakoff_str);
        // regime/leakoff desconhecidos: exceção PT do núcleo (quirk: propaga
        // std::invalid_argument → ValueError no Python).
        const gmc::RegimeFratura rg = gmc::regime_fratura_from_string(regime_str);
        const gmc::Leakoff lk = gmc::leakoff_from_string(leakoff_str);
        meta_local.parametros_geomec = parametros_from_dict(d, rg, lk, ctx);
        meta_local.tem_geomec = true;
    };

    // ═════════════════════════════════════════════════════════════════════════
    // Fase 10 — ML híbrido físico-guidado: gate físico pós-modelo (CL-01)
    // ═════════════════════════════════════════════════════════════════════════
    namespace mlp = alakoro::ml_physics;

    // Converte um VereditoFisico em dict Python (strings PT de motivos e
    // nomes das restrições violadas; medidas NaN quando indeterminadas).
    auto veredito_to_dict = [](const mlp::VereditoFisico<double>& r) {
        static const char* kNomes[] = {"VelocidadeSom", "VelocidadePlausivel",
                                       "GradienteTermico", "ContrasteLocal"};
        py::list violacoes;
        py::list motivos;
        std::size_t k = 0;  // motivos é compacto: um por violação, em ordem
        for (std::size_t i = 0; i < r.violacoes.size(); ++i) {
            if (r.violacoes[i]) {
                violacoes.append(kNomes[i]);
                motivos.append(r.motivos[k++]);
            }
        }
        py::dict out;
        out["aprovada"] = r.aprovada;
        out["velocidade_aparente_m_s"] = r.velocidade_aparente_m_s;
        out["gradiente_local_cpm"] = r.gradiente_local_cpm;
        out["contraste_sigma"] = r.contraste_sigma;
        out["violacoes"] = std::move(violacoes);
        out["motivos"] = std::move(motivos);
        return out;
    };

    m.def("avalia_predicao_fisica_d",
          [&](CContigArrayD dados_2d, double dt_s, double dz_m,
              std::size_t loc_t, std::size_t loc_z, bool e_termica,
              std::optional<py::dict> limiares) {
              auto buf = dados_2d.request();
              if (buf.ndim != 2 || buf.shape[0] == 0 || buf.shape[1] == 0) {
                  throw std::invalid_argument(
                      "avalia_predicao_fisica_d: dados_2d deve ser 2D (tempo, canal) nao vazio");
              }
              const auto n_t = static_cast<std::size_t>(buf.shape[0]);
              const auto n_z = static_cast<std::size_t>(buf.shape[1]);
              mlp::LimiaresFisicos lim;
              if (limiares.has_value()) {
                  constexpr const char* ctx = "avalia_predicao_fisica_d";
                  const py::dict& d = *limiares;
                  lim.velocidade_som_fibra_m_s = dict_req_double(d, "velocidade_som_fibra_m_s", ctx);
                  lim.velocidade_plausivel_max_m_s = dict_req_double(d, "velocidade_plausivel_max_m_s", ctx);
                  lim.gradiente_termico_min_cpm = dict_req_double(d, "gradiente_termico_min_cpm", ctx);
                  lim.gradiente_termico_max_cpm = dict_req_double(d, "gradiente_termico_max_cpm", ctx);
                  lim.contraste_sigma_minimo = dict_req_double(d, "contraste_sigma_minimo", ctx);
                  lim.janela_canais = dict_req_size(d, "janela_canais", ctx);
              }
              auto r = mlp::avalia_predicao<double>(
                  std::span<const double>(static_cast<const double*>(buf.ptr), n_t * n_z),
                  n_t, n_z, dt_s, dz_m, loc_t, loc_z, e_termica, lim);
              return veredito_to_dict(r);
          },
          py::arg("dados_2d"), py::arg("dt_s"), py::arg("dz_m"),
          py::arg("loc_t"), py::arg("loc_z"), py::arg("e_termica"),
          py::arg("limiares") = py::none(),
          "Gate fisico pos-modelo (Fase 10): avalia uma predicao de evento contra o "
          "patch (dados_2d) onde foi detectada. Mede velocidade aparente por "
          "correlacao cruzada entre canais vizinhos, gradiente termico por "
          "diferencas centrais (so quando e_termica=True) e contraste local "
          "robusto (pico vs mediana+MAD da janela). Medidas indeterminadas sao "
          "NaN e NUNCA violacao. Retorna dict com aprovada, "
          "velocidade_aparente_m_s, gradiente_local_cpm, contraste_sigma, "
          "violacoes (lista de nomes) e motivos (lista PT). limiares=None usa os "
          "defaults de LimiaresFisicos.");

    m.def("propaga_kgd_d",
          [&](py::dict parametros, std::string regime, std::string leakoff) {
              const gmc::RegimeFratura rg = gmc::regime_fratura_from_string(regime);
              const gmc::Leakoff lk = gmc::leakoff_from_string(leakoff);
              const gmc::ParametrosGeomec p = parametros_from_dict(
                  parametros, rg, lk, "propaga_kgd_d");

              gmc::ResultadoGeomec<double> r =
                  (rg == gmc::RegimeFratura::Tenacidade)
                      ? gmc::propaga_kgd<double, gmc::RegimeFratura::Tenacidade>(p)
                      : gmc::propaga_kgd<double, gmc::RegimeFratura::Viscosidade>(p);

              py::dict out;
              out["tempos_s"] = vector_to_numpy(std::move(r.tempos_s));
              out["comprimento_m"] = vector_to_numpy(std::move(r.comprimento_m));
              out["abertura_max_m"] = vector_to_numpy(std::move(r.abertura_max_m));
              out["pressao_net_pa"] = vector_to_numpy(std::move(r.pressao_net_pa));
              out["perfil_x_m"] = vector_to_numpy(std::move(r.perfil_x_m));
              out["perfil_abertura_m"] = vector_to_numpy(std::move(r.perfil_abertura_m));
              out["e_linha_pa"] = r.e_linha_pa;
              out["w_max_analitico_m"] = r.w_max_analitico_m;
              out["p_net_analitico_pa"] = r.p_net_analitico_pa;
              out["n_passos_efetivos"] = r.n_passos_efetivos;
              return out;
          },
          py::arg("parametros"), py::arg("regime") = "tenacidade",
          py::arg("leakoff") = "nenhum",
          "Propaga uma fratura hidráulica KGD lumped pseudo-3D (Fase 8): altura H "
          "constante, duas asas, elasticidade plano-deformação de Sneddon. Vértices "
          "de regime: 'tenacidade' (L ∝ t^{2/3}) e 'viscosidade' (K_IC→0, L ∝ t^{4/5}); "
          "leakoff de Carter opcional ('nenhum'|'carter', padrão desligado). "
          "`parametros` é um dict com e_pascal, poisson, k1c_pam_sqrt, "
          "viscosidade_pa_s, vazao_m3_s (TOTAL, q=Q/2 por asa), altura_m, "
          "tempo_total_s, n_passos (>=50), n_x (>=64) e opcional leakoff_m_s_sqrt "
          "(2·c_l). Retorna dict com tempos_s, comprimento_m, abertura_max_m, "
          "pressao_net_pa (entrada), perfil_x_m, perfil_abertura_m, e_linha_pa, "
          "w_max_analitico_m, p_net_analitico_pa e n_passos_efetivos.");

    m.def("valida_kgd_d",
          [&](py::dict resultado, py::dict parametros, std::string regime,
              std::string leakoff) {
              const gmc::RegimeFratura rg = gmc::regime_fratura_from_string(regime);
              const gmc::Leakoff lk = gmc::leakoff_from_string(leakoff);
              const gmc::ParametrosGeomec p = parametros_from_dict(
                  parametros, rg, lk, "valida_kgd_d");

              auto extrai_array = [&](const char* chave) -> std::vector<double> {
                  if (!resultado.contains(chave)) {
                      throw std::invalid_argument(
                          std::string("valida_kgd_d: chave '") + chave +
                          "' ausente no dict de resultado");
                  }
                  const py::handle v = resultado[chave];
                  if (!py::isinstance<py::array>(v)) {
                      throw std::invalid_argument(
                          std::string("valida_kgd_d: '") + chave +
                          "' deve ser um numpy array 1D");
                  }
                  auto arr = py::cast<py::array_t<double, py::array::c_style |
                                                             py::array::forcecast>>(v);
                  auto buf = arr.request();
                  if (buf.ndim != 1) {
                      throw std::invalid_argument(
                          std::string("valida_kgd_d: '") + chave + "' deve ser 1D");
                  }
                  const auto n = static_cast<std::size_t>(buf.shape[0]);
                  const double* ptr = static_cast<const double*>(buf.ptr);
                  return std::vector<double>(ptr, ptr + n);
              };

              gmc::ResultadoGeomec<double> r;
              r.tempos_s = extrai_array("tempos_s");
              r.comprimento_m = extrai_array("comprimento_m");
              r.abertura_max_m = extrai_array("abertura_max_m");
              const gmc::MetricasValidacao<double> mv = gmc::valida_kgd<double>(r, p);

              py::dict out;
              out["erro_volume"] = mv.erro_volume;
              out["erro_tenacidade"] = mv.erro_tenacidade;
              out["expoente_loglog"] = mv.expoente_loglog;
              out["r2_loglog"] = mv.r2_loglog;
              return out;
          },
          py::arg("resultado"), py::arg("parametros"),
          py::arg("regime") = "tenacidade", py::arg("leakoff") = "nenhum",
          "Valida o dict devolvido por propaga_kgd_d contra os fechamentos "
          "analíticos: erro_volume (fechamento de volume com leakoff Carter), "
          "erro_tenacidade (|p̄√(πL) − K_IC|/K_IC, NaN no regime viscoso) e "
          "regressão log-log L×t na janela [0.1, 1.0]·t_total (expoente esperado "
          "2/3 em 'tenacidade', 4/5 em 'viscosidade'). Retorna dict com erro_volume, "
          "erro_tenacidade, expoente_loglog e r2_loglog.");

    m.def("abertura_sneddon_d",
          [](double x, double p_net, double meio_comprimento, double e_linha) {
              return gmc::abertura_sneddon<double>(p_net, x, meio_comprimento, e_linha);
          },
          py::arg("x"), py::arg("p_net"), py::arg("meio_comprimento"),
          py::arg("e_linha"),
          "Abertura Sneddon/Griffith w(x) = (4·p_net/E′)·√(L² − x²) [m] de uma asa "
          "de fratura em plano de deformação. Levanta ValueError se |x| > L.");

    m.def("comprimento_kgd_analitico_d",
          [](double e_linha, double k1c, double mu, double q_total, double h,
             double t) {
              return gmc::comprimento_kgd_analitico<double>(e_linha, k1c, mu, q_total,
                                                            h, t);
          },
          py::arg("e_linha"), py::arg("k1c"), py::arg("mu"), py::arg("q_total"),
          py::arg("h"), py::arg("t"),
          "Comprimento analítico do vértice de tenacidade do KGD (sem leakoff): "
          "L(t) = [Q·E′·t/(4√π·H·K_IC)]^{2/3}, com Q = vazão total das duas asas. "
          "A constante lumped coincide com a solução clássica (Detournay 2004) em "
          "~0.3%. 'mu' é validado mas não usado no vértice K.");

    py::class_<CanonicalInferenceEngine>(m, "CanonicalInferenceEngine")
        .def(py::init<>())
        .def("infer",
             [optional_field_2d, optional_field_1d, geomec_from_kwarg](const CanonicalInferenceEngine& engine,
                                 CContigArrayD dts_array,
                                 std::optional<CContigArrayD> das_array,
                                 const InferenceMetadata& meta,
                                 std::optional<CContigArrayD> strain_array,
                                 std::optional<CContigArrayD> pressao_array,
                                 std::optional<CContigArrayD> vazao_array,
                                 std::optional<py::dict> geomec) {
                 auto dts_buf = dts_array.request();
                 if (dts_buf.ndim != 2) {
                     throw std::invalid_argument("dts must be a 2D array (time, channel)");
                 }
                 const std::size_t n_times = static_cast<std::size_t>(dts_buf.shape[0]);
                 const std::size_t n_channels = static_cast<std::size_t>(dts_buf.shape[1]);
                 std::span<const double> dts_span(static_cast<const double*>(dts_buf.ptr),
                                                  n_times * n_channels);
                 auto das_span = optional_field_2d(das_array, n_times, n_channels, "das");
                 auto strain_span = optional_field_2d(strain_array, n_times, n_channels, "strain");
                 // CL-12/Fase 9: entradas opcionais da FIPRule (cópia do metadata).
                 InferenceMetadata meta_local = meta;
                 optional_field_1d(pressao_array, meta_local.pressao_mpa, "pressao_mpa");
                 optional_field_1d(vazao_array, meta_local.vazao_m3_min, "vazao_m3_min");
                 // Fase 8: parâmetros geomecânicos opcionais (kwarg geomec → metadata).
                 geomec_from_kwarg(geomec, meta_local);
                 return engine.infer(dts_span, das_span, n_times, n_channels, meta_local,
                                     strain_span);
             },
             py::arg("dts"), py::arg("das") = py::none(), py::arg("metadata"),
             py::arg("strain") = py::none(),
             py::arg("pressao_mpa") = py::none(), py::arg("vazao_m3_min") = py::none(),
             py::arg("geomec") = py::none(),
             "Executa as regras canônicas em DTS (e opcionalmente DAS e strain geomecânico "
             "CL-09). CL-12/Fase 9: pressao_mpa/vazao_m3_min (1D, mesmo tamanho) alimentam "
             "a FIPRule; ausentes = regra silenciosa. Fase 8: `geomec` (dict com e_pascal, "
             "poisson, k1c_pam_sqrt, viscosidade_pa_s, vazao_m3_s, altura_m, tempo_total_s, "
             "n_passos, n_x e opcionais regime/leakoff/leakoff_m_s_sqrt) alimenta a "
             "GeomecModelRule (evento hydraulic_fracture_growth); ausente = regra silenciosa.");

    m.def("infer_events_d",
          [optional_field_2d, optional_field_1d, geomec_from_kwarg](CContigArrayD dts_array,
                              std::optional<CContigArrayD> das_array,
                              const InferenceMetadata& meta,
                              std::optional<CContigArrayD> strain_array,
                              std::optional<CContigArrayD> pressao_array,
                              std::optional<CContigArrayD> vazao_array,
                              std::optional<py::dict> geomec) {
              CanonicalInferenceEngine engine;
              auto dts_buf = dts_array.request();
              if (dts_buf.ndim != 2) {
                  throw std::invalid_argument("dts must be a 2D array (time, channel)");
              }
              const std::size_t n_times = static_cast<std::size_t>(dts_buf.shape[0]);
              const std::size_t n_channels = static_cast<std::size_t>(dts_buf.shape[1]);
              std::span<const double> dts_span(static_cast<const double*>(dts_buf.ptr),
                                               n_times * n_channels);
              auto das_span = optional_field_2d(das_array, n_times, n_channels, "das");
              auto strain_span = optional_field_2d(strain_array, n_times, n_channels, "strain");
              // CL-12/Fase 9: entradas opcionais da FIPRule (cópia do metadata).
              InferenceMetadata meta_local = meta;
              optional_field_1d(pressao_array, meta_local.pressao_mpa, "pressao_mpa");
              optional_field_1d(vazao_array, meta_local.vazao_m3_min, "vazao_m3_min");
              // Fase 8: parâmetros geomecânicos opcionais (kwarg geomec → metadata).
              geomec_from_kwarg(geomec, meta_local);
              return engine.infer(dts_span, das_span, n_times, n_channels, meta_local,
                                  strain_span);
          },
          py::arg("dts"), py::arg("das") = py::none(), py::arg("metadata"),
          py::arg("strain") = py::none(),
          py::arg("pressao_mpa") = py::none(), py::arg("vazao_m3_min") = py::none(),
          py::arg("geomec") = py::none(),
          "Função de conveniência: executa CanonicalInferenceEngine.infer() (strain, "
          "dados de FIP e parâmetros geomecânicos `geomec` opcionais ao final).");

    // =============================================================================
    // MSE — Monitoramento da Saúde Estrutural (DFOS em edifícios antigos)
    // =============================================================================
    namespace mse = alakoro::mse;

    py::enum_<mse::MaterialAlvenaria>(m, "MaterialAlvenaria",
                                      "Masonry and timber materials for MSE thermal/hygroscopic analysis")
        .value("Tijolo", mse::MaterialAlvenaria::Tijolo)
        .value("Pedra", mse::MaterialAlvenaria::Pedra)
        .value("Argamassa", mse::MaterialAlvenaria::Argamassa)
        .value("Concreto", mse::MaterialAlvenaria::Concreto)
        .value("MadeiraConifera", mse::MaterialAlvenaria::MadeiraConifera)
        .value("MadeiraTropicalDensa", mse::MaterialAlvenaria::MadeiraTropicalDensa);

    m.def("mse_material_traits_d",
          [](const std::string& material) {
              return dispatch_mse_material(material, [](auto material_c) {
                  constexpr auto M = decltype(material_c)::value;
                  return py::make_tuple(
                      mse::MaterialTraits<M>::difusividade_m2_s,
                      mse::MaterialTraits<M>::coef_dilatacao_1_c,
                      mse::penetracao_termica_m<M>(mse::ThermalWaveSolver<M>::kPeriodoDiarioS),
                      mse::penetracao_termica_m<M>(mse::ThermalWaveSolver<M>::kPeriodoAnualS));
              });
          },
          py::arg("material"),
          "Material traits -> (diffusivity_m2_s, expansion_1_per_c, "
          "penetration_daily_m, penetration_annual_m). "
          "material: 'tijolo' | 'pedra' | 'argamassa' | 'concreto' | "
          "'madeira_conifera' | 'madeira_tropical'.");

    m.def("mse_material_hygro_traits_d",
          [](const std::string& material) {
              return dispatch_mse_material(material, [](auto material_c) {
                  constexpr auto M = decltype(material_c)::value;
                  using Traits = mse::MaterialTraits<M>;
                  py::dict d;
                  d["nome"] = std::string(mse::material_nome<M>());
                  d["difusividade_m2_s"] = Traits::difusividade_m2_s;
                  d["coef_dilatacao_1_c"] = Traits::coef_dilatacao_1_c;
                  d["difusividade_transversal_m2_s"] = Traits::difusividade_transversal_m2_s;
                  d["difusividade_longitudinal_m2_s"] = Traits::difusividade_longitudinal_m2_s;
                  d["coef_dilatacao_transv_1_c"] = Traits::coef_dilatacao_transv_1_c;
                  d["coef_higro_long_ue_pct_uc"] = Traits::coef_higro_long_ue_pct_uc;
                  d["coef_higro_transv_ue_pct_uc"] = Traits::coef_higro_transv_ue_pct_uc;
                  d["is_ortotropico"] = Traits::is_ortotropico;
                  d["penetracao_diaria_transv_m"] =
                      mse::penetracao_termica_m<M>(mse::ThermalWaveSolver<M>::kPeriodoDiarioS, false);
                  d["penetracao_diaria_long_m"] =
                      mse::penetracao_termica_m<M>(mse::ThermalWaveSolver<M>::kPeriodoDiarioS, true);
                  d["penetracao_anual_transv_m"] =
                      mse::penetracao_termica_m<M>(mse::ThermalWaveSolver<M>::kPeriodoAnualS, false);
                  return d;
              });
          },
          py::arg("material"),
          "Propriedades higrotérmicas estendidas (ortotropia e higroexpansão em µε/%UC) "
          "de alvenaria e madeira (Glass & Zelinka 2021; Chudnoff 1984).");

    m.def("mse_hygro_strain_d",
          [](CContigArrayD ur_pct, double dt_s, double tau_s, double beta_ue_rh,
             double ur_referencia_pct) {
              auto buf = ur_pct.request();
              if (buf.ndim != 1 || buf.shape[0] == 0) {
                  throw std::invalid_argument("mse_hygro_strain_d: ur_pct deve ser um array 1D não vazio");
              }
              const auto n = static_cast<std::size_t>(buf.shape[0]);
              return vector_to_numpy(mse::decompoe_onda_higroscopica(
                  std::span<const double>(static_cast<const double*>(buf.ptr), n),
                  dt_s, tau_s, beta_ue_rh, ur_referencia_pct));
          },
          py::arg("ur_pct"), py::arg("dt_s"), py::arg("tau_s"), py::arg("beta_ue_rh"),
          py::arg("ur_referencia_pct") = std::numeric_limits<double>::quiet_NaN(),
          "Deformação higroscópica ε_hig(t) [µε] a partir de UR(t) [%] com atraso de "
          "difusão de 1ª ordem (tau_s). NaN/Inf na UR produzem NaN na saída.");

    m.def("mse_gauge_sinc_d",
          [](CContigArrayD sinal_2d, double dx_m, double comprimento_gauge_m) {
              auto buf = sinal_2d.request();
              if (buf.ndim != 2 || buf.shape[0] == 0 || buf.shape[1] == 0) {
                  throw std::invalid_argument("mse_gauge_sinc_d: sinal_2d deve ser 2D (tempo, canal) não vazio");
              }
              const auto n_t = static_cast<std::size_t>(buf.shape[0]);
              const auto n_z = static_cast<std::size_t>(buf.shape[1]);
              return vector_to_numpy_2d(
                  mse::filtra_gauge_sinc(
                      std::span<const double>(static_cast<const double*>(buf.ptr), n_t * n_z),
                      n_t, n_z, dx_m, comprimento_gauge_m),
                  n_t, n_z);
          },
          py::arg("sinal_2d"), py::arg("dx_m"), py::arg("comprimento_gauge_m"),
          "Filtro espacial de gauge length DAS H(kx) = sinc(kx·Lg/2) via FFT ao longo do eixo z.");

    m.def("mse_sta_lta_espacial_d",
          [](CContigArrayD envoltoria_2d, std::size_t janela_canais,
             std::size_t n_sta, std::size_t n_lta) {
              auto buf = envoltoria_2d.request();
              if (buf.ndim != 2 || buf.shape[0] == 0 || buf.shape[1] == 0) {
                  throw std::invalid_argument(
                      "mse_sta_lta_espacial_d: envoltoria_2d deve ser 2D (tempo, canal) não vazia");
              }
              const auto n_t = static_cast<std::size_t>(buf.shape[0]);
              const auto n_z = static_cast<std::size_t>(buf.shape[1]);
              return vector_to_numpy_2d(
                  mse::sta_lta_espacial(
                      std::span<const double>(static_cast<const double*>(buf.ptr), n_t * n_z),
                      n_t, n_z, janela_canais, n_sta, n_lta),
                  n_t, n_z);
          },
          py::arg("envoltoria_2d"), py::arg("janela_canais"), py::arg("n_sta"), py::arg("n_lta"),
          "Razão STA/LTA local com janela espacial de canais vizinhos (evita diluição "
          "de eventos acústicos localizados em vigas discretas de madeira).");

    m.def("mse_thermal_wave_d",
          [](const std::string& material,
             py::array_t<double> profundidades,
             py::array_t<double> tempos,
             py::array_t<double> amplitudes_k,
             double periodo_s,
             bool incluir_anual) {
              auto prof_buf = profundidades.request();
              auto tem_buf = tempos.request();
              auto amp_buf = amplitudes_k.request();
              if (prof_buf.ndim != 1 || tem_buf.ndim != 1 || amp_buf.ndim != 1) {
                  throw std::invalid_argument(
                      "mse_thermal_wave_d: profundidades, tempos and amplitudes_k must be 1D arrays");
              }
              const std::size_t n_pos = static_cast<std::size_t>(prof_buf.shape[0]);
              const std::size_t n_t = static_cast<std::size_t>(tem_buf.shape[0]);
              if (n_pos == 0 || n_t == 0) {
                  throw std::invalid_argument("mse_thermal_wave_d: arrays must not be empty");
              }
              if (amp_buf.shape[0] != tem_buf.shape[0]) {
                  throw std::invalid_argument(
                      "mse_thermal_wave_d: amplitudes_k must have the same size as tempos");
              }
              std::span<const double> prof_span(static_cast<const double*>(prof_buf.ptr), n_pos);
              std::span<const double> tempos_span(static_cast<const double*>(tem_buf.ptr), n_t);
              std::span<const double> amp_span(static_cast<const double*>(amp_buf.ptr), n_t);

              std::vector<double> saida(n_t * n_pos, 0.0);
              std::span<double> saida_span(saida.data(), saida.size());
              dispatch_mse_material(material, [&](auto material_c) {
                  constexpr auto M = decltype(material_c)::value;
                  mse::ThermalWaveSolver<M> solver(prof_span);
                  if (incluir_anual) {
                      solver.template apply<true>(tempos_span, amp_span, saida_span, periodo_s);
                  } else {
                      solver.template apply<false>(tempos_span, amp_span, saida_span, periodo_s);
                  }
              });
              return vector_to_numpy_2d(std::move(saida), n_t, n_pos);
          },
          py::arg("material"), py::arg("profundidades"), py::arg("tempos"),
          py::arg("amplitudes_k"), py::arg("periodo_s"), py::arg("incluir_anual") = false,
          "Analytic Ångström thermal wave T(t, x) for a masonry material. "
          "Returns a 2D array (time, depth) with harmonic daily (periodo_s) plus "
          "optional annual component.");

    m.def("mse_crack_strain_profile_d",
          [](py::array_t<double> posicoes,
             py::array_t<double> posicoes_fissura,
             py::array_t<double> aberturas_mm,
             double comprimento_transferencia_m,
             double resolucao_espacial_m) {
              auto pos_buf = posicoes.request();
              auto fiss_buf = posicoes_fissura.request();
              auto ab_buf = aberturas_mm.request();
              if (pos_buf.ndim != 1 || fiss_buf.ndim != 1 || ab_buf.ndim != 1) {
                  throw std::invalid_argument("mse_crack_strain_profile_d: all arrays must be 1D");
              }
              if (fiss_buf.shape[0] != ab_buf.shape[0]) {
                  throw std::invalid_argument(
                      "mse_crack_strain_profile_d: posicoes_fissura and aberturas_mm sizes differ");
              }
              auto perfil = mse::perfil_deformacao_fissura<double>(
                  std::span<const double>(static_cast<const double*>(pos_buf.ptr),
                                          static_cast<std::size_t>(pos_buf.shape[0])),
                  std::span<const double>(static_cast<const double*>(fiss_buf.ptr),
                                          static_cast<std::size_t>(fiss_buf.shape[0])),
                  std::span<const double>(static_cast<const double*>(ab_buf.ptr),
                                          static_cast<std::size_t>(ab_buf.shape[0])),
                  comprimento_transferencia_m,
                  resolucao_espacial_m);
              return vector_to_numpy(std::move(perfil));
          },
          py::arg("posicoes"), py::arg("posicoes_fissura"), py::arg("aberturas_mm"),
          py::arg("comprimento_transferencia_m"), py::arg("resolucao_espacial_m"),
          "Crack strain profile eps(x) = sum_k (w_k / L_t) * triangle(x; center_k, 2*SR) "
          "with gauge-length moving average (window = L_t / SR samples).");

    m.def("mse_ae_impulse_d",
          [](std::size_t n_amostras, double fs_hz, double f0_hz, double f1_hz,
             double duracao_s, double amplitude_ue, std::uint64_t seed) {
              return vector_to_numpy(
                  mse::impulso_ae(n_amostras, fs_hz, f0_hz, f1_hz,
                                  duracao_s, amplitude_ue, seed));
          },
          py::arg("n_amostras"), py::arg("fs_hz"), py::arg("f0_hz"), py::arg("f1_hz"),
          py::arg("duracao_s"), py::arg("amplitude_ue"), py::arg("seed"),
          "Band-limited AE impulse (f0..f1, deterministic phases from seed) with fast "
          "rise + exponential decay, followed by a permanent crack-opening step "
          "(0.1 * amplitude_ue).");

    m.def("mse_modal_decay_d",
          [](std::size_t n_amostras, double fs_hz, double frequencia_hz,
             double amortecimento, double amplitude) {
              return vector_to_numpy(
                  mse::decaimento_modal(n_amostras, fs_hz, frequencia_hz,
                                        amortecimento, amplitude));
          },
          py::arg("n_amostras"), py::arg("fs_hz"), py::arg("frequencia_hz"),
          py::arg("amortecimento"), py::arg("amplitude"),
          "Damped modal ringing x(t) = A * exp(-zeta*wn*t) * cos(wd*t), "
          "wd = wn*sqrt(1 - zeta^2). Typical 1-5 Hz masonry tower modes.");

    // ─── Heritage planning (roteamento de fibra em patrimônio por ortofoto) ───
    using CContigArrayHeritageD = py::array_t<double, py::array::c_style | py::array::forcecast>;
    m.def("planeja_rota_heranca",
          [](CContigArrayHeritageD criticidade,
             std::pair<std::size_t, std::size_t> origem,
             std::optional<std::pair<std::size_t, std::size_t>> destino,
             double passo_m, double comprimento_max_m, double raio_minimo_curvatura_m,
             double peso_criticidade, double peso_perpendicularidade,
             std::size_t max_iteracoes,
             std::optional<CContigArrayHeritageD> orientacao_fissuras,
             std::optional<CContigArrayHeritageD> densidade_fissuras) {
              auto buf = criticidade.request();
              if (buf.ndim != 2 || buf.shape[0] == 0 || buf.shape[1] == 0) {
                  throw std::invalid_argument(
                      "planeja_rota_heranca: criticidade deve ser um array 2D não vazio "
                      "(linhas, colunas)");
              }
              const auto linhas = static_cast<std::size_t>(buf.shape[0]);
              const auto colunas = static_cast<std::size_t>(buf.shape[1]);
              auto span_mapa = [&](const std::optional<CContigArrayHeritageD>& arr,
                                   const char* nome) -> std::span<const double> {
                  if (!arr.has_value()) {
                      return {};
                  }
                  auto b = arr->request();
                  if (b.ndim != 2 || static_cast<std::size_t>(b.shape[0]) != linhas
                      || static_cast<std::size_t>(b.shape[1]) != colunas) {
                      throw std::invalid_argument(
                          std::string("planeja_rota_heranca: ") + nome
                          + " deve ter a mesma shape (linhas, colunas) da criticidade");
                  }
                  return std::span<const double>(static_cast<const double*>(b.ptr),
                                                 linhas * colunas);
              };
              alakoro::heritage::ParametrosPlanejamentoHeranca params;
              params.passo_m = passo_m;
              params.comprimento_max_m = comprimento_max_m;
              params.raio_minimo_curvatura_m = raio_minimo_curvatura_m;
              params.peso_criticidade = peso_criticidade;
              params.peso_perpendicularidade = peso_perpendicularidade;
              params.max_iteracoes = max_iteracoes;
              return alakoro::heritage::planeja_rota_heranca(
                  std::span<const double>(static_cast<const double*>(buf.ptr), linhas * colunas),
                  linhas, colunas, origem, destino, params,
                  span_mapa(orientacao_fissuras, "orientacao_fissuras"),
                  span_mapa(densidade_fissuras, "densidade_fissuras"));
          },
          py::arg("criticidade"), py::arg("origem"), py::arg("destino") = py::none(),
          py::arg("passo_m") = 1.0, py::arg("comprimento_max_m") = 1000.0,
          py::arg("raio_minimo_curvatura_m") = 0.35, py::arg("peso_criticidade") = 0.8,
          py::arg("peso_perpendicularidade") = 0.5, py::arg("max_iteracoes") = 2000000,
          py::arg("orientacao_fissuras") = py::none(), py::arg("densidade_fissuras") = py::none(),
          "Planeja rota de fibra em grade de criticidade (Dijkstra 8-conectivo com estado de "
          "rumo, raio mínimo de curvatura dx/R e bônus de perpendicularidade às fissuras). "
          "Retorna lista de células (linha, coluna). destino=None ⇒ máxima cobertura.");

    m.def("comprimento_polilinha",
          [](CContigArrayHeritageD pontos) {
              auto buf = pontos.request();
              if (buf.ndim != 2 || buf.shape[0] == 0 || buf.shape[1] != 2) {
                  throw std::invalid_argument(
                      "comprimento_polilinha: pontos deve ter shape (N, 2) em metros");
              }
              const auto n = static_cast<std::size_t>(buf.shape[0]);
              const auto* ptr = static_cast<const double*>(buf.ptr);
              std::vector<std::pair<double, double>> vertices;
              vertices.reserve(n);
              for (std::size_t i = 0; i < n; ++i) {
                  vertices.emplace_back(ptr[2 * i], ptr[2 * i + 1]);
              }
              return alakoro::heritage::comprimento_polilinha(
                  std::span<const std::pair<double, double>>(vertices));
          },
          py::arg("pontos"),
          "Comprimento [m] de polilinha plana (soma das distâncias euclidianas entre vértices).");

    // ── Benchmark (Fase 6): cronômetro RAII move-only + estatísticas ─────────
    py::class_<alakoro::benchmark::Cronometro>(m, "BenchmarkCronometro")
        .def(py::init<>())
        .def("reinicia", &alakoro::benchmark::Cronometro::reinicia)
        .def("pausa", &alakoro::benchmark::Cronometro::pausa)
        .def("retoma", &alakoro::benchmark::Cronometro::retoma)
        .def("rodando", &alakoro::benchmark::Cronometro::rodando)
        .def("decorrido_s", [](const alakoro::benchmark::Cronometro& c) {
            return c.decorrido<alakoro::benchmark::Segundos>();
        })
        .def("decorrido_ms", [](const alakoro::benchmark::Cronometro& c) {
            return c.decorrido<alakoro::benchmark::Milissegundos>();
        })
        .def("decorrido_min", [](const alakoro::benchmark::Cronometro& c) {
            return c.decorrido<alakoro::benchmark::Minutos>();
        })
        .def("__enter__", [](alakoro::benchmark::Cronometro& c) { return &c; })
        .def("__exit__", [](alakoro::benchmark::Cronometro& c, py::args) { c.pausa(); },
             py::return_value_policy::reference_internal)
        .doc() = "Cronômetro monotônico RAII (move-only; inicia no construtor; pausa/retoma acumulam).";

    m.def("benchmark_estatisticas_d",
          [](CContigArrayHeritageD amostras) {
              auto buf = amostras.request();
              if (buf.ndim != 1 || buf.shape[0] == 0) {
                  throw std::invalid_argument(
                      "benchmark_estatisticas_d: amostras deve ter shape (N>=1,)");
              }
              const auto n = static_cast<std::size_t>(buf.shape[0]);
              alakoro::benchmark::Estatisticas est(
                  std::span<const double>(static_cast<const double*>(buf.ptr), n));
              py::dict saida;
              saida["media"] = est.media;
              saida["desvio_padrao"] = est.desvio_padrao;
              saida["minimo"] = est.minimo;
              saida["maximo"] = est.maximo;
              saida["n"] = est.n;
              return saida;
          },
          py::arg("amostras"),
          "Estatísticas descritivas de tempos (N>=1): média, desvio-padrão amostral "
          "(n−1; 0 para n<2), mínimo, máximo e n.");

    // Re-exporta os nomes MSE e da Onda 2 como atributos do pacote
    // `alakoro_core`. O __init__.py do pacote mantém uma lista fixa de
    // importações (fora do escopo deste módulo C++); sem isso,
    // `from alakoro_core import mse_*` / `decouple_strain_temperature_d`
    // falhariam. PYBIND11_MODULE executa durante o `from ._alakoro_core
    // import (...)` do __init__, então o pacote pai já está em sys.modules.
    if (PyObject* pkg = PyImport_ImportModule("alakoro_core")) {
        py::object pacote = py::reinterpret_steal<py::object>(pkg);
        for (const char* nome : {"mse_thermal_wave_d",
                                 "mse_crack_strain_profile_d",
                                 "mse_ae_impulse_d",
                                 "mse_modal_decay_d",
                                 "mse_material_traits_d",
                                 "mse_material_hygro_traits_d",
                                 "mse_hygro_strain_d",
                                 "mse_gauge_sinc_d",
                                 "mse_sta_lta_espacial_d",
                                 "MaterialAlvenaria",
                                 "decouple_strain_temperature_d",
                                 "mask_trailing_meters_d",
                                 "attenuation_correct_single_ended_d",
                                 "correct_attenuation_double_ended_d",
                                 "FractureMorphologyConfig",
                                 "compute_strain_rate_d",
                                 "detect_fracture_patterns_d",
                                 "detect_fip_d",
                                 "avalia_predicao_fisica_d",
                                 "propaga_kgd_d",
                                 "valida_kgd_d",
                                 "abertura_sneddon_d",
                                 "comprimento_kgd_analitico_d",
                                 "gauge_length_deconvolve_tikhonov_d",
                                 "dts_forward_model_1d_d",
                                 "monta_operador_g_d",
                                 "aplica_operador_g_d",
                                 "inversao_tikhonov_d",
                                 "curva_l_d",
                                 "inverte_perfil_termico_d",
                                 "fk_filter_d",
                                 "fk_filter_d_das",
                                 "fk_filter_d_dts",
                                 "dip_velocity_filter_d",
                                 "dip_velocity_filter_d_das",
                                 "dip_velocity_filter_d_dts",
                                 "das_reduction_d_das",
                                 "das_reduction_d_dts",
                                 "decimate_d_das",
                                 "decimate_d_dts",
                                 "planeja_rota_heranca",
                                 "comprimento_polilinha"}) {
            pacote.attr(nome) = m.attr(nome);
        }
    } else {
        // Import standalone do .so (sem o pacote): mantém só o módulo nativo.
        PyErr_Clear();
    }
}
