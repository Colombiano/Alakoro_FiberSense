/**
 * @file edge_reduction.hpp
 * @brief Núcleo C++20 de redução edge de dados DAS (CL-14 / J-01).
 *
 * Combina decimação anti-aliasing zero-phase (FIR sinc × Hann centrada) e
 * extração de energia espectral por bandas via STFT com janela de Hann,
 * produzindo representações compactas (quicklook decimado + cubo de bandas)
 * para monitoramento em borda e transmissão (S05, S08, S15).
 *
 * Recursos C++20:
 *   - concepts (FloatingPoint)
 *   - std::span views
 *   - resultado agregado move-only `noexcept`
 *   - reutilização de buffer FFT único (sem alocação por frame/canal)
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/fft.hpp"
#include "alakoro/time_frequency.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace alakoro::reduction {

/**
 * @brief Cubo compacto de energia por banda de frequência.
 *
 * Layout de `cube`: `(banda, frame, canal)` row-major, com
 * `cube[(b * n_frames + frame) * n_channels + c]`.
 */
template <FloatingPoint T>
struct BandEnergyResult {
    std::vector<T> cube;                  ///< Energia normalizada (n_bands × n_frames × n_channels)
    std::size_t n_bands = 0;              ///< Número de bandas
    std::size_t n_frames = 0;             ///< Número de janelas STFT
    std::size_t n_channels = 0;           ///< Número de canais
    std::size_t n_fft = 0;                ///< Tamanho da FFT da STFT
    std::vector<double> band_centers_hz;  ///< Frequência central de cada banda [Hz]

    BandEnergyResult() = default;
    BandEnergyResult(BandEnergyResult&&) noexcept = default;
    BandEnergyResult& operator=(BandEnergyResult&&) noexcept = default;
    BandEnergyResult(const BandEnergyResult&) = delete;
    BandEnergyResult& operator=(const BandEnergyResult&) = delete;
};

/**
 * @brief Decimação anti-aliasing zero-phase por canal (FIR sinc × Hann centrada).
 *
 * Aplica filtro passa-baixa simétrico de comprimento `2*M + 1` (M = max(4, 2·factor))
 * com corte em 0,8 × Nyquist pós-decimação (`fc = 0.4 / factor`). Por ser simétrico
 * (`h[-k] == h[k]`), o filtro tem fase estritamente zero (sem atraso de grupo),
 * ao contrário do IIR causal de 1ª ordem de `processors.hpp`.
 *
 * @tparam T Tipo de ponto flutuante
 * @param data Dados 2D row-major (n_times × n_channels)
 * @param n_times Número de amostras temporais (>= 1)
 * @param n_channels Número de canais (>= 1)
 * @param factor Fator de decimação inteiro (>= 1)
 * @return Sinal decimado `(max(1, n_times / factor), n_channels)`
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> decimate_zero_phase(std::span<const T> data,
                                                 std::size_t n_times,
                                                 std::size_t n_channels,
                                                 std::size_t factor) {
    if (n_times == 0 || n_channels == 0 || data.size() != n_times * n_channels) {
        throw std::invalid_argument("decimate_zero_phase: data deve ter shape (n_times >= 1, n_channels >= 1)");
    }
    if (factor == 0) {
        throw std::invalid_argument("decimate_zero_phase: factor deve ser >= 1");
    }
    if (factor == 1) {
        return std::vector<T>(data.begin(), data.end());
    }

    const std::size_t n_out = std::max<std::size_t>(1, n_times / factor);
    const std::size_t meia = std::max<std::size_t>(4, 2 * factor);
    const double fc = 0.4 / static_cast<double>(factor);  // ciclos/amostra (0.8 × Nyquist_novo)

    std::vector<double> h(2 * meia + 1, 0.0);
    double soma_h = 0.0;
    for (std::ptrdiff_t k = -static_cast<std::ptrdiff_t>(meia);
         k <= static_cast<std::ptrdiff_t>(meia); ++k) {
        const double x = 2.0 * fc * static_cast<double>(k);
        const double sinc = (std::abs(x) < 1.0e-12)
            ? 1.0
            : (std::sin(std::numbers::pi_v<double> * x) / (std::numbers::pi_v<double> * x));
        const double u = static_cast<double>(k + static_cast<std::ptrdiff_t>(meia))
            / static_cast<double>(2 * meia);
        const double janela = 0.5 * (1.0 - std::cos(2.0 * std::numbers::pi_v<double> * u));
        const double coef = 2.0 * fc * sinc * janela;
        h[static_cast<std::size_t>(k + static_cast<std::ptrdiff_t>(meia))] = coef;
        soma_h += coef;
    }
    const double inv_soma = 1.0 / soma_h;
    for (auto& v : h) {
        v *= inv_soma;
    }

    std::vector<T> filtrado(n_times * n_channels, T{});
    std::vector<T> coluna(n_times, T{});
    for (std::size_t c = 0; c < n_channels; ++c) {
        for (std::size_t t = 0; t < n_times; ++t) {
            const T v = data[t * n_channels + c];
            coluna[t] = std::isfinite(v) ? v : T{};
        }
        for (std::size_t t = 0; t < n_times; ++t) {
            double acc = 0.0;
            for (std::size_t j = 0; j < h.size(); ++j) {
                const std::ptrdiff_t idx = std::clamp<std::ptrdiff_t>(
                    static_cast<std::ptrdiff_t>(t) + static_cast<std::ptrdiff_t>(j)
                        - static_cast<std::ptrdiff_t>(meia),
                    0, static_cast<std::ptrdiff_t>(n_times - 1));
                acc += h[j] * static_cast<double>(coluna[static_cast<std::size_t>(idx)]);
            }
            filtrado[t * n_channels + c] = static_cast<T>(acc);
        }
    }

    std::vector<T> saida(n_out * n_channels, T{});
    for (std::size_t t = 0; t < n_out; ++t) {
        const std::size_t t_src = std::min(t * factor, n_times - 1);
        std::move(filtrado.begin() + static_cast<std::ptrdiff_t>(t_src * n_channels),
                  filtrado.begin() + static_cast<std::ptrdiff_t>((t_src + 1) * n_channels),
                  saida.begin() + static_cast<std::ptrdiff_t>(t * n_channels));
    }
    return saida;
}

/**
 * @brief Extrai cubo de energia por bandas via STFT com janela de Hann.
 *
 * Para cada canal e janela temporal, calcula `E_b(frame, c) = Σ_{k ∈ b} |X_k|² / Σ_j w_j²`,
 * onde `X_k` é a FFT de `n_fft` pontos do trecho janelado. Reutiliza um único buffer
 * complexo `n_fft` em todo o processamento.
 *
 * @tparam T Tipo de ponto flutuante
 * @param data Dados 2D row-major (n_times × n_channels)
 * @param n_times Número de amostras temporais
 * @param n_channels Número de canais
 * @param sampling_rate_hz Taxa de amostragem [Hz] (> 0)
 * @param bands_hz Pares `(f_low, f_high)` em Hz (`0 <= f_low < f_high <= fs/2`)
 * @param window_size Tamanho da janela STFT em amostras (4 <= window_size <= n_fft)
 * @param hop_size Deslocamento entre janelas em amostras (>= 1)
 * @param n_fft Tamanho da FFT (potência de 2, >= window_size)
 */
template <FloatingPoint T>
[[nodiscard]] BandEnergyResult<T> band_energy_cube(std::span<const T> data,
                                                   std::size_t n_times,
                                                   std::size_t n_channels,
                                                   double sampling_rate_hz,
                                                   std::span<const std::pair<double, double>> bands_hz,
                                                   std::size_t window_size,
                                                   std::size_t hop_size,
                                                   std::size_t n_fft) {
    if (n_times == 0 || n_channels == 0 || data.size() != n_times * n_channels) {
        throw std::invalid_argument("band_energy_cube: data deve ter shape (n_times >= 1, n_channels >= 1)");
    }
    if (!(sampling_rate_hz > 0.0) || !std::isfinite(sampling_rate_hz)) {
        throw std::invalid_argument("band_energy_cube: sampling_rate_hz deve ser finito e > 0");
    }
    if (bands_hz.empty()) {
        throw std::invalid_argument("band_energy_cube: bands_hz não pode ser vazio");
    }
    if (!fft::is_power_of_two(n_fft) || window_size < 4 || window_size > n_fft || hop_size == 0) {
        throw std::invalid_argument(
            "band_energy_cube: requer n_fft potência de 2, 4 <= window_size <= n_fft e hop_size >= 1");
    }

    const double nyquist = 0.5 * sampling_rate_hz;
    const double df = sampling_rate_hz / static_cast<double>(n_fft);
    const std::size_t n_freq = n_fft / 2 + 1;

    std::vector<std::pair<std::size_t, std::size_t>> bins(bands_hz.size());
    std::vector<double> centros(bands_hz.size(), 0.0);
    for (std::size_t b = 0; b < bands_hz.size(); ++b) {
        const double lo = bands_hz[b].first;
        const double hi = bands_hz[b].second;
        if (!(lo >= 0.0) || !(hi > lo) || hi > nyquist + 1.0e-9) {
            throw std::invalid_argument("band_energy_cube: banda inválida ou acima de Nyquist");
        }
        const std::size_t k0 = static_cast<std::size_t>(std::ceil(lo / df - 1.0e-9));
        const bool ultima = (b + 1 == bands_hz.size());
        const std::size_t k1 = (ultima && std::abs(hi - nyquist) < 1.0e-9)
            ? n_freq
            : std::min(n_freq, static_cast<std::size_t>(std::ceil(hi / df - 1.0e-9)));
        bins[b] = {std::min(k0, n_freq), std::max(std::min(k0, n_freq), k1)};
        centros[b] = 0.5 * (lo + hi);
    }

    BandEnergyResult<T> res;
    res.n_bands = bands_hz.size();
    res.n_channels = n_channels;
    res.n_fft = n_fft;
    res.band_centers_hz = std::move(centros);
    res.n_frames = (n_times >= window_size) ? ((n_times - window_size) / hop_size + 1) : 0;
    res.cube.assign(res.n_bands * res.n_frames * n_channels, T{});
    if (res.n_frames == 0) {
        return res;
    }

    const auto janela = alakoro::time_frequency::hann_window<T>(window_size);
    double energia_janela = 0.0;
    for (const T w : janela) {
        energia_janela += static_cast<double>(w) * static_cast<double>(w);
    }
    const double inv_energia = 1.0 / std::max(energia_janela, 1.0e-30);

    std::vector<std::complex<T>> buf(n_fft);
    std::vector<double> potencia(n_freq, 0.0);
    for (std::size_t c = 0; c < n_channels; ++c) {
        for (std::size_t frame = 0; frame < res.n_frames; ++frame) {
            const std::size_t inicio = frame * hop_size;
            std::fill(buf.begin(), buf.end(), std::complex<T>{});
            for (std::size_t i = 0; i < window_size; ++i) {
                const T v = data[(inicio + i) * n_channels + c];
                const T limpo = std::isfinite(v) ? v : T{};
                buf[i] = std::complex<T>{limpo * janela[i], T{}};
            }
            alakoro::fft::fft<T>(buf, false);
            for (std::size_t k = 0; k < n_freq; ++k) {
                potencia[k] = static_cast<double>(std::norm(buf[k])) * inv_energia;
            }
            for (std::size_t b = 0; b < res.n_bands; ++b) {
                const auto [k0, k1] = bins[b];
                double acc = 0.0;
                for (std::size_t k = k0; k < k1; ++k) {
                    acc += potencia[k];
                }
                res.cube[(b * res.n_frames + frame) * n_channels + c] = static_cast<T>(acc);
            }
        }
    }
    return res;
}

} // namespace alakoro::reduction
