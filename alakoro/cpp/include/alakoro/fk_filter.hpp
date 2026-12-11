/**
 * @file fk_filter.hpp
 * @brief Filtro 2D frequência-número de onda (f-k) / dip-velocity para painéis DAS.
 *
 * Remove ruído coerente de baixa velocidade aparente (ex.: washboard, ground roll,
 * acoplamento superficial) preservando chegadas refratadas e sinais de interesse,
 * sem introduzir nulos periódicos de número de onda como o filtro boxcar de gauge
 * length (Shragge et al., 2022 — S19).
 *
 * Recursos C++20:
 *   - concepts (FloatingPoint)
 *   - std::span views (zero-copy na entrada)
 *   - enum class forte + dispatch por string
 *   - std::bit_ceil para padding radix-2 em 2D
 *   - move semantics no retorno do buffer proprietário
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/fft.hpp"

#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace alakoro::filters {

/**
 * @brief Direção de propagação aceita pelo filtro de velocidade aparente.
 */
enum class PropagationDirection {
    Both,       ///< Ambas as direções (usa |v|)
    Positive,   ///< Apenas v > 0 (onda s(z − v·t) com v > 0)
    Negative,   ///< Apenas v < 0 (onda s(z + |v|·t))
};

/**
 * @brief Converte o nome da direção (Python/Lua) para `PropagationDirection`.
 */
[[nodiscard]] inline PropagationDirection direction_from_string(std::string_view nome) {
    if (nome == "both") {
        return PropagationDirection::Both;
    }
    if (nome == "positive") {
        return PropagationDirection::Positive;
    }
    if (nome == "negative") {
        return PropagationDirection::Negative;
    }
    throw std::invalid_argument(
        "direction: direção desconhecida '" + std::string(nome) + "' (use 'both', 'positive' ou 'negative')");
}

namespace detail {

/**
 * @brief Índice de reflexão half-sample (mirror): a b c d | c b a b c d ...
 */
[[nodiscard]] inline std::size_t indice_reflexao(std::size_t idx, std::size_t n) noexcept {
    if (n <= 1) {
        return 0;
    }
    const std::size_t periodo = 2 * (n - 1);
    const std::size_t r = idx % periodo;
    return (r < n) ? r : (periodo - r);
}

/**
 * @brief Peso da banda de velocidade [v_min, v_max] com rampas de cosseno.
 *
 * Transição suave de largura `taper_ms` (m/s) abaixo de v_min e acima de v_max
 * evita descontinuidades na máscara que causariam ringing de Gibbs em (t, z).
 */
[[nodiscard]] inline double peso_banda_velocidade(double av, double v_min, double v_max,
                                                  double taper_ms) noexcept {
    if (av < v_min) {
        if (taper_ms <= 0.0 || av <= v_min - taper_ms) {
            return 0.0;
        }
        const double u = (av - (v_min - taper_ms)) / taper_ms;
        return 0.5 * (1.0 - std::cos(std::numbers::pi_v<double> * u));
    }
    if (std::isfinite(v_max) && av > v_max) {
        if (taper_ms <= 0.0 || av >= v_max + taper_ms) {
            return 0.0;
        }
        const double u = (av - v_max) / taper_ms;
        return 0.5 * (1.0 + std::cos(std::numbers::pi_v<double> * u));
    }
    return 1.0;
}

} // namespace detail

/**
 * @brief Filtro 2D f-k / dip-velocity em painel (tempo, canal).
 *
 * Transforma o painel d(t, z) para D(f, kx) via FFT 2D com extensão reflexiva
 * (mirror) em ambos os eixos até potências de 2 (N_t >= 2·n_times, N_z >= 2·n_channels),
 * aplica máscara real hermitiana na velocidade aparente v = −f/kx e retorna ao
 * domínio (t, z) via IFFT 2D.
 *
 * Como v(−f, −kx) = v(f, kx), a máscara real é hermitiana e a saída é estritamente
 * real, sem notches espectrais periódicos (Shragge et al., 2022).
 *
 * @tparam T Tipo de ponto flutuante
 * @param data Painel 2D row-major (n_times × n_channels) na unidade da modalidade
 * @param n_times Número de amostras temporais (>= 4)
 * @param n_channels Número de canais espaciais (>= 4)
 * @param sampling_rate_hz Taxa de amostragem temporal f_s [Hz] (> 0)
 * @param channel_spacing_m Espaçamento espacial Δz entre canais [m] (> 0)
 * @param v_min Velocidade aparente mínima preservada [m/s] (>= 0; rejeita ruído lento < v_min)
 * @param v_max Velocidade aparente máxima preservada [m/s] (> v_min; +inf = sem teto)
 * @param direction Direção de propagação (`Both`, `Positive` ou `Negative`)
 * @param velocity_taper_ms Largura da rampa de cosseno nas bordas de velocidade [m/s] (>= 0)
 * @param edge_taper Aplica taper de cosseno de 5% nas bordas temporais antes da reflexão
 * @return Painel filtrado (n_times × n_channels), mesma unidade da entrada
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> dip_velocity_filter_2d(std::span<const T> data,
                                                    std::size_t n_times,
                                                    std::size_t n_channels,
                                                    double sampling_rate_hz,
                                                    double channel_spacing_m,
                                                    double v_min,
                                                    double v_max,
                                                    PropagationDirection direction = PropagationDirection::Both,
                                                    double velocity_taper_ms = 50.0,
                                                    bool edge_taper = true) {
    if (n_times < 4 || n_channels < 4 || data.size() != n_times * n_channels) {
        throw std::invalid_argument("dip_velocity_filter_2d: data deve ter shape (n_times >= 4, n_channels >= 4)");
    }
    if (!(sampling_rate_hz > 0.0) || !std::isfinite(sampling_rate_hz)) {
        throw std::invalid_argument("dip_velocity_filter_2d: sampling_rate_hz deve ser finito e > 0");
    }
    if (!(channel_spacing_m > 0.0) || !std::isfinite(channel_spacing_m)) {
        throw std::invalid_argument("dip_velocity_filter_2d: channel_spacing_m deve ser finito e > 0");
    }
    if (!(v_min >= 0.0) || !std::isfinite(v_min)) {
        throw std::invalid_argument("dip_velocity_filter_2d: v_min deve ser finito e >= 0");
    }
    if (std::isnan(v_max) || v_max <= v_min) {
        throw std::invalid_argument("dip_velocity_filter_2d: v_max deve ser > v_min (finito ou +inf)");
    }
    if (!(velocity_taper_ms >= 0.0) || !std::isfinite(velocity_taper_ms)) {
        throw std::invalid_argument("dip_velocity_filter_2d: velocity_taper_ms deve ser finito e >= 0");
    }

    const std::size_t n_t_fft = std::bit_ceil(2 * n_times);
    const std::size_t n_z_fft = std::bit_ceil(2 * n_channels);

    // Taper temporal opcional de 5% nas extremidades para suavizar a emenda da reflexão.
    std::vector<T> entrada(data.begin(), data.end());
    if (edge_taper && n_times >= 8) {
        const std::size_t n_borda = std::max<std::size_t>(1, n_times / 20);
        for (std::size_t b = 0; b < n_borda; ++b) {
            const double u = static_cast<double>(b) / static_cast<double>(n_borda);
            const T ganho = static_cast<T>(0.5 * (1.0 - std::cos(std::numbers::pi_v<double> * u)));
            T* linha_ini = entrada.data() + b * n_channels;
            T* linha_fim = entrada.data() + (n_times - 1 - b) * n_channels;
            for (std::size_t z = 0; z < n_channels; ++z) {
                linha_ini[z] *= ganho;
                linha_fim[z] *= ganho;
            }
        }
    }

    std::vector<std::complex<T>> painel(n_t_fft * n_z_fft);
    for (std::size_t it = 0; it < n_t_fft; ++it) {
        const std::size_t t_src = detail::indice_reflexao(it, n_times);
        const T* origem = entrada.data() + t_src * n_channels;
        std::complex<T>* destino = painel.data() + it * n_z_fft;
        for (std::size_t iz = 0; iz < n_z_fft; ++iz) {
            const T v = origem[detail::indice_reflexao(iz, n_channels)];
            destino[iz] = std::complex<T>{std::isfinite(v) ? v : T{}, T{}};
        }
    }

    // FFT 2D: ao longo dos canais (linhas) e depois ao longo do tempo (colunas).
    for (std::size_t it = 0; it < n_t_fft; ++it) {
        std::vector<std::complex<T>> linha(painel.begin() + static_cast<std::ptrdiff_t>(it * n_z_fft),
                                           painel.begin() + static_cast<std::ptrdiff_t>((it + 1) * n_z_fft));
        alakoro::fft::fft<T>(linha, false);
        std::move(linha.begin(), linha.end(), painel.begin() + static_cast<std::ptrdiff_t>(it * n_z_fft));
    }
    {
        std::vector<std::complex<T>> coluna(n_t_fft);
        for (std::size_t iz = 0; iz < n_z_fft; ++iz) {
            for (std::size_t it = 0; it < n_t_fft; ++it) {
                coluna[it] = painel[it * n_z_fft + iz];
            }
            alakoro::fft::fft<T>(coluna, false);
            for (std::size_t it = 0; it < n_t_fft; ++it) {
                painel[it * n_z_fft + iz] = coluna[it];
            }
        }
    }

    // Aplica a máscara dip-velocity hermitiana no domínio (f, kx).
    const double df = sampling_rate_hz / static_cast<double>(n_t_fft);
    const double dkx = 1.0 / (static_cast<double>(n_z_fft) * channel_spacing_m);
    for (std::size_t it = 0; it < n_t_fft; ++it) {
        const double f = (it <= n_t_fft / 2)
            ? static_cast<double>(it) * df
            : static_cast<double>(static_cast<std::ptrdiff_t>(it) - static_cast<std::ptrdiff_t>(n_t_fft)) * df;
        for (std::size_t iz = 0; iz < n_z_fft; ++iz) {
            const double kx = (iz <= n_z_fft / 2)
                ? static_cast<double>(iz) * dkx
                : static_cast<double>(static_cast<std::ptrdiff_t>(iz) - static_cast<std::ptrdiff_t>(n_z_fft)) * dkx;

            double peso = 0.0;
            if (f == 0.0) {
                peso = (v_min == 0.0 && direction == PropagationDirection::Both) ? 1.0 : 0.0;
            } else if (kx == 0.0) {
                // Eventos horizontais no painel (|v| = ∞): só passam se v_max for infinito.
                if (direction == PropagationDirection::Both && !std::isfinite(v_max)) {
                    peso = 1.0;
                }
            } else {
                const double v = -f / kx;
                if (direction == PropagationDirection::Positive && v <= 0.0) {
                    peso = 0.0;
                } else if (direction == PropagationDirection::Negative && v >= 0.0) {
                    peso = 0.0;
                } else {
                    const double av = std::abs(v);
                    peso = detail::peso_banda_velocidade(av, v_min, v_max, velocity_taper_ms);
                }
            }
            painel[it * n_z_fft + iz] *= static_cast<T>(peso);
        }
    }

    // IFFT 2D (colunas + linhas) e recorte para o shape original.
    {
        std::vector<std::complex<T>> coluna(n_t_fft);
        for (std::size_t iz = 0; iz < n_z_fft; ++iz) {
            for (std::size_t it = 0; it < n_t_fft; ++it) {
                coluna[it] = painel[it * n_z_fft + iz];
            }
            alakoro::fft::fft<T>(coluna, true);
            for (std::size_t it = 0; it < n_t_fft; ++it) {
                painel[it * n_z_fft + iz] = coluna[it];
            }
        }
    }
    std::vector<T> saida(n_times * n_channels, T{});
    for (std::size_t it = 0; it < n_t_fft; ++it) {
        std::vector<std::complex<T>> linha(painel.begin() + static_cast<std::ptrdiff_t>(it * n_z_fft),
                                           painel.begin() + static_cast<std::ptrdiff_t>((it + 1) * n_z_fft));
        alakoro::fft::fft<T>(linha, true);
        if (it < n_times) {
            T* destino = saida.data() + it * n_channels;
            for (std::size_t iz = 0; iz < n_channels; ++iz) {
                destino[iz] = linha[iz].real();
            }
        }
    }
    return saida;
}

} // namespace alakoro::filters
