/**
 * @file adaptive.hpp
 * @brief Filtros adaptativos e compensação de hardware para DAS/DTS/DSS.
 *
 * Recursos C++20:
 *   - concepts (FloatingPoint)
 *   - std::span views (zero-copy)
 *   - templates para precisão float/double
 *   - enum class + dispatch em tempo de compilação (if constexpr)
 *   - move semantics na devolução de buffers proprietários
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/fft.hpp"
#include "alakoro/validation.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace alakoro::adaptive {

/**
 * @brief Método de compensação de gauge length.
 */
enum class GaugeMethod {
    Tikhonov,   ///< Deconvolução regularizada de Tikhonov no domínio espectral (padrão)
    Unsharp,    ///< Realce ad-hoc legado: y + λ·(y − média móvel local)
};

/**
 * @brief Converte o nome do método (Python/Lua) para `GaugeMethod`.
 */
[[nodiscard]] inline GaugeMethod gauge_method_from_string(std::string_view nome) {
    if (nome == "tikhonov") {
        return GaugeMethod::Tikhonov;
    }
    if (nome == "unsharp") {
        return GaugeMethod::Unsharp;
    }
    throw std::invalid_argument(
        "gauge_method: método desconhecido '" + std::string(nome) + "' (use 'tikhonov' ou 'unsharp')");
}

/**
 * @brief Deconvolução espacial de Tikhonov do filtro de gauge length (média móvel boxcar).
 *
 * O interrogador φ-OTDR mede a média espacial da deformação sobre a base L_G:
 *   y = A x,  (A x)_i = (1/M) Σ_{k=0}^{M-1} x_{i + k − (M−1)/2},  M = round(L_G / Δz)
 *
 * Resolve o problema inverso regularizado (mínimos quadrados com Tikhonov):
 *   min_x ||A x − y||² + λ ||D_p x||²,   p ∈ {0, 1, 2}
 *
 * No domínio da frequência espacial (FFT radix-2 com extensão reflexiva simétrica
 * nas bordas, preservando DC e evitando degraus artificiais), a solução é:
 *   X(θ) = conj(H(θ)) / (|H(θ)|² + λ·|L_p(θ)|²) · Y(θ)
 * onde H(θ) = [sin(Mθ/2)/(M·sin(θ/2))]·exp(−iθ(M−1)/2) é a resposta 2π-periódica
 * e hermitiana do boxcar de M amostras (par ou ímpar), |L_0|² = 1,
 * |L_1|² = 2(1−cos θ) e |L_2|² = 4(1−cos θ)².
 *
 * Nos nulos espectrais do gauge (θ = 2πm/M, λ_min = L_G), H(θ) = 0 mas
 * |L_p(θ)|² > 0 (para p ≥ 1), de modo que o ganho tende a zero em vez de
 * amplificar ruído (Dean, Cuny & Hartog, 2017; Shragge et al., 2022).
 *
 * LIMITE FÍSICO: componentes espaciais com |k_x| > 2π/L_G (estruturas muito
 * menores que L_G) não são recuperáveis de forma confiável; λ controla o
 * compromisso entre fidelidade na banda passante e suavidade fora dela.
 * λ é adimensional na grade de canais (relativo a passos de Δz).
 *
 * @tparam T Tipo de ponto flutuante
 * @param data Dados 2D row-major (n_times × n_channels) na unidade da modalidade
 * @param n_times Número de amostras temporais
 * @param n_channels Número de canais espaciais (>= 3)
 * @param gauge_length_m Comprimento gauge L_G [m] (>= 0; <= Δz retorna cópia)
 * @param channel_spacing_m Espaçamento espacial Δz entre canais [m] (> 0)
 * @param regularization Peso λ >= 0 da regularização de Tikhonov (padrão: 0.3)
 * @param diff_order Ordem p do operador de suavização: 0 (Wiener), 1 (padrão) ou 2
 * @return Dados deconvolveidos (mesmo shape e unidade de `data`)
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> gauge_length_deconvolve_tikhonov(std::span<const T> data,
                                                              std::size_t n_times,
                                                              std::size_t n_channels,
                                                              double gauge_length_m,
                                                              double channel_spacing_m,
                                                              double regularization = 0.3,
                                                              int diff_order = 1) {
    if (n_channels < 3 || n_times == 0 || data.size() != n_times * n_channels) {
        throw std::invalid_argument("gauge_length_deconvolve_tikhonov: data deve ter shape (n_times >= 1, n_channels >= 3)");
    }
    if (!(channel_spacing_m > 0.0) || !std::isfinite(channel_spacing_m)) {
        throw std::invalid_argument("gauge_length_deconvolve_tikhonov: channel_spacing_m deve ser finito e > 0");
    }
    if (!(gauge_length_m >= 0.0) || !std::isfinite(gauge_length_m)) {
        throw std::invalid_argument("gauge_length_deconvolve_tikhonov: gauge_length_m deve ser finito e >= 0");
    }
    if (!(regularization >= 0.0) || !std::isfinite(regularization)) {
        throw std::invalid_argument("gauge_length_deconvolve_tikhonov: regularization deve ser finita e >= 0");
    }
    if (diff_order < 0 || diff_order > 2) {
        throw std::invalid_argument("gauge_length_deconvolve_tikhonov: diff_order deve ser 0, 1 ou 2");
    }

    std::vector<T> copia(data.begin(), data.end());
    if (gauge_length_m <= channel_spacing_m) {
        return copia;
    }
    const std::size_t M = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(gauge_length_m / channel_spacing_m)));
    if (M <= 1) {
        return copia;
    }

    std::size_t n_fft = 1;
    while (n_fft < 2 * n_channels) {
        n_fft <<= 1;
    }

    // Índices de reflexão simétrica nas bordas (a b c d | c b a b c d ...).
    std::vector<std::size_t> indice_espelhado(n_fft);
    const std::size_t periodo_reflexao = 2 * (n_channels - 1);
    for (std::size_t j = 0; j < n_fft; ++j) {
        const std::size_t r = j % periodo_reflexao;
        indice_espelhado[j] = (r < n_channels) ? r : (periodo_reflexao - r);
    }

    // Pré-computa o filtro de Tikhonov W(θ) = conj(H)/( |H|² + λ·|L_p|² ).
    // Para a janela centrada [i − M/2, i + M/2 − 1] (convenção uniform_filter1d),
    // H(θ) = [sin(Mθ/2)/(M·sin(θ/2))]·exp(−iθ·(M mod 2 == 0 ? 1/2 : 0)) é
    // 2π-periódica e hermitiana (H(−θ) = conj(H(θ))) para M par ou ímpar.
    std::vector<std::complex<T>> filtro(n_fft);
    const double inv_M = 1.0 / static_cast<double>(M);
    const double fase_por_theta = (M % 2 == 0) ? -0.5 : 0.0;
    for (std::size_t j = 0; j < n_fft; ++j) {
        const double theta = 2.0 * std::numbers::pi_v<double> * static_cast<double>(j) / static_cast<double>(n_fft);
        const double seno_meio = std::sin(0.5 * theta);
        std::complex<T> h{1.0, 0.0};
        if (std::abs(seno_meio) > 1.0e-12) {
            const T amp = static_cast<T>(std::sin(0.5 * static_cast<double>(M) * theta) * inv_M / seno_meio);
            const double fase = fase_por_theta * theta;
            h = amp * std::complex<T>{static_cast<T>(std::cos(fase)), static_cast<T>(std::sin(fase))};
        }
        const double um_menos_cos = 2.0 * seno_meio * seno_meio;
        double l2 = 1.0;
        if (diff_order == 1) {
            l2 = um_menos_cos;
        } else if (diff_order == 2) {
            l2 = um_menos_cos * um_menos_cos;
        }
        const double denom = std::norm(h) + regularization * l2;
        filtro[j] = (denom > 1.0e-18) ? (std::conj(h) / static_cast<T>(denom)) : std::complex<T>{};
    }

    std::vector<T> saida(n_times * n_channels, T{});
    std::vector<std::complex<T>> linha(n_fft);
    for (std::size_t t = 0; t < n_times; ++t) {
        const T* origem = data.data() + t * n_channels;
        for (std::size_t j = 0; j < n_fft; ++j) {
            const T v = origem[indice_espelhado[j]];
            linha[j] = std::complex<T>{std::isfinite(v) ? v : T{}, T{}};
        }
        alakoro::fft::fft<T>(linha, false);
        for (std::size_t j = 0; j < n_fft; ++j) {
            linha[j] *= filtro[j];
        }
        alakoro::fft::fft<T>(linha, true);
        T* destino = saida.data() + t * n_channels;
        for (std::size_t c = 0; c < n_channels; ++c) {
            destino[c] = linha[c].real();
        }
    }
    return saida;
}

/**
 * @brief Compensação de gauge length (Tikhonov regularizado por padrão; Unsharp legado opcional).
 *
 * O gauge length do interrogador age como uma média móvel espacial passa-baixa
 * de largura L_G, suavizando variações ao longo do poço e limitando a resolução
 * espacial efetiva a ≈ L_G. O método padrão (`GaugeMethod::Tikhonov`) resolve a
 * deconvolução regularizada no domínio espectral; `GaugeMethod::Unsharp` mantém
 * o realce ad-hoc legado `y + λ·(y − média_local)` para comparação.
 *
 * @tparam T Tipo de ponto flutuante
 * @param data Dados 2D contíguos (n_times × n_channels)
 * @param n_times Número de amostras temporais
 * @param n_channels Número de canais
 * @param gauge_length_m Comprimento gauge do interrogador [m] (>= 0)
 * @param channel_spacing_m Espaçamento entre canais [m] (> 0)
 * @param regularization Fator de regularização (padrão: 0.3)
 * @param method Método de compensação (`GaugeMethod::Tikhonov` padrão ou `Unsharp`)
 * @param diff_order Ordem da derivada de suavização no Tikhonov (0, 1 ou 2; padrão 1)
 * @return Dados compensados
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> gauge_length_compensation(std::span<const T> data,
                                                       std::size_t n_times,
                                                       std::size_t n_channels,
                                                       double gauge_length_m,
                                                       double channel_spacing_m,
                                                       double regularization = 0.3,
                                                       GaugeMethod method = GaugeMethod::Tikhonov,
                                                       int diff_order = 1) {
    if (method == GaugeMethod::Tikhonov) {
        return gauge_length_deconvolve_tikhonov(
            data, n_times, n_channels, gauge_length_m, channel_spacing_m, regularization, diff_order);
    }
    if (n_channels < 3 || n_times == 0 || data.size() != n_times * n_channels) {
        throw std::invalid_argument("gauge_length_compensation: data deve ter shape (n_times >= 1, n_channels >= 3)");
    }
    if (!(channel_spacing_m > 0.0) || !std::isfinite(channel_spacing_m)) {
        throw std::invalid_argument("gauge_length_compensation: channel_spacing_m deve ser finito e > 0");
    }
    if (!(gauge_length_m >= 0.0) || !std::isfinite(gauge_length_m)) {
        throw std::invalid_argument("gauge_length_compensation: gauge_length_m deve ser finito e >= 0");
    }
    if (!(regularization >= 0.0) || !std::isfinite(regularization)) {
        throw std::invalid_argument("gauge_length_compensation: regularization deve ser finita e >= 0");
    }

    // Caminho legado (unsharp mask), com clamp de janela corrigido para n_channels pares.
    std::size_t L = static_cast<std::size_t>(std::max(1.0, std::round(gauge_length_m / channel_spacing_m)));
    if (L > n_channels) {
        L = n_channels;
    }
    if (L % 2 == 0 && L < n_channels) {
        L += 1;
    }

    // Caminho legado (unsharp mask): sanitiza não finitos para zero antes da média local.
    std::vector<T> clean(data.size());
    validation::sanitize_nonfinite_to_zero(data, clean);
    std::vector<T> result(n_times * n_channels);

    for (std::size_t t = 0; t < n_times; ++t) {
        for (std::size_t c = 0; c < n_channels; ++c) {
            const std::size_t half = L / 2;
            const std::size_t start = (c < half) ? 0 : (c - half);
            const std::size_t end = std::min(c + half + 1, n_channels);

            T local_mean = T{};
            for (std::size_t cc = start; cc < end; ++cc) {
                local_mean += clean[t * n_channels + cc];
            }
            local_mean /= static_cast<T>(end - start);

            const T value = clean[t * n_channels + c];
            result[t * n_channels + c] = value + static_cast<T>(regularization) * (value - local_mean);
        }
    }

    return result;
}

/**
 * @brief Filtro adaptativo LMS (Least Mean Squares).
 *
 * Cancela interferência presente em um sinal de referência usando o algoritmo
 * LMS de Widrow-Hoff. Útil para remover ruído periódico conhecido (bombas,
 * compressores, etc.) de canais DAS.
 *
 * @tparam T Tipo de ponto flutuante
 * @param primary Sinal primário (com ruído desejado)
 * @param reference Sinal de referência (ruído correlacionado)
 * @param mu Passo de adaptação
 * @param filter_order Ordem do filtro adaptativo
 * @return Par {sinal_filtrado, erro}
 */
template <FloatingPoint T>
std::pair<std::vector<T>, std::vector<T>> lms_filter(std::span<const T> primary,
                                                      std::span<const T> reference,
                                                      double mu,
                                                      std::size_t filter_order) {
    if (primary.size() != reference.size()) {
        throw std::invalid_argument("primary e reference devem ter o mesmo tamanho");
    }
    validation::require_positive_finite(mu, "lms_filter: mu");
    validation::require_finite_data<T>(primary, "lms_filter: primary");
    validation::require_finite_data<T>(reference, "lms_filter: reference");
    if (filter_order == 0 || filter_order > primary.size()) {
        throw std::invalid_argument("filter_order inválido");
    }

    const std::size_t n = primary.size();
    std::vector<T> weights(filter_order, T{});
    std::vector<T> filtered(n, T{});
    std::vector<T> error(n, T{});

    for (std::size_t i = filter_order; i < n; ++i) {
        // Vetor de entrada de referência (atrasos)
        std::vector<T> x(filter_order);
        for (std::size_t j = 0; j < filter_order; ++j) {
            x[j] = reference[i - j];
        }

        // Saída do filtro
        T y = T{};
        for (std::size_t j = 0; j < filter_order; ++j) {
            y += weights[j] * x[j];
        }

        T e = primary[i] - y;
        filtered[i] = y;
        error[i] = e;

        // Atualização LMS
        for (std::size_t j = 0; j < filter_order; ++j) {
            weights[j] += static_cast<T>(mu) * e * x[j];
        }
    }

    return {filtered, error};
}

/**
 * @brief Filtro adaptativo RLS (Recursive Least Squares).
 *
 * Versão recursiva de mínimos quadrados com matriz de correlação inversa.
 * Converge mais rápido que LMS mas com maior custo computacional.
 *
 * @tparam T Tipo de ponto flutuante
 * @param primary Sinal primário
 * @param reference Sinal de referência
 * @param lambda_ Fator de esquecimento (0 < lambda <= 1)
 * @param delta Valor inicial da diagonal da matriz P (> 0)
 * @param filter_order Ordem do filtro
 * @return Par {sinal_filtrado, erro}
 */
template <FloatingPoint T>
std::pair<std::vector<T>, std::vector<T>> rls_filter(std::span<const T> primary,
                                                      std::span<const T> reference,
                                                      double lambda_,
                                                      double delta,
                                                      std::size_t filter_order) {
    if (primary.size() != reference.size()) {
        throw std::invalid_argument("primary e reference devem ter o mesmo tamanho");
    }
    if (!(lambda_ > 0.0 && lambda_ <= 1.0)) {
        throw std::invalid_argument("lambda deve ser finito e estar em (0, 1]");
    }
    validation::require_positive_finite(delta, "rls_filter: delta");
    validation::require_finite_data<T>(primary, "rls_filter: primary");
    validation::require_finite_data<T>(reference, "rls_filter: reference");
    if (filter_order == 0 || filter_order > primary.size()) {
        throw std::invalid_argument("filter_order inválido");
    }

    const std::size_t n = primary.size();
    std::vector<T> weights(filter_order, T{});
    std::vector<T> filtered(n, T{});
    std::vector<T> error(n, T{});

    // Matriz de correlação inversa P = delta^-1 * I
    std::vector<T> P(filter_order * filter_order, T{});
    for (std::size_t i = 0; i < filter_order; ++i) {
        P[i * filter_order + i] = static_cast<T>(1.0 / delta);
    }

    for (std::size_t i = filter_order; i < n; ++i) {
        std::vector<T> x(filter_order);
        for (std::size_t j = 0; j < filter_order; ++j) {
            x[j] = reference[i - j];
        }

        // g = P * x / (lambda + x^T * P * x)
        std::vector<T> Px(filter_order);
        for (std::size_t j = 0; j < filter_order; ++j) {
            T sum = T{};
            for (std::size_t k = 0; k < filter_order; ++k) {
                sum += P[j * filter_order + k] * x[k];
            }
            Px[j] = sum;
        }

        T xTPx = T{};
        for (std::size_t j = 0; j < filter_order; ++j) {
            xTPx += x[j] * Px[j];
        }
        T denom = static_cast<T>(lambda_) + xTPx;
        if (!(denom > T{}) || !std::isfinite(denom)) {
            throw std::runtime_error("rls_filter: denominador singular ou nao finito");
        }

        std::vector<T> g(filter_order);
        for (std::size_t j = 0; j < filter_order; ++j) {
            g[j] = Px[j] / denom;
        }

        // y = w^T * x
        T y = T{};
        for (std::size_t j = 0; j < filter_order; ++j) {
            y += weights[j] * x[j];
        }

        T e = primary[i] - y;
        filtered[i] = y;
        error[i] = e;

        // Atualização dos pesos
        for (std::size_t j = 0; j < filter_order; ++j) {
            weights[j] += g[j] * e;
        }

        // Atualização de P: P = (P - g * x^T * P) / lambda
        std::vector<T> gxT_P(filter_order * filter_order, T{});
        for (std::size_t j = 0; j < filter_order; ++j) {
            for (std::size_t k = 0; k < filter_order; ++k) {
                gxT_P[j * filter_order + k] = g[j] * Px[k];
            }
        }

        for (std::size_t j = 0; j < filter_order; ++j) {
            for (std::size_t k = 0; k < filter_order; ++k) {
                P[j * filter_order + k] = (P[j * filter_order + k] - gxT_P[j * filter_order + k]) / static_cast<T>(lambda_);
            }
        }
    }

    return {filtered, error};
}

/**
 * @brief Aplica LMS canal-a-canal em dados 2D.
 *
 * Usa o canal vizinho à direita como referência para cada canal.
 */
template <FloatingPoint T>
std::vector<T> lms_filter_2d(std::span<const T> data,
                             std::size_t n_times,
                             std::size_t n_channels,
                             double mu,
                             std::size_t filter_order) {
    validation::require_positive_finite(mu, "lms_filter_2d: mu");
    validation::require_valid_2d<T>(data, n_times, n_channels, "lms_filter_2d");
    std::vector<T> result(n_times * n_channels);

    for (std::size_t c = 0; c < n_channels; ++c) {
        std::size_t ref_c = (c + 1) % n_channels;
        std::vector<T> primary(n_times), reference(n_times);
        for (std::size_t t = 0; t < n_times; ++t) {
            primary[t] = data[t * n_channels + c];
            reference[t] = data[t * n_channels + ref_c];
        }

        auto [filtered, error] = lms_filter(
            std::span<const T>(primary),
            std::span<const T>(reference),
            mu, filter_order);

        for (std::size_t t = 0; t < n_times; ++t) {
            result[t * n_channels + c] = error[t];
        }
    }

    return result;
}

/**
 * @brief Aplica RLS canal-a-canal em dados 2D.
 */
template <FloatingPoint T>
std::vector<T> rls_filter_2d(std::span<const T> data,
                             std::size_t n_times,
                             std::size_t n_channels,
                             double lambda_,
                             double delta,
                             std::size_t filter_order) {
    if (!(lambda_ > 0.0 && lambda_ <= 1.0)) {
        throw std::invalid_argument("lambda deve ser finito e estar em (0, 1]");
    }
    validation::require_positive_finite(delta, "rls_filter_2d: delta");
    validation::require_valid_2d<T>(data, n_times, n_channels, "rls_filter_2d");
    std::vector<T> result(n_times * n_channels);

    for (std::size_t c = 0; c < n_channels; ++c) {
        std::size_t ref_c = (c + 1) % n_channels;
        std::vector<T> primary(n_times), reference(n_times);
        for (std::size_t t = 0; t < n_times; ++t) {
            primary[t] = data[t * n_channels + c];
            reference[t] = data[t * n_channels + ref_c];
        }

        auto [filtered, error] = rls_filter(
            std::span<const T>(primary),
            std::span<const T>(reference),
            lambda_, delta, filter_order);

        for (std::size_t t = 0; t < n_times; ++t) {
            result[t * n_channels + c] = error[t];
        }
    }

    return result;
}

} // namespace alakoro::adaptive
