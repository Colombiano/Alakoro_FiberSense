/**
 * @file fracture_pressure.hpp
 * @brief Detecção de FIP (fracture initiation pressure) por ajuste linear
 *        por partes de P_downhole × Q_injeção (auditoria F-03, Fase 9 / CL-12).
 *
 * Header-only, C++20, STL puro. A FIP é o "joelho" da quebra de inclinação
 * da curva pressão × vazão medida durante o breakdown/iniciação de fratura:
 * antes do joelho a reta descreve a resposta elástica do poço; depois, a
 * propagação hidráulica. Estimamos o joelho por ajuste de mínimos
 * quadrados com dois segmentos retos independentes, variando o split por
 * somas prefixo (O(1) por candidato, O(n) no total).
 *
 * / Piecewise-linear (2-segment) least-squares fit of downhole pressure vs
 * injection rate; the slope-break knee is the fracture initiation pressure
 * (FIP). Prefix sums make every candidate split O(1), O(n) overall.
 *
 * Recursos C++20: concepts (FloatingPoint), std::span views (zero-copy),
 * if constexpr, retorno por valor (NRVO/move), guards via validation.hpp.
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace alakoro {
namespace frac_pressure {

/**
 * @brief Resultado da detecção de FIP.
 *
 * Campos em unidades do SI de engenharia de petróleo: pressão [MPa] e
 * vazão [m³/min]. Todos os valores são finitos quando a função retorna.
 *
 * / FIP detection result. All fields are finite on successful return.
 */
template <FloatingPoint T>
struct ResultadoFIP {
    T fip_mpa;              ///< Pressão no joelho [MPa] (média das ordenadas das duas retas em x_joelho).
    T vazao_joelho_m3_min;  ///< Vazão no joelho [m³/min] (média das vazões vizinhas ao split ótimo).
    T sse_total;            ///< Soma dos erros² do ajuste de 2 segmentos (mesma unidade² de y).
    T r2_ajuste;            ///< Qualidade do ajuste de 2 segmentos: 1 − sse_2seg/sst_total.
    T confianca;            ///< 0..1 — redução de SSE relativa ao ajuste de linha única (saturada).
};

namespace detail {

/**
 * @brief Ajuste de reta y = a + b·x por mínimos quadrados sobre somas acumuladas.
 *
 * @param m    Número de pontos do segmento.
 * @param sx   Soma de x.
 * @param sy   Soma de y.
 * @param sxx  Soma de x².
 * @param sxy  Soma de x·y.
 * @param syy  Soma de y².
 * @returns Intercepto `a`, inclinação `b` e SSE do segmento.
 *
 * Se o denominador é quase nulo (segmento ~vertical em x, variança nula),
 * assume b = 0 e a = ȳ, ainda reportando a SSE corretamente. / If the
 * denominator is near-zero, falls back to b = 0, a = mean(y).
 */
template <FloatingPoint T>
struct RetaAjustada {
    T a;
    T b;
    T sse;
};

template <FloatingPoint T>
inline RetaAjustada<T> ajustar_reta(std::size_t m, T sx, T sy, T sxx, T sxy, T syy) {
    const T fm = static_cast<T>(m);
    const T denom = fm * sxx - sx * sx;
    const T escala = fm * sxx + sx * sx + static_cast<T>(1e-30);
    T a, b;
    if (std::abs(denom) < static_cast<T>(1e-12) * escala) {
        // Segmento degenerado: x ~ constante. Reta horizontal na média.
        b = T{0};
        a = sy / fm;
    } else {
        b = (fm * sxy - sx * sy) / denom;
        a = (sy - b * sx) / fm;
    }
    // SSE = Σ(y − a − b·x)² expandida em somas acumuladas.
    const T sse = syy - T{2} * a * sy - T{2} * b * sxy +
                  fm * a * a + T{2} * a * b * sx + b * b * sxx;
    return {a, b, std::max<T>(sse, T{0})};
}

} // namespace detail

/**
 * @brief Detecta a FIP como o joelho de uma quebra de inclinação P × Q.
 *
 * Varre todos os splits candidatos s ∈ [min_pontos, n − min_pontos] e ajusta
 * duas retas independentes (mínimos quadrados) nos segmentos [0, s) e
 * [s, n). Usamos somas prefixo de x, y, x², x·y e y² para obter O(1) por
 * candidato (O(n) no total). O joelho ótimo é o split de menor SSE total.
 *
 * A ordenada no joelho (`fip_mpa`) é a **média das ordenadas das duas retas
 * ajustadas** avaliadas em x_joelho; a abscissa (`vazao_joelho_m3_min`) é a
 * média aritmética das vazões das duas amostras vizinhas ao split
 * (vazao[s−1] e vazao[s]). Se as duas retas forem quase paralelas
 * (|b1 − b2| abaixo de eps relativo), o joelho é fisicamente fraco, mas o
 * resultado ainda é reportado — a `confianca` tende a ficar baixa nesse
 * caso (a SSE do ajuste de 2 segmentos se aproxima da de linha única).
 *
 * @param pressao_mpa       Ordenadas y (pressão downhole [MPa]).
 * @param vazao_m3_min      Abscissas x (vazão de injeção [m³/min]).
 * @param min_pontos_segmento Mínimo de pontos por segmento (>= 2, padrão 5).
 *
 * @returns ResultadoFIP preenchido por valor (NRVO/move).
 *
 * @throws std::invalid_argument Se os spans tiverem tamanhos diferentes,
 *         se min_pontos_segmento < 2, se n < 2·min_pontos + 1 ou se
 *         qualquer amostra for NaN/±Inf (require_finite_data).
 *
 * / Scans every candidate knee split via prefix sums and returns the
 * two-segment least-squares fit with minimum total SSE. The knee pressure
 * is the average of both fitted lines evaluated at the knee flow rate.
 * Confidence = clip(1 − sse_2seg/sse_1line, 0, 1); if the single-line SSE
 * is ~0, confidence is 1.
 */
template <FloatingPoint T>
[[nodiscard]] ResultadoFIP<T> detect_fip(std::span<const T> pressao_mpa,
                                         std::span<const T> vazao_m3_min,
                                         std::size_t min_pontos_segmento = 5) {
    constexpr std::string_view fn = "frac_pressure::detect_fip";
    if (pressao_mpa.size() != vazao_m3_min.size()) {
        throw std::invalid_argument(
            std::string(fn) + ": pressao_mpa e vazao_m3_min devem ter o mesmo tamanho");
    }
    if (min_pontos_segmento < 2) {
        throw std::invalid_argument(
            std::string(fn) + ": min_pontos_segmento deve ser >= 2");
    }
    const std::size_t n = pressao_mpa.size();
    if (n < 2 * min_pontos_segmento + 1) {
        throw std::invalid_argument(
            std::string(fn) + ": numero de pontos insuficiente (n < 2*min_pontos_segmento + 1)");
    }
    validation::require_finite_data(pressao_mpa, fn);
    validation::require_finite_data(vazao_m3_min, fn);

    // Somas prefixo: índice i guarda a soma das amostras [0, i).
    std::vector<T> pre_x(n + 1, T{0}), pre_y(n + 1, T{0});
    std::vector<T> pre_xx(n + 1, T{0}), pre_xy(n + 1, T{0}), pre_yy(n + 1, T{0});
    for (std::size_t i = 0; i < n; ++i) {
        const T x = vazao_m3_min[i];
        const T y = pressao_mpa[i];
        pre_x[i + 1] = pre_x[i] + x;
        pre_y[i + 1] = pre_y[i] + y;
        pre_xx[i + 1] = pre_xx[i] + x * x;
        pre_xy[i + 1] = pre_xy[i] + x * y;
        pre_yy[i + 1] = pre_yy[i] + y * y;
    }

    auto seg = [&](std::size_t lo, std::size_t hi, auto& out_sx, auto& out_sy,
                   auto& out_sxx, auto& out_sxy, auto& out_syy) {
        out_sx = pre_x[hi] - pre_x[lo];
        out_sy = pre_y[hi] - pre_y[lo];
        out_sxx = pre_xx[hi] - pre_xx[lo];
        out_sxy = pre_xy[hi] - pre_xy[lo];
        out_syy = pre_yy[hi] - pre_yy[lo];
    };

    // Varredura do split ótimo (menor SSE total dos dois segmentos).
    T melhor_sse = std::numeric_limits<T>::infinity();
    std::size_t melhor_split = min_pontos_segmento;
    detail::RetaAjustada<T> reta1{T{0}, T{0}, T{0}}, reta2{T{0}, T{0}, T{0}};
    for (std::size_t s = min_pontos_segmento; s + min_pontos_segmento <= n; ++s) {
        T sx1, sy1, sxx1, sxy1, syy1, sx2, sy2, sxx2, sxy2, syy2;
        seg(0, s, sx1, sy1, sxx1, sxy1, syy1);
        seg(s, n, sx2, sy2, sxx2, sxy2, syy2);
        const auto r1 = detail::ajustar_reta(s, sx1, sy1, sxx1, sxy1, syy1);
        const auto r2 = detail::ajustar_reta(n - s, sx2, sy2, sxx2, sxy2, syy2);
        const T sse = r1.sse + r2.sse;
        if (sse < melhor_sse) {
            melhor_sse = sse;
            melhor_split = s;
            reta1 = r1;
            reta2 = r2;
        }
    }

    // Abscissa do joelho: média das vazões vizinhas ao split ótimo.
    const T x_joelho = (vazao_m3_min[melhor_split - 1] + vazao_m3_min[melhor_split]) / T{2};
    // Ordenada do joelho: média das ordenadas das duas retas em x_joelho.
    // (Se as retas forem quase paralelas o joelho é fraco, mas reportamos
    // mesmo assim — a confiança reflete a fraca redução de SSE.)
    const T y1 = reta1.a + reta1.b * x_joelho;
    const T y2 = reta2.a + reta2.b * x_joelho;
    const T fip = (y1 + y2) / T{2};

    // Estatísticas globais para confiança e R².
    const T sx_t = pre_x[n], sy_t = pre_y[n], sxx_t = pre_xx[n], sxy_t = pre_xy[n],
            syy_t = pre_yy[n];
    const auto linha_unica = detail::ajustar_reta(n, sx_t, sy_t, sxx_t, sxy_t, syy_t);
    const T media_y = sy_t / static_cast<T>(n);
    const T sst = std::max<T>(syy_t - static_cast<T>(n) * media_y * media_y, T{0});

    constexpr T eps = std::numeric_limits<T>::epsilon() * T{64};
    T r2;
    if (sst <= eps * std::max<T>(syy_t, T{1})) {
        r2 = T{1}; // y ~ constante: qualquer ajuste é perfeito por convenção.
    } else {
        r2 = T{1} - melhor_sse / sst;
    }

    T confianca;
    const T sse1_ref = std::max<T>(linha_unica.sse, T{0});
    if (sse1_ref <= eps * std::max<T>(syy_t, T{1})) {
        confianca = T{1}; // linha única já explica tudo: quebra indetectável.
    } else {
        confianca = std::clamp(T{1} - melhor_sse / sse1_ref, T{0}, T{1});
    }

    return ResultadoFIP<T>{fip, x_joelho, melhor_sse, r2, confianca};
}

} // namespace frac_pressure
} // namespace alakoro
