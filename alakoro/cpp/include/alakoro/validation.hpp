/**
 * @file validation.hpp
 * @brief Guardas C++20 de finitude (NaN/Inf), shape e parâmetros escalares (CL-01 / J-03).
 *
 * Centraliza verificações explícitas para os processadores C++ públicos:
 * entradas com NaN/Inf ou parâmetros não finitos lançam `std::invalid_argument`
 * com mensagem clara (traduzida para `ValueError` pelo pybind11), evitando
 * propagação silenciosa de NaN em estados recursivos, decomposições e estatísticas.
 *
 * Recursos C++20:
 *   - concepts (FloatingPoint)
 *   - std::span views (zero-copy)
 *   - std::string_view para nome da função/parâmetro sem alocação no caminho feliz
 */

#pragma once

#include "alakoro/concepts.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace alakoro::validation {

/**
 * @brief Exige parâmetro escalar finito e estritamente positivo (> 0).
 */
inline void require_positive_finite(double valor, std::string_view nome) {
    if (!(valor > 0.0) || !std::isfinite(valor)) {
        throw std::invalid_argument(std::string(nome) + " deve ser finito e > 0");
    }
}

/**
 * @brief Exige parâmetro escalar finito e não negativo (>= 0).
 */
inline void require_nonnegative_finite(double valor, std::string_view nome) {
    if (!(valor >= 0.0) || !std::isfinite(valor)) {
        throw std::invalid_argument(std::string(nome) + " deve ser finito e >= 0");
    }
}

/**
 * @brief Exige parâmetro escalar finito.
 */
inline void require_finite_param(double valor, std::string_view nome) {
    if (!std::isfinite(valor)) {
        throw std::invalid_argument(std::string(nome) + " deve ser finito (sem NaN/Inf)");
    }
}

/**
 * @brief Exige `size == n_times * n_channels` (sem overflow na multiplicação).
 */
inline void require_shape(std::size_t size, std::size_t n_times, std::size_t n_channels,
                          std::string_view fn) {
    if (n_times != 0 && n_channels > static_cast<std::size_t>(-1) / n_times) {
        throw std::invalid_argument(std::string(fn) + ": shape 2D overflow");
    }
    if (size != n_times * n_channels) {
        throw std::invalid_argument(
            std::string(fn) + ": tamanho do buffer difere de n_times * n_channels");
    }
}

/**
 * @brief Exige que todas as amostras sejam finitas (sem NaN nem ±Inf).
 *
 * @throws std::invalid_argument Com o nome da função e o índice flat do primeiro
 *         valor não finito encontrado.
 */
template <NumericScalar T>
inline void require_finite_data(std::span<const T> data, std::string_view fn) {
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (!std::isfinite(data[i])) {
            throw std::invalid_argument(
                std::string(fn) + ": dados contem NaN/Inf no indice " + std::to_string(i));
        }
    }
}

/**
 * @brief Valida shape 2D e finitude de todos os elementos em uma única chamada.
 */
template <NumericScalar T>
inline void require_valid_2d(std::span<const T> data, std::size_t n_times,
                             std::size_t n_channels, std::string_view fn) {
    require_shape(data.size(), n_times, n_channels, fn);
    require_finite_data(data, fn);
}

/**
 * @brief Copia `src` para `dst` substituindo NaN/Inf por `T{0}` (uso interno).
 *
 * Usado por motores que já registram canais inválidos em quality_flags antes de
 * chamar filtros que exigem dados finitos (ex.: `InferenceEngine`).
 */
template <NumericScalar T>
inline void sanitize_nonfinite_to_zero(std::span<const T> src, std::span<T> dst) {
    const std::size_t n = (src.size() < dst.size()) ? src.size() : dst.size();
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = std::isfinite(src[i]) ? src[i] : T{};
    }
}

/**
 * @brief Sobrecarga que redimensiona `dst` para `src.size()` antes de copiar.
 */
template <NumericScalar T>
inline void sanitize_nonfinite_to_zero(std::span<const T> src, std::vector<T>& dst) {
    dst.resize(src.size());
    sanitize_nonfinite_to_zero<T>(src, std::span<T>(dst));
}

} // namespace alakoro::validation
