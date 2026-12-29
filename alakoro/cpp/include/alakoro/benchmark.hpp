/**
 * @file benchmark.hpp
 * @brief Cronômetro RAII move-only e estatísticas de benchmark (C++20, STL puro).
 *
 * Suporte ao módulo de benchmark fotogramétrico da Fase 6 (heritage):
 * medir etapas do pipeline (COLMAP CPU vs CUDA, ODM CPU vs GPU) com
 * repetições e relatório de tempos médios/desvio/speedup.
 *
 * Recursos C++20:
 *   - metaprogramação de unidades de tempo com `std::ratio` (Segundos,
 *     Milissegundos, Minutos) — `decorrido<Unidade>()` converte em
 *     tempo de compilação, sem fatores mágicos em runtime;
 *   - `Cronometro` RAII move-only (não copiável — posse exclusiva da
 *     medição em andamento; `inicia()` no construtor);
 *   - `Estatisticas` agregado move-only construído de `std::span` zero-copy
 *     (média, desvio-padrão amostral n-1, mínimo, máximo);
 *   - `std::chrono::steady_clock` (monotônico — imune a ajustes de relógio).
 */

#pragma once

#include "alakoro/concepts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <ratio>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace alakoro::benchmark {

// ─── Unidades de tempo (metaprogramação com std::ratio) ──────────────────────

struct Segundos : std::ratio<1> {};        ///< Unidade base [s].
struct Milissegundos : std::milli {};      ///< 10⁻³ s.
struct Minutos : std::ratio<60> {};        ///< 60 s.

/**
 * @brief Fator de conversão da unidade `U` para segundos (tempo de compilação).
 */
template <typename U>
inline constexpr double fator_para_segundos() noexcept {
    return static_cast<double>(U::num) / static_cast<double>(U::den);
}

// ─── Cronômetro RAII move-only ───────────────────────────────────────────────

/**
 * @brief Cronômetro monotônico com pausa/acumulação (RAII, move-only).
 *
 * Inicia automaticamente na construção. Cópia desabilitada (posse exclusiva
 * da medição); movimento permitido (transfere o estado acumulado).
 */
class Cronometro {
  public:
    using Relogio = std::chrono::steady_clock;

    Cronometro() : _inicio(Relogio::now()), _rodando(true) {}

    Cronometro(const Cronometro&) = delete;
    Cronometro& operator=(const Cronometro&) = delete;
    Cronometro(Cronometro&&) noexcept = default;
    Cronometro& operator=(Cronometro&&) noexcept = default;

    /** @brief (Re)inicia a contagem, descartando o tempo acumulado. */
    void reinicia() noexcept {
        _acumulado = duracao::zero();
        _inicio = Relogio::now();
        _rodando = true;
    }

    /** @brief Pausa o cronômetro (o tempo decorrido fica acumulado). */
    void pausa() noexcept {
        if (_rodando) {
            _acumulado += Relogio::now() - _inicio;
            _rodando = false;
        }
    }

    /** @brief Retoma após `pausa()` (sem perder o acumulado). */
    void retoma() noexcept {
        if (!_rodando) {
            _inicio = Relogio::now();
            _rodando = true;
        }
    }

    /** @brief true enquanto a contagem está ativa. */
    [[nodiscard]] bool rodando() const noexcept { return _rodando; }

    /**
     * @brief Tempo decorrido (acumulado + corrente) em `Unidade` [s padrão].
     */
    template <typename Unidade = Segundos>
    [[nodiscard]] double decorrido() const noexcept {
        const auto total = _acumulado + (_rodando ? Relogio::now() - _inicio
                                                  : duracao::zero());
        return std::chrono::duration<double>(total).count() / fator_para_segundos<Unidade>();
    }

  private:
    using duracao = Relogio::duration;
    Relogio::time_point _inicio;
    duracao _acumulado{duracao::zero()};
    bool _rodando;
};

// ─── Estatísticas de repetições ─────────────────────────────────────────────

/**
 * @brief Estatísticas descritivas de um conjunto de tempos (agregado move-only).
 */
struct Estatisticas {
    double media;          ///< Média aritmética [na unidade dos dados].
    double desvio_padrao;  ///< Desvio-padrão amostral (n−1); 0 para n < 2.
    double minimo;         ///< Menor amostra.
    double maximo;         ///< Maior amostra.
    std::size_t n;         ///< Nº de amostras.

    /**
     * @brief Constrói as estatísticas de `amostras` (zero-copy via span).
     * @throws std::invalid_argument se vazio.
     */
    explicit Estatisticas(std::span<const double> amostras) : n(amostras.size()) {
        if (n == 0) {
            throw std::invalid_argument("Estatisticas: ao menos uma amostra é necessária");
        }
        const auto [min_it, max_it] = std::minmax_element(amostras.begin(), amostras.end());
        minimo = *min_it;
        maximo = *max_it;
        media = std::accumulate(amostras.begin(), amostras.end(), 0.0) /
                static_cast<double>(n);
        if (n < 2) {
            desvio_padrao = 0.0;
            return;
        }
        double soma = 0.0;
        for (double v : amostras) {
            const double d = v - media;
            soma += d * d;
        }
        desvio_padrao = std::sqrt(soma / static_cast<double>(n - 1));
    }

    Estatisticas(const Estatisticas&) = delete;
    Estatisticas& operator=(const Estatisticas&) = delete;
    Estatisticas(Estatisticas&&) noexcept = default;
    Estatisticas& operator=(Estatisticas&&) noexcept = default;
};

}  // namespace alakoro::benchmark
