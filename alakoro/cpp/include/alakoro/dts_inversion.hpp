/**
 * @file dts_inversion.hpp
 * @brief Inversão térmica DTS (Fase 7, achado F-01 da auditoria): modelo direto
 *        1D de condução com termo fonte por intervalo perfurado + regularização
 *        de Tikhonov com escolha de λ pela curva L.
 *
 * PT: resolve o problema inverso de estimar forças térmicas por intervalo
 * perfurado a partir de perfis de temperatura DTS, via modelo direto de
 * condução 1D transiente (Euler implícito, Neumann homogêneo) e inversão
 * regularizada min ‖Gm − d‖² + λ²‖Lm‖² com λ escolhido pela curva L (Hansen).
 *
 * EN: 1D transient heat conduction forward model (implicit Euler, zero-flux
 * Neumann) + Tikhonov normal-equations solver (dense Cholesky with diagonal
 * pivoting) + L-curve λ selection. All header-only, C++20.
 *
 * Recursos C++20:
 *   - concepts (FloatingPoint)
 *   - std::span views (zero-copy)
 *   - if constexpr na montagem de LᵀL e no dispatcher de diff_order
 *   - move semantics (FatoracaoTridiagonal e structs de resultado são move-only
 *     ou baratos de mover)
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace alakoro::dts_inversion {

/**
 * @brief Fatoração tridiagonal (Thomas/LU) de matriz simétrica, move-only.
 *
 * PT: armazena os diagonais fatorados de uma matriz tridiagonal simétrica
 * (fatoração tipo Thomas sem pivoteamento, aproveitando a simetria). A
 * fatoração é feita UMA vez no construtor; `resolve` aplica as substituições
 * direta e regressiva em O(n) por lado, permitindo reutilizar a MESMA
 * fatoração para muitos RHS (todos os passos de tempo e todas as fontes do
 * modelo direto 1D — esse é o ponto de eficiência central deste módulo).
 *
 * EN: symmetric tridiagonal Thomas factorization, stored once and reused for
 * many right-hand sides. Move-only: the factorization is a resource that must
 * not be copied implicitly.
 *
 * @tparam T Tipo de ponto flutuante
 */
template <FloatingPoint T>
class FatoracaoTridiagonal {
public:
    /**
     * @brief Fatora matriz simétrica tridiagonal constante (Toeplitz) n×n.
     *
     * @param n Ordem da matriz (>= 2)
     * @param diag_principal Valor constante da diagonal principal
     * @param diag_superior Valor constante da diagonal superior (e inferior)
     * @throws std::invalid_argument Se n < 2 ou coeficientes não finitos
     * @throws std::runtime_error Se algum pivô se anular na fatoração
     */
    FatoracaoTridiagonal(std::size_t n, T diag_principal, T diag_superior)
        : pivos_(n), multiplicadores_(n > 0 ? n - 1 : 0), diag_superior_(n > 0 ? n - 1 : 0) {
        if (n < 2) {
            throw std::invalid_argument("FatoracaoTridiagonal: n deve ser >= 2");
        }
        validation::require_finite_param(static_cast<double>(diag_principal), "diag_principal");
        validation::require_finite_param(static_cast<double>(diag_superior), "diag_superior");
        std::vector<T> diag(n, diag_principal);
        std::vector<T> off(n - 1, diag_superior);
        fatora(std::span<const T>(diag), std::span<const T>(off));
    }

    /**
     * @brief Fatora matriz simétrica tridiagonal geral (diagonais arbitrárias).
     *
     * PT: usada internamente para impor contorno de Neumann (que quebra a
     * estrutura Toeplitz nas primeira/última posições da diagonal secundária).
     *
     * @param n Ordem da matriz (>= 2)
     * @param diag Diagonal principal [n]
     * @param diag_superior Diagonal superior [n−1] (a inferior é idêntica)
     */
    [[nodiscard]] static FatoracaoTridiagonal simetrica(std::size_t n,
                                                        std::span<const T> diag,
                                                        std::span<const T> diag_superior) {
        FatoracaoTridiagonal fat(n, T{1}, T{0});  // placeholders, refatora em seguida
        fat.fatora(diag, diag_superior);
        return fat;
    }

    // Move-only: a fatoração é um recurso proprietário (padrão RAII do módulo).
    FatoracaoTridiagonal(const FatoracaoTridiagonal&) = delete;
    FatoracaoTridiagonal& operator=(const FatoracaoTridiagonal&) = delete;
    FatoracaoTridiagonal(FatoracaoTridiagonal&&) noexcept = default;
    FatoracaoTridiagonal& operator=(FatoracaoTridiagonal&&) noexcept = default;
    ~FatoracaoTridiagonal() = default;

    /** @brief Ordem n da matriz fatorada. */
    [[nodiscard]] std::size_t n() const noexcept { return pivos_.size(); }

    /**
     * @brief Resolve o sistema fatorado para um RHS, por substituição.
     *
     * @param rhs Lado direito [n]
     * @param out Saída x [n] (pode conter lixo; é totalmente sobrescrita)
     */
    void resolve(std::span<const T> rhs, std::span<T> out) const {
        const std::size_t n = pivos_.size();
        if (rhs.size() < n || out.size() < n) {
            throw std::invalid_argument("FatoracaoTridiagonal::resolve: rhs/out devem ter tamanho >= n");
        }
        // Substituição direta (L y = rhs).
        out[0] = rhs[0];
        for (std::size_t i = 1; i < n; ++i) {
            out[i] = rhs[i] - multiplicadores_[i - 1] * out[i - 1];
        }
        // Substituição regressiva (U x = y); U tem diag pivos_ e sup diag_superior_.
        out[n - 1] = out[n - 1] / pivos_[n - 1];
        for (std::size_t i = n - 1; i-- > 0;) {
            out[i] = (out[i] - diag_superior_[i] * out[i + 1]) / pivos_[i];
        }
    }

private:
    std::vector<T> pivos_;          ///< Diagonal de U (pivôs da fatoração)
    std::vector<T> multiplicadores_;///< Diagonal de L abaixo da principal [n−1]
    std::vector<T> diag_superior_;  ///< Diagonal superior de U [n−1]

    void fatora(std::span<const T> diag, std::span<const T> off) {
        const std::size_t n = pivos_.size();
        if (diag.size() != n || off.size() != n - 1) {
            throw std::invalid_argument("FatoracaoTridiagonal: shapes de diag/off incompatíveis com n");
        }
        validation::require_finite_data(diag, "FatoracaoTridiagonal::fatora");
        validation::require_finite_data(off, "FatoracaoTridiagonal::fatora");
        std::copy(off.begin(), off.end(), diag_superior_.begin());
        pivos_[0] = diag[0];
        const T tol = std::numeric_limits<T>::epsilon() *
                      std::max<T>(T{1}, std::abs(diag[0])) * T{8};
        if (!(std::abs(pivos_[0]) > tol)) {
            throw std::runtime_error("FatoracaoTridiagonal: pivô nulo na fatoração (índice 0)");
        }
        for (std::size_t i = 1; i < n; ++i) {
            multiplicadores_[i - 1] = off[i - 1] / pivos_[i - 1];
            pivos_[i] = diag[i] - off[i - 1] * multiplicadores_[i - 1];
            if (!(std::abs(pivos_[i]) > tol)) {
                throw std::runtime_error(
                    "FatoracaoTridiagonal: pivô nulo na fatoração (índice " +
                    std::to_string(i) + ")");
            }
        }
    }
};

/**
 * @brief Resultado da curva L (rho × eta em escala log-log).
 *
 * PT: para cada λ avaliado, ρ = ‖Gmλ−d‖₂ (resíduo) e η = ‖Lmλ‖₂ (seminorma da
 * solução), mais a curvatura da polilinha em escala log-log e o índice ótimo
 * (máximo da curvatura — o "canto" da curva L, Hansen 1992).
 */
template <FloatingPoint T>
struct CurvaL {
    std::vector<T> lambdas;      ///< λ avaliados (crescentes, > 0)
    std::vector<T> rho;          ///< ‖Gmλ − d‖₂ por λ
    std::vector<T> eta;          ///< ‖Lmλ‖₂ por λ
    std::vector<T> curvaturas;   ///< Curvatura log-log por λ (extremos = 0)
    std::size_t indice_otimo{};  ///< argmax da curvatura
};

/**
 * @brief Resultado da inversão térmica completa (curva L + λ ótimo).
 */
template <FloatingPoint T>
struct ResultadoInversao {
    std::vector<T> forcas;              ///< m do λ ótimo [n_fontes]
    T lambda_otimo{};                   ///< λ escolhido pela curva L
    std::size_t indice_lambda_otimo{};  ///< Índice do λ ótimo na grade
    std::vector<T> lambdas;             ///< Grade de λ avaliada
    std::vector<T> rho;                 ///< Resíduo por λ
    std::vector<T> eta;                 ///< Seminorma por λ
};

namespace detail {

/** @brief Valida parâmetros de malha/tempo comuns ao forward model e a G. */
template <FloatingPoint T>
void valida_malha_tempo(T dz_m, T alpha_m2_s, T dt_s, std::size_t n_z, std::size_t n_passos) {
    validation::require_positive_finite(static_cast<double>(dz_m), "dz_m");
    validation::require_positive_finite(static_cast<double>(alpha_m2_s), "alpha_m2_s");
    validation::require_positive_finite(static_cast<double>(dt_s), "dt_s");
    if (n_z < 3) {
        throw std::invalid_argument("dts_inversion: n_z deve ser >= 3");
    }
    if (n_passos < 1) {
        throw std::invalid_argument("dts_inversion: n_passos deve ser >= 1");
    }
}

/** @brief Valida fontes (centros/meias-larguras) e retorna o nº de fontes. */
template <FloatingPoint T>
std::size_t valida_fontes(std::span<const T> fonte_centros_m,
                          std::span<const T> fonte_meias_larguras_m) {
    if (fonte_centros_m.empty()) {
        throw std::invalid_argument("dts_inversion: pelo menos uma fonte é necessária");
    }
    if (fonte_centros_m.size() != fonte_meias_larguras_m.size()) {
        throw std::invalid_argument(
            "dts_inversion: fonte_centros_m e fonte_meias_larguras_m devem ter o mesmo tamanho");
    }
    validation::require_finite_data(fonte_centros_m, "dts_inversion: fonte_centros_m");
    validation::require_finite_data(fonte_meias_larguras_m, "dts_inversion: fonte_meias_larguras_m");
    for (std::size_t j = 0; j < fonte_meias_larguras_m.size(); ++j) {
        validation::require_positive_finite(
            static_cast<double>(fonte_meias_larguras_m[j]),
            "dts_inversion: fonte_meias_larguras_m[" + std::to_string(j) + "]");
    }
    return fonte_centros_m.size();
}

/** @brief Valida índices de observação: não vazios, ordenados, < n_passos. */
inline void valida_indices_observacao(std::span<const std::size_t> indices_observacao,
                                      std::size_t n_passos) {
    if (indices_observacao.empty()) {
        throw std::invalid_argument("dts_inversion: indices_observacao não pode ser vazio");
    }
    for (std::size_t k = 0; k < indices_observacao.size(); ++k) {
        if (indices_observacao[k] >= n_passos) {
            throw std::invalid_argument(
                "dts_inversion: indices_observacao[" + std::to_string(k) +
                "] deve ser < n_passos");
        }
        if (k > 0 && indices_observacao[k] <= indices_observacao[k - 1]) {
            throw std::invalid_argument(
                "dts_inversion: indices_observacao deve ser estritamente crescente");
        }
    }
}

/**
 * @brief Monta e fatora UMA vez a matriz do sistema implícito de Euler.
 *
 * PT: A = tridiag(−r, 1+2r, −r), r = α·Δt/Δz². Contorno de Neumann homogêneo
 * (dT/dz = 0 nas duas pontas) por nós fantasmas espelhados (2ª ordem), que
 * dobra o coeficiente da diagonal secundária nas extremidades — por isso a
 * fatoração usa a forma geral `simetrica` e não a Toeplitz.
 *
 * A matriz é a mesma em todos os passos de tempo e para todas as fontes, de
 * modo que a fatoração (O(n)) é amortizada sobre n_passos × n_fontes solves.
 */
template <FloatingPoint T>
[[nodiscard]] FatoracaoTridiagonal<T> monta_sistema_implicito(T alpha_m2_s, T dt_s, T dz_m,
                                                              std::size_t n_z) {
    const T r = alpha_m2_s * dt_s / (dz_m * dz_m);
    std::vector<T> diag(n_z, T{1} + T{2} * r);
    std::vector<T> off(n_z - 1, -r);
    off[0] = T{2} * off[0];             // Neumann 2ª ordem no nó 0
    off[n_z - 2] = T{2} * off[n_z - 2]; // Neumann 2ª ordem no nó n_z−1
    return FatoracaoTridiagonal<T>::simetrica(n_z, std::span<const T>(diag),
                                              std::span<const T>(off));
}

/**
 * @brief Termo fonte boxcar normalizado (integral 1 em z), já multiplicado por Δt.
 *
 * PT: contribuição Δt·s(z) nos nós cuja distância ao centro é <= meia-largura;
 * altura 1/(2w) dentro do intervalo. `forca` escala linearmente.
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> fonte_boxcar_dt(T z0_m, T dz_m, std::size_t n_z, T centro_m,
                                             T meia_largura_m, T forca, T dt_s) {
    std::vector<T> s_dt(n_z, T{0});
    const T altura_dt = forca * dt_s / (T{2} * meia_largura_m);
    // Tolerância para nós exatamente na borda do boxcar (erro de arredondamento).
    const T tol = meia_largura_m * std::numeric_limits<T>::epsilon() * T{8} +
                  dz_m * std::numeric_limits<T>::epsilon() * T{8};
    for (std::size_t i = 0; i < n_z; ++i) {
        const T z = z0_m + static_cast<T>(i) * dz_m;
        if (std::abs(z - centro_m) <= meia_largura_m + tol) {
            s_dt[i] = altura_dt;
        }
    }
    return s_dt;
}

/**
 * @brief Integra o modelo 1D (Euler implícito) reaproveitando a fatoração.
 *
 * PT: T⁰ = 0 (condição inicial nula); a cada passo resolve A T^{k+1} = T^k + Δt·s
 * com a MESMA FatoracaoTridiagonal. Amostra T nas observações (índices
 * estritamente crescentes) no layout row-major (n_obs × n_z).
 *
 * @param fonte_dt Termo fonte Δt·s por nó [n_z]
 * @param T_atual Buffer de trabalho [n_z] (sobrescrito, zero na entrada)
 * @param saida Saída (n_obs × n_z) row-major, pré-dimensionada
 */
template <FloatingPoint T>
void propaga_1d(const FatoracaoTridiagonal<T>& fat,
                std::span<const T> fonte_dt,
                std::size_t n_z,
                std::size_t n_passos,
                std::span<const std::size_t> indices_observacao,
                std::vector<T>& T_atual,
                std::vector<T>& saida) {
    std::fill(T_atual.begin(), T_atual.end(), T{0});
    std::vector<T> rhs(n_z);
    std::size_t cursor = 0;
    for (std::size_t k = 0; k < n_passos; ++k) {
        for (std::size_t i = 0; i < n_z; ++i) {
            rhs[i] = T_atual[i] + fonte_dt[i];
        }
        fat.resolve(std::span<const T>(rhs), std::span<T>(T_atual));
        if (cursor < indices_observacao.size() && indices_observacao[cursor] == k) {
            std::copy(T_atual.begin(), T_atual.end(),
                      saida.begin() + static_cast<std::ptrdiff_t>(cursor * n_z));
            ++cursor;
        }
    }
}

/** @brief Norma de L·m para operadores de diferenças (runtime switch). */
template <FloatingPoint T>
[[nodiscard]] T norma_operador_l(std::span<const T> m, std::size_t n_f, int diff_order) {
    switch (diff_order) {
        case 0:
            return std::sqrt(std::inner_product(m.begin(), m.end(), m.begin(), T{0}));
        case 1: {
            if (n_f < 2) {
                throw std::invalid_argument("norma_operador_l: diff_order=1 exige n_fontes >= 2");
            }
            T acc = T{0};
            for (std::size_t i = 0; i + 1 < n_f; ++i) {
                const T d = m[i + 1] - m[i];
                acc += d * d;
            }
            return std::sqrt(acc);
        }
        case 2: {
            if (n_f < 3) {
                throw std::invalid_argument("norma_operador_l: diff_order=2 exige n_fontes >= 3");
            }
            T acc = T{0};
            for (std::size_t i = 0; i + 2 < n_f; ++i) {
                const T d = m[i + 2] - T{2} * m[i + 1] + m[i];
                acc += d * d;
            }
            return std::sqrt(acc);
        }
        default:
            throw std::invalid_argument("norma_operador_l: diff_order deve ser 0, 1 ou 2");
    }
}

/**
 * @brief Acumula λ²LᵀL em A (que já contém GᵀG), com if constexpr em DiffOrder.
 *
 * PT: L é denso mas pequeno (n_fontes tipicamente < 100), então LᵀL é montado
 * explicitamente por bandas:
 *   - ordem 0: L = I → LᵀL = I;
 *   - ordem 1: LᵀL tridiagonal (diag 2 no interior, 1 nas pontas; off −1);
 *   - ordem 2: LᵀL pentadiagonal (diag 6/5/1, off1 −4/−2, off2 1).
 */
template <FloatingPoint T, int DiffOrder>
void acumula_ltl(std::vector<T>& A, std::size_t n_f, T lambda2) {
    static_assert(DiffOrder >= 0 && DiffOrder <= 2, "DiffOrder deve ser 0, 1 ou 2");
    auto at = [n_f](std::vector<T>& M, std::size_t i, std::size_t j) -> T& {
        return M[i * n_f + j];
    };
    if constexpr (DiffOrder == 0) {
        for (std::size_t i = 0; i < n_f; ++i) {
            at(A, i, i) += lambda2;
        }
    } else if constexpr (DiffOrder == 1) {
        if (n_f < 2) {
            throw std::invalid_argument("inversao_tikhonov: diff_order=1 exige n_fontes >= 2");
        }
        for (std::size_t i = 0; i < n_f; ++i) {
            const T d = (i == 0 || i == n_f - 1) ? T{1} : T{2};
            at(A, i, i) += lambda2 * d;
            if (i + 1 < n_f) {
                at(A, i, i + 1) -= lambda2;
                at(A, i + 1, i) -= lambda2;
            }
        }
    } else {
        if (n_f < 3) {
            throw std::invalid_argument("inversao_tikhonov: diff_order=2 exige n_fontes >= 3");
        }
        for (std::size_t i = 0; i < n_f; ++i) {
            const T d = (i == 0 || i == n_f - 1) ? T{1} : ((i == 1 || i == n_f - 2) ? T{5} : T{6});
            at(A, i, i) += lambda2 * d;
            if (i + 1 < n_f) {
                const T o1 = (i == 0 || i == n_f - 2) ? T{-2} : T{-4};
                at(A, i, i + 1) += lambda2 * o1;
                at(A, i + 1, i) += lambda2 * o1;
            }
            if (i + 2 < n_f) {
                at(A, i, i + 2) += lambda2;
                at(A, i + 2, i) += lambda2;
            }
        }
    }
}

/**
 * @brief Resolve sistema SPD por Cholesky com pivoteamento diagonal.
 *
 * PT: a matriz A = GᵀG + λ²LᵀL é simétrica positiva definida por construção;
 * o pivoteamento diagonal é uma salvaguarda numérica. Se o melhor pivô
 * disponível for <= eps·max_diag, a matriz é (numericamente) singular e
 * lançamos std::runtime_error.
 *
 * @param A Matriz simétrica n×n row-major (movida; destruída na fatoração)
 * @param b Lado direito [n] (movido)
 * @param contexto Nome da rotina chamadora para a mensagem de erro
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> cholesky_resolve(std::vector<T> A, std::size_t n,
                                              std::vector<T> b,
                                              std::string_view contexto) {
    auto at = [n](std::vector<T>& M, std::size_t i, std::size_t j) -> T& {
        return M[i * n + j];
    };
    T max_diag = T{0};
    for (std::size_t i = 0; i < n; ++i) {
        max_diag = std::max(max_diag, std::abs(at(A, i, i)));
    }
    const T limiar = max_diag * std::numeric_limits<T>::epsilon() *
                     static_cast<T>(std::max<std::size_t>(n, 1)) * T{16};
    std::vector<std::size_t> perm(n);
    for (std::size_t i = 0; i < n; ++i) {
        perm[i] = i;
    }
    // Fatoração P A Pᵀ = L Lᵀ com pivoteamento diagonal.
    for (std::size_t j = 0; j < n; ++j) {
        std::size_t p = j;
        for (std::size_t k = j + 1; k < n; ++k) {
            if (std::abs(at(A, k, k)) > std::abs(at(A, p, p))) {
                p = k;
            }
        }
        if (!(at(A, p, p) > limiar)) {
            throw std::runtime_error(
                std::string(contexto) +
                ": matriz do sistema (GᵀG + λ²LᵀL) é singular ou mal condicionada; "
                "aumente lambda ou verifique as fontes");
        }
        if (p != j) {
            for (std::size_t k = 0; k < n; ++k) {
                std::swap(at(A, j, k), at(A, p, k));
            }
            for (std::size_t k = 0; k < n; ++k) {
                std::swap(at(A, k, j), at(A, k, p));
            }
            std::swap(b[j], b[p]);
            std::swap(perm[j], perm[p]);
        }
        const T piv = std::sqrt(at(A, j, j));
        at(A, j, j) = piv;
        for (std::size_t i = j + 1; i < n; ++i) {
            at(A, i, j) /= piv;
        }
        for (std::size_t i = j + 1; i < n; ++i) {
            const T lik = at(A, i, j);
            for (std::size_t k = j + 1; k <= i; ++k) {
                at(A, i, k) -= lik * at(A, k, j);
            }
        }
    }
    // Substituição direta L z = P b.
    std::vector<T> z(n);
    for (std::size_t i = 0; i < n; ++i) {
        T acc = b[i];
        for (std::size_t k = 0; k < i; ++k) {
            acc -= at(A, i, k) * z[k];
        }
        z[i] = acc / at(A, i, i);
    }
    // Substituição regressiva Lᵀ w = z.
    std::vector<T> w(n);
    for (std::size_t i = n; i-- > 0;) {
        T acc = z[i];
        for (std::size_t k = i + 1; k < n; ++k) {
            acc -= at(A, k, i) * w[k];
        }
        w[i] = acc / at(A, i, i);
    }
    // Desfaz a permutação: x[perm[i]] = w[i].
    std::vector<T> x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[perm[i]] = w[i];
    }
    return x;
}

/** @brief Valida G/d comuns às rotinas de inversão. */
template <FloatingPoint T>
void valida_g_d(std::span<const T> G, std::size_t n_obs_total, std::size_t n_fontes,
                std::span<const T> d, std::string_view fn) {
    if (n_obs_total < 1 || n_fontes < 1) {
        throw std::invalid_argument(std::string(fn) + ": n_obs_total e n_fontes devem ser >= 1");
    }
    validation::require_valid_2d(G, n_obs_total, n_fontes, fn);
    if (d.size() != n_obs_total) {
        throw std::invalid_argument(std::string(fn) +
                                    ": d deve ter tamanho n_obs_total (= n_obs * n_z)");
    }
    validation::require_finite_data(d, fn);
}

} // namespace detail

/**
 * @brief Modelo direto 1D transiente de condução com termo fonte por intervalo.
 *
 * PT: resolve ∂T/∂t = α·∂²T/∂z² + s(z) por Euler implícito em malha uniforme
 * z = z0 + i·Δz, com Neumann homogêneo (dT/dz = 0) nas duas pontas e condição
 * inicial nula. Cada fonte j contribui um boxcar normalizado (integral 1 em z)
 * nos nós com |z − z_j| ≤ w_j, escalado pela força e ativo em todos os passos
 * (t_on = 0). A tridiagonal do sistema implícito é fatorada UMA vez e
 * reutilizada em todos os passos.
 *
 * EN: implicit-Euler 1D heat equation, zero-flux Neumann BC, boxcar sources.
 *
 * @param z0_m Posição inicial da malha [m]
 * @param n_z Número de nós espaciais (>= 3)
 * @param dz_m Espaçamento Δz [m] (> 0)
 * @param alpha_m2_s Difusividade térmica α [m²/s] (> 0)
 * @param dt_s Passo temporal Δt [s] (> 0)
 * @param n_passos Número de passos (>= 1)
 * @param fonte_centros_m Centro z_j de cada intervalo perfurado [m] [n_fontes]
 * @param fonte_meias_larguras_m Meia-largura w_j de cada intervalo [m] (> 0) [n_fontes]
 * @param forcas Força térmica de cada fonte [n_fontes] (ativa em todos os passos)
 * @param indices_observacao Passos em que amostrar T (ordenados, < n_passos)
 * @return T empilhado por observação, layout row-major (n_obs × n_z)
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> forward_model_1d(
    T z0_m, std::size_t n_z, T dz_m, T alpha_m2_s, T dt_s, std::size_t n_passos,
    std::span<const T> fonte_centros_m,
    std::span<const T> fonte_meias_larguras_m,
    std::span<const T> forcas,
    std::span<const std::size_t> indices_observacao) {
    detail::valida_malha_tempo(dz_m, alpha_m2_s, dt_s, n_z, n_passos);
    const std::size_t n_fontes = detail::valida_fontes(fonte_centros_m, fonte_meias_larguras_m);
    if (forcas.size() != n_fontes) {
        throw std::invalid_argument("forward_model_1d: forcas deve ter tamanho n_fontes");
    }
    validation::require_finite_data(forcas, "forward_model_1d: forcas");
    detail::valida_indices_observacao(indices_observacao, n_passos);

    const auto fat = detail::monta_sistema_implicito(alpha_m2_s, dt_s, dz_m, n_z);
    std::vector<T> fonte_dt(n_z, T{0});
    for (std::size_t j = 0; j < n_fontes; ++j) {
        const auto s_j = detail::fonte_boxcar_dt(z0_m, dz_m, n_z, fonte_centros_m[j],
                                                 fonte_meias_larguras_m[j], forcas[j], dt_s);
        for (std::size_t i = 0; i < n_z; ++i) {
            fonte_dt[i] += s_j[i];
        }
    }
    std::vector<T> T_atual(n_z);
    std::vector<T> saida(indices_observacao.size() * n_z);
    detail::propaga_1d(fat, std::span<const T>(fonte_dt), n_z, n_passos,
                       indices_observacao, T_atual, saida);
    return saida;
}

/**
 * @brief Monta o operador direto G (respostas a fontes unitárias).
 *
 * PT: cada coluna j de G é a resposta do modelo direto a uma fonte unitária
 * (força = 1) no intervalo j, empilhada nas mesmas observações, no layout
 * row-major (n_obs·n_z) × n_fontes. A tridiagonal do sistema implícito é
 * fatorada UMA ÚNICA vez e reaproveitada para TODAS as fontes e TODOS os
 * passos de tempo — o ponto de eficiência central deste módulo (Euler
 * implícito = matriz constante no tempo).
 *
 * @return G row-major com shape (n_obs·n_z, n_fontes)
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> monta_operador_g(
    T z0_m, std::size_t n_z, T dz_m, T alpha_m2_s, T dt_s, std::size_t n_passos,
    std::span<const T> fonte_centros_m,
    std::span<const T> fonte_meias_larguras_m,
    std::span<const std::size_t> indices_observacao) {
    detail::valida_malha_tempo(dz_m, alpha_m2_s, dt_s, n_z, n_passos);
    const std::size_t n_fontes = detail::valida_fontes(fonte_centros_m, fonte_meias_larguras_m);
    detail::valida_indices_observacao(indices_observacao, n_passos);

    const auto fat = detail::monta_sistema_implicito(alpha_m2_s, dt_s, dz_m, n_z);
    const std::size_t n_linhas = indices_observacao.size() * n_z;
    std::vector<T> G(n_linhas * n_fontes);
    std::vector<T> T_atual(n_z);
    std::vector<T> resposta(n_linhas);
    for (std::size_t j = 0; j < n_fontes; ++j) {
        // Fonte UNITÁRIA (força = 1): a coluna j é a resposta linear a e_j.
        const auto fonte_dt = detail::fonte_boxcar_dt(
            z0_m, dz_m, n_z, fonte_centros_m[j], fonte_meias_larguras_m[j], T{1}, dt_s);
        detail::propaga_1d(fat, std::span<const T>(fonte_dt), n_z, n_passos,
                           indices_observacao, T_atual, resposta);
        for (std::size_t linha = 0; linha < n_linhas; ++linha) {
            G[linha * n_fontes + j] = resposta[linha];
        }
    }
    return G;
}

/**
 * @brief Aplica G a um vetor de forças: d = G·m (dados sintéticos/resíduos).
 *
 * @param G Operador row-major (n_obs_total × n_fontes)
 * @param m Vetor de forças [n_fontes]
 * @return G·m [n_obs_total]
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> aplica_operador_g(std::span<const T> G, std::size_t n_obs_total,
                                               std::size_t n_fontes,
                                               std::span<const T> m) {
    if (n_obs_total < 1 || n_fontes < 1) {
        throw std::invalid_argument("aplica_operador_g: n_obs_total e n_fontes devem ser >= 1");
    }
    validation::require_shape(G.size(), n_obs_total, n_fontes, "aplica_operador_g");
    if (m.size() != n_fontes) {
        throw std::invalid_argument("aplica_operador_g: m deve ter tamanho n_fontes");
    }
    validation::require_finite_data(G, "aplica_operador_g: G");
    validation::require_finite_data(m, "aplica_operador_g: m");
    std::vector<T> out(n_obs_total, T{0});
    for (std::size_t i = 0; i < n_obs_total; ++i) {
        T acc = T{0};
        const std::size_t base = i * n_fontes;
        for (std::size_t j = 0; j < n_fontes; ++j) {
            acc += G[base + j] * m[j];
        }
        out[i] = acc;
    }
    return out;
}

/**
 * @brief Solver de Tikhonov por equações normais com Cholesky denso.
 *
 * PT: resolve (GᵀG + λ²LᵀL) m = Gᵀd, com LᵀL montado explicitamente (pequeno)
 * e Cholesky denso com pivoteamento diagonal. A montagem de LᵀL usa
 * if constexpr em DiffOrder: 0 → identidade; 1 → diferenças primeiras
 * ((n_f−1)×n_f); 2 → diferenças segundas ((n_f−2)×n_f).
 *
 * EN: normal-equations Tikhonov solve; SPD by construction, diagonal-pivoted
 * dense Cholesky; compile-time diff_order via if constexpr.
 *
 * @tparam DiffOrder Ordem do operador de suavização (0, 1 ou 2)
 * @param diff_order_runtime Deve ser igual a DiffOrder (validação cruzada)
 * @return m [n_fontes]
 */
template <FloatingPoint T, int DiffOrder>
[[nodiscard]] std::vector<T> inversao_tikhonov(
    std::span<const T> G, std::size_t n_obs_total, std::size_t n_fontes,
    std::span<const T> d, T lambda, int diff_order_runtime) {
    static_assert(DiffOrder >= 0 && DiffOrder <= 2, "DiffOrder deve ser 0, 1 ou 2");
    if (diff_order_runtime != DiffOrder) {
        throw std::invalid_argument(
            "inversao_tikhonov: diff_order_runtime difere do parâmetro de template DiffOrder");
    }
    detail::valida_g_d(G, n_obs_total, n_fontes, d, "inversao_tikhonov");
    validation::require_nonnegative_finite(static_cast<double>(lambda), "lambda");

    // A = GᵀG e b = Gᵀd.
    std::vector<T> A(n_fontes * n_fontes, T{0});
    std::vector<T> b(n_fontes, T{0});
    for (std::size_t linha = 0; linha < n_obs_total; ++linha) {
        const std::size_t base = linha * n_fontes;
        const T d_linha = d[linha];
        for (std::size_t p = 0; p < n_fontes; ++p) {
            const T gp = G[base + p];
            b[p] += gp * d_linha;
            for (std::size_t q = p; q < n_fontes; ++q) {
                A[p * n_fontes + q] += gp * G[base + q];
            }
        }
    }
    for (std::size_t p = 0; p < n_fontes; ++p) {
        for (std::size_t q = 0; q < p; ++q) {
            A[p * n_fontes + q] = A[q * n_fontes + p];
        }
    }
    // A += λ²LᵀL (montagem por bandas com if constexpr em DiffOrder).
    detail::acumula_ltl<T, DiffOrder>(A, n_fontes, lambda * lambda);
    return detail::cholesky_resolve<T>(std::move(A), n_fontes, std::move(b),
                                       "inversao_tikhonov");
}

/**
 * @brief Dispatcher runtime de `inversao_tikhonov` para DiffOrder ∈ {0, 1, 2}.
 *
 * PT: o switch seleciona a instanciação <T, p> em tempo de compilação; use
 * `inversao_tikhonov<T, p>` diretamente quando p for conhecido em tempo de
 * compilação.
 */
template <FloatingPoint T>
[[nodiscard]] std::vector<T> inversao_tikhonov_dispatch(
    std::span<const T> G, std::size_t n_obs_total, std::size_t n_fontes,
    std::span<const T> d, T lambda, int diff_order) {
    switch (diff_order) {
        case 0:
            return inversao_tikhonov<T, 0>(G, n_obs_total, n_fontes, d, lambda, 0);
        case 1:
            return inversao_tikhonov<T, 1>(G, n_obs_total, n_fontes, d, lambda, 1);
        case 2:
            return inversao_tikhonov<T, 2>(G, n_obs_total, n_fontes, d, lambda, 2);
        default:
            throw std::invalid_argument("inversao_tikhonov_dispatch: diff_order deve ser 0, 1 ou 2");
    }
}

/**
 * @brief Curva L: ρ(λ) = ‖Gmλ−d‖₂, η(λ) = ‖Lmλ‖₂ e curvatura log-log.
 *
 * PT: para cada λ (estritamente positivos, crescentes, >= 3 pontos) resolve a
 * inversão e registra o par (ρ, η). A curvatura κ_i é a da polilinha
 * (log ρ_i, log η_i) medida pela fórmula do círculo circumscrito (Hansen,
 * 1992); o índice ótimo é argmax κ (o canto da curva L).
 *
 * @return CurvaL preenchida (extremos da curvatura = 0)
 */
template <FloatingPoint T>
[[nodiscard]] CurvaL<T> curva_l(std::span<const T> G, std::size_t n_obs_total,
                                std::size_t n_fontes, std::span<const T> d,
                                std::span<const T> lambdas, int diff_order) {
    detail::valida_g_d(G, n_obs_total, n_fontes, d, "curva_l");
    if (lambdas.size() < 3) {
        throw std::invalid_argument("curva_l: lambdas deve ter pelo menos 3 pontos");
    }
    validation::require_finite_data(lambdas, "curva_l: lambdas");
    for (std::size_t i = 0; i < lambdas.size(); ++i) {
        if (!(lambdas[i] > T{0})) {
            throw std::invalid_argument("curva_l: todos os lambdas devem ser > 0");
        }
        if (i > 0 && !(lambdas[i] > lambdas[i - 1])) {
            throw std::invalid_argument("curva_l: lambdas devem ser estritamente crescentes");
        }
    }
    if (diff_order < 0 || diff_order > 2) {
        throw std::invalid_argument("curva_l: diff_order deve ser 0, 1 ou 2");
    }

    CurvaL<T> saida;
    const std::size_t n_l = lambdas.size();
    saida.lambdas.assign(lambdas.begin(), lambdas.end());
    saida.rho.resize(n_l);
    saida.eta.resize(n_l);
    saida.curvaturas.assign(n_l, T{0});
    saida.indice_otimo = 0;

    for (std::size_t i = 0; i < n_l; ++i) {
        const auto m = inversao_tikhonov_dispatch<T>(G, n_obs_total, n_fontes, d,
                                                     lambdas[i], diff_order);
        const auto Gm = aplica_operador_g<T>(G, n_obs_total, n_fontes,
                                             std::span<const T>(m));
        T res2 = T{0};
        for (std::size_t k = 0; k < n_obs_total; ++k) {
            const T r = Gm[k] - d[k];
            res2 += r * r;
        }
        saida.rho[i] = std::sqrt(res2);
        saida.eta[i] = detail::norma_operador_l<T>(std::span<const T>(m), n_fontes, diff_order);
    }

    // Curvatura da polilinha (log ρ, log η) por pontos triplos (círculo
    // circumscrito): κ = 2·|(p_i−p_{i−1})×(p_{i+1}−p_i)| / (a·b·c).
    T kappa_max = T{0};
    for (std::size_t i = 1; i + 1 < n_l; ++i) {
        const T x1 = std::log(saida.rho[i - 1]);
        const T y1 = std::log(saida.eta[i - 1]);
        const T x2 = std::log(saida.rho[i]);
        const T y2 = std::log(saida.eta[i]);
        const T x3 = std::log(saida.rho[i + 1]);
        const T y3 = std::log(saida.eta[i + 1]);
        const T a = std::hypot(x2 - x1, y2 - y1);
        const T b = std::hypot(x3 - x2, y3 - y2);
        const T c = std::hypot(x3 - x1, y3 - y1);
        const T cruz = std::abs((x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2));
        if (a * b * c > T{0}) {
            saida.curvaturas[i] = T{2} * cruz / (a * b * c);
        }
        if (saida.curvaturas[i] > kappa_max) {
            kappa_max = saida.curvaturas[i];
            saida.indice_otimo = i;
        }
    }
    return saida;
}

/**
 * @brief Inversão térmica completa: grade de λ + curva L + λ ótimo.
 *
 * PT: resolve a inversão em uma grade log-uniforme de λ (padrão: [1e-4, 1e2]
 * com n_lambdas pontos), escolhe λ pelo canto da curva L e devolve a solução
 * do λ ótimo junto com a curva completa.
 *
 * EN: full L-curve inversion — log-spaced λ grid, corner selection, solution.
 *
 * @param diff_order Ordem do operador L (0, 1 ou 2; padrão 1)
 * @param faixa_lambda Intervalo (lo, hi) da grade log; default [1e-4, 1e2]
 * @param n_lambdas Número de pontos da grade (>= 3; padrão 40)
 * @return ResultadoInversao (move barato: só vetores)
 */
template <FloatingPoint T>
[[nodiscard]] ResultadoInversao<T> inverte_perfil_termico(
    std::span<const T> G, std::size_t n_obs_total, std::size_t n_fontes,
    std::span<const T> d, int diff_order = 1,
    std::optional<std::pair<T, T>> faixa_lambda = std::nullopt,
    std::size_t n_lambdas = 40) {
    detail::valida_g_d(G, n_obs_total, n_fontes, d, "inverte_perfil_termico");
    if (diff_order < 0 || diff_order > 2) {
        throw std::invalid_argument("inverte_perfil_termico: diff_order deve ser 0, 1 ou 2");
    }
    if (n_lambdas < 3) {
        throw std::invalid_argument("inverte_perfil_termico: n_lambdas deve ser >= 3");
    }
    T lo = static_cast<T>(1.0e-4);
    T hi = static_cast<T>(1.0e2);
    if (faixa_lambda.has_value()) {
        lo = faixa_lambda->first;
        hi = faixa_lambda->second;
        validation::require_positive_finite(static_cast<double>(lo), "faixa_lambda.first");
        validation::require_positive_finite(static_cast<double>(hi), "faixa_lambda.second");
        if (!(hi > lo)) {
            throw std::invalid_argument("inverte_perfil_termico: faixa_lambda deve ser (lo, hi) com hi > lo");
        }
    }

    // Grade log-uniforme em [lo, hi].
    std::vector<T> lambdas(n_lambdas);
    const T fator = std::pow(hi / lo, T{1} / static_cast<T>(n_lambdas - 1));
    for (std::size_t i = 0; i < n_lambdas; ++i) {
        lambdas[i] = lo * std::pow(fator, static_cast<T>(i));
    }

    CurvaL<T> cl = curva_l<T>(G, n_obs_total, n_fontes, d, std::span<const T>(lambdas),
                              diff_order);
    const T lambda_otimo = cl.lambdas[cl.indice_otimo];
    auto m_otimo = inversao_tikhonov_dispatch<T>(G, n_obs_total, n_fontes, d,
                                                 lambda_otimo, diff_order);

    ResultadoInversao<T> res;
    res.forcas = std::move(m_otimo);
    res.lambda_otimo = lambda_otimo;
    res.indice_lambda_otimo = cl.indice_otimo;
    res.lambdas = std::move(cl.lambdas);
    res.rho = std::move(cl.rho);
    res.eta = std::move(cl.eta);
    return res;
}

} // namespace alakoro::dts_inversion
