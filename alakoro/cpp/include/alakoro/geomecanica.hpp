/**
 * @file geomecanica.hpp
 * @brief Propagador KGD lumped pseudo-3D com elasticidade de Sneddon/Griffith
 *        em plano de deformação (Fase 8 — geomecânica acoplada / fratura
 *        hidráulica, vértices de regime tenacidade K e viscosidade M).
 *
 * Modelo deliberadamente MVP (sem solver PDE de lubrificação): fratura de
 * altura H constante com duas asas simétricas (half-length L(t) por asa),
 * elasticidade plano-deformação não-local de Sneddon, sistema "lumped"
 * self-similar resolvido fechado a cada passo e marcha temporal explícita.
 *
 * Convenções adotadas (fixas e documentadas):
 *   - Q = vazão TOTAL injetada (m³/s) nas duas asas; q = Q/2 por asa.
 *   - E′ = E/(1−ν²) (módulo de plano de deformação).
 *   - K′ = √(32/π)·K_IC (convenção Adachi–Detournay; o fechamento lumped
 *     usa diretamente K_IC com K_I = p̄√(πL), equivalente).
 *   - Vazão de leakoff de Carter parametrizada por leakoff_m_s_sqrt = 2·c_l
 *     (m/s^{1/2}), padrão desligado (Leakoff::Nenhum).
 *
 * DECISÃO DE ARQUITETURA (por que não há tridiagonal nem Cholesky aqui):
 * a elasticidade de Sneddon é uma integral densa não-local (abertura em cada
 * x depende da pressão em todo [0,L]); o sistema discretizado natural seria
 * uma matriz densa O(n²), e não uma tridiagonal como na inversão térmica
 * DTS (dts_inversion.hpp). No entanto, no lumped self-similar cada passo
 * reduz a um sistema 2×2 (w_max, p̄) com solução FECHADA por regime
 * (critério K_I = K_IC no vértice K; balanço de volume + lubrificação no
 * vértice M). Logo não há sistema linear a fatorar — apenas fechamentos
 * algébricos e uma ODE escalar em L — e nada de FatoracaoTridiagonal/Cholesky.
 *
 * Núcleo do propagador (método lumped self-similar):
 *   - Regime Tenacidade (if constexpr): p̄ = K_IC/√(πL) (critério K_I=K_IC);
 *     w_max = 4p̄L/E′. Armazenamento por asa S = H·∫w dx = (π/2)·H·w_max·L
 *     = 2√π·H·K_IC·L^{3/2}/E′. A ODE tipo Kanninen (influxo por asa menos
 *     leakoff alimenta o armazenamento) fica
 *         dL/dt = (q − q_leak)·E′ / (3√π·H·K_IC·√L),
 *     cuja solução exata é L(t) = [q·E′·t/(2√π·H·K_IC)]^{2/3} ∝ t^{2/3}.
 *     A constante lumped (4√π)^{-2/3} ≡ 0,2712 (na forma com Q total)
 *     coincide com a constante da solução auto-similar clássica de Detournay
 *     (2004) em ~0,3% — validação cruzada documentada.
 *   - Regime Viscosidade (K_IC → 0): a pressão de entrada é a da solução
 *     viscosa auto-similar lumped, p_net(0) = p̄ + Δp_lub, com p̄ = E′·w_max/(4L)
 *     (Sneddon) e Δp_lub = 12·μ·q·L/(H·w̄³), w̄ = (π/4)·w_max (queda de
 *     pressão de Poiseuille com largura média; crescente com L), e w_max pelo
 *     balanço de volume w_max = 2·(q·t − V_leak/2)/(π·H·L). O avanço segue a
 *     ODE do vértice viscoso auto-similar,
 *         dL/dt = (4/5)·(Q − Q_leak)·L / (Q·t − V_leak),
 *     i.e. L ∝ (Q·t − V_leak)^{4/5}: o influxo menos leakoff alimenta o
 *     armazenamento 2·H·d(∫w dx)/dt com ∫w dx = (π/2)·w_max·L.
 *   - Integração: com leakoff desligado a ODE é de variáveis separadas e é
 *     integrada EXATAMENTE em cada passo (marcha explícita de passo exato —
 *     a trajetória amostrada coincide com a lei de potência fechada); com
 *     leakoff Carter ligado usa-se Euler explícito com a taxa lumped
 *     (documentada abaixo). Comportamento determinístico bit a bit.
 *
 * NOTA TÉCNICA (expoente do vértice viscoso): a solução clássica de
 * fratura plano-deformação (KGD estrito) com K_IC = 0 e sem leakoff escala
 * L ∝ t^{2/3} (Detournay 2004, "Propagation regimes of fluid-driven fractures
 * in impermeable rocks"); o expoente t^{4/5} pertence à família PKN/radial.
 * Este módulo segue a convenção do projeto (Fase 8), que adota o vértice
 * viscoso L ∝ t^{4/5}; a constante γ_v = 0,616 é herdada da solução clássica
 * como calibração lumped de ordem de grandeura. / Technical note: the
 * classical plane-strain zero-toughness KGD solution scales as t^{2/3}; this
 * module implements the project-specified t^{4/5} viscosity vertex.
 *
 * Leakoff Carter (opcional, padrão desligado): versão lumped com exposição
 * precoce — a área de cada asa (H·L por face, duas faces) é tratada como
 * exposta desde t ≈ 0, dando por asa V_leak = 2·(2c_l)·H·L·√t e, nas duas
 * asas, V_leak,tot = 4·(2c_l)·H·L·√t. O fechamento de volume
 * Q·t − V_leak,tot = π·H·w_max·L é validado por valida_kgd(); não há solução
 * analítica de comprimento com leakoff neste MVP.
 *
 * Recursos C++20: concepts (FloatingPoint), if constexpr por regime,
 * std::span/views zero-copy, retorno por valor (NRVO/move), guards via
 * validation.hpp. Header-only, STL puro, sem dependências novas.
 *
 * / KGD lumped pseudo-3D propagator (MVP): constant-height fracture, two
 * symmetric wings, plane-strain Sneddon elasticity, closed 2x2 lumped system
 * per step (no dense solve — see architecture note above), exact explicit
 * power-law steps (Carter leakoff → forward Euler). Q = total rate, q = Q/2
 * per wing, E′ = E/(1−ν²), K′ = √(32/π)·K_IC.
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace alakoro {
namespace geomecanica {

/**
 * @brief Vértice de regime de propagação da fratura.
 */
enum class RegimeFratura : std::uint8_t {
    Tenacidade,   ///< Vértice K: propagação governada por K_IC (L ∝ t^{2/3}).
    Viscosidade,  ///< Vértice M: propagação governada pela viscosidade (K_IC→0).
};

/**
 * @brief Modelo de leakoff (filtrado para a formação).
 */
enum class Leakoff : std::uint8_t {
    Nenhum,  ///< Sem leakoff (padrão): fechamento de volume exato.
    Carter,  ///< Leakoff de Carter lumped com exposição precoce (sem analítica).
};

/**
 * @brief Traits constexpr por regime de fratura (rótulos PT/EN).
 */
template <RegimeFratura R>
struct FractureRegimeTraits;

template <>
struct FractureRegimeTraits<RegimeFratura::Tenacidade> {
    static constexpr std::string_view nome_pt = "Tenacidade";
    static constexpr std::string_view nome_en = "Toughness-dominated";
    static constexpr std::string_view expoente_esperado = "2/3";
};

template <>
struct FractureRegimeTraits<RegimeFratura::Viscosidade> {
    static constexpr std::string_view nome_pt = "Viscosidade";
    static constexpr std::string_view nome_en = "Viscosity-dominated";
    static constexpr std::string_view expoente_esperado = "4/5";
};

/**
 * @brief Converte string (PT/EN) em RegimeFratura.
 * @throws std::invalid_argument Se o nome for desconhecido (mensagem PT).
 */
[[nodiscard]] inline RegimeFratura regime_fratura_from_string(std::string_view nome) {
    if (nome == "tenacidade" || nome == "toughness" || nome == "K") {
        return RegimeFratura::Tenacidade;
    }
    if (nome == "viscosidade" || nome == "viscosity" || nome == "M") {
        return RegimeFratura::Viscosidade;
    }
    throw std::invalid_argument(
        "regime_fratura: regime desconhecido '" + std::string(nome) +
        "' (use 'tenacidade' ou 'viscosidade')");
}

/**
 * @brief Converte string (PT/EN) em Leakoff.
 * @throws std::invalid_argument Se o nome for desconhecido (mensagem PT).
 */
[[nodiscard]] inline Leakoff leakoff_from_string(std::string_view nome) {
    if (nome == "nenhum" || nome == "none" || nome == "off") {
        return Leakoff::Nenhum;
    }
    if (nome == "carter" || nome == "Carter") {
        return Leakoff::Carter;
    }
    throw std::invalid_argument(
        "leakoff: modelo desconhecido '" + std::string(nome) +
        "' (use 'nenhum' ou 'carter')");
}

/**
 * @brief Parâmetros do propagador KGD lumped (unidades SI).
 *
 * Convenção de vazão: `vazao_m3_s` é a vazão TOTAL das duas asas (q = Q/2
 * por asa). `leakoff_m_s_sqrt` é 2·c_l de Carter [m/s^{1/2}] (>= 0).
 */
struct ParametrosGeomec {
    double e_pascal;            ///< Módulo de Young E [Pa].
    double poisson;             ///< Coeficiente de Poisson ν, 0 <= ν < 0.5.
    double k1c_pam_sqrt;        ///< Tenacidade K_IC [Pa·m^{1/2}] (vértice K).
    double viscosidade_pa_s;    ///< Viscosidade do fluido μ [Pa·s].
    double vazao_m3_s;          ///< Vazão TOTAL Q [m³/s] (q = Q/2 por asa).
    double altura_m;            ///< Altura constante H da fratura [m].
    double tempo_total_s;       ///< Horizonte da simulação [s].
    double leakoff_m_s_sqrt = 0.0;  ///< 2·c_l de Carter [m/s^{1/2}], >= 0.
    std::size_t n_passos;       ///< Número de passos temporais (>= 50).
    std::size_t n_x;            ///< Pontos da malha do perfil (>= 64).
    RegimeFratura regime = RegimeFratura::Tenacidade;  ///< Regime (redundante ao template).
    Leakoff leakoff = Leakoff::Nenhum;                 ///< Modelo de leakoff.
};

/**
 * @brief Resultado da propagação KGD (proprietário, move-only).
 *
 * Mantém as séries temporais e o perfil de abertura do último instante.
 * Cópia excluída; movimento `noexcept` (buffers grandes seguem para as
 * camadas de visualização/processamento sem custo).
 */
template <FloatingPoint T>
struct ResultadoGeomec {
    std::vector<T> tempos_s;         ///< Instantes armazenados t_k [s].
    std::vector<T> comprimento_m;    ///< Half-length por asa L(t_k) [m].
    std::vector<T> abertura_max_m;   ///< Abertura máxima w_max(t_k) [m].
    std::vector<T> pressao_net_pa;   ///< Pressão líquida de entrada p_net(0) [Pa].
    std::vector<T> perfil_x_m;       ///< Malha estática [0, L_final] (n_x pontos).
    std::vector<T> perfil_abertura_m;///< Abertura Sneddon no último instante [m].
    T e_linha_pa;                    ///< E′ = E/(1−ν²) [Pa].
    T w_max_analitico_m;             ///< Referência Sneddon no instante final [m].
    T p_net_analitico_pa;            ///< Referência Sneddon no instante final [Pa].
    std::size_t n_passos_efetivos;   ///< Passos efetivamente armazenados.

    ResultadoGeomec() = default;
    ~ResultadoGeomec() = default;

    ResultadoGeomec(ResultadoGeomec&&) noexcept = default;
    ResultadoGeomec& operator=(ResultadoGeomec&&) noexcept = default;
    ResultadoGeomec(const ResultadoGeomec&) = delete;
    ResultadoGeomec& operator=(const ResultadoGeomec&) = delete;
};

static_assert(!std::is_copy_constructible_v<ResultadoGeomec<double>>,
              "ResultadoGeomec possui buffers proprietarios e deve ser move-only");
static_assert(std::is_nothrow_move_constructible_v<ResultadoGeomec<double>> &&
              std::is_nothrow_move_assignable_v<ResultadoGeomec<double>>,
              "Movimento de ResultadoGeomec deve ser noexcept");

/**
 * @brief Métricas de validação da propagação contra os fechamentos analíticos.
 */
template <FloatingPoint T>
struct MetricasValidacao {
    T erro_volume;      ///< |2H(π/2)w_maxL − (Qt − V_leak)|/(Qt − V_leak) no final.
    T erro_tenacidade;  ///< |p̄√(πL) − K_IC|/K_IC (NaN no regime viscoso).
    T expoente_loglog;  ///< Expoente da regressão log-log L×t em [0.1, 1.0]·t_total.
    T r2_loglog;        ///< R² da regressão log-log (esperado ~1.0).
};

// ─────────────────────────────────────────────────────────────────────────────
// Funções analíticas elementares
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Módulo de elasticidade de plano de deformação E′ = E/(1−ν²) [Pa].
 * @throws std::invalid_argument Se E não for finito/positivo ou ν ∉ [0, 0.5).
 */
template <FloatingPoint T>
[[nodiscard]] inline T modulo_plano_deformacao(T e_pascal, T poisson) {
    validation::require_positive_finite(static_cast<double>(e_pascal), "e_pascal");
    if (!(poisson >= T{0}) || !(poisson < T{0.5}) || !std::isfinite(poisson)) {
        throw std::invalid_argument("poisson deve ser finito e em [0, 0.5)");
    }
    return e_pascal / (T{1} - poisson * poisson);
}

/**
 * @brief Abertura Sneddon/Griffith w(x) = (4·p_net/E′)·√(L² − x²) [m].
 *
 * @param p_net_pa Pressão líquida uniforme equivalente p̄ [Pa].
 * @param x_m Posição ao longo da asa [m], |x| <= L.
 * @param meio_comprimento_m Half-length L da asa [m].
 * @param e_linha_pa Módulo de plano de deformação E′ [Pa].
 * @returns Abertura local [m]; zero em |x| = L.
 * @throws std::invalid_argument Se parâmetros não forem finitos/positivos ou |x| > L.
 */
template <FloatingPoint T>
[[nodiscard]] inline T abertura_sneddon(T p_net_pa, T x_m, T meio_comprimento_m,
                                        T e_linha_pa) {
    validation::require_positive_finite(static_cast<double>(p_net_pa), "p_net_pa");
    validation::require_positive_finite(static_cast<double>(meio_comprimento_m),
                                        "meio_comprimento_m");
    validation::require_positive_finite(static_cast<double>(e_linha_pa), "e_linha_pa");
    validation::require_finite_param(static_cast<double>(x_m), "x_m");
    if (std::abs(x_m) > meio_comprimento_m) {
        throw std::invalid_argument("abertura_sneddon: |x_m| deve ser <= meio_comprimento_m");
    }
    const T raiz = std::sqrt(std::max<T>(meio_comprimento_m * meio_comprimento_m -
                                             x_m * x_m,
                                         T{0}));
    return (T{4} * p_net_pa / e_linha_pa) * raiz;
}

/**
 * @brief Intensidade de tensão de modo I no bico, K_I = p̄·√(πL) [Pa·m^{1/2}].
 */
template <FloatingPoint T>
[[nodiscard]] inline T intensidade_tenacidade_sneddon(T p_net_pa, T meio_comprimento_m) {
    validation::require_positive_finite(static_cast<double>(p_net_pa), "p_net_pa");
    validation::require_positive_finite(static_cast<double>(meio_comprimento_m),
                                        "meio_comprimento_m");
    return p_net_pa * std::sqrt(std::numbers::pi_v<T> * meio_comprimento_m);
}

/**
 * @brief Comprimento analítico do vértice de tenacidade (sem leakoff).
 *
 * Derivação (internamente consistente com o propagador): critério K_I = K_IC
 * dá p̄ = K_IC/√(πL); o armazenamento por asa S = (π/2)·H·w_max·L com
 * w_max = 4p̄L/E′ vira S = 2√π·H·K_IC·L^{3/2}/E′; o balanço q·t = S integra
 * em L(t) = [q·E′·t/(2√π·H·K_IC)]^{2/3} com q = Q/2:
 *   L(t) = [Q·E′·t/(4√π·H·K_IC)]^{2/3}  ∝ t^{2/3}.
 * A constante (4√π)^{−2/3} = 0,2712 coincide com a solução auto-similar
 * clássica (Detournay 2004, com K′ = √(32/π)·K_IC) em ~0,3%.
 *
 * @param mu Viscosidade [Pa·s] (não usada no vértice K; validada por completude).
 */
template <FloatingPoint T>
[[nodiscard]] inline T comprimento_kgd_analitico(T e_linha_pa, T k1c, T mu,
                                                 T q_total_m3_s, T h_m, T t_s) {
    validation::require_positive_finite(static_cast<double>(e_linha_pa), "e_linha_pa");
    validation::require_positive_finite(static_cast<double>(k1c), "k1c");
    validation::require_positive_finite(static_cast<double>(mu), "mu");
    validation::require_positive_finite(static_cast<double>(q_total_m3_s), "q_total_m3_s");
    validation::require_positive_finite(static_cast<double>(h_m), "h_m");
    validation::require_positive_finite(static_cast<double>(t_s), "t_s");
    const T q = q_total_m3_s / T{2};  // por asa
    const T arg = q * e_linha_pa * t_s /
                  (T{2} * std::sqrt(std::numbers::pi_v<T>) * h_m * k1c);
    return std::pow(arg, T{2} / T{3});
}

// ─────────────────────────────────────────────────────────────────────────────
// Detalhe: validação, fechamentos e marcha
// ─────────────────────────────────────────────────────────────────────────────
namespace detail {

/** @brief Valida os parâmetros do propagador (guards PT via validation.hpp). */
inline void valida_parametros(const ParametrosGeomec& p) {
    constexpr std::string_view fn = "geomecanica::propaga_kgd";
    validation::require_positive_finite(p.e_pascal, std::string(fn) + ": e_pascal");
    if (!(p.poisson >= 0.0) || !(p.poisson < 0.5) || !std::isfinite(p.poisson)) {
        throw std::invalid_argument(std::string(fn) + ": poisson deve ser finito e em [0, 0.5)");
    }
    if (p.regime == RegimeFratura::Tenacidade) {
        validation::require_positive_finite(p.k1c_pam_sqrt,
                                            std::string(fn) + ": k1c_pam_sqrt");
    } else {
        validation::require_finite_param(p.k1c_pam_sqrt,
                                         std::string(fn) + ": k1c_pam_sqrt");
    }
    validation::require_positive_finite(p.viscosidade_pa_s,
                                        std::string(fn) + ": viscosidade_pa_s");
    validation::require_positive_finite(p.vazao_m3_s, std::string(fn) + ": vazao_m3_s");
    validation::require_positive_finite(p.altura_m, std::string(fn) + ": altura_m");
    validation::require_positive_finite(p.tempo_total_s,
                                        std::string(fn) + ": tempo_total_s");
    validation::require_nonnegative_finite(p.leakoff_m_s_sqrt,
                                           std::string(fn) + ": leakoff_m_s_sqrt");
    if (p.n_passos < 50) {
        throw std::invalid_argument(std::string(fn) + ": n_passos deve ser >= 50");
    }
    if (p.n_x < 64) {
        throw std::invalid_argument(std::string(fn) + ": n_x deve ser >= 64");
    }
}

/** @brief Constante de calibração lumped do vértice viscoso (γ_v). */
inline constexpr double gama_vicoso = 0.616;

/**
 * @brief Leakoff Carter lumped acumulado nas DUAS asas [m³]:
 *        V = 4·(2c_l)·H·L·√t (2 asas × 2 faces × área H·L exposta desde t≈0).
 */
template <FloatingPoint T>
[[nodiscard]] inline T volume_leakoff_total(T dois_cl, T h, T L, T t) {
    return T{4} * dois_cl * h * L * std::sqrt(t);
}

/**
 * @brief Taxa de leakoff explícita por asa [m³/s], desprezando o termo de
 *        expansão dL/dt na derivada (Euler explícito; documentado no cabeçalho).
 */
template <FloatingPoint T>
[[nodiscard]] inline T taxa_leakoff_asa(T dois_cl, T h, T L, T t) {
    return dois_cl * h * L / std::sqrt(t);  // 2 faces × (2c_l) × H × L / (2√t)
}

} // namespace detail

/**
 * @brief Propaga a fratura KGD lumped (duas asas, altura H constante).
 *
 * Marcha temporal explícita em t ∈ (0, t_total] com n_passos uniformes. Em
 * cada passo, dado L, resolve FECHADO o sistema lumped 2×2:
 *   - Tenacidade (if constexpr): p̄ = K_IC/√(πL), w_max = 4p̄L/E′.
 *   - Viscosidade: w_max pelo balanço de volume (com leakoff acumulado),
 *     p̄ = E′·w_max/(4L) e Δp_lub = 12·μ·q·L/(H·w̄³), w̄ = (π/4)·w_max;
 *     pressão de entrada p_net(0) = p̄ + Δp_lub.
 * O avanço dL/dt é a ODE tipo Kanninen do cabeçalho; com leakoff desligado é
 * integrada exatamente por passo (variáveis separadas), com Carter ligado
 * usa-se Euler explícito. O perfil de abertura é avaliado na malha estática
 * [0, L_final] com a forma de Sneddon no último instante.
 *
 * @tparam T Tipo de ponto flutuante.
 * @tparam R Regime (template autoritativo; `p.regime` deve coincidir).
 * @throws std::invalid_argument Se os parâmetros forem inválidos (guards PT).
 * @throws std::runtime_error Se o balanço de volume ficar não positivo (Carter).
 */
template <FloatingPoint T, RegimeFratura R = RegimeFratura::Tenacidade>
[[nodiscard]] ResultadoGeomec<T> propaga_kgd(const ParametrosGeomec& p) {
    constexpr std::string_view fn = "geomecanica::propaga_kgd";
    if (p.regime != R) {
        throw std::invalid_argument(
            std::string(fn) + ": p.regime difere do parametro de template");
    }
    detail::valida_parametros(p);

    const T e_linha = modulo_plano_deformacao<T>(static_cast<T>(p.e_pascal),
                                                 static_cast<T>(p.poisson));
    const T q = static_cast<T>(p.vazao_m3_s) / T{2};       // por asa
    const T Q = static_cast<T>(p.vazao_m3_s);              // total
    const T H = static_cast<T>(p.altura_m);
    const T mu = static_cast<T>(p.viscosidade_pa_s);
    const T mu_linha = T{12} * mu;                          // convenção Detournay
    const T k1c = static_cast<T>(p.k1c_pam_sqrt);
    const T dois_cl = static_cast<T>(p.leakoff_m_s_sqrt);   // 2·c_l
    const T t_total = static_cast<T>(p.tempo_total_s);
    const bool com_leakoff = (p.leakoff == Leakoff::Carter);
    const T dt = t_total / static_cast<T>(p.n_passos);

    ResultadoGeomec<T> r;
    r.e_linha_pa = e_linha;
    r.tempos_s.reserve(p.n_passos);
    r.comprimento_m.reserve(p.n_passos);
    r.abertura_max_m.reserve(p.n_passos);
    r.pressao_net_pa.reserve(p.n_passos);

    // Constante da lei de potência por asa (sem leakoff), para o passo exato.
    // Tenacidade: d(L^{3/2})/dt = q·E′/(2√π·H·K_IC).
    // Viscosidade: L(t) = γ_v·(E′·q³·t⁴/(μ′·H⁴))^{1/5}.
    const T c_tenacidade = q * e_linha /
                           (T{2} * std::sqrt(std::numbers::pi_v<T>) * H * k1c);
    const T c_viscosidade =
        static_cast<T>(detail::gama_vicoso) *
        std::pow(e_linha * q * q * q / (mu_linha * H * H * H * H), T{1} / T{5});

    T V_leak = T{0};  // acumulado total (Euler explícito quando Carter)

    auto estado = [&](T t, T L, T& w_max, T& p_bar, T& p_entrada) {
        // Leakoff Carter lumped com exposição precoce (fechamento, não taxa).
        const T v_leak = com_leakoff ? detail::volume_leakoff_total(dois_cl, H, L, t)
                                     : T{0};
        if constexpr (R == RegimeFratura::Tenacidade) {
            // Fechamento do vértice K: critério K_I = K_IC.
            p_bar = k1c / std::sqrt(std::numbers::pi_v<T> * L);
            w_max = T{4} * p_bar * L / e_linha;
            (void)v_leak;  // armazenamento do vértice K é exato por construção
        } else {
            // Fechamento do vértice M: balanço de volume por asa
            // (π/2)·H·w_max·L = q·t − V_leak/2.
            const T inj_asas = q * t - v_leak / T{2};
            if (!(inj_asas > T{0})) {
                throw std::runtime_error(
                    std::string(fn) + ": volume injetado insuficiente para o "
                                      "armazenamento (leakoff Carter excessivo)");
            }
            w_max = T{2} * inj_asas / (std::numbers::pi_v<T> * H * L);
            p_bar = e_linha * w_max / (T{4} * L);
        }
        // Pressão de entrada: Sneddon + queda de lubrificação de Poiseuille
        // com largura média w̄ = (π/4)·w_max (crescente com L).
        const T w_medio = (std::numbers::pi_v<T> / T{4}) * w_max;
        const T dp_lub = T{12} * mu * q * L / (H * w_medio * w_medio * w_medio);
        p_entrada = p_bar + dp_lub;
    };

    T L = T{0};
    for (std::size_t k = 1; k <= p.n_passos; ++k) {
        const T t = static_cast<T>(k) * dt;
        // Avanço dL/dt (ODE tipo Kanninen do cabeçalho).
        if (com_leakoff) {
            if (k == 1) {
                // Semente: lei fechada sem leakoff avaliada em t_1 (aproximação
                // explícita documentada; evita a singularidade L=0 do Euler).
                L = (R == RegimeFratura::Tenacidade)
                        ? std::pow(c_tenacidade * t, T{2} / T{3})
                        : c_viscosidade * std::pow(t, T{4} / T{5});
            } else {
                // Euler explícito com taxa de leakoff por asa.
                const T rate = detail::taxa_leakoff_asa(dois_cl, H, L, t - dt);
                if constexpr (R == RegimeFratura::Tenacidade) {
                    const T den = T{3} * std::sqrt(std::numbers::pi_v<T>) * H * k1c *
                                  std::sqrt(L);
                    L = L + dt * (q - rate) * e_linha / den;
                } else {
                    const T inj = Q * t - V_leak;
                    const T passo = (inj > T{0}) ? dt * (T{8} / T{5}) * (q - rate) * L / inj
                                                 : T{0};
                    L = L + passo;
                }
            }
            // Taxa explícita do passo para acumular o leakoff.
            const T rate = detail::taxa_leakoff_asa(dois_cl, H, L, t);
            V_leak += T{2} * rate * dt;  // duas asas
        } else if constexpr (R == RegimeFratura::Tenacidade) {
            // Passo exato: L^{3/2} avança linearmente; semente L(dt) exata.
            L = (k == 1) ? std::pow(c_tenacidade * t, T{2} / T{3})
                         : std::pow(std::pow(L, T{3} / T{2}) + c_tenacidade * dt,
                                    T{2} / T{3});
        } else {
            // Passo exato da lei L ∝ t^{4/5}; semente L(dt) exata.
            L = (k == 1) ? c_viscosidade * std::pow(t, T{4} / T{5})
                         : L * std::pow(t / (t - dt), T{4} / T{5});
        }

        T w_max, p_bar, p_entrada;
        estado(t, L, w_max, p_bar, p_entrada);
        r.tempos_s.push_back(t);
        r.comprimento_m.push_back(L);
        r.abertura_max_m.push_back(w_max);
        r.pressao_net_pa.push_back(p_entrada);
    }

    // Referências analíticas (leakoff desligado) no instante final.
    const T L_f = r.comprimento_m.back();
    if constexpr (R == RegimeFratura::Tenacidade) {
        const T L_ref = comprimento_kgd_analitico<T>(e_linha, k1c, mu, Q, H, t_total);
        r.w_max_analitico_m = T{4} * k1c * std::sqrt(L_ref) /
                              (e_linha * std::sqrt(std::numbers::pi_v<T>));
        r.p_net_analitico_pa = k1c / std::sqrt(std::numbers::pi_v<T> * L_ref);
    } else {
        const T L_ref = c_viscosidade * std::pow(t_total, T{4} / T{5});
        const T w_ref = T{2} * q * t_total / (std::numbers::pi_v<T> * H * L_ref);
        r.w_max_analitico_m = w_ref;
        r.p_net_analitico_pa = e_linha * w_ref / (T{4} * L_ref);
    }

    // Perfil de abertura: malha estática [0, L_final], forma de Sneddon com a
    // pressão líquida equivalente p̄ do instante final (w(0) = w_max por
    // construção em ambos os regimes).
    T w_f, p_bar_f, p_ent_f;
    estado(t_total, L_f, w_f, p_bar_f, p_ent_f);
    (void)p_ent_f;
    r.perfil_x_m.resize(p.n_x);
    r.perfil_abertura_m.resize(p.n_x);
    for (std::size_t i = 0; i < p.n_x; ++i) {
        const T x = L_f * static_cast<T>(i) / static_cast<T>(p.n_x - 1);
        r.perfil_x_m[i] = x;
        r.perfil_abertura_m[i] =
            abertura_sneddon<T>(p_bar_f, x, L_f, e_linha);
    }

    r.n_passos_efetivos = r.tempos_s.size();
    return r;
}

/**
 * @brief Valida o resultado da propagação contra os fechamentos analíticos.
 *
 * - erro_volume: |2·H·(π/2)·w_max·L − (Q·t − V_leak)|/(Q·t − V_leak) no
 *   instante final (V_leak lumped de Carter; 0 sem leakoff).
 * - erro_tenacidade: |p̄·√(πL) − K_IC|/K_IC com p̄ = E′·w_max/(4L)
 *   (NaN no regime viscoso, que ignora K_IC).
 * - expoente_loglog / r2_loglog: regressão linear de ln L × ln t na janela
 *   t ∈ [0.1, 1.0]·t_total (esperado 2/3 no vértice K, 4/5 no vértice M).
 *
 * @throws std::invalid_argument Se as séries forem vazias/não finitas ou a
 *         janela tiver menos de 8 pontos.
 */
template <FloatingPoint T>
[[nodiscard]] MetricasValidacao<T> valida_kgd(const ResultadoGeomec<T>& r,
                                              const ParametrosGeomec& p) {
    constexpr std::string_view fn = "geomecanica::valida_kgd";
    const std::size_t n = r.tempos_s.size();
    if (n == 0 || r.comprimento_m.size() != n || r.abertura_max_m.size() != n) {
        throw std::invalid_argument(
            std::string(fn) + ": series temporais vazias ou com tamanhos inconsistentes");
    }
    validation::require_finite_data(std::span<const T>(r.tempos_s), fn);
    validation::require_finite_data(std::span<const T>(r.comprimento_m), fn);
    validation::require_finite_data(std::span<const T>(r.abertura_max_m), fn);

    const T e_linha = modulo_plano_deformacao<T>(static_cast<T>(p.e_pascal),
                                                 static_cast<T>(p.poisson));
    const T Q = static_cast<T>(p.vazao_m3_s);
    const T H = static_cast<T>(p.altura_m);
    const T t_total = static_cast<T>(p.tempo_total_s);
    const T L_f = r.comprimento_m.back();
    const T w_f = r.abertura_max_m.back();
    validation::require_positive_finite(static_cast<double>(L_f), "L_final");
    validation::require_positive_finite(static_cast<double>(w_f), "w_max_final");

    // Fechamento de volume no instante final (spec: 2·H·(π/2)·w_max·L).
    const T v_leak = (p.leakoff == Leakoff::Carter)
                         ? detail::volume_leakoff_total<T>(static_cast<T>(p.leakoff_m_s_sqrt),
                                                           H, L_f, t_total)
                         : T{0};
    const T armazenamento = T{2} * H * (std::numbers::pi_v<T> / T{2}) * w_f * L_f;
    const T injetado = Q * t_total - v_leak;
    if (!(injetado > T{0})) {
        throw std::invalid_argument(
            std::string(fn) + ": volume injetado menos leakoff deve ser > 0");
    }
    const T erro_volume = std::abs(armazenamento - injetado) / injetado;

    // Fechamento de tenacidade (vértice K apenas).
    T erro_tenacidade = std::numeric_limits<T>::quiet_NaN();
    if (p.regime == RegimeFratura::Tenacidade) {
        const T p_bar = e_linha * w_f / (T{4} * L_f);
        const T ki = p_bar * std::sqrt(std::numbers::pi_v<T> * L_f);
        erro_tenacidade = std::abs(ki - static_cast<T>(p.k1c_pam_sqrt)) /
                          static_cast<T>(p.k1c_pam_sqrt);
    }

    // Regressão log-log L × t na janela [0.1, 1.0]·t_total.
    std::vector<T> lx, ly;
    for (std::size_t i = 0; i < n; ++i) {
        if (r.tempos_s[i] >= T{0.1} * t_total && r.tempos_s[i] <= t_total &&
            r.comprimento_m[i] > T{0}) {
            lx.push_back(std::log(r.tempos_s[i]));
            ly.push_back(std::log(r.comprimento_m[i]));
        }
    }
    if (lx.size() < 8) {
        throw std::invalid_argument(
            std::string(fn) + ": janela [0.1, 1.0]*t_total com menos de 8 pontos");
    }
    const T m = static_cast<T>(lx.size());
    T sx = T{0}, sy = T{0}, sxx = T{0}, sxy = T{0}, syy = T{0};
    for (std::size_t i = 0; i < lx.size(); ++i) {
        sx += lx[i];
        sy += ly[i];
        sxx += lx[i] * lx[i];
        sxy += lx[i] * ly[i];
        syy += ly[i] * ly[i];
    }
    const T denom = m * sxx - sx * sx;
    const T escala = m * sxx + sx * sx + static_cast<T>(1e-30);
    T expoente, r2;
    if (std::abs(denom) < static_cast<T>(1e-12) * escala) {
        expoente = T{0};
        r2 = T{1};
    } else {
        expoente = (m * sxy - sx * sy) / denom;
        const T a = (sy - expoente * sx) / m;
        T sse = T{0};
        for (std::size_t i = 0; i < lx.size(); ++i) {
            const T e = ly[i] - a - expoente * lx[i];
            sse += e * e;
        }
        const T media = sy / m;
        const T sst = std::max<T>(syy - m * media * media, T{0});
        r2 = (sst <= std::numeric_limits<T>::epsilon() * std::max<T>(syy, T{1}))
                 ? T{1}
                 : T{1} - sse / sst;
    }

    return MetricasValidacao<T>{erro_volume, erro_tenacidade, expoente, r2};
}

} // namespace geomecanica
} // namespace alakoro
