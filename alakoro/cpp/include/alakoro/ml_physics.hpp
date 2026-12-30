/**
 * @file ml_physics.hpp
 * @brief Regras físicas pós-modelo da Fase 10 (ML híbrido físico-guidado):
 *        cada predição de evento é avaliada contra o pedaço de dados (patch)
 *        onde foi detectada, antes de virar saída do pipeline.
 *
 * Header-only, C++20, STL puro. A ideia é barata e deliberada: o modelo ML
 * propõe (tipo, localização, confiança) e a física dispõe — uma predição que
 * exige velocidade aparente maior que o som na fibra, gradiente térmico fora
 * da faixa geotérmica plausível ou evidência local abaixo do contraste mínimo
 * é reprovada com motivo legível (PT), sem tocar na confiança do modelo.
 *
 * Três verificações independentes:
 *   1. Velocidade aparente (sempre, dados DAS/strain): correlação cruzada
 *      (molde np.correlate do extrator Python, ML:D-04) entre as colunas
 *      vizinhas ao pico (loc_z−1, loc_z+1; vizinhas disponíveis nas bordas)
 *      num trecho temporal centrado em loc_t. v = sign(lag)·dz/(dt·|lag|)
 *      para o lag do máximo; lag 0 (evento estático) ou correlação ~0 deixam
 *      a velocidade indeterminada (NaN) **sem violação** — indeterminado não
 *      é violação.
 *      |v| > velocidade_som_fibra_m_s → VelocidadeSom (rejeição absoluta);
 *      caso contrário |v| > velocidade_plausivel_max_m_s → VelocidadePlausivel.
 *   2. Gradiente térmico (apenas se e_termica): média das diferenças centrais
 *      dT/dz ao longo da coluna loc_t na janela [loc_z − janela_canais,
 *      loc_z + janela_canais]. |grad| fora de [min, max] (ou não finito) →
 *      GradienteTermico (anomalia térmica sem gradiente plausível).
 *   3. Contraste local (sempre): pico |valor| da coluna loc_t na janela
 *      espacial ±janela_canais contra o fundo robusto (mediana e MAD da
 *      janela, excluída a própria amostra do pico). contraste < mínimo →
 *      ContrasteLocal (evento sem evidência local).
 *
 * / Post-model physics gate (Phase 10, physics-guided hybrid ML). Each ML
 * event prediction is checked against its own detection patch: apparent
 * velocity from normalized cross-correlation between neighbour columns,
 * plausible geothermal gradient for thermal events, and robust local
 * contrast. An indeterminate measurement is NaN and is NOT a violation.
 *
 * Recursos C++20: concepts (FloatingPoint), std::span views (zero-copy),
 * retorno move-only por valor, guards PT via validation.hpp (CL-01).
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/validation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace alakoro {
namespace ml_physics {

/**
 * @brief Limiares físicos configuráveis do gate pós-modelo.
 *
 * Valores default calibrados para DAS de poço (som na fibra ~5 km/s, eventos
 * hidráulicos tipicamente < 1,5 km/s aparentes, gradiente geotérmico normal
 * 15–45 °C/km).
 *
 * / Configurable physical thresholds for the post-model gate.
 */
struct LimiaresFisicos {
    double velocidade_som_fibra_m_s = 5000.0;      ///< Rejeição absoluta: |v| nunca excede o som na fibra [m/s].
    double velocidade_plausivel_max_m_s = 1500.0;  ///< Limite plausível para eventos de poço [m/s].
    double gradiente_termico_min_cpm = 0.015;      ///< Faixa geotérmica plausível [°C/m].
    double gradiente_termico_max_cpm = 0.045;      ///< Faixa geotérmica plausível [°C/m].
    double contraste_sigma_minimo = 2.0;           ///< Pico da janela vs fundo local [σ robustos].
    std::size_t janela_canais = 10;                ///< Janela espacial do gradiente/contraste (≥ 2 canais).
};

/**
 * @brief Restrição física violada (índice estável para violacoes[]).
 *
 * / Which physical constraint was violated (stable index into violacoes[]).
 */
enum class RestricaoViolada : std::uint8_t {
    VelocidadeSom = 0,    ///< |v aparente| > velocidade_som_fibra_m_s.
    VelocidadePlausivel,  ///< som ≥ |v| > velocidade_plausivel_max_m_s.
    GradienteTermico,     ///< Gradiente térmico fora da faixa geotérmica plausível.
    ContrasteLocal,       ///< Pico local abaixo do contraste mínimo (sem evidência).
    _N                    ///< Número de restrições (tamanho de violacoes).
};

/**
 * @brief Veredito físico de uma predição (proprietário, move-only).
 *
 * Campos de medida são NaN quando indeterminados (velocidade estática ou sem
 * correlação; gradiente quando o evento não é térmico). `violacoes` é
 * indexada por RestricaoViolada com tamanho _N; `motivos` tem um texto PT
 * por violação, na mesma ordem.
 *
 * / Physics verdict for one prediction. Measurement fields are NaN when
 * indeterminate; violacoes is indexed by RestricaoViolada (size _N).
 */
template <FloatingPoint T>
struct VereditoFisico {
    bool aprovada = false;              ///< true = nenhuma violação.
    T velocidade_aparente_m_s = std::numeric_limits<T>::quiet_NaN();  ///< NaN se indeterminada.
    T gradiente_local_cpm = std::numeric_limits<T>::quiet_NaN();      ///< NaN se não e_termica ou indeterminado.
    T contraste_sigma = std::numeric_limits<T>::quiet_NaN();          ///< NaN se indeterminado.
    std::vector<bool> violacoes;        ///< Índice por RestricaoViolada (size _N).
    std::vector<std::string> motivos;   ///< PT, um motivo por violação.

    VereditoFisico() = default;
    ~VereditoFisico() = default;

    VereditoFisico(VereditoFisico&&) noexcept = default;
    VereditoFisico& operator=(VereditoFisico&&) noexcept = default;
    VereditoFisico(const VereditoFisico&) = delete;
    VereditoFisico& operator=(const VereditoFisico&) = delete;
};

static_assert(!std::is_copy_constructible_v<VereditoFisico<double>>,
              "VereditoFisico possui buffers proprietarios e deve ser move-only");
static_assert(std::is_nothrow_move_constructible_v<VereditoFisico<double>> &&
              std::is_nothrow_move_assignable_v<VereditoFisico<double>>,
              "Movimento de VereditoFisico deve ser noexcept");

namespace detail {

/// Mediana de uma amostra (copia e ordena; janelas são pequenas).
template <FloatingPoint T>
inline T mediana(std::vector<T> amostras) {
    if (amostras.empty()) return std::numeric_limits<T>::quiet_NaN();
    std::sort(amostras.begin(), amostras.end());
    const std::size_t n = amostras.size();
    if (n % 2 == 1) return amostras[n / 2];
    return (amostras[n / 2 - 1] + amostras[n / 2]) / T{2};
}

/// σ robusto da janela via MAD: 1.4826·mediana(|x − mediana(x)|).
template <FloatingPoint T>
inline T sigma_robusto(std::vector<T> amostras) {
    const T med = mediana(amostras);
    for (auto& x : amostras) x = std::abs(x - med);
    return T{1.4826} * mediana(std::move(amostras));
}

} // namespace detail

/**
 * @brief Avalia uma predição de evento contra o patch onde foi detectada.
 *
 * Veredito independente do tipo predito pelo modelo: a velocidade aparente e
 * o contraste local são sempre medidos (dados DAS/strain); o gradiente
 * térmico só é medido (e só pode violar) quando `e_termica` é true — para
 * eventos não térmicos `gradiente_local_cpm` fica NaN e GradienteTermico
 * nunca é registrado. Medidas indeterminadas (evento estático, correlação ~0,
 * janela degenerada) produzem NaN **sem violação**: o gate reprova apenas
 * evidência física contrária, nunca ausência de evidência.
 *
 * Correlação cruzada: entre as colunas loc_z−1 e loc_z+1 (nas bordas usa-se
 * o par disponível: (0,1) ou (n_z−2, n_z−1)) no trecho temporal
 * [loc_t − W, loc_t + W] com W = min(janela_canais, n_t/4), no molde do
 * extrator Python (np.correlate full sobre sinais demeanados, somas norma-
 * lizadas por L·σa·σb). A penalidade de sobreposição decresce a correlação
 * com |lag|, estabilizando o pico. O lag do máximo global define
 * v = sign(lag)·dz/(dt·|lag|); se o máximo ocorre em lag 0 (evento estático,
 * e.g. rampa suave ou sinal idêntico nas colunas) ou a correlação de pico é
 * ~0, a velocidade é indeterminada (NaN, sem violação).
 *
 * @param dados  Patch 2D row-major (tempo × canal), todas as amostras finitas.
 * @param n_t    Amostras temporais (≥ 2).
 * @param n_z    Canais espaciais (≥ 3).
 * @param dt_s   Passo temporal [s] (> 0, finito).
 * @param dz_m   Espaçamento entre canais [m] (> 0, finito).
 * @param loc_t  Índice temporal do pico predito, dentro do domínio.
 * @param loc_z  Índice do canal do pico predito, dentro do domínio.
 * @param e_termica  true = evento térmico (mede/viola gradiente).
 * @param lim    Limiares físicos (default = LimiaresFisicos{}).
 *
 * @returns VereditoFisico move-only com medidas, violações e motivos PT.
 *
 * @throws std::invalid_argument Dados vazios/NaN/Inf (require_finite_data,
 *         CL-01), shape inconsistente, n_t < 2, n_z < 3, dt_s/dz_m não
 *         positivos, loc fora do domínio, janela_canais < 2 ou limiares
 *         não positivos/não finitos ou inconsistentes
 *         (som > plausível > 0, grad_min < grad_max).
 *
 * / Post-model physics gate. Always measures apparent velocity and local
 * contrast; measures the thermal gradient only for thermal events.
 * Indeterminate measurements are NaN and never violations — the gate only
 * rejects physics-contradicting evidence.
 */
template <FloatingPoint T>
[[nodiscard]] VereditoFisico<T> avalia_predicao(
    std::span<const T> dados, std::size_t n_t, std::size_t n_z,
    double dt_s, double dz_m,
    std::size_t loc_t, std::size_t loc_z, bool e_termica,
    const LimiaresFisicos& lim = {}) {
    constexpr std::string_view fn = "ml_physics::avalia_predicao";
    validation::require_valid_2d(dados, n_t, n_z, fn);
    if (n_t < 2) {
        throw std::invalid_argument(std::string(fn) + ": n_t deve ser >= 2");
    }
    if (n_z < 3) {
        throw std::invalid_argument(std::string(fn) + ": n_z deve ser >= 3");
    }
    validation::require_positive_finite(dt_s, std::string(fn) + ": dt_s");
    validation::require_positive_finite(dz_m, std::string(fn) + ": dz_m");
    if (loc_t >= n_t) {
        throw std::invalid_argument(std::string(fn) + ": loc_t fora do dominio [0, n_t)");
    }
    if (loc_z >= n_z) {
        throw std::invalid_argument(std::string(fn) + ": loc_z fora do dominio [0, n_z)");
    }
    if (lim.janela_canais < 2) {
        throw std::invalid_argument(std::string(fn) + ": janela_canais deve ser >= 2");
    }
    validation::require_positive_finite(lim.velocidade_som_fibra_m_s,
                                        std::string(fn) + ": velocidade_som_fibra_m_s");
    validation::require_positive_finite(lim.velocidade_plausivel_max_m_s,
                                        std::string(fn) + ": velocidade_plausivel_max_m_s");
    if (!(lim.velocidade_som_fibra_m_s > lim.velocidade_plausivel_max_m_s)) {
        throw std::invalid_argument(
            std::string(fn) +
            ": velocidade_som_fibra_m_s deve ser maior que velocidade_plausivel_max_m_s");
    }
    validation::require_positive_finite(lim.gradiente_termico_min_cpm,
                                        std::string(fn) + ": gradiente_termico_min_cpm");
    validation::require_positive_finite(lim.gradiente_termico_max_cpm,
                                        std::string(fn) + ": gradiente_termico_max_cpm");
    if (!(lim.gradiente_termico_min_cpm < lim.gradiente_termico_max_cpm)) {
        throw std::invalid_argument(
            std::string(fn) +
            ": gradiente_termico_min_cpm deve ser menor que gradiente_termico_max_cpm");
    }
    validation::require_nonnegative_finite(lim.contraste_sigma_minimo,
                                           std::string(fn) + ": contraste_sigma_minimo");

    VereditoFisico<T> v;
    v.violacoes.assign(static_cast<std::size_t>(RestricaoViolada::_N), false);
    const auto registra = [&](RestricaoViolada r, const std::string& motivo) {
        v.violacoes[static_cast<std::size_t>(r)] = true;
        v.motivos.push_back(motivo);
    };

    const auto at = [&](std::size_t t, std::size_t z) -> T {
        return dados[t * n_z + z];
    };

    // ─── 1. Velocidade aparente por correlação cruzada (sempre) ───
    // Par de colunas vizinhas ao pico: (loc_z−1, loc_z+1) no interior; nas
    // bordas usa-se o par disponível. Trecho temporal centrado em loc_t.
    std::size_t z_a = 0, z_b = 1;
    if (loc_z > 0 && loc_z + 1 < n_z) {
        z_a = loc_z - 1;
        z_b = loc_z + 1;
    } else if (loc_z > 0) {
        z_a = n_z - 2;
        z_b = n_z - 1;
    }
    const std::size_t w_t = std::min(lim.janela_canais, n_t / 4);
    const std::size_t t0 = (loc_t >= w_t) ? loc_t - w_t : 0;
    const std::size_t t1 = std::min(n_t - 1, loc_t + w_t);
    const std::size_t L = t1 - t0 + 1;

    std::vector<T> a(L), b(L);
    T ma = T{0}, mb = T{0};
    for (std::size_t i = 0; i < L; ++i) {
        a[i] = at(t0 + i, z_a);
        b[i] = at(t0 + i, z_b);
        ma += a[i];
        mb += b[i];
    }
    ma /= static_cast<T>(L);
    mb /= static_cast<T>(L);
    T va = T{0}, vb = T{0};
    for (std::size_t i = 0; i < L; ++i) {
        a[i] -= ma;
        b[i] -= mb;
        va += a[i] * a[i];
        vb += b[i] * b[i];
    }
    const T sa = std::sqrt(va);
    const T sb = std::sqrt(vb);
    constexpr T kEpsStd = static_cast<T>(1e-12);
    constexpr T kCorrMin = static_cast<T>(1e-6);
    if (sa > kEpsStd && sb > kEpsStd) {
        // Correlação no molde do extrator Python (ML:D-04, np.correlate full):
        // somas de produtos demeanados normalizadas por L·σa·σb (viés de
        // sobreposição fixo). A penalidade de sobreposição decresce a
        // correlação com |lag|, o que estabiliza o pico contra os falsos
        // máximos de janelas minúsculas que a normalização por sobreposição
        // produziria. Sinais muito suaves (rampa pura) têm pico em lag 0 e
        // ficam indeterminados — comportamento documentado, não violação.
        const std::size_t lag_max = L - 1;
        T melhor_corr = -std::numeric_limits<T>::infinity();
        long melhor_lag = 0;
        const T norm = static_cast<T>(L) * sa * sb;
        for (long lag = -static_cast<long>(lag_max);
             lag <= static_cast<long>(lag_max); ++lag) {
            const std::size_t lap = L - static_cast<std::size_t>(std::labs(lag));
            const std::size_t i_lo = static_cast<std::size_t>(std::max(0L, -lag));
            T soma = T{0};
            for (std::size_t k = 0; k < lap; ++k) {
                // b deslocado de `lag` relativamente a a: j = i + lag >= 0.
                const std::size_t i = i_lo + k;
                const std::size_t j = static_cast<std::size_t>(static_cast<long>(i) + lag);
                soma += a[i] * b[j];
            }
            const T corr = soma / norm;
            if (corr > melhor_corr) {
                melhor_corr = corr;
                melhor_lag = lag;
            }
        }
        // lag 0 (máximo em deslocamento nulo → evento estático) ou correlação
        // ~0 deixa a velocidade indeterminada: NaN e SEM violação.
        if (melhor_lag != 0 && melhor_corr > kCorrMin) {
            const T velocidade =
                (melhor_lag > 0 ? T{1} : T{-1}) * static_cast<T>(dz_m) /
                (static_cast<T>(dt_s) * static_cast<T>(std::labs(melhor_lag)));
            v.velocidade_aparente_m_s = velocidade;
            const T modulo = std::abs(velocidade);
            if (modulo > lim.velocidade_som_fibra_m_s) {
                std::ostringstream oss;
                oss << "velocidade aparente " << modulo
                    << " m/s excede o som na fibra ("
                    << lim.velocidade_som_fibra_m_s << " m/s)";
                registra(RestricaoViolada::VelocidadeSom, oss.str());
            } else if (modulo > lim.velocidade_plausivel_max_m_s) {
                std::ostringstream oss;
                oss << "velocidade aparente " << modulo
                    << " m/s acima do plausivel para eventos de poco ("
                    << lim.velocidade_plausivel_max_m_s << " m/s)";
                registra(RestricaoViolada::VelocidadePlausivel, oss.str());
            }
        }
    }

    // ─── Janela espacial comum (gradiente e contraste) ───
    const std::size_t z_lo = (loc_z >= lim.janela_canais) ? loc_z - lim.janela_canais : 0;
    const std::size_t z_hi = std::min(n_z - 1, loc_z + lim.janela_canais);

    // ─── 2. Gradiente térmico (apenas e_termica) ───
    if (e_termica) {
        T soma = T{0};
        std::size_t cnt = 0;
        for (std::size_t z = z_lo; z <= z_hi; ++z) {
            if (z >= 1 && z + 1 < n_z) {
                soma += (at(loc_t, z + 1) - at(loc_t, z - 1)) /
                        (T{2} * static_cast<T>(dz_m));
                ++cnt;
            }
        }
        const T grad = (cnt > 0) ? soma / static_cast<T>(cnt)
                                 : std::numeric_limits<T>::quiet_NaN();
        v.gradiente_local_cpm = grad;
        if (!std::isfinite(grad) || std::abs(grad) < lim.gradiente_termico_min_cpm ||
            std::abs(grad) > lim.gradiente_termico_max_cpm) {
            std::ostringstream oss;
            oss << "gradiente termico local " << grad << " C/m fora da faixa "
                << "geotermica plausivel [" << lim.gradiente_termico_min_cpm
                << ", " << lim.gradiente_termico_max_cpm << "] C/m";
            registra(RestricaoViolada::GradienteTermico, oss.str());
        }
    }

    // ─── 3. Contraste local (sempre) ───
    {
        std::vector<T> janela;
        janela.reserve(z_hi - z_lo + 1);
        std::size_t idx_pico = 0;
        T pico = T{0};
        for (std::size_t z = z_lo; z <= z_hi; ++z) {
            const T val = at(loc_t, z);
            janela.push_back(val);
            if (std::abs(val) > pico) {
                pico = std::abs(val);
                idx_pico = janela.size() - 1;
            }
        }
        // Fundo robusto: mediana e MAD da janela excluída a amostra do pico
        // (o próprio evento não deve contaminar a estimativa do fundo).
        std::vector<T> fundo;
        fundo.reserve(janela.size() - 1);
        for (std::size_t i = 0; i < janela.size(); ++i) {
            if (i != idx_pico) fundo.push_back(janela[i]);
        }
        const T sigma = detail::sigma_robusto(std::move(fundo));
        T contraste = std::numeric_limits<T>::quiet_NaN();
        if (std::isfinite(sigma) && sigma > T{0}) {
            contraste = pico / sigma;
        } else if (pico > T{0}) {
            contraste = std::numeric_limits<T>::infinity();  // pico em zona morta
        } else {
            contraste = T{0};  // janela uniformemente nula: sem evidência
        }
        v.contraste_sigma = contraste;
        if (std::isfinite(contraste) && contraste < lim.contraste_sigma_minimo) {
            std::ostringstream oss;
            oss << "contraste local " << contraste << " sigma abaixo do minimo "
                << lim.contraste_sigma_minimo << " sigma (evento sem evidencia local)";
            registra(RestricaoViolada::ContrasteLocal, oss.str());
        }
    }

    v.aprovada = std::none_of(v.violacoes.begin(), v.violacoes.end(),
                              [](bool x) { return x; });
    return v;
}

} // namespace ml_physics
} // namespace alakoro
