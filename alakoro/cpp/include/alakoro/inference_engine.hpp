/**
 * @file inference_engine.hpp
 * @brief Motor de inferência C++20 com metaprogramação e corrotinas internas.
 *
 * Prova de conceito do InferenceEngine do Alakoro. O objetivo é demonstrar
 * como C++20 moderno (concepts, if constexpr, variadic templates, fold
 * expressions e corrotinas) pode ser usado para implementar regras de
 * inferência tipadas por evento, depois expostas ao Python via pybind11.
 *
 * Design:
 *   - Cada evento canônico é um valor de enum (CanonicalEvent).
 *   - EventTraits<E> fornece nome, rótulos PT/EN e recomendação em tempo de
 *     compilação (constexpr std::string_view).
 *   - Cada regra é uma corrotina que produz InferenceResult via co_yield,
 *     permitindo pausar/resumir o processamento internamente.
 *   - A engine é um template variádico InferenceEngine<Events...> que, em
 *     tempo de compilação, registra quais regras executar. Usamos fold
 *     expressions para percorrer todas as regras.
 *   - Do ponto de vista do Python, a API exposta é síncrona: a engine
 *     consome o generator C++ internamente e devolve um vector de resultados.
 *
 * Onda 2 (auditoria técnica): CL-08 (banda LF-DAS no traço antes das regras),
 * CL-04 (SlopeVelocity por correlação cruzada do envelope com velocidade COM
 * SINAL + FlowDiscriminationRule ternária) e campos cinemáticos em
 * InferenceResult (apparent_velocity_ms, flow_direction, discrimination).
 *
 * Onda 3: CL-09 (FractureMorphologyRule sobre strain geomecânico opcional,
 * com gauge_length_m e shutin_time_s em InferenceMetadata e campos
 * morfológicos aditivos ao final de InferenceResult).
 *
 * Fase 9 (CL-12): FIPRule (pressão de iniciação de fratura por ajuste de 2
 * segmentos de P × Q, auditoria F-03) e WaterBreakthroughRule (razão ΔT/X_f
 * do cluster térmico, auditoria F-04), ambas no alias CanonicalInferenceEngine.
 *
 * Fase 8 (geomecânica): GeomecModelRule — evento aditivo
 * HydraulicFractureGrowth com o estado terminal do propagador KGD
 * (geomecanica::propaga_kgd) a partir de `parametros_geomec`/`tem_geomec` em
 * InferenceMetadata (kwarg opcional `geomec` no binding).
 */

#pragma once

#include "alakoro/concepts.hpp"
#include "alakoro/core.hpp"
#include "alakoro/event_detection.hpp"
#include "alakoro/filters.hpp"
#include "alakoro/fft.hpp"
#include "alakoro/fracture_morphology.hpp"
#include "alakoro/geomecanica.hpp"
#include "alakoro/fracture_pressure.hpp"
#include "alakoro/time_frequency.hpp"
#include "alakoro/validation.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <coroutine>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace alakoro {
namespace inference {

/**
 * @brief Resultado de uma regra de inferência.
 *
 * Estrutura simples e POD-friendly para facilitar o binding com pybind11.
 */
struct InferenceResult {
    std::string event_type;      ///< Código do evento (ex: "joule_thomson")
    std::string event_label_pt;  ///< Rótulo em português
    std::string event_label_en;  ///< Rótulo em inglês
    double confidence = 0.0;     ///< Confiança entre 0.0 e 1.0
    double depth_md = 0.0;       ///< Profundidade estimada (m)
    std::string severity;        ///< "Low", "Medium", "High", "Critical"
    std::string recommendation;  ///< Recomendação operacional

    // ─── CL-04: velocidade de escoamento e discriminação ternária ───
    /// Velocidade aparente COM SINAL em m/s (convencão: + = descendente,
    /// z crescente com a profundidade MD). NaN = indeterminada.
    /// Signed apparent velocity in m/s (+ = descending); NaN = undetermined.
    float apparent_velocity_ms = std::numeric_limits<float>::quiet_NaN();
    /// Direção do fluxo: "up" | "down" | "undetermined".
    std::string flow_direction = "undetermined";
    /// Discriminação ternária da FlowDiscriminationRule:
    /// "hydraulic" | "thermal" | "inconclusive"; "none" quando não aplicável.
    std::string discrimination = "none";

    // ─── CL-09: morfologia de fraturamento (campos aditivos ao final) ───
    /// Padrão morfológico detectado ("none" quando não aplicável):
    /// "convergence_band" | "heart_shape" | "blue_wings" | "antenna" |
    /// "break_line" | "post_shutin_reversal".
    std::string morphology = "none";
    /// Instante de referência do padrão morfológico (s). NaN = não aplicável.
    double morphology_time_s = std::numeric_limits<double>::quiet_NaN();
    /// Largura característica de convergência/banda (m). NaN = não aplicável.
    double convergence_width_m = std::numeric_limits<double>::quiet_NaN();
    /// Altura vertical afetada pelo padrão (m). NaN = não aplicável.
    double affected_height_m = std::numeric_limits<double>::quiet_NaN();

    // ─── CL-12/Fase 9: FIP e water breakthrough (campos aditivos ao final) ───
    /// Pressão de iniciação de fratura (FIP) [MPa]. NaN = não aplicável.
    /// Fracture initiation pressure [MPa]; NaN = not applicable.
    double fip_pressure_mpa = std::numeric_limits<double>::quiet_NaN();
    /// Vazão de injeção no joelho da FIP [m³/min]. NaN = não aplicável.
    double fip_flow_m3_min = std::numeric_limits<double>::quiet_NaN();
    /// Razão ΔT/X_f do cluster térmico [°C/m]. NaN = não aplicável.
    double delta_t_over_xf = std::numeric_limits<double>::quiet_NaN();
    /// Largura X_f do cluster térmico [m]. NaN = não aplicável.
    double cluster_width_m = std::numeric_limits<double>::quiet_NaN();

    // ─── Fase 8: crescimento de fratura hidráulica KGD (campos aditivos ao final) ───
    /// Half-length por asa da fratura modelada L(t_f) [m]. NaN = não aplicável.
    /// Fracture half-length per wing at the final time [m]; NaN = not applicable.
    double frac_half_length_m = std::numeric_limits<double>::quiet_NaN();
    /// Pressão líquida de entrada modelada p̄(t_f) [Pa]. NaN = não aplicável.
    /// Modeled net pressure at the final time [Pa]; NaN = not applicable.
    double frac_net_pressure_pa = std::numeric_limits<double>::quiet_NaN();
    /// Abertura máxima modelada w_max(t_f) [m]. NaN = não aplicável.
    /// Modeled maximum fracture width [m]; NaN = not applicable.
    double frac_max_width_m = std::numeric_limits<double>::quiet_NaN();
    /// Regime de propagação modelado: "tenacidade" | "viscosidade"; "none" =
    /// não aplicável (modelo geomecânico não executado).
    /// Modeled propagation regime; "none" = not applicable.
    std::string frac_regime = "none";
};

/**
 * @brief Os eventos canônicos do Alakoro (15 originais + CL-04 + CL-09 + CL-12/Fase 9
 *        + Fase 8 geomecânica).
 *
 * Enum class forte evita conversões implícitas acidentais e permite switch
 * estático em templates. Novos valores são sempre acrescentados ao final
 * para preservar os valores numéricos existentes.
 */
enum class CanonicalEvent : std::uint8_t {
    JouleThomson,
    SlopeVelocity,
    WarmBack,
    ValveChatter,
    SluggingCycle,
    LeakPath,
    GlvBellowRupture,
    PerforationEffectiveness,
    FracScreenout,
    FracProppantDistribution,
    FracHeightGrowth,
    CementBondEvaluation,
    ReCementingAssessment,
    CrossflowZonal,
    CementChanneling,
    FlowDiscrimination,  ///< CL-04: discriminação ternária de fluxo
    FracMorphology,      ///< CL-09: padrões morfológicos de fraturamento
    FractureInitiationPressure,  ///< CL-12/Fase 9: FIP por ajuste de 2 segmentos (F-03)
    WaterBreakthrough,           ///< CL-12/Fase 9: ΔT/X_f do cluster térmico (F-04)
    HydraulicFractureGrowth,     ///< Fase 8: crescimento de fratura KGD (GeomecModelRule)
};

/**
 * @brief Metadados de aquisição necessários para as heurísticas.
 *
 * Usamos uma struct independente para não acoplar a engine a
 * AcquisitionMetadata do core.hpp, facilitando testes unitários.
 */
struct InferenceMetadata {
    double sampling_rate_hz = 0.0; ///< Taxa de amostragem no tempo (DAS/DTS)
    double depth_step_m = 1.0;     ///< Espaçamento entre canais/profundidades
    double surface_temp_c = 20.0;  ///< Temperatura superficial para baseline
    double geo_gradient_cpm = 0.03;///< Gradiente geotérmico (°C/m)

    // ─── CL-08: bandas LF-DAS e hidráulica ───
    /// Banda LF-DAS inferior (Hz): abaixo de ~0.05 Hz fica o strain
    /// quase-estático (separado); acima de ~1 Hz, conteúdo acústico.
    double low_freq_band_hz = 0.05;
    /// Banda LF-DAS superior (Hz). Acima deste limiar o sinal é acústico.
    double high_freq_band_hz = 1.0;
    /// Banda de energia hidráulica inferior (Hz) para a discriminação
    /// ternária de fluxo (CL-04).
    double discrim_low_freq_hz = 15.0;
    /// Banda de energia hidráulica superior (Hz).
    double discrim_high_freq_hz = 100.0;
    /// Se true, aplica bandpass Butterworth (filters.hpp) no traço DAS
    /// nas bandas [low_freq_band_hz, high_freq_band_hz] antes das regras.
    bool apply_band_filter = true;

    // ─── CL-09: parâmetros geométricos/operacionais da fratura ───
    /// Comprimento gauge do interrogador (m) para compatibilidade de largura.
    double gauge_length_m = 5.0;
    /// Instante de shut-in (s). NaN = não informado (padrão retrocompatível).
    double shutin_time_s = std::numeric_limits<double>::quiet_NaN();

    // ─── CL-12/Fase 9: entradas opcionais da FIPRule (F-03) ───
    /// Pressão downhole [MPa] amostrada durante o breakdown (eixo y do ajuste
    /// P × Q). Vetor vazio = regra FIP silenciosa (padrão FractureMorphologyRule).
    std::vector<double> pressao_mpa;
    /// Vazão de injeção [m³/min] correspondente a `pressao_mpa` (eixo x).
    std::vector<double> vazao_m3_min;

    // ─── Fase 8: parâmetros do modelo geomecânico KGD (GeomecModelRule) ───
    /// Parâmetros do propagador KGD (geomecanica::ParametrosGeomec, unidades SI).
    /// Válidos apenas quando `tem_geomec` é true.
    geomecanica::ParametrosGeomec parametros_geomec;
    /// true quando o usuário forneceu parâmetros geomecânicos via kwarg `geomec`;
    /// false (padrão) = GeomecModelRule silenciosa, resultado idêntico ao
    /// anterior à Fase 8.
    bool tem_geomec = false;
};

// =============================================================================
// Metaprogramação: traits por evento
// =============================================================================

/**
 * @brief Traits padrão para cada evento canônico.
 *
 * Especializações explícitas abaixo. Usar constexpr std::string_view permite
 * que esses valores sejam resolvidos em tempo de compilação.
 */
template <CanonicalEvent E>
struct EventTraits {
    static constexpr std::string_view code = "unknown";
    static constexpr std::string_view label_pt = "Desconhecido";
    static constexpr std::string_view label_en = "Unknown";
    static constexpr std::string_view recommendation = "Investigar manualmente.";
};

#define ALAKORO_EVENT_TRAITS(EVENT, CODE, PT, EN, RECO) \
    template <>                                          \
    struct EventTraits<CanonicalEvent::EVENT> {          \
        static constexpr std::string_view code = CODE;   \
        static constexpr std::string_view label_pt = PT; \
        static constexpr std::string_view label_en = EN; \
        static constexpr std::string_view recommendation = RECO; \
    }

ALAKORO_EVENT_TRAITS(JouleThomson,
    "joule_thomson",
    "Dipolo Térmico Joule-Thomson",
    "Joule-Thomson Thermal Dipole",
    "Verificar passagem de gas/líquido na interface e validar PVT local.");

ALAKORO_EVENT_TRAITS(SlopeVelocity,
    "slope_velocity",
    "Rastreamento de Inclinação (Velocidade)",
    "Slope Tracking (Velocity)",
    "Acompanhar fronte móvel para estimativa de velocidade de escoamento.");

ALAKORO_EVENT_TRAITS(WarmBack,
    "warm_back",
    "Recuperação Térmica (Warm-Back)",
    "Thermal Recovery (Warm-Back)",
    "Identificar zonas de injeção e acompanhar recuperação térmica.");

ALAKORO_EVENT_TRAITS(ValveChatter,
    "valve_chatter",
    "Chatter/Multipointing de Válvula",
    "Valve Chatter/Multipointing",
    "Inspecionar válvula de gás-lift e ajustar frequência de operação.");

ALAKORO_EVENT_TRAITS(SluggingCycle,
    "slugging_cycle",
    "Ciclo de Slugging",
    "Slugging Cycle",
    "Avaliar separador e controle de produção para mitigar slugging.");

ALAKORO_EVENT_TRAITS(LeakPath,
    "leak_path",
    "Caminho de Vazamento Tubing-Ânulo",
    "Leak Path Tubing-Annulus",
    "Verificar integridade de tubos e vedacao do ânulo.");

ALAKORO_EVENT_TRAITS(GlvBellowRupture,
    "glv_bellow_rupture",
    "Fole Furado de Válvula de Gás Lift",
    "Gas Lift Valve Bellow Rupture",
    "Substituir ou reparar o GLV com fole comprometido.");

ALAKORO_EVENT_TRAITS(PerforationEffectiveness,
    "perforation_effectiveness",
    "Efetividade de Canhoneio",
    "Perforation Effectiveness",
    "Comparar resfriamento entre intervalos perfurados.");

ALAKORO_EVENT_TRAITS(FracScreenout,
    "frac_screenout",
    "Embuchamento de Fratura (Screen-out)",
    "Fracture Screen-out",
    "Monitorar pressão de superfície e considerar flush.");

ALAKORO_EVENT_TRAITS(FracProppantDistribution,
    "frac_proppant_distribution",
    "Distribuição de Propante",
    "Proppant Distribution",
    "Avaliar distribuição vertical de propante e ajustar estágios.");

ALAKORO_EVENT_TRAITS(FracHeightGrowth,
    "frac_height_growth",
    "Crescimento de Altura de Fratura",
    "Fracture Height Growth",
    "Verificar barreiras geomecânicas e altura efetiva da fratura.");

ALAKORO_EVENT_TRAITS(CementBondEvaluation,
    "cement_bond_evaluation",
    "Avaliação de Cimentação (CBL/VDL)",
    "Cement Bond Evaluation (CBL/VDL)",
    "Correlacionar com log CBL/VDL para mapear qualidade do cimento.");

ALAKORO_EVENT_TRAITS(ReCementingAssessment,
    "re_cementing_assessment",
    "Avaliação de Recimentação",
    "Re-Cementing Assessment",
    "Validar efetividade do squeeze e comparar com cimentação original.");

ALAKORO_EVENT_TRAITS(CrossflowZonal,
    "crossflow_zonal",
    "Fluxo Cruzado Zonal",
    "Zonal Crossflow",
    "Investigar comunicação entre zonas e possíveis falhas de isolamento.");

ALAKORO_EVENT_TRAITS(CementChanneling,
    "cement_channeling",
    "Canalização de Cimento",
    "Cement Channeling",
    "Avaliar necessidade de squeeze para eliminar canais no cimento.");

ALAKORO_EVENT_TRAITS(FlowDiscrimination,
    "flow_discrimination",
    "Discriminação de Fluxo (Térmico × Hidráulico)",
    "Flow Discrimination (Thermal × Hydraulic)",
    "Correlacionar evidências térmicas (DTS), acústicas (DAS 15-100 Hz) e "
    "cinemáticas (velocidade aparente) antes de classificar o evento.");

ALAKORO_EVENT_TRAITS(FracMorphology,
    "frac_morphology",
    "Padrão Morfológico de Fraturamento",
    "Fracture Morphology Pattern",
    "Validar o padrão morfológico com o campo de strain/strain rate e o gauge length.");

ALAKORO_EVENT_TRAITS(FractureInitiationPressure,
    "fip",
    "Iniciação de Fratura (FIP)",
    "Fracture Initiation Pressure",
    "Verificar a pressão de tratamento e a programação de estágios.");

ALAKORO_EVENT_TRAITS(WaterBreakthrough,
    "water_breakthrough",
    "Water Breakthrough",
    "Water Breakthrough",
    "Investigar conificação de água e planejar teste de produção.");

ALAKORO_EVENT_TRAITS(HydraulicFractureGrowth,
    "hydraulic_fracture_growth",
    "Crescimento de Fratura Hidráulica (KGD)",
    "Hydraulic Fracture Growth (KGD)",
    "Comparar o half-length L modelado (KGD) com a morfologia observada "
    "(CL-09, campo strain) e ajustar o programa de injeção (vazão, volume) "
    "conforme o regime de propagação.");

#undef ALAKORO_EVENT_TRAITS

// =============================================================================
// Corrotinas C++20 internas
// =============================================================================

/**
 * @brief Generator simples que produz InferenceResult via co_yield.
 *
 * Em vez de retornar um vector enorme de uma só vez, cada regra pode pausar
 * após processar um canal ou uma etapa. Isso demonstra o uso de corrotinas
 * sem expor complexidade ao Python.
 *
 * Implementação mínima de generator sem dependências externas.
 */
struct ResultGenerator {
    struct promise_type {
        InferenceResult current_value;

        ResultGenerator get_return_object() {
            return ResultGenerator{std::coroutine_handle<promise_type>::from_promise(*this)};
        }

        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void unhandled_exception() { std::terminate(); }
        void return_void() noexcept {}

        std::suspend_always yield_value(InferenceResult value) noexcept {
            current_value = std::move(value);
            return {};
        }
    };

    using handle_type = std::coroutine_handle<promise_type>;

    explicit ResultGenerator(handle_type h) : handle_(h) {}

    // Não copiável: coroutine_handle é um recurso único.
    ResultGenerator(const ResultGenerator&) = delete;
    ResultGenerator& operator=(const ResultGenerator&) = delete;

    ResultGenerator(ResultGenerator&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    ResultGenerator& operator=(ResultGenerator&& other) noexcept {
        if (this != &other) {
            if (handle_) handle_.destroy();
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    ~ResultGenerator() {
        if (handle_) handle_.destroy();
    }

    bool done() const noexcept { return handle_.done(); }
    void resume() { if (handle_) handle_.resume(); }

    const InferenceResult& value() const noexcept {
        return handle_.promise().current_value;
    }

private:
    handle_type handle_;
};

// =============================================================================
// Helpers numéricos
// =============================================================================

namespace detail {

/**
 * @brief Extrai o perfil médio no tempo (média sobre as amostras temporais).
 */
inline std::vector<double> temporal_mean(std::span<const double> data,
                                          std::size_t n_times,
                                          std::size_t n_channels) {
    std::vector<double> mean(n_channels, 0.0);
    if (n_times == 0 || n_channels == 0) return mean;
    for (std::size_t c = 0; c < n_channels; ++c) {
        double sum = 0.0;
        for (std::size_t t = 0; t < n_times; ++t) {
            sum += data[t * n_channels + c];
        }
        mean[c] = sum / static_cast<double>(n_times);
    }
    return mean;
}

/**
 * @brief Subtrai baseline geotérmico linear.
 */
inline std::vector<double> remove_geobaseline(const std::vector<double>& profile,
                                               double depth_step_m,
                                               double surface_temp_c,
                                               double geo_gradient_cpm) {
    std::vector<double> anomaly(profile.size());
    for (std::size_t i = 0; i < profile.size(); ++i) {
        double depth = static_cast<double>(i) * depth_step_m;
        double baseline = surface_temp_c + geo_gradient_cpm * depth;
        anomaly[i] = profile[i] - baseline;
    }
    return anomaly;
}

/**
 * @brief Subtrai baseline local ajustado pelas bordas do perfil.
 *
 * Útil quando o gradiente geotérmico global não se ajusta bem devido a
 * offset ou ruído. Ajusta uma reta usando médias das bordas (10% iniciais
 * e 10% finais) e subtrai do perfil inteiro.
 */
inline std::vector<double> remove_edge_baseline(const std::vector<double>& profile) {
    if (profile.size() < 10) return profile;
    std::size_t edge = profile.size() / 10;
    if (edge < 2) edge = 2;

    double mean_start = std::accumulate(profile.begin(), profile.begin() + edge, 0.0) /
                        static_cast<double>(edge);
    double mean_end = std::accumulate(profile.end() - edge, profile.end(), 0.0) /
                      static_cast<double>(edge);

    double slope = (mean_end - mean_start) / static_cast<double>(profile.size() - 1);
    std::vector<double> anomaly(profile.size());
    for (std::size_t i = 0; i < profile.size(); ++i) {
        double baseline = mean_start + slope * static_cast<double>(i);
        anomaly[i] = profile[i] - baseline;
    }
    return anomaly;
}

/**
 * @brief Ajusta um polinômio de grau N por mínimos quadrados e retorna
 *        o perfil com baseline subtraído.
 *
 * Usamos o método dos mínimos quadrados lineares via sistema normal.
 * Grau 2 ou 3 é suficiente para capturar tendências geotérmicas não-lineares
 * sem absorver anomalias localizadas de interesse.
 */
inline std::vector<double> remove_polynomial_baseline(const std::vector<double>& profile,
                                                       std::size_t degree = 2) {
    if (profile.size() < degree + 2) return profile;
    const std::size_t n = profile.size();
    const std::size_t m = degree + 1;

    // Monta A^T A e A^T b para o sistema normal.
    std::vector<std::vector<double>> ata(m, std::vector<double>(m, 0.0));
    std::vector<double> atb(m, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        double x = static_cast<double>(i) / static_cast<double>(n - 1); // normalizado [0,1]
        double power = 1.0;
        std::vector<double> row(m, 1.0);
        for (std::size_t j = 1; j < m; ++j) {
            power *= x;
            row[j] = power;
        }
        for (std::size_t j = 0; j < m; ++j) {
            atb[j] += row[j] * profile[i];
            for (std::size_t k = 0; k < m; ++k) {
                ata[j][k] += row[j] * row[k];
            }
        }
    }

    // Resolução por eliminação de Gauss simples (sistema pequeno: grau <= 3).
    std::vector<double> coeffs(m, 0.0);
    std::vector<std::vector<double>> aug(m, std::vector<double>(m + 1));
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) aug[i][j] = ata[i][j];
        aug[i][m] = atb[i];
    }

    for (std::size_t col = 0; col < m; ++col) {
        // Pivoteamento parcial.
        std::size_t pivot = col;
        for (std::size_t row = col + 1; row < m; ++row) {
            if (std::abs(aug[row][col]) > std::abs(aug[pivot][col])) pivot = row;
        }
        std::swap(aug[col], aug[pivot]);
        if (std::abs(aug[col][col]) < 1e-12) continue;
        for (std::size_t row = col + 1; row < m; ++row) {
            double factor = aug[row][col] / aug[col][col];
            for (std::size_t j = col; j <= m; ++j) {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }

    for (int i = static_cast<int>(m) - 1; i >= 0; --i) {
        double sum = aug[i][m];
        for (std::size_t j = i + 1; j < m; ++j) {
            sum -= aug[i][j] * coeffs[j];
        }
        coeffs[i] = (std::abs(aug[i][i]) > 1e-12) ? sum / aug[i][i] : 0.0;
    }

    // Subtrai o polinômio ajustado.
    std::vector<double> anomaly(n);
    for (std::size_t i = 0; i < n; ++i) {
        double x = static_cast<double>(i) / static_cast<double>(n - 1);
        double baseline = 0.0;
        double power = 1.0;
        for (std::size_t j = 0; j < m; ++j) {
            baseline += coeffs[j] * power;
            power *= x;
        }
        anomaly[i] = profile[i] - baseline;
    }
    return anomaly;
}

/**
 * @brief Subtrai baseline de mediana móvel.
 *
 * A mediana é robusta a outliers, preservando anomalias localizadas.
 * A janela é simétrica; nas bordas, usa a mediana disponível.
 */
inline std::vector<double> remove_median_baseline(const std::vector<double>& profile,
                                                   std::size_t window = 51) {
    if (profile.size() < window) return profile;
    std::vector<double> baseline(profile.size());
    std::size_t half = window / 2;
    std::vector<double> window_vals;
    window_vals.reserve(window);

    for (std::size_t i = 0; i < profile.size(); ++i) {
        window_vals.clear();
        std::size_t start = (i > half) ? i - half : 0;
        std::size_t end = std::min(i + half + 1, profile.size());
        for (std::size_t j = start; j < end; ++j) {
            window_vals.push_back(profile[j]);
        }
        std::nth_element(window_vals.begin(),
                         window_vals.begin() + window_vals.size() / 2,
                         window_vals.end());
        baseline[i] = window_vals[window_vals.size() / 2];
    }

    std::vector<double> anomaly(profile.size());
    for (std::size_t i = 0; i < profile.size(); ++i) {
        anomaly[i] = profile[i] - baseline[i];
    }
    return anomaly;
}

/**
 * @brief Calcula o p-ésimo percentil de um vetor (0 <= p <= 100).
 *
 * Usa std::nth_element para eficiência O(N) em média.
 */
inline double percentile(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    if (p <= 0.0) return *std::min_element(v.begin(), v.end());
    if (p >= 100.0) return *std::max_element(v.begin(), v.end());
    std::vector<double> copy(v);
    std::size_t idx = static_cast<std::size_t>(p / 100.0 * static_cast<double>(copy.size() - 1));
    std::nth_element(copy.begin(), copy.begin() + idx, copy.end());
    return copy[idx];
}

/**
 * @brief Mediana absoluta dos desvios (MAD), estimativa robusta de dispersão.
 */
inline double mad(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double med = percentile(v, 50.0);
    std::vector<double> abs_dev;
    abs_dev.reserve(v.size());
    for (double x : v) abs_dev.push_back(std::abs(x - med));
    return percentile(abs_dev, 50.0);
}

/**
 * @brief Amplitude interquartil (IQR).
 */
inline double iqr(const std::vector<double>& v) {
    return percentile(v, 75.0) - percentile(v, 25.0);
}

/**
 * @brief Threshold adaptativo robusto.
 *
 * Usa MAD ou IQR para definir um threshold que não depende de hipóteses
 * gaussianas. O fator k controla a sensibilidade (padrão 2.0).
 */
enum class AdaptiveMethod { Mad, Iqr };

inline double adaptive_threshold(const std::vector<double>& v,
                                  AdaptiveMethod method = AdaptiveMethod::Mad,
                                  double k = 2.0) {
    if (method == AdaptiveMethod::Iqr) {
        return k * iqr(v);
    }
    // MAD: fator de escala 1.4826 para consistência com desvio padrão gaussiano.
    return k * 1.4826 * mad(v);
}

/**
 * @brief Encontra índices de picos locais com amplitude mínima.
 */
inline std::vector<std::size_t> find_peaks(const std::vector<double>& signal,
                                            double min_height,
                                            std::size_t min_distance = 1) {
    std::vector<std::size_t> peaks;
    if (signal.size() < 3) return peaks;
    for (std::size_t i = 1; i + 1 < signal.size(); ++i) {
        if (signal[i] > signal[i - 1] && signal[i] > signal[i + 1] &&
            std::abs(signal[i]) >= min_height) {
            peaks.push_back(i);
        }
    }
    // Aplica min_distance de forma simples (ordem crescente).
    if (min_distance > 1 && !peaks.empty()) {
        std::vector<std::size_t> filtered{peaks.front()};
        for (std::size_t i = 1; i < peaks.size(); ++i) {
            if (peaks[i] - filtered.back() >= min_distance) {
                filtered.push_back(peaks[i]);
            }
        }
        peaks = std::move(filtered);
    }
    return peaks;
}

/**
 * @brief Encontra índices de vales (mínimos locais) com amplitude mínima.
 */
inline std::vector<std::size_t> find_valleys(const std::vector<double>& signal,
                                              double min_depth,
                                              std::size_t min_distance = 1) {
    std::vector<std::size_t> valleys;
    if (signal.size() < 3) return valleys;
    for (std::size_t i = 1; i + 1 < signal.size(); ++i) {
        if (signal[i] < signal[i - 1] && signal[i] < signal[i + 1] &&
            std::abs(signal[i]) >= min_depth) {
            valleys.push_back(i);
        }
    }
    if (min_distance > 1 && !valleys.empty()) {
        std::vector<std::size_t> filtered{valleys.front()};
        for (std::size_t i = 1; i < valleys.size(); ++i) {
            if (valleys[i] - filtered.back() >= min_distance) {
                filtered.push_back(valleys[i]);
            }
        }
        valleys = std::move(filtered);
    }
    return valleys;
}

/**
 * @brief Calcula energia média do DAS ao longo do tempo para cada canal.
 */
inline std::vector<double> das_energy_profile(std::span<const double> data,
                                               std::size_t n_times,
                                               std::size_t n_channels) {
    std::vector<double> energy(n_channels, 0.0);
    if (n_times == 0 || n_channels == 0) return energy;
    for (std::size_t c = 0; c < n_channels; ++c) {
        double sum_sq = 0.0;
        for (std::size_t t = 0; t < n_times; ++t) {
            double v = data[t * n_channels + c];
            sum_sq += v * v;
        }
        energy[c] = sum_sq / static_cast<double>(n_times);
    }
    return energy;
}

/**
 * @brief Desvio padrão amostral.
 */
inline double std_dev(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    return std::sqrt(sq / static_cast<double>(v.size() - 1));
}

/**
 * @brief Converte índice de canal em profundidade MD.
 */
inline double channel_to_depth(std::size_t channel, double depth_step_m) {
    return static_cast<double>(channel) * depth_step_m;
}

// ─── CL-04: velocidade aparente por correlação cruzada do envelope ───

/// Limiar de concordância do pico de correlação (CL-04): abaixo dele o
/// deslocamento observado é considerado acidental e a velocidade fica
/// indeterminada.
inline constexpr double kVelocityCorrelationThreshold = 0.5;

/**
 * @brief Estimativa de velocidade aparente com sinal (CL-04).
 *
 * Convencão de sinal: v = dz/dt com z = profundidade MD (crescente para
 * baixo). v > 0 → frente/evento descendente; v < 0 → ascendente.
 * determined == false modela velocidade indeterminada (apparent_velocity_ms
 * permanece NaN no InferenceResult).
 */
struct VelocityEstimate {
    double velocity_ms = std::numeric_limits<double>::quiet_NaN();
    double correlation = 0.0;   ///< Pico de correlação do melhor par adjacente
    double lag_samples = 0.0;   ///< Atraso refinado (parabólico), em amostras
    std::size_t channel = 0;    ///< Canal do melhor par (c, c+1)
    bool determined = false;
};

/**
 * @brief Refinamento parabólico de sub-amostra de um pico discreto.
 *
 * Dados os valores vizinhos y[-1], y[0], y[+1] do pico, devolve o deslocamento
 * δ ∈ [-1, 1] do máximo da parábola que interpola os três pontos.
 */
inline double parabolic_peak_offset(double y_prev, double y_peak, double y_next) noexcept {
    const double denom = y_prev - 2.0 * y_peak + y_next;
    if (std::abs(denom) < 1e-12) return 0.0;
    const double delta = 0.5 * (y_prev - y_next) / denom;
    return std::clamp(delta, -1.0, 1.0);
}

/**
 * @brief Verifica se um campo contém energia não-trivial.
 */
inline bool has_nonzero_energy(std::span<const double> field) {
    double acc = 0.0;
    for (double v : field) acc += v * v;
    return acc > 1e-20;
}

/**
 * @brief Estima velocidade aparente a partir de um campo 2D (t × z).
 *
 * Algoritmo (CL-04):
 *   1. remove a média temporal por canal (anomalia);
 *   2. calcula a envoltória de Hilbert por canal (event_detection.hpp);
 *   3. correlação cruzada (time_frequency.hpp) das envoltórias de canais
 *      adjacentes (c, c+1) com atraso máximo limitado;
 *   4. pico global com refinamento parabólico de sub-amostra;
 *   5. v = depth_step · fs / lag (lag > 0 → descendente → v > 0).
 *
 * Sem concordância (correlação máxima < 0.5), deslocamento menor que meia
 * amostra (região onde o refinamento sub-amostra é fisicamente duvidoso) ou
 * campo degenerado → recai no rastreio de frente (front tracking), o
 * estimador apropriado para frentes térmicas quase-estáticas, cuja
 * envoltória não carrega informação de fase temporal (o pico de correlação
 * degenera para lag ≈ 0). O rastreio localiza a frente (argmin/argmax
 * significativo por fatia temporal) e ajusta z_front(t) por mínimos
 * quadrados; a concordância é o |r| de Pearson do ajuste.
 */
inline VelocityEstimate estimate_velocity_from_field(std::span<const double> field,
                                                     std::size_t n_times,
                                                     std::size_t n_channels,
                                                     const InferenceMetadata& meta) {
    VelocityEstimate est;
    if (field.empty() || n_times < 16 || n_channels < 2 ||
        !(meta.sampling_rate_hz > 0.0) || !std::isfinite(meta.sampling_rate_hz) ||
        !(meta.depth_step_m > 0.0) || !std::isfinite(meta.depth_step_m)) {
        return est;
    }

    // Sanitiza NaN/Inf para zero antes de médias, envoltória e percentis.
    std::vector<double> clean_field(field.size());
    validation::sanitize_nonfinite_to_zero(field, clean_field);

    // 1. Anomalia: remove média temporal por canal.
    std::vector<double> anomaly(field.size());
    for (std::size_t c = 0; c < n_channels; ++c) {
        double mean = 0.0;
        for (std::size_t t = 0; t < n_times; ++t) mean += clean_field[t * n_channels + c];
        mean /= static_cast<double>(n_times);
        for (std::size_t t = 0; t < n_times; ++t) {
            anomaly[t * n_channels + c] = clean_field[t * n_channels + c] - mean;
        }
    }

    // 2. Envoltória de Hilbert por canal.
    const auto envelope = event_detection::hilbert_envelope_2d(
        std::span<const double>(anomaly), n_times, n_channels);

    // 3. Correlação cruzada das envoltórias de canais adjacentes, com
    //    rastreio de pico parabólico por par.
    const std::size_t max_lag = std::min<std::size_t>(n_times / 4, 256);
    struct PairLag {
        double lag;
        double peak;
        std::size_t channel;
    };
    std::vector<PairLag> candidates;
    candidates.reserve(n_channels);
    std::vector<double> x(n_times), y(n_times);
    for (std::size_t c = 0; c + 1 < n_channels; ++c) {
        for (std::size_t t = 0; t < n_times; ++t) {
            x[t] = envelope[t * n_channels + c];
            y[t] = envelope[t * n_channels + c + 1];
        }
        auto corr = time_frequency::cross_correlation(
            std::span<const double>(x), std::span<const double>(y), max_lag);

        const auto peak_it = std::max_element(corr.begin(), corr.end());
        const std::size_t p = static_cast<std::size_t>(std::distance(corr.begin(), peak_it));
        const double peak = *peak_it;
        if (peak < kVelocityCorrelationThreshold) continue;

        double delta = 0.0;
        if (p > 0 && p + 1 < corr.size()) {
            delta = parabolic_peak_offset(corr[p - 1], corr[p], corr[p + 1]);
        }
        candidates.push_back(PairLag{
            static_cast<double>(p) - static_cast<double>(max_lag) + delta,
            peak, c});
    }

    // 4. Concordância: um deslocamento real aparece em vários pares
    //    adjacentes consecutivos com o mesmo lag; picos isolados de ruído
    //    são rejeitados por não terem apoio (consenso espacial).
    double best_lag = 0.0;
    double best_peak = 0.0;
    std::size_t best_channel = 0;
    for (const auto& cand : candidates) {
        std::size_t supporters = 0;
        for (const auto& other : candidates) {
            if (std::abs(other.lag - cand.lag) <= 1.0) ++supporters;
        }
        if (supporters >= 3 && cand.peak > best_peak) {
            best_peak = cand.peak;
            best_lag = cand.lag;
            best_channel = cand.channel;
        }
    }

    // 5. Concordância + deslocamento mínimo de meia amostra.
    if (best_peak >= kVelocityCorrelationThreshold && std::abs(best_lag) >= 0.5) {
        est.velocity_ms = meta.depth_step_m * meta.sampling_rate_hz / best_lag;
        est.correlation = best_peak;
        est.lag_samples = best_lag;
        est.channel = best_channel;
        est.determined = true;
        return est;
    }

    // 6. Fallback: rastreio de frente para regimes quase-estáticos.
    //    Por fatia temporal, localiza o desvio máximo significativo
    //    (> 3 · MAD da fatia) e ajusta z_front(t) por mínimos quadrados.
    std::vector<double> tz, zz;
    tz.reserve(n_times);
    zz.reserve(n_times);
    double idx_sum = 0.0;
    std::size_t n_tracked = 0;
    std::vector<double> slice(n_channels);
    for (std::size_t t = 0; t < n_times; ++t) {
        for (std::size_t c = 0; c < n_channels; ++c) slice[c] = clean_field[t * n_channels + c];
        const double med = percentile(slice, 50.0);
        const double slice_mad = mad(slice);
        const auto min_it = std::min_element(slice.begin(), slice.end());
        const auto max_it = std::max_element(slice.begin(), slice.end());
        const double dev_min = med - *min_it;
        const double dev_max = *max_it - med;
        const double dev = std::max(dev_min, dev_max);
        const double spread = 1.4826 * slice_mad;
        if (dev > 3.0 * std::max(spread, 1e-9)) {
            const std::size_t idx = (dev_min >= dev_max)
                ? static_cast<std::size_t>(std::distance(slice.begin(), min_it))
                : static_cast<std::size_t>(std::distance(slice.begin(), max_it));
            zz.push_back(static_cast<double>(idx) * meta.depth_step_m);
            tz.push_back(static_cast<double>(t) / meta.sampling_rate_hz);
            idx_sum += static_cast<double>(idx);
            ++n_tracked;
        }
    }

    if (zz.size() >= 6) {
        // Ajuste linear z = v·t + b (mínimos quadrados 2×2) + Pearson r.
        const std::size_t n = zz.size();
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            sx += tz[i]; sy += zz[i];
            sxx += tz[i] * tz[i]; sxy += tz[i] * zz[i];
            syy += zz[i] * zz[i];
        }
        const double dn = static_cast<double>(n);
        const double var_x = sxx - sx * sx / dn;
        const double var_y = syy - sy * sy / dn;
        if (std::abs(var_x) > 1e-12 && std::abs(var_y) > 1e-12) {
            const double v = (sxy - sx * sy / dn) / var_x;
            const double r = (sxy - sx * sy / dn) / std::sqrt(var_x * var_y);
            if (std::abs(r) >= kVelocityCorrelationThreshold) {
                est.velocity_ms = v;
                est.correlation = std::abs(r);
                est.channel = static_cast<std::size_t>(idx_sum / static_cast<double>(n_tracked));
                est.lag_samples = meta.depth_step_m * meta.sampling_rate_hz / v;
                est.determined = true;
            }
        }
    }
    return est;
}

/**
 * @brief Estima velocidade aparente priorizando DAS e recaindo em DTS.
 *
 * A assinatura canônica de slope velocity pode vir apenas como frente térmica
 * móvel (DAS degenerado/zerado); nesse caso a cinemática é estimada sobre o
 * campo DTS. Quando o DAS contém energia, ele é usado (sensível ao
 * bandpass LF de CL-08). Cada campo é analisado primeiro por correlação
 * cruzada do envelope e, se não houver concordância, por rastreio de frente
 * (regime quase-estático, CL-04).
 */
inline VelocityEstimate estimate_apparent_velocity(std::span<const double> dts,
                                                   std::span<const double> das,
                                                   std::size_t n_times,
                                                   std::size_t n_channels,
                                                   const InferenceMetadata& meta) {
    if (!das.empty() && has_nonzero_energy(das)) {
        auto est = estimate_velocity_from_field(das, n_times, n_channels, meta);
        if (est.determined) return est;
        // DAS energético porém incoerente: tenta DTS antes de desistir.
    }
    if (!dts.empty()) {
        return estimate_velocity_from_field(dts, n_times, n_channels, meta);
    }
    return VelocityEstimate{};
}

/**
 * @brief Energia DAS por canal restrita a uma banda espectral (CL-04).
 *
 * Soma da PSD (fft.hpp) nos bins de frequência em [f_low, f_high] Hz para
 * cada canal. Retorna vetor de tamanho n_channels.
 */
inline std::vector<double> band_energy_profile(std::span<const double> das,
                                               std::size_t n_times,
                                               std::size_t n_channels,
                                               double sampling_rate_hz,
                                               double f_low,
                                               double f_high) {
    std::vector<double> energy(n_channels, 0.0);
    if (das.empty() || sampling_rate_hz <= 0.0 || f_high <= f_low) return energy;

    const auto psd = fft::psd<double>(das, n_times, n_channels, sampling_rate_hz);
    const std::size_t n_freq = n_times / 2 + 1;
    for (std::size_t c = 0; c < n_channels; ++c) {
        double acc = 0.0;
        for (std::size_t k = 0; k < n_freq; ++k) {
            const double f = static_cast<double>(k) * sampling_rate_hz /
                             static_cast<double>(n_times);
            if (f >= f_low && f <= f_high) acc += psd[k * n_channels + c];
        }
        energy[c] = acc;
    }
    return energy;
}

} // namespace detail

// =============================================================================
// Regras de inferência tipadas por evento
// =============================================================================

/**
 * @brief Concept para uma regra de inferência válida.
 *
 * Requer uma função estática apply que recebe dados DTS/DAS + metadados e
 * retorna um ResultGenerator.
 */
template <typename R>
concept InferenceRule = requires(std::span<const double> dts,
                                  std::span<const double> das,
                                  std::size_t n_times,
                                  std::size_t n_channels,
                                  const InferenceMetadata& meta) {
    { R::apply(dts, das, n_times, n_channels, meta) } -> std::same_as<ResultGenerator>;
};

/**
 * @brief Cria um InferenceResult preenchido a partir dos traits de evento.
 */
template <CanonicalEvent E>
InferenceResult make_result(double confidence, double depth_md,
                            std::string_view severity) {
    return InferenceResult{
        std::string(EventTraits<E>::code),
        std::string(EventTraits<E>::label_pt),
        std::string(EventTraits<E>::label_en),
        confidence,
        depth_md,
        std::string(severity),
        std::string(EventTraits<E>::recommendation)
    };
}

/**
 * @brief Regra 1: Joule-Thomson.
 *
 * Heurística: detectar um dipolo térmico (região fria seguida de quente)
 * no perfil médio de temperatura após remoção da baseline geotérmica.
 */
struct JouleThomsonRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        // Baseline polinomial grau 2: mais robusto que reta geotérmica pura.
        auto anomaly = detail::remove_polynomial_baseline(mean_profile, 2);
        if (anomaly.size() < 20) co_return;

        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 1.5);

        // Janela deslizante: encontra o ponto de maior contraste entre
        // região anterior (espera-se fria) e posterior (espera-se quente).
        std::size_t window = anomaly.size() / 20;
        if (window < 5) window = 5;

        double best_score = 0.0;
        std::size_t best_idx = 0;
        for (std::size_t i = window; i + window < anomaly.size(); ++i) {
            double before = std::accumulate(anomaly.begin() + i - window,
                                            anomaly.begin() + i, 0.0) /
                            static_cast<double>(window);
            double after = std::accumulate(anomaly.begin() + i,
                                           anomaly.begin() + i + window, 0.0) /
                           static_cast<double>(window);
            double score = after - before;
            if (score > best_score) {
                best_score = score;
                best_idx = i;
            }
        }

        if (best_score > threshold) {
            double depth = detail::channel_to_depth(best_idx, meta.depth_step_m);
            double conf = std::min(best_score / (5.0 * threshold), 1.0);
            co_yield make_result<CanonicalEvent::JouleThomson>(
                conf, depth, conf > 0.7 ? "High" : (conf > 0.4 ? "Medium" : "Low"));
        }
        co_return;
    }
};

/**
 * @brief Regra 2: Slope Velocity (CL-04 — velocidade COM SINAL).
 *
 * Heurística: correlação cruzada das envoltórias de Hilbert entre canais
 * adjacentes (função cross_correlation de time_frequency.hpp) com
 * rastreio de pico parabólico de sub-amostra. A velocidade aparente é COM
 * SINAL: v = dz/dt com z = profundidade MD (v > 0 → descendente).
 *
 * Critério de emissão (rejeição de produção espúria): a regra só emite
 * evento quando a velocidade é determinada, positiva (v > 0) e o pico de
 * correlação do melhor par adjacente é concordante (≥ 0.5). Caso contrário
 * (v ≤ 0, correlação < 0.5 ou campo sem energia) a velocidade fica
 * indeterminada (NaN) e NENHUM evento é emitido.
 *
 * A estimativa prioriza o DAS (sensível ao bandpass LF de CL-08) e recai
 * no campo DTS quando o DAS é degenerado (frente térmica pura). Para frentes
 * quase-estáticas, cujo envelope não carrega fase temporal, a velocidade é
 * estimada por rastreio de frente (CL-04, ver estimate_velocity_from_field).
 */
struct SlopeVelocityRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double> das,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto est = detail::estimate_apparent_velocity(dts, das, n_times, n_channels, meta);

        // CL-04: v <= 0 ou correlação máxima < 0.5 → indeterminado e a regra
        // não emite evento (rejeição de produção espúria).
        if (!est.determined || !(est.velocity_ms > 0.0)) co_return;

        const double conf = std::min(est.correlation, 1.0);
        const double depth = detail::channel_to_depth(est.channel, meta.depth_step_m);

        auto res = make_result<CanonicalEvent::SlopeVelocity>(
            conf, depth, conf > 0.7 ? "High" : "Medium");
        res.apparent_velocity_ms = static_cast<float>(est.velocity_ms);
        res.flow_direction = "down";  // v > 0 → frente descendente
        res.recommendation += " Velocidade aparente: " +
            std::to_string(est.velocity_ms) + " m/s (descendente).";
        co_yield std::move(res);
    }
};

/**
 * @brief Regra 16 (CL-04): Discriminação ternária de fluxo.
 *
 * Emite um InferenceResult com classificação "hydraulic" | "thermal" |
 * "inconclusive" quando há evidências concomitantes na mesma profundidade:
 *
 *   (i)   anomalia térmica DTS (mesma lógica das regras térmicas existentes:
 *         perfil médio temporal, baseline polinomial, threshold MAD);
 *   (ii)  energia DAS na banda hidráulica [discrim_low_freq_hz,
 *         discrim_high_freq_hz] acima do fundo (MAD espacial sobre canais);
 *   (iii) velocidade aparente > 0 determinada (correlação ≥ 0.5).
 *
 * Matriz de decisão / Decision matrix:
 *
 *   (i) térmica | (ii) banda | (iii) v>0 | discriminação
 *   ------------+-----------+----------+----------------
 *       sim     |    sim    |   sim    |  hydraulic
 *       sim     |    não    |   não    |  thermal  (só térmico forte)
 *   demais combinações não vazias        |  inconclusive
 *
 * A regra só emite quando ao menos uma condição é satisfeita; nada consta
 * (campo sem evidências) → co_return silencioso. A direção do fluxo é
 * propagada em flow_direction ("up"/"down"/"undetermined") a partir do sinal
 * da velocidade quando determinada.
 *
 * Nota: esta regra analisa o DAS bruto (não condicionado pelo bandpass LF
 * de CL-08) porque a banda hidráulica (15–100 Hz) é espectralmente distinta
 * da banda LF (0.05–1 Hz) — o engine faz esse despacho via if constexpr em
 * execute_rule.
 */
struct FlowDiscriminationRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double> das,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (n_times == 0 || n_channels == 0 || dts.empty()) co_return;

        // (i) Anomalia térmica (regra térmica existente concordando).
        bool thermal_ok = false;
        std::size_t thermal_idx = 0;
        {
            auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
            auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
            const double threshold =
                detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 1.5);
            double max_abs = 0.0;
            for (std::size_t i = 0; i < anomaly.size(); ++i) {
                if (std::abs(anomaly[i]) > max_abs) {
                    max_abs = std::abs(anomaly[i]);
                    thermal_idx = i;
                }
            }
            thermal_ok = max_abs > threshold && max_abs > 1e-12;
        }

        // (ii) Energia DAS na banda hidráulica acima do fundo (MAD espacial).
        bool band_ok = false;
        std::size_t band_idx = 0;
        if (!das.empty() && detail::has_nonzero_energy(das)) {
            auto energy = detail::band_energy_profile(das, n_times, n_channels,
                                                      meta.sampling_rate_hz,
                                                      meta.discrim_low_freq_hz,
                                                      meta.discrim_high_freq_hz);
            const double background = detail::percentile(energy, 50.0);
            const double spread = detail::mad(energy);
            const double limit = background + 2.0 * 1.4826 * spread;
            double max_e = 0.0;
            for (std::size_t c = 0; c < n_channels; ++c) {
                if (energy[c] > max_e) {
                    max_e = energy[c];
                    band_idx = c;
                }
            }
            band_ok = max_e > limit;
        }

        // (iii) Velocidade aparente > 0 determinada.
        const auto vest = detail::estimate_apparent_velocity(dts, das, n_times, n_channels, meta);
        const bool velocity_ok = vest.determined && vest.velocity_ms > 0.0;

        const int n_met = (thermal_ok ? 1 : 0) + (band_ok ? 1 : 0) + (velocity_ok ? 1 : 0);
        if (n_met == 0) co_return;

        std::string_view discrimination;
        if (thermal_ok && band_ok && velocity_ok) {
            discrimination = "hydraulic";
        } else if (thermal_ok && !band_ok && !velocity_ok) {
            discrimination = "thermal";  // só térmico forte
        } else {
            discrimination = "inconclusive";
        }

        // Profundidade: prioriza a evidência térmica, depois acústica, depois
        // o canal da melhor estimativa de velocidade.
        std::size_t idx = thermal_ok ? thermal_idx : (band_ok ? band_idx : vest.channel);
        const double depth = detail::channel_to_depth(idx, meta.depth_step_m);
        const double conf = static_cast<double>(n_met) / 3.0;

        auto res = make_result<CanonicalEvent::FlowDiscrimination>(
            conf, depth,
            conf > 0.7 ? "High" : (conf > 0.4 ? "Medium" : "Low"));
        res.discrimination = std::string(discrimination);
        if (vest.determined) {
            res.apparent_velocity_ms = static_cast<float>(vest.velocity_ms);
            res.flow_direction = vest.velocity_ms > 0.0 ? "down" : "up";
        }
        res.recommendation += " Discriminação: " + std::string(discrimination) + ".";
        co_yield std::move(res);
    }
};

/**
 * @brief Regra 17 (CL-09): Padrões morfológicos de fraturamento em strain.
 *
 * Consome o campo opcional de strain geomecânico (tempo × canal) e emite um
 * `InferenceResult` por padrão detectado (`convergence_band`, `heart_shape`,
 * `blue_wings`, `antenna`, `break_line`, `post_shutin_reversal`), preenchendo
 * os campos aditivos `morphology`, `morphology_time_s`, `convergence_width_m`
 * e `affected_height_m`.
 *
 * Quando `strain` está ausente ou vazio, a regra retorna imediatamente sem
 * emitir resultados, preservando integralmente o comportamento anterior.
 * Não aplica o bandpass térmico/acústico LF de CL-08 nem conversão térmica:
 * opera diretamente sobre o strain geomecânico em unidades consistentes.
 */
struct FractureMorphologyRule {
    static ResultGenerator apply(std::span<const double> strain,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        // Nenhuma exceção pode escapar da corrotina (unhandled_exception → terminate).
        if (strain.empty() || n_times < 4 || n_channels < 2) co_return;
        if (!(meta.sampling_rate_hz > 0.0) || !std::isfinite(meta.sampling_rate_hz) ||
            !(meta.depth_step_m > 0.0) || !std::isfinite(meta.depth_step_m) ||
            !(meta.gauge_length_m > 0.0) || !std::isfinite(meta.gauge_length_m)) {
            co_return;
        }

        const double dt_s = 1.0 / meta.sampling_rate_hz;
        alakoro::fracture::FractureMorphologyConfig cfg;
        cfg.gauge_length_m = meta.gauge_length_m;
        cfg.shutin_time_s = meta.shutin_time_s;

        auto analysis = alakoro::fracture::detect_fracture_patterns<double>(
            strain, n_times, n_channels, dt_s, meta.depth_step_m, cfg);

        for (const auto& det : analysis.detections) {
            auto res = make_result<CanonicalEvent::FracMorphology>(
                det.confidence, det.depth_md,
                det.confidence > 0.7 ? "High" : (det.confidence > 0.45 ? "Medium" : "Low"));
            res.morphology = std::string(alakoro::fracture::fracture_pattern_name(det.pattern));
            res.morphology_time_s = det.time_s;
            res.convergence_width_m = det.width_m;
            res.affected_height_m = det.height_m;
            res.recommendation += " Padrão: " + res.morphology +
                " (topo=" + std::to_string(det.top_md) +
                " m, base=" + std::to_string(det.bottom_md) +
                " m, t=" + std::to_string(det.time_s) + " s).";
            co_yield std::move(res);
        }
    }
};

/**
 * @brief Regra CL-12/Fase 9: Fracture Initiation Pressure (FIP, auditoria F-03).
 *
 * Estima a pressão de iniciação de fratura pelo joelho de uma quebra de
 * inclinação da curva pressão downhole × vazão de injeção, via
 * frac_pressure::detect_fip (ajuste de mínimos quadrados com 2 segmentos).
 *
 * Os dados vêm dos novos campos `pressao_mpa`/`vazao_m3_min` de
 * InferenceMetadata (populados pelo wrapper Python a partir de kwargs
 * opcionais). Quando ausentes, vazios ou de tamanhos diferentes, a regra
 * retorna silenciosamente (co_return), no padrão silencioso da CL-09 —
 * o resultado é idêntico ao das chamadas anteriores à Fase 9.
 *
 * Evento de poço inteiro: depth_md = NaN (sem profundidade associada; o
 * campo é um double livre no resultado e NaN já é usado como sentinela nos
 * demais campos). Confidence = confiança do ajuste; abaixo do limiar mínimo
 * (0.3) a regra silencia. Severity por faixa de confiança (>= 0.7 High,
 * >= 0.45 Medium, senão Low).
 */
struct FIPRule {
    /// Limiar mínimo de confiança do ajuste de 2 segmentos para emitir o evento.
    static constexpr double confianca_minima = 0.3;

    static ResultGenerator apply(std::span<const double>,
                                 std::span<const double>,
                                 std::size_t,
                                 std::size_t,
                                 const InferenceMetadata& meta) {
        if (meta.pressao_mpa.empty() || meta.vazao_m3_min.empty() ||
            meta.pressao_mpa.size() != meta.vazao_m3_min.size()) {
            co_return;
        }
        alakoro::frac_pressure::ResultadoFIP<double> fip;
        try {
            // detect_fip lança std::invalid_argument em dados inválidos; a
            // corrotina não pode propagar exceções (terminate), logo silenciamos.
            fip = alakoro::frac_pressure::detect_fip<double>(
                std::span<const double>(meta.pressao_mpa),
                std::span<const double>(meta.vazao_m3_min));
        } catch (...) {
            co_return;
        }
        if (!(fip.confianca >= confianca_minima)) co_return;

        const std::string_view sev = fip.confianca >= 0.7 ? "High"
            : (fip.confianca >= 0.45 ? "Medium" : "Low");
        auto res = make_result<CanonicalEvent::FractureInitiationPressure>(
            fip.confianca, std::numeric_limits<double>::quiet_NaN(), sev);
        res.fip_pressure_mpa = fip.fip_mpa;
        res.fip_flow_m3_min = fip.vazao_joelho_m3_min;
        res.recommendation += " FIP=" + std::to_string(fip.fip_mpa) +
            " MPa em " + std::to_string(fip.vazao_joelho_m3_min) +
            " m³/min (R²=" + std::to_string(fip.r2_ajuste) + ").";
        co_yield std::move(res);
    }
};

/**
 * @brief Regra CL-12/Fase 9: Water Breakthrough (auditoria F-04).
 *
 * Port da feature ML `delta_T_over_xf` (alakoro/ml/features.py) para regra
 * canônica. Para dados DTS (temperatura, n_times × n_channels), o desvio é
 * medido contra o mediano espacial de cada instante (robusto ao próprio
 * cluster); a amplitude por canal é o máximo temporal do |desvio| e o
 * cluster é a faixa contígua de canais ao redor do pico cuja amplitude
 * excede 50% da amplitude de pico. ΔT é a amplitude de pico do cluster [°C]
 * e X_f = largura × Δz é a sua extensão [m]; a razão ΔT/X_f [°C/m] indica
 * o avanço de água (breakthrough) na zona.
 *
 * Dispara quando delta_T_over_xf >= limiar (0.1 °C/m, calibrável depois via
 * Lua no wrapper) E a anomalia é persistente (presente em >= 50% dos
 * instantes dentro do cluster). Confidence = função saturada de
 * (razão/limiar − 1) mapeada em 0..1 com cap em 0.95; severity: >= 2×
 * limiar High, senão (>= 1×) Medium.
 *
 * Limitação documentada: a resolução espacial do cluster é limitada pelo
 * gauge length do interrogador (metadata.gauge_length_m); clusters mais
 * estreitos que o gauge são suavizados. Não impomos largura mínima.
 */
struct WaterBreakthroughRule {
    /// Razão ΔT/X_f mínima para emitir o evento [°C/m].
    static constexpr double limiar_padrao_dc_m = 0.1;
    /// Fração mínima de instantes com anomalia para considerar persistente.
    static constexpr double fracao_persistencia_minima = 0.5;

    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (dts.empty() || n_times < 2 || n_channels < 3) co_return;
        if (!(meta.depth_step_m > 0.0) || !std::isfinite(meta.depth_step_m)) {
            co_return;
        }

        // Desvio por instante contra o mediano espacial da linha.
        std::vector<double> amp(n_channels, 0.0);
        std::vector<double> linha(n_channels);
        for (std::size_t t = 0; t < n_times; ++t) {
            const double* row = dts.data() + t * n_channels;
            std::copy(row, row + n_channels, linha.begin());
            const auto meio = linha.begin() + static_cast<std::ptrdiff_t>(n_channels / 2);
            std::nth_element(linha.begin(), meio, linha.end());
            const double mediano = *meio;
            for (std::size_t c = 0; c < n_channels; ++c) {
                amp[c] = std::max(amp[c], std::abs(row[c] - mediano));
            }
        }

        const auto pico_it = std::max_element(amp.begin(), amp.end());
        const std::size_t pico_c = static_cast<std::size_t>(pico_it - amp.begin());
        const double pico_amp = *pico_it;
        if (pico_amp < 1e-9) co_return;

        // Cluster: faixa contígua ao redor do pico com amplitude >= 50% do pico.
        const double meio_amp = 0.5 * pico_amp;
        std::size_t lo = pico_c, hi = pico_c;
        while (lo > 0 && amp[lo - 1] >= meio_amp) --lo;
        while (hi + 1 < n_channels && amp[hi + 1] >= meio_amp) ++hi;
        if (hi - lo + 1 < 2) co_return; // cluster de canal único: sem X_f confiável

        const double xf = static_cast<double>(hi - lo + 1) * meta.depth_step_m;
        if (!(xf > 0.0)) co_return;
        const double razao = pico_amp / xf;
        if (!(razao >= limiar_padrao_dc_m)) co_return;

        // Persistência: instantes cujo desvio positivo dentro do cluster
        // (contra o mediano espacial da linha) atinge pelo menos 50% da
        // amplitude de pico global.
        std::size_t n_persistentes = 0;
        for (std::size_t t = 0; t < n_times; ++t) {
            const double* row = dts.data() + t * n_channels;
            std::copy(row, row + n_channels, linha.begin());
            const auto meio = linha.begin() + static_cast<std::ptrdiff_t>(n_channels / 2);
            std::nth_element(linha.begin(), meio, linha.end());
            const double mediano = *meio;
            double pico_linha = 0.0;
            for (std::size_t c = lo; c <= hi; ++c) {
                pico_linha = std::max(pico_linha, row[c] - mediano);
            }
            if (pico_linha >= meio_amp) ++n_persistentes;
        }
        if (static_cast<double>(n_persistentes) <
            fracao_persistencia_minima * static_cast<double>(n_times)) {
            co_return;
        }

        const double confianca = std::min(0.95, razao / limiar_padrao_dc_m - 1.0);
        const std::string_view sev =
            razao >= 2.0 * limiar_padrao_dc_m ? "High" : "Medium";
        const double depth_md = 0.5 * static_cast<double>(lo + hi) * meta.depth_step_m;
        auto res = make_result<CanonicalEvent::WaterBreakthrough>(
            confianca, depth_md, sev);
        res.delta_t_over_xf = razao;
        res.cluster_width_m = xf;
        res.recommendation += " ΔT/X_f=" + std::to_string(razao) +
            " °C/m em " + std::to_string(depth_md) +
            " m (X_f=" + std::to_string(xf) + " m).";
        co_yield std::move(res);
    }
};

/**
 * @brief Regra Fase 8: crescimento de fratura hidráulica KGD (GeomecModelRule).
 *
 * Executa o propagador lumped pseudo-3D geomecanica::propaga_kgd<double> com
 * os parâmetros SI de `meta.parametros_geomec` (populados pelo binding a
 * partir do kwarg opcional `geomec`). Quando `meta.tem_geomec` é false
 * (padrão), a regra retorna silenciosamente — o resultado é idêntico ao das
 * chamadas anteriores à Fase 8.
 *
 * Emite UM evento no instante final do horizonte modelado (t_f = tempo_total_s),
 * com o estado terminal da fratura: half-length por asa L(t_f), pressão líquida
 * de entrada p̄(t_f), abertura máxima w_max(t_f) e o regime de propagação
 * ("tenacidade" | "viscosidade").
 *
 * Evento de poço inteiro: depth_md = NaN (sem profundidade associada; padrão
 * FIPRule). Confidence = 0.7 fixa (documentado): o modelo é determinístico
 * (bit a bit) e não carrega incerteza no MVP, logo uma confiança calibrada não
 * se aplica — 0.7 reflete apenas a validade de ordem de grandeza do fechamento
 * lumped. Severity fixa "Medium".
 *
 * Acoplamento CL-09 (MVP): as regras executam como corrotinas independentes
 * sem visibilidade mútua dos resultados, então não há confronto automático com
 * os padrões morfológicos — a recomendação orienta a comparação manual do L
 * modelado com a morfologia observada.
 *
 * Quirk 21: propaga_kgd lança std::invalid_argument/std::runtime_error em
 * parâmetros inválidos; como a corrotina não pode propagar exceções
 * (unhandled_exception → terminate), a chamada fica em try/catch interno e
 * qualquer falha silencia a regra.
 */
struct GeomecModelRule {
    /// Confiança fixa do evento (modelo determinístico, sem incerteza no MVP).
    static constexpr double confianca_fixa = 0.7;

    static ResultGenerator apply(std::span<const double>,
                                 std::span<const double>,
                                 std::size_t,
                                 std::size_t,
                                 const InferenceMetadata& meta) {
        if (!meta.tem_geomec) co_return;

        namespace gmc = alakoro::geomecanica;
        gmc::ResultadoGeomec<double> geo;
        try {
            // Dispatch por regime (o template é autoritativo e valida p.regime).
            if (meta.parametros_geomec.regime == gmc::RegimeFratura::Tenacidade) {
                geo = gmc::propaga_kgd<double, gmc::RegimeFratura::Tenacidade>(
                    meta.parametros_geomec);
            } else {
                geo = gmc::propaga_kgd<double, gmc::RegimeFratura::Viscosidade>(
                    meta.parametros_geomec);
            }
        } catch (...) {
            co_return;
        }
        if (geo.comprimento_m.empty() || geo.pressao_net_pa.empty() ||
            geo.abertura_max_m.empty()) {
            co_return;
        }

        const double l_final = geo.comprimento_m.back();
        const double p_final = geo.pressao_net_pa.back();
        const double w_final = geo.abertura_max_m.back();
        const std::string regime_str =
            meta.parametros_geomec.regime == gmc::RegimeFratura::Tenacidade
                ? "tenacidade"
                : "viscosidade";

        auto res = make_result<CanonicalEvent::HydraulicFractureGrowth>(
            confianca_fixa, std::numeric_limits<double>::quiet_NaN(), "Medium");
        res.frac_half_length_m = l_final;
        res.frac_net_pressure_pa = p_final;
        res.frac_max_width_m = w_final;
        res.frac_regime = regime_str;
        res.recommendation += " L modelado=" + std::to_string(l_final) +
            " m, p̄=" + std::to_string(p_final / 1.0e6) +
            " MPa, w_max=" + std::to_string(w_final * 1.0e3) +
            " mm (regime " + regime_str + ", t=" +
            std::to_string(geo.tempos_s.back()) + " s). Comparar com a " +
            "morfologia CL-09 e ajustar o programa de injeção.";
        co_yield std::move(res);
    }
};

/**
 * @brief Regra 3: Warm-Back.
 *
 * Heurística: múltiplos picos térmicos negativos (resfriamento por injeção)
 * seguidos de tendência de recuperação na segunda metade.
 */
struct WarmBackRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 1.5);
        // Warm-back: múltiplos vales de resfriamento.
        auto valleys = detail::find_valleys(anomaly, threshold, 20);

        if (valleys.size() >= 2) {
            double mean_depth = 0.0;
            for (std::size_t p : valleys) mean_depth += detail::channel_to_depth(p, meta.depth_step_m);
            mean_depth /= static_cast<double>(valleys.size());
            double conf = std::min(static_cast<double>(valleys.size()) / 5.0, 1.0);
            co_yield make_result<CanonicalEvent::WarmBack>(
                conf, mean_depth, conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 4: Valve Chatter.
 *
 * Heurística: pico de energia DAS localizado e oscilatório. Como o DAS
 * sintético pode ter amplitude baixa, usamos também anomalia térmica
 * localizada (DTS) como evidência secundária.
 */
struct ValveChatterRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double> das,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (n_channels == 0 || n_times == 0) co_return;

        double best_conf = 0.0;
        std::size_t best_idx = 0;

        // Evidência DAS: energia localizada.
        if (!das.empty()) {
            auto energy = detail::das_energy_profile(das, n_times, n_channels);
            double max_e = *std::max_element(energy.begin(), energy.end());
            for (std::size_t i = 0; i < n_channels; ++i) {
                double conf = std::min(energy[i] / (max_e + 1e-12), 1.0);
                if (conf > best_conf) {
                    best_conf = conf;
                    best_idx = i;
                }
            }
        }

        // Evidência DTS: pico térmico localizado.
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 1.5);
        auto thermal_peaks = detail::find_peaks(anomaly, threshold, 5);
        for (std::size_t p : thermal_peaks) {
            double conf = std::min(std::abs(anomaly[p]) / std::max(threshold, 0.1), 1.0);
            if (conf > best_conf) {
                best_conf = conf;
                best_idx = p;
            }
        }

        if (best_conf > 0.25) {
            co_yield make_result<CanonicalEvent::ValveChatter>(
                best_conf, detail::channel_to_depth(best_idx, meta.depth_step_m),
                best_conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 5: Slugging Cycle.
 *
 * Heurística: alta variância espacial de energia DAS em intervalo profundo.
 * Como o DAS sintético pode ser fraco, também usamos oscilação térmica (DTS)
 * como evidência secundária.
 */
struct SluggingCycleRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double> das,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (n_channels == 0 || n_times < 4) co_return;

        double best_conf = 0.0;
        std::size_t best_idx = 0;

        // Evidência DAS: coeficiente de variação da energia.
        if (!das.empty()) {
            auto energy = detail::das_energy_profile(das, n_times, n_channels);
            double mean_e = std::accumulate(energy.begin(), energy.end(), 0.0) / energy.size();
            double var = 0.0;
            for (double e : energy) var += (e - mean_e) * (e - mean_e);
            var /= static_cast<double>(energy.size());
            double coeff_var = (mean_e > 1e-12) ? std::sqrt(var) / mean_e : 0.0;
            if (coeff_var > best_conf) {
                best_conf = coeff_var;
                best_idx = std::distance(energy.begin(),
                                         std::max_element(energy.begin(), energy.end()));
            }
        }

        // Evidência DTS: desvio padrão temporal por canal (oscilação de temperatura).
        for (std::size_t c = 0; c < n_channels; ++c) {
            double sum = 0.0;
            double sum_sq = 0.0;
            for (std::size_t t = 0; t < n_times; ++t) {
                double v = dts[t * n_channels + c];
                sum += v;
                sum_sq += v * v;
            }
            double mean_c = sum / static_cast<double>(n_times);
            double var_c = sum_sq / static_cast<double>(n_times) - mean_c * mean_c;
            double std_c = std::sqrt(std::max(var_c, 0.0));
            if (std_c > best_conf) {
                best_conf = std_c;
                best_idx = c;
            }
        }

        // Normaliza pela escala de temperatura típica do poço (~10 °C).
        double conf = std::min(best_conf / 10.0, 1.0);
        if (conf > 0.3) {
            co_yield make_result<CanonicalEvent::SluggingCycle>(
                conf, detail::channel_to_depth(best_idx, meta.depth_step_m),
                conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 6: Leak Path.
 *
 * Heurística: anomalia térmica positiva crescente e localizada.
 * Comparamos a segunda metade da aquisição com a primeira: regiões que
 * aqueceram consistentemente indicam vazamento.
 */
struct LeakPathRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (n_times < 10 || n_channels == 0) co_return;
        std::size_t mid_t = n_times / 2;
        auto first = detail::temporal_mean(dts.subspan(0, mid_t * n_channels), mid_t, n_channels);
        auto second = detail::temporal_mean(
            dts.subspan(mid_t * n_channels, (n_times - mid_t) * n_channels),
            n_times - mid_t, n_channels);
        auto second_anom = detail::remove_polynomial_baseline(std::move(second), 2);
        auto first_anom = detail::remove_polynomial_baseline(std::move(first), 2);
        for (std::size_t i = 0; i < n_channels; ++i) {
            second_anom[i] -= first_anom[i];
        }
        double threshold = detail::adaptive_threshold(second_anom, detail::AdaptiveMethod::Mad, 2.0);
        auto max_it = std::max_element(second_anom.begin(), second_anom.end());
        if (*max_it > threshold) {
            std::size_t p = std::distance(second_anom.begin(), max_it);
            double conf = std::min(*max_it / std::max(threshold, 0.1), 1.0);
            co_yield make_result<CanonicalEvent::LeakPath>(
                conf, detail::channel_to_depth(p, meta.depth_step_m),
                conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 7: GLV Bellow Rupture.
 *
 * Heurística: múltiplos picos de energia DAS espaçados regularmente (válvulas),
 * com um deles apresentando queda relativa de energia.
 *
 * Severidade "Critical": emitida quando a confiança excede 0.95 — nesse patamar
 * a evidência DAS cobre um grande número de válvulas (>= 8 picos), o que indica
 * fole rompido com alto risco operacional. É a única condição "Critical" do
 * motor, alinhada ao enum do JSON Schema v1.1.0
 * (payload.diagnosis.severity: Low | Medium | High | Critical).
 */
struct GlvBellowRuptureRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double> das,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (n_times == 0 || n_channels == 0) co_return;

        std::vector<std::size_t> peaks;

        // Evidência DAS: picos de energia espaçados regularmente.
        // Usamos percentil alto para filtrar picos de ruído e manter apenas
        // as válvulas de GLV, que são eventos localizados e energéticos.
        if (!das.empty()) {
            auto energy = detail::das_energy_profile(das, n_times, n_channels);
            double threshold = detail::percentile(energy, 90.0);
            peaks = detail::find_peaks(energy, threshold, 30);
        }

        // Fallback DTS: múltiplos picos térmicos espaçados regularmente.
        if (peaks.size() < 3) {
            auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
            auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
            double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 2.0);
            peaks = detail::find_peaks(anomaly, threshold, 30);
        }

        if (peaks.size() >= 3) {
            // Procura gap onde uma válvula deveria existir.
            std::vector<double> spacings;
            for (std::size_t i = 1; i < peaks.size(); ++i) {
                spacings.push_back(static_cast<double>(peaks[i] - peaks[i - 1]) * meta.depth_step_m);
            }
            double median_spacing = spacings[spacings.size() / 2];
            double rupture_depth = 0.0;
            for (std::size_t i = 1; i < peaks.size(); ++i) {
                if (spacings[i - 1] > 1.5 * median_spacing) {
                    rupture_depth = detail::channel_to_depth(peaks[i - 1], meta.depth_step_m) +
                                    median_spacing;
                    break;
                }
            }
            double conf = std::min(static_cast<double>(peaks.size()) / 8.0, 1.0);
            if (rupture_depth > 0.0) {
                co_yield make_result<CanonicalEvent::GlvBellowRupture>(
                    conf, rupture_depth,
                    conf > 0.95 ? "Critical" : (conf > 0.6 ? "High" : "Medium"));
            }
        }
        co_return;
    }
};

/**
 * @brief Regra 8: Perforation Effectiveness.
 *
 * Heurística: regiões com anomalia térmica negativa acentuada e extensa.
 */
struct PerforationEffectivenessRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 2.0);
        std::vector<std::size_t> negative_zones;
        for (std::size_t i = 0; i < anomaly.size(); ++i) {
            if (std::abs(anomaly[i]) > threshold) negative_zones.push_back(i);
        }
        if (negative_zones.size() > 20) {
            double mean_depth = std::accumulate(negative_zones.begin(), negative_zones.end(), 0.0) /
                                static_cast<double>(negative_zones.size()) * meta.depth_step_m;
            double conf = std::min(static_cast<double>(negative_zones.size()) / 200.0, 1.0);
            co_yield make_result<CanonicalEvent::PerforationEffectiveness>(
                conf, mean_depth, conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 9: Frac Screenout.
 *
 * Heurística: transição de anomalia negativa (injeção) para positiva
 * (aquecimento pós-screenout) na segunda metade temporal.
 */
struct FracScreenoutRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (n_times < 10 || n_channels == 0) co_return;
        std::size_t mid_t = n_times / 2;
        auto first = detail::temporal_mean(dts.subspan(0, mid_t * n_channels), mid_t, n_channels);
        auto second = detail::temporal_mean(
            dts.subspan(mid_t * n_channels, (n_times - mid_t) * n_channels),
            n_times - mid_t, n_channels);
        auto anom1 = detail::remove_polynomial_baseline(std::move(first), 2);
        auto anom2 = detail::remove_polynomial_baseline(std::move(second), 2);

        double threshold = detail::adaptive_threshold(anom2, detail::AdaptiveMethod::Mad, 1.5);
        double min1 = *std::min_element(anom1.begin(), anom1.end());
        double max2 = *std::max_element(anom2.begin(), anom2.end());
        if (min1 < -threshold && max2 > threshold) {
            std::size_t p = std::distance(anom2.begin(), std::max_element(anom2.begin(), anom2.end()));
            double conf = std::min((std::abs(min1) + max2) / std::max(4.0 * threshold, 0.1), 1.0);
            co_yield make_result<CanonicalEvent::FracScreenout>(
                conf, detail::channel_to_depth(p, meta.depth_step_m),
                conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 10: Frac Proppant Distribution.
 *
 * Heurística: múltiplos sub-intervalos com anomalias térmicas negativas
 * dentro de uma janela profunda.
 */
struct FracProppantDistributionRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 1.5);
        auto peaks = detail::find_peaks(anomaly, threshold, 8);
        if (peaks.size() >= 2) {
            double mean_depth = 0.0;
            for (std::size_t p : peaks) mean_depth += detail::channel_to_depth(p, meta.depth_step_m);
            mean_depth /= static_cast<double>(peaks.size());
            double conf = std::min(static_cast<double>(peaks.size()) / 6.0, 1.0);
            co_yield make_result<CanonicalEvent::FracProppantDistribution>(
                conf, mean_depth, conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 11: Frac Height Growth.
 *
 * Heurística: anomalia térmica vertical ampla (crescimento acima do target).
 */
struct FracHeightGrowthRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 2.0);
        std::size_t first = n_channels, last = 0;
        for (std::size_t i = 0; i < anomaly.size(); ++i) {
            if (std::abs(anomaly[i]) > threshold) {
                first = std::min(first, i);
                last = std::max(last, i);
            }
        }
        if (first < last) {
            double height = static_cast<double>(last - first) * meta.depth_step_m;
            double conf = std::min(height / 100.0, 1.0);
            double mid = (static_cast<double>(first) + static_cast<double>(last)) * 0.5 * meta.depth_step_m;
            co_yield make_result<CanonicalEvent::FracHeightGrowth>(
                conf, mid, conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 12: Cement Bond Evaluation.
 *
 * Heurística: alta variabilidade espacial do perfil médio de temperatura.
 */
struct CementBondEvaluationRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        // Mediana movel preserva melhor as anomalias localizadas do que
        // polinomio global para este evento.
        auto anomaly = detail::remove_median_baseline(mean_profile, 51);
        double dispersion = detail::std_dev(anomaly);
        double conf = std::min(dispersion / 3.0, 1.0);
        if (conf > 0.12) {
            co_yield make_result<CanonicalEvent::CementBondEvaluation>(
                conf, static_cast<double>(n_channels) * meta.depth_step_m * 0.5,
                conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 13: Re-Cementing Assessment.
 *
 * Heurística: presença de anomalias negativas seguidas de estabilização.
 */
struct ReCementingAssessmentRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        if (n_times < 10 || n_channels == 0) co_return;
        std::size_t mid_t = n_times / 2;
        auto first = detail::temporal_mean(dts.subspan(0, mid_t * n_channels), mid_t, n_channels);
        auto second = detail::temporal_mean(
            dts.subspan(mid_t * n_channels, (n_times - mid_t) * n_channels),
            n_times - mid_t, n_channels);
        auto anom1 = detail::remove_polynomial_baseline(std::move(first), 2);
        auto anom2 = detail::remove_polynomial_baseline(std::move(second), 2);
        double threshold = detail::adaptive_threshold(anom2, detail::AdaptiveMethod::Mad, 1.5);
        double min1 = *std::min_element(anom1.begin(), anom1.end());
        double mean2 = std::accumulate(anom2.begin(), anom2.end(), 0.0) / anom2.size();
        if (min1 < -threshold && std::abs(mean2) < threshold) {
            std::size_t p = std::distance(anom1.begin(), std::min_element(anom1.begin(), anom1.end()));
            double conf = std::min(std::abs(min1) / std::max(4.0 * threshold, 0.1), 1.0);
            co_yield make_result<CanonicalEvent::ReCementingAssessment>(
                conf, detail::channel_to_depth(p, meta.depth_step_m),
                conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 14: Crossflow Zonal.
 *
 * Heurística: múltiplos picos térmicos positivos e negativos alternados.
 */
struct CrossflowZonalRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 1.5);
        auto pos_peaks = detail::find_peaks(anomaly, threshold, 15);
        auto neg_valleys = detail::find_valleys(anomaly, threshold, 15);
        if (pos_peaks.size() >= 2 && neg_valleys.size() >= 2) {
            double mean_depth = 0.0;
            for (std::size_t p : pos_peaks) mean_depth += detail::channel_to_depth(p, meta.depth_step_m);
            for (std::size_t p : neg_valleys) mean_depth += detail::channel_to_depth(p, meta.depth_step_m);
            mean_depth /= static_cast<double>(pos_peaks.size() + neg_valleys.size());
            double conf = std::min((pos_peaks.size() + neg_valleys.size()) / 8.0, 1.0);
            co_yield make_result<CanonicalEvent::CrossflowZonal>(
                conf, mean_depth, conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

/**
 * @brief Regra 15: Cement Channeling.
 *
 * Heurística: canais estreitos e múltiplos no perfil de anomalia térmica.
 */
struct CementChannelingRule {
    static ResultGenerator apply(std::span<const double> dts,
                                 std::span<const double>,
                                 std::size_t n_times,
                                 std::size_t n_channels,
                                 const InferenceMetadata& meta) {
        auto mean_profile = detail::temporal_mean(dts, n_times, n_channels);
        auto anomaly = detail::remove_polynomial_baseline(std::move(mean_profile), 2);
        double threshold = detail::adaptive_threshold(anomaly, detail::AdaptiveMethod::Mad, 1.5);
        // Canalização aparece como múltiplos vales (resfriamento) estreitos.
        auto valleys = detail::find_valleys(anomaly, threshold, 5);
        if (valleys.size() >= 3) {
            double mean_depth = 0.0;
            for (std::size_t p : valleys) mean_depth += detail::channel_to_depth(p, meta.depth_step_m);
            mean_depth /= static_cast<double>(valleys.size());
            double conf = std::min(static_cast<double>(valleys.size()) / 8.0, 1.0);
            co_yield make_result<CanonicalEvent::CementChanneling>(
                conf, mean_depth, conf > 0.7 ? "High" : "Medium");
        }
        co_return;
    }
};

// =============================================================================
// Executor com metaprogramação variádica
// =============================================================================

/**
 * @brief Consome um ResultGenerator e acumula os resultados em um vector.
 *
 * Esta é a ponte entre a API corrotinada interna e a API síncrona exposta.
 */
inline std::vector<InferenceResult> collect_results(ResultGenerator gen) {
    std::vector<InferenceResult> results;
    results.reserve(4); // estimativa inicial; evita realocações para regras típicas
    while (!gen.done()) {
        gen.resume();
        if (!gen.done()) {
            results.push_back(std::move(gen.value()));
        }
    }
    return results;
}

/**
 * @brief Engine de inferência parametrizada por uma lista de eventos.
 *
 * Usa if constexpr para mapear cada evento para sua regra correspondente
 * e fold expressions para executar todas as regras.
 */
template <CanonicalEvent... Events>
class InferenceEngine {
public:
    static_assert(sizeof...(Events) > 0, "InferenceEngine precisa de pelo menos um evento.");

    /**
     * @brief Executa todas as regras registradas e retorna resultados agregados.
     *
     * @param strain Campo opcional de strain geomecânico (CL-09), com o mesmo
     *        shape (n_times × n_channels) de `dts`/`das`. Ausente/vazio por
     *        padrão: nesse caso a `FractureMorphologyRule` não emite nada e o
     *        resultado é idêntico ao das chamadas anteriores à CL-09.
     * @throws std::invalid_argument Se metadata.sampling_rate_hz <= 0 ou se
     *         `strain` não vazio tiver tamanho/metadados morfológicos inválidos.
     *
     * CL-08: quando metadata.apply_band_filter é true e o DAS está presente,
     * aplica um bandpass Butterworth (filters.hpp) na banda LF-DAS
     * [low_freq_band_hz, high_freq_band_hz] antes das regras. O condicionamento
     * só é aplicado quando a banda cabe abaixo de Nyquist; caso contrário é
     * ignorado (degradação graceful, sem exceção).
     */
    std::vector<InferenceResult> infer(std::span<const double> dts,
                                       std::span<const double> das,
                                       std::size_t n_times,
                                       std::size_t n_channels,
                                       const InferenceMetadata& meta,
                                       std::span<const double> strain = {}) const {
        if (!(meta.sampling_rate_hz > 0.0) || !std::isfinite(meta.sampling_rate_hz)) {
            throw std::invalid_argument(
                "InferenceEngine::infer: sampling_rate_hz must be finite and > 0 (got " +
                std::to_string(meta.sampling_rate_hz) + ")");
        }
        if (!strain.empty()) {
            if (n_channels != 0 && n_times > std::numeric_limits<std::size_t>::max() / n_channels) {
                throw std::invalid_argument("InferenceEngine::infer: shape excessivamente grande");
            }
            if (strain.size() != n_times * n_channels) {
                throw std::invalid_argument(
                    "InferenceEngine::infer: strain must have the same shape (time, channel) as dts");
            }
            if (!(meta.depth_step_m > 0.0) || !std::isfinite(meta.depth_step_m)) {
                throw std::invalid_argument(
                    "InferenceEngine::infer: depth_step_m must be > 0 when strain is provided");
            }
            if (!(meta.gauge_length_m > 0.0) || !std::isfinite(meta.gauge_length_m)) {
                throw std::invalid_argument(
                    "InferenceEngine::infer: gauge_length_m must be > 0 when strain is provided");
            }
            if (std::isinf(meta.shutin_time_s) || meta.shutin_time_s < 0.0) {
                throw std::invalid_argument(
                    "InferenceEngine::infer: shutin_time_s must be >= 0 or NaN");
            }
        }

        // CL-08: condicionamento LF do traço DAS antes das regras.
        std::vector<double> das_filtered;
        std::span<const double> das_conditioned = das;
        if (meta.apply_band_filter && !das.empty()) {
            const double nyquist = meta.sampling_rate_hz / 2.0;
            if (meta.low_freq_band_hz > 0.0 &&
                meta.high_freq_band_hz > meta.low_freq_band_hz &&
                meta.high_freq_band_hz < nyquist) {
                // Canais inválidos já foram contabilizados pelo wrapper Python;
                // aqui evitamos que NaN/Inf contaminem o estado recursivo do IIR.
                das_filtered.resize(das.size());
                validation::sanitize_nonfinite_to_zero(das, das_filtered);
                filters::butterworth_bandpass<double, 2>(
                    std::span<double>(das_filtered), n_times, n_channels,
                    meta.sampling_rate_hz,
                    meta.low_freq_band_hz, meta.high_freq_band_hz);
                das_conditioned = std::span<const double>(das_filtered);
            }
        }

        std::vector<InferenceResult> all;
        all.reserve(sizeof...(Events));
        // Fold expression sobre uma lambda que executa uma regra por evento.
        (execute_rule<Events>(dts, das_conditioned, das, strain, n_times, n_channels, meta, all), ...);
        return all;
    }

private:
    template <CanonicalEvent E>
    void execute_rule(std::span<const double> dts,
                      std::span<const double> das_conditioned,
                      std::span<const double> das_raw,
                      std::span<const double> strain,
                      std::size_t n_times,
                      std::size_t n_channels,
                      const InferenceMetadata& meta,
                      std::vector<InferenceResult>& out) const {
        ResultGenerator gen = [&]() {
            if constexpr (E == CanonicalEvent::JouleThomson) {
                return JouleThomsonRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::SlopeVelocity) {
                return SlopeVelocityRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::WarmBack) {
                return WarmBackRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::ValveChatter) {
                return ValveChatterRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::SluggingCycle) {
                return SluggingCycleRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::LeakPath) {
                return LeakPathRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::GlvBellowRupture) {
                return GlvBellowRuptureRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::PerforationEffectiveness) {
                return PerforationEffectivenessRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::FracScreenout) {
                return FracScreenoutRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::FracProppantDistribution) {
                return FracProppantDistributionRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::FracHeightGrowth) {
                return FracHeightGrowthRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::CementBondEvaluation) {
                return CementBondEvaluationRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::ReCementingAssessment) {
                return ReCementingAssessmentRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::CrossflowZonal) {
                return CrossflowZonalRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::CementChanneling) {
                return CementChannelingRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::FlowDiscrimination) {
                // CL-04: a discriminação analisa o DAS bruto — o bandpass LF
                // de CL-08 destruiria a banda hidráulica (15–100 Hz).
                return FlowDiscriminationRule::apply(dts, das_raw, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::FracMorphology) {
                // CL-09: morfologia usa o strain geomecânico bruto (sem bandpass).
                return FractureMorphologyRule::apply(strain, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::FractureInitiationPressure) {
                // CL-12/Fase 9: FIP lê pressão × vazão do metadata (kwargs opcionais).
                return FIPRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::WaterBreakthrough) {
                // CL-12/Fase 9: breakthrough usa o canal térmico DTS.
                return WaterBreakthroughRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else if constexpr (E == CanonicalEvent::HydraulicFractureGrowth) {
                // Fase 8: modelo KGD lê os parâmetros do metadata (kwarg opcional geomec).
                return GeomecModelRule::apply(dts, das_conditioned, n_times, n_channels, meta);
            } else {
                // Nunca deve ocorrer, mas mantém o código bem formado.
                return ResultGenerator{nullptr};
            }
        }();
        auto partial = collect_results(std::move(gen));
        out.insert(out.end(),
                   std::make_move_iterator(partial.begin()),
                   std::make_move_iterator(partial.end()));
    }
};

/**
 * @brief Alias conveniente para a engine com todos os 20 eventos canônicos.
 *
 * CL-12/Fase 9: o alias ganha FractureInitiationPressure (FIPRule) e
 * WaterBreakthrough (WaterBreakthroughRule), no padrão dos CL-04/CL-09.
 * Fase 8: ganha HydraulicFractureGrowth (GeomecModelRule, modelo KGD).
 */
using CanonicalInferenceEngine = InferenceEngine<
    CanonicalEvent::JouleThomson,
    CanonicalEvent::SlopeVelocity,
    CanonicalEvent::WarmBack,
    CanonicalEvent::ValveChatter,
    CanonicalEvent::SluggingCycle,
    CanonicalEvent::LeakPath,
    CanonicalEvent::GlvBellowRupture,
    CanonicalEvent::PerforationEffectiveness,
    CanonicalEvent::FracScreenout,
    CanonicalEvent::FracProppantDistribution,
    CanonicalEvent::FracHeightGrowth,
    CanonicalEvent::CementBondEvaluation,
    CanonicalEvent::ReCementingAssessment,
    CanonicalEvent::CrossflowZonal,
    CanonicalEvent::CementChanneling,
    CanonicalEvent::FlowDiscrimination,
    CanonicalEvent::FracMorphology,
    CanonicalEvent::FractureInitiationPressure,  ///< CL-12/Fase 9 (F-03)
    CanonicalEvent::WaterBreakthrough,           ///< CL-12/Fase 9 (F-04)
    CanonicalEvent::HydraulicFractureGrowth      ///< Fase 8: modelo KGD
>;

} // namespace inference
} // namespace alakoro
