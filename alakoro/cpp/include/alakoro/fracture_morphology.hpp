/**
 * @file fracture_morphology.hpp
 * @brief Detecção morfológica de padrões de fraturamento em strain geomecânico (CL-09).
 *
 * Núcleo C++20 header-only para LF-DAS / DSS geomecânico. O campo de entrada é
 * strain arbitrário em unidades consistentes (ex.: µε), disposto em row-major
 * (tempo × canal). NÃO se trata de temperatura nem de fase térmica: nenhuma
 * conversão térmica (como 0,0028 °C/rad) é aplicada aqui.
 *
 * Recursos C++20 utilizados:
 *   - concepts (`FloatingPoint`) nas funções template;
 *   - `FracturePatternTraits<P>` constexpr e dispatch com `if constexpr`;
 *   - fold expression para executar os detectores registrados em compilação;
 *   - `std::span` para views zero-copy sobre os buffers de entrada;
 *   - move semantics: `FractureMorphologyResult` é move-only `noexcept`.
 *
 * Padrões suportados:
 *   - `convergence_band`: banda persistente com largura compatível com o gauge;
 *   - `heart_shape`: dois lóbulos/ridges convergindo para um vértice (hit);
 *   - `blue_wings`: flancos compressivos simétricos divergindo após o hit;
 *   - `antenna`: ridge oblíquo antes do hit principal, sem heart prévio;
 *   - `break_line`: inversão local de sinal dentro de banda ativa na injeção;
 *   - `post_shutin_reversal`: inversão global do strain rate após o shut-in,
 *     preservando o sinal do strain acumulado.
 */

#pragma once

#include "alakoro/concepts.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace alakoro::fracture {

/**
 * @brief Identificador forte dos seis padrões morfológicos de fraturamento.
 */
enum class FracturePattern : std::uint8_t {
    ConvergenceBand = 0,
    HeartShape,
    BlueWings,
    Antenna,
    BreakLine,
    PostShutinReversal,
};

/**
 * @brief Nome canônico (string estável da API Python) de cada padrão.
 */
constexpr std::string_view fracture_pattern_name(FracturePattern p) noexcept {
    switch (p) {
        case FracturePattern::ConvergenceBand: return "convergence_band";
        case FracturePattern::HeartShape: return "heart_shape";
        case FracturePattern::BlueWings: return "blue_wings";
        case FracturePattern::Antenna: return "antenna";
        case FracturePattern::BreakLine: return "break_line";
        case FracturePattern::PostShutinReversal: return "post_shutin_reversal";
    }
    return "unknown";
}

/**
 * @brief Rótulo em português de cada padrão morfológico.
 */
constexpr std::string_view fracture_pattern_label_pt(FracturePattern p) noexcept {
    switch (p) {
        case FracturePattern::ConvergenceBand: return "Banda de Convergência";
        case FracturePattern::HeartShape: return "Coração de Convergência (Fracture Hit)";
        case FracturePattern::BlueWings: return "Asas Azuis (Flancos Compressivos)";
        case FracturePattern::Antenna: return "Antena (Ridge Oblíquo Pré-Hit)";
        case FracturePattern::BreakLine: return "Linha de Ruptura (Inversão Local)";
        case FracturePattern::PostShutinReversal: return "Reversão Pós-Shut-In";
    }
    return "Desconhecido";
}

/**
 * @brief Traits padrão por padrão morfológico (especializações abaixo).
 */
template <FracturePattern P>
struct FracturePatternTraits {
    static constexpr std::string_view code = "unknown";
    static constexpr std::string_view label_pt = "Desconhecido";
    static constexpr std::string_view label_en = "Unknown";
    static constexpr std::string_view recommendation = "Investigar manualmente.";
    static constexpr bool requires_shutin = false;
    static constexpr bool uses_ridges = false;
};

#define ALAKORO_FRACTURE_TRAITS(PATTERN, PT, EN, RECO, SHUTIN, RIDGES) \
    template <>                                                        \
    struct FracturePatternTraits<FracturePattern::PATTERN> {           \
        static constexpr std::string_view code = #PATTERN;             \
        static constexpr std::string_view label_pt = PT;               \
        static constexpr std::string_view label_en = EN;               \
        static constexpr std::string_view recommendation = RECO;       \
        static constexpr bool requires_shutin = SHUTIN;                \
        static constexpr bool uses_ridges = RIDGES;                    \
    }

ALAKORO_FRACTURE_TRAITS(
    ConvergenceBand,
    "Banda de Convergência",
    "Convergence Band",
    "Verificar largura da banda em relação ao gauge length e persistência temporal.",
    false, false);

ALAKORO_FRACTURE_TRAITS(
    HeartShape,
    "Coração de Convergência (Fracture Hit)",
    "Heart Shape (Fracture Hit)",
    "Confirmar colisão/convergência de fratura na profundidade e instante do vértice.",
    false, true);

ALAKORO_FRACTURE_TRAITS(
    BlueWings,
    "Asas Azuis (Flancos Compressivos)",
    "Blue Wings (Compressive Flanks)",
    "Avaliar simetria e migração dos flancos compressivos após o hit.",
    false, true);

ALAKORO_FRACTURE_TRAITS(
    Antenna,
    "Antena (Ridge Oblíquo Pré-Hit)",
    "Antenna (Pre-Hit Oblique Ridge)",
    "Investigar reativação ou propagação oblíqua anterior ao hit principal.",
    false, true);

ALAKORO_FRACTURE_TRAITS(
    BreakLine,
    "Linha de Ruptura (Inversão Local)",
    "Break Line (Local Sign Reversal)",
    "Inspecionar inversão local de sinal dentro da zona ativa durante a injeção.",
    false, false);

ALAKORO_FRACTURE_TRAITS(
    PostShutinReversal,
    "Reversão Pós-Shut-In",
    "Post-Shut-In Reversal",
    "Comparar relaxamento do strain rate pós-shut-in com o strain acumulado.",
    true, false);

#undef ALAKORO_FRACTURE_TRAITS

/**
 * @brief Configuração e limiares ajustáveis dos detectores morfológicos.
 *
 * Todos os limiares são explícitos e determinísticos. `shutin_time_s` em NaN
 * indica shut-in não informado (o detector de reversão pós-shut-in não emite).
 */
struct FractureMorphologyConfig {
    double gauge_length_m = 5.0;     ///< Comprimento gauge do interrogador (m)
    double shutin_time_s = std::numeric_limits<double>::quiet_NaN(); ///< Instante de shut-in (s) ou NaN

    // ─── Limiares globais ───
    double min_snr = 4.5;            ///< SNR mínimo sobre o piso de ruído robusto (MAD)
    double min_confidence = 0.35;    ///< Confiança mínima para emitir uma detecção
    std::size_t smoothing = 1;       ///< Raio da suavização temporal do strain rate (amostras)
    std::size_t min_track_points = 5;///< Nº mínimo de fatias temporais de um ridge válido

    // ─── Banda de convergência ───
    double band_min_gauge_ratio = 0.35;  ///< Largura mínima da banda / gauge_length_m
    double band_max_gauge_ratio = 3.0;   ///< Largura máxima da banda / gauge_length_m
    double band_min_persistence = 0.20;  ///< Fração mínima de persistência temporal
    double band_min_abs_width_m = 1.0;   ///< Piso absoluto de largura da banda (m)
    double band_max_abs_width_m = 80.0;  ///< Teto absoluto de largura da banda (m)

    // ─── Heart shape (convergência de dois lóbulos) ───
    double heart_min_slope_ms = 0.05;    ///< |dz/dt| mínimo de cada lóbulo (m/s)
    double heart_max_slope_ms = 25.0;    ///< |dz/dt| máximo aceito para ridge geomecânico (m/s)
    double heart_min_corr = 0.70;        ///< Correlação de Pearson mínima do ridge
    double heart_vertex_tol_s = 1.5;     ///< Tolerância temporal do vértice (s)
    double heart_min_initial_sep_m = 3.0;///< Separação inicial mínima entre lóbulos (m)
    double heart_max_initial_sep_m = 120.0; ///< Separação inicial máxima (m)

    // ─── Blue wings (flancos compressivos pós-hit) ───
    double wings_min_slope_ms = 0.05;    ///< |dz/dt| mínimo de divergência (m/s)
    double wings_min_corr = 0.65;        ///< Correlação mínima dos flancos
    double wings_min_sep_m = 3.0;        ///< Separação final mínima entre flancos (m)
    bool wings_require_compressive = true; ///< Exigir sinal oposto ao strain do hit

    // ─── Antena (ridge oblíquo pré-hit) ───
    double antenna_min_slope_ms = 0.10;  ///< Inclinação oblíqua mínima |dz/dt| (m/s)
    double antenna_min_corr = 0.75;      ///< Correlação mínima do ajuste linear
    double antenna_max_rmse_m = 2.0;     ///< Resíduo RMS máximo do ajuste (m)

    // ─── Break line (inversão local durante a injeção) ───
    double break_min_snr = 4.0;              ///< SNR mínimo da faixa de sinal oposto
    double break_max_width_gauge_ratio = 1.5;///< Largura máxima da inversão / gauge

    // ─── Reversão pós-shut-in ───
    double reversal_min_snr = 3.5;           ///< SNR mínimo das médias pré/pós-shut-in
    double reversal_min_channel_fraction = 0.30; ///< Fração mínima de canais ativos revertidos
};

/**
 * @brief Uma detecção morfológica individual.
 */
struct FracturePatternResult {
    FracturePattern pattern = FracturePattern::ConvergenceBand;
    double confidence = 0.0;   ///< Confiança em [0, 1]
    double depth_md = 0.0;     ///< Profundidade de referência (m MD)
    double time_s = 0.0;       ///< Instante de referência (s)
    double width_m = 0.0;      ///< Largura característica do padrão (m)
    double height_m = 0.0;     ///< Altura vertical afetada (bottom_md - top_md, m)
    double top_md = 0.0;       ///< Limite superior em profundidade (m MD)
    double bottom_md = 0.0;    ///< Limite inferior em profundidade (m MD)
    double snr = 0.0;          ///< Razão sinal-ruído robusta associada
};

/**
 * @brief Resultado agregado da análise morfológica (proprietário, move-only).
 *
 * Mantém os buffers calculados (strain rate e baseline) junto das detecções
 * para evitar cópias quando o resultado segue para camadas de visualização ou
 * processamento. Cópia é excluída; movimento é `noexcept`.
 */
struct FractureMorphologyResult {
    std::vector<FracturePatternResult> detections; ///< Padrões detectados
    std::vector<double> strain_rate;               ///< dε/dt suavizado, row-major (t × z)
    std::vector<double> baseline;                  ///< Baseline robusta por canal (n_z)
    std::size_t n_times = 0;                       ///< Número de amostras temporais
    std::size_t n_channels = 0;                    ///< Número de canais espaciais

    FractureMorphologyResult() = default;
    ~FractureMorphologyResult() = default;

    FractureMorphologyResult(FractureMorphologyResult&&) noexcept = default;
    FractureMorphologyResult& operator=(FractureMorphologyResult&&) noexcept = default;
    FractureMorphologyResult(const FractureMorphologyResult&) = delete;
    FractureMorphologyResult& operator=(const FractureMorphologyResult&) = delete;
};

static_assert(!std::is_copy_constructible_v<FractureMorphologyResult>,
              "FractureMorphologyResult possui buffers proprietários e deve ser move-only");
static_assert(std::is_nothrow_move_constructible_v<FractureMorphologyResult> &&
              std::is_nothrow_move_assignable_v<FractureMorphologyResult>,
              "Movimento de FractureMorphologyResult deve ser noexcept");

/**
 * @brief Calcula a taxa de strain dε/dt ao longo do tempo.
 *
 * Usa diferenças centrais no interior `(x[t+1] - x[t-1]) / (2·dt_s)` e
 * diferenças unilaterais nas bordas. Amostras não finitas (NaN/±Inf) são
 * ignoradas no estêncil: se um dos vizinhos for não finito, recai na
 * diferença unilateral disponível; onde não há par finito (ou em canais
 * mortos/constantes e com menos de duas amostras válidas), a saída é 0.0.
 * Assim a saída é sempre finita e não propaga lixo numérico.
 *
 * Quando `smoothing > 0`, aplica média móvel centrada de raio `smoothing`
 * (janela `2·smoothing + 1`) sobre as taxas válidas, truncada nas bordas e
 * calculada em O(n_times) por canal via somas prefixadas.
 *
 * @tparam T Tipo de ponto flutuante da entrada (`float` ou `double`)
 * @param strain Campo 2D row-major (tempo × canal) em unidades consistentes
 * @param n_times Número de amostras no tempo
 * @param n_channels Número de canais/profundidades
 * @param dt_s Intervalo real entre traces (s), finito e > 0
 * @param smoothing Raio da suavização temporal (0 = sem suavização)
 * @return Vetor flat row-major (n_times × n_channels) em unidade_de_strain/s
 * @throws std::invalid_argument Se `dt_s` inválido ou tamanho incompatível
 */
template <FloatingPoint T>
std::vector<double> compute_strain_rate(std::span<const T> strain,
                                        std::size_t n_times,
                                        std::size_t n_channels,
                                        double dt_s,
                                        std::size_t smoothing = 0) {
    if (!(dt_s > 0.0) || !std::isfinite(dt_s)) {
        throw std::invalid_argument("compute_strain_rate: dt_s deve ser finito e > 0");
    }
    if (n_channels != 0 && n_times > std::numeric_limits<std::size_t>::max() / n_channels) {
        throw std::invalid_argument("compute_strain_rate: shape excessivamente grande");
    }
    if (strain.size() != n_times * n_channels) {
        throw std::invalid_argument("compute_strain_rate: tamanho de strain incompatível com o shape");
    }

    std::vector<double> out(strain.size(), 0.0);
    if (n_times < 2 || n_channels == 0) {
        return out;
    }

    const double inv_dt = 1.0 / dt_s;
    const double inv_2dt = 0.5 / dt_s;
    const std::size_t radius = std::min(smoothing, n_times - 1);

    std::vector<double> raw(n_times);
    std::vector<double> valid(n_times);
    std::vector<double> prefix_val(n_times + 1);
    std::vector<double> prefix_cnt(n_times + 1);

    for (std::size_t c = 0; c < n_channels; ++c) {
        std::size_t n_finite = 0;
        double min_v = std::numeric_limits<double>::infinity();
        double max_v = -std::numeric_limits<double>::infinity();
        for (std::size_t t = 0; t < n_times; ++t) {
            const double v = static_cast<double>(strain[t * n_channels + c]);
            if (std::isfinite(v)) {
                ++n_finite;
                min_v = std::min(min_v, v);
                max_v = std::max(max_v, v);
            }
        }

        // Canal morto (constante, sem variância ou com < 2 amostras válidas).
        if (n_finite < 2 || max_v - min_v <= 1e-15 * std::max(1.0, std::max(std::abs(min_v), std::abs(max_v)))) {
            continue;
        }

        auto at = [&](std::size_t t) noexcept -> double {
            return static_cast<double>(strain[t * n_channels + c]);
        };
        auto finite_at = [&](std::size_t t) noexcept -> bool {
            return std::isfinite(at(t));
        };

        for (std::size_t t = 0; t < n_times; ++t) {
            raw[t] = 0.0;
            valid[t] = 0.0;
            if (!finite_at(t)) {
                continue;
            }
            const bool has_prev = (t > 0) && finite_at(t - 1);
            const bool has_next = (t + 1 < n_times) && finite_at(t + 1);
            if (has_prev && has_next) {
                raw[t] = (at(t + 1) - at(t - 1)) * inv_2dt;
                valid[t] = 1.0;
            } else if (has_next) {
                raw[t] = (at(t + 1) - at(t)) * inv_dt;
                valid[t] = 1.0;
            } else if (has_prev) {
                raw[t] = (at(t) - at(t - 1)) * inv_dt;
                valid[t] = 1.0;
            }
        }

        if (radius == 0) {
            for (std::size_t t = 0; t < n_times; ++t) {
                out[t * n_channels + c] = raw[t];
            }
            continue;
        }

        prefix_val[0] = 0.0;
        prefix_cnt[0] = 0.0;
        for (std::size_t t = 0; t < n_times; ++t) {
            prefix_val[t + 1] = prefix_val[t] + raw[t];
            prefix_cnt[t + 1] = prefix_cnt[t] + valid[t];
        }
        for (std::size_t t = 0; t < n_times; ++t) {
            const std::size_t lo = (t > radius) ? t - radius : 0;
            const std::size_t hi = std::min(n_times - 1, t + radius);
            const double cnt = prefix_cnt[hi + 1] - prefix_cnt[lo];
            out[t * n_channels + c] =
                (cnt > 0.0) ? (prefix_val[hi + 1] - prefix_val[lo]) / cnt : 0.0;
        }
    }
    return out;
}

namespace detail {

inline double clamp01(double v) noexcept {
    return std::clamp(v, 0.0, 1.0);
}

/**
 * @brief Mediana in-place via `std::nth_element` (sem cópia do vetor).
 */
inline double median_inplace(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const std::size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    double med = v[mid];
    if (v.size() % 2 == 0) {
        const double lo = *std::max_element(v.begin(), v.begin() + mid);
        med = 0.5 * (med + lo);
    }
    return med;
}

inline double percentile_copy(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    const double pos = std::clamp(p, 0.0, 100.0) / 100.0 * static_cast<double>(v.size() - 1);
    const auto k = static_cast<std::size_t>(std::floor(pos));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    double val = v[k];
    if (k + 1 < v.size() && pos > static_cast<double>(k)) {
        const double hi = *std::min_element(v.begin() + k + 1, v.end());
        val = val + (hi - val) * (pos - static_cast<double>(k));
    }
    return val;
}

inline double mad_scale(std::vector<double>& v) {
    if (v.empty()) return 0.0;
    const double med = median_inplace(v);
    for (double& x : v) x = std::abs(x - med);
    return 1.4826 * median_inplace(v);
}

/**
 * @brief Combina o quartil inferior dos MADs por canal com o piso teórico de ruído branco.
 *
 * Em traces curtas ou suavizadas, a taxa dε/dt tem forte autocorrelação
 * temporal, o que faz o MAD de um único canal subestimar o desvio real. Por
 * outro lado, quando todos os canais carregam sinal persistente forte, o MAD
 * por canal confunde sinal com ruído. Usamos o piso analítico de ruído branco
 * (obtido de Δ²ε) como limite inferior sempre que o quartil inferior dos
 * canais estiver na mesma ordem de grandeza (≤ 2×), preservando o quartil
 * empírico quando ele é maior (ruído correlacionado).
 */
inline double estimate_noise_floor(const std::vector<double>& channel_scales,
                                   double white_noise_std) {
    double q25 = 0.0;
    if (!channel_scales.empty()) {
        std::vector<double> copy = channel_scales;
        q25 = percentile_copy(std::move(copy), 25.0);
    }
    if (white_noise_std > 0.0 && (q25 <= 2.0 * white_noise_std)) {
        return std::max(q25, white_noise_std);
    }
    return q25;
}

struct RidgePoint {
    std::size_t t = 0;
    double t_s = 0.0;
    double z_m = 0.0;
    double amp = 0.0;
    double weight = 0.0;
};

struct RidgeTrack {
    std::vector<RidgePoint> pts;
    double slope = 0.0;
    double intercept = 0.0;
    double corr = 0.0;
    double rmse_m = 0.0;
    double t_mean = 0.0;
    double z_mean = 0.0;
    double t_start = 0.0;
    double t_end = 0.0;
    double mean_abs_amp = 0.0;
    double mean_amp = 0.0;
    bool valid = false;
};

inline void fit_track(RidgeTrack& tr) {
    const std::size_t n = tr.pts.size();
    if (n < 2) return;
    double st = 0.0, sz = 0.0, stt = 0.0, szz = 0.0, stz = 0.0, amp_acc = 0.0, signed_acc = 0.0;
    for (const auto& p : tr.pts) {
        st += p.t_s;
        sz += p.z_m;
        stt += p.t_s * p.t_s;
        szz += p.z_m * p.z_m;
        stz += p.t_s * p.z_m;
        amp_acc += p.weight;
        signed_acc += p.amp;
    }
    const double dn = static_cast<double>(n);
    const double var_t = stt - st * st / dn;
    const double var_z = szz - sz * sz / dn;
    if (var_t <= 1e-12) return;

    const double cov = stz - st * sz / dn;
    tr.slope = cov / var_t;
    tr.t_mean = st / dn;
    tr.z_mean = sz / dn;
    tr.intercept = tr.z_mean - tr.slope * tr.t_mean;
    tr.t_start = tr.pts.front().t_s;
    tr.t_end = tr.pts.back().t_s;
    tr.mean_abs_amp = amp_acc / dn;
    tr.mean_amp = signed_acc / dn;

    double ss_res = 0.0;
    for (const auto& p : tr.pts) {
        const double r = p.z_m - (tr.intercept + tr.slope * p.t_s);
        ss_res += r * r;
    }
    tr.rmse_m = std::sqrt(ss_res / dn);
    tr.corr = (var_z > 1e-12)
        ? std::clamp(cov / std::sqrt(var_t * var_z), -1.0, 1.0)
        : 0.0;
    tr.valid = true;
}

/**
 * @brief Contexto pré-processado compartilhado pelos seis detectores.
 */
struct MorphologyContext {
    std::size_t n_times = 0;
    std::size_t n_channels = 0;
    double dt_s = 1.0;
    double depth_step_m = 1.0;
    double t_max_s = 0.0;
    FractureMorphologyConfig cfg;

    std::vector<double> rate;
    std::vector<double> strain_anom;
    std::vector<double> baseline;
    std::vector<bool> valid_channel;
    double noise_rate = 1.0;
    double noise_strain = 1.0;
    double thr_rate = 1.0;
    double thr_strain = 1.0;
    bool has_signal = false;

    std::vector<RidgeTrack> tracks;
    bool tracks_ready = false;
    std::vector<bool> track_used;

    bool has_heart = false;
    double hit_time_s = std::numeric_limits<double>::quiet_NaN();
    double hit_depth_m = std::numeric_limits<double>::quiet_NaN();

    template <FloatingPoint U>
    MorphologyContext(std::span<const U> strain,
                      std::size_t nt,
                      std::size_t nz,
                      double dt,
                      double dz,
                      const FractureMorphologyConfig& config,
                      std::vector<double>&& rate_in)
        : n_times(nt),
          n_channels(nz),
          dt_s(dt),
          depth_step_m(dz),
          t_max_s(static_cast<double>(nt > 0 ? nt - 1 : 0) * dt),
          cfg(config),
          rate(std::move(rate_in)),
          strain_anom(strain.size(), std::numeric_limits<double>::quiet_NaN()),
          baseline(nz, 0.0),
          valid_channel(nz, false) {
        const std::size_t n_base = std::max<std::size_t>(2, nt / 10);
        std::vector<double> scratch;
        scratch.reserve(nt);
        std::vector<double> channel_rate_scales;
        std::vector<double> channel_strain_scales;
        std::vector<double> d2_strain;
        channel_rate_scales.reserve(nz);
        channel_strain_scales.reserve(nz);

        // Amostragem determinística com stride para limitar memória em grades grandes.
        const std::size_t total = strain.size();
        const std::size_t stride = std::max<std::size_t>(1, total / 65536);

        double max_abs_rate = 0.0;
        double max_abs_strain = 0.0;

        for (std::size_t c = 0; c < nz; ++c) {
            scratch.clear();
            for (std::size_t t = 0; t < nt; ++t) {
                const double v = strain[t * nz + c];
                if (std::isfinite(v)) scratch.push_back(v);
            }
            if (scratch.size() < 2) continue;

            double mn = *std::min_element(scratch.begin(), scratch.end());
            double mx = *std::max_element(scratch.begin(), scratch.end());
            const double mx_abs = std::max(std::abs(mn), std::abs(mx));
            if (mx - mn <= 1e-15 * std::max(1.0, mx_abs)) continue;
            valid_channel[c] = true;

            // Baseline causal: mediana das primeiras amostras finitas (pré-injeção).
            std::vector<double> head;
            for (std::size_t t = 0; t < std::min(nt, n_base); ++t) {
                const double v = strain[t * nz + c];
                if (std::isfinite(v)) head.push_back(v);
            }
            if (head.empty()) head.push_back(scratch.front());
            baseline[c] = median_inplace(head);

            for (std::size_t t = 0; t < nt; ++t) {
                const double v = strain[t * nz + c];
                if (std::isfinite(v)) {
                    const double a = v - baseline[c];
                    strain_anom[t * nz + c] = a;
                    max_abs_strain = std::max(max_abs_strain, std::abs(a));
                }
                max_abs_rate = std::max(max_abs_rate, std::abs(rate[t * nz + c]));
            }

            scratch.clear();
            for (std::size_t t = 0; t < nt; ++t) {
                scratch.push_back(rate[t * nz + c]);
            }
            channel_rate_scales.push_back(mad_scale(scratch));

            scratch.clear();
            for (std::size_t t = 0; t < nt; ++t) {
                const double a = strain_anom[t * nz + c];
                if (std::isfinite(a)) scratch.push_back(a);
            }
            if (!scratch.empty()) {
                channel_strain_scales.push_back(mad_scale(scratch));
            }
        }

        for (std::size_t idx = 0; idx + 2 * nz < total; idx += stride) {
            const std::size_t c = idx % nz;
            const std::size_t t = idx / nz;
            if (c + 2 >= nz || t + 2 >= nt) continue;
            if (!valid_channel[c] || !valid_channel[c + 1] || !valid_channel[c + 2]) continue;
            const double x0 = strain[idx];
            const double x1 = strain[idx + nz];
            const double x2 = strain[idx + 2 * nz];
            if (std::isfinite(x0) && std::isfinite(x1) && std::isfinite(x2)) {
                d2_strain.push_back(x2 - 2.0 * x1 + x0);
            }
        }

        // Para ruído branco de desvio σ em ε, Var(Δ²ε) = 6σ². A diferença
        // central tem desvio σ/(√2·dt); a média móvel de raio R ≥ 1 (janela
        // W = 2R+1) cancela os termos internos e deixa exatamente dois pares
        // ±1/(2W·dt), logo desvio σ/(W·dt) no interior da trace.
        double sigma_strain = 0.0;
        if (!d2_strain.empty()) {
            sigma_strain = mad_scale(d2_strain) / std::sqrt(6.0);
        }
        const double rate_factor = (cfg.smoothing == 0)
            ? 1.0 / (std::sqrt(2.0) * dt_s)
            : 1.0 / (static_cast<double>(2 * cfg.smoothing + 1) * dt_s);
        const double sigma_rate_white = sigma_strain * rate_factor;

        noise_rate = estimate_noise_floor(channel_rate_scales, sigma_rate_white);
        noise_strain = estimate_noise_floor(channel_strain_scales, sigma_strain);

        if (noise_rate <= 0.0) noise_rate = (max_abs_rate > 0.0) ? 1e-9 * max_abs_rate : 1.0;
        if (noise_strain <= 0.0) noise_strain = (max_abs_strain > 0.0) ? 1e-9 * max_abs_strain : 1.0;

        thr_rate = cfg.min_snr * noise_rate;
        thr_strain = cfg.min_snr * noise_strain;
        has_signal = (max_abs_rate > 0.0 || max_abs_strain > 0.0) &&
                     (max_abs_rate >= thr_rate || max_abs_strain >= thr_strain);
    }

    double depth_of(double channel_float) const noexcept {
        return channel_float * depth_step_m;
    }

    double time_of(std::size_t t) const noexcept {
        return static_cast<double>(t) * dt_s;
    }

    void ensure_tracks() {
        if (tracks_ready) return;
        tracks_ready = true;
        extract_tracks();
    }

    /**
     * @brief Extrai ridges por centróides ponderados de |dε/dt| por fatia temporal.
     *
     * Em cada instante, agrupa canais consecutivos acima de `thr_rate` e calcula
     * o centróide ponderado (sub-canal), o que permite rastrear inclinações
     * menores que 1 canal/amostra sem degraus de quantização. O vínculo entre
     * fatias usa vizinho mais próximo com predição de velocidade constante.
     */
    void extract_tracks() {
        const double max_jump_base = std::max(3.0 * depth_step_m, 80.0 * dt_s);
        std::vector<RidgePoint> cands;
        std::vector<std::size_t> order;
        std::vector<std::size_t> active;
        std::vector<bool> run_mask(n_channels, false);

        for (std::size_t t = 0; t < n_times; ++t) {
            const double t_s = time_of(t);
            const std::size_t base = t * n_channels;
            auto mag = [&](std::size_t c) noexcept -> double {
                return valid_channel[c] ? std::abs(rate[base + c]) : 0.0;
            };
            // Fechamento morfológico 1D: pontes de 1 canal com amplitude ≥ 0,5·limiar
            // evitam que ruído fragmente uma banda/ridge coerente em micro-trilhas.
            for (std::size_t c = 0; c < n_channels; ++c) {
                const double m = mag(c);
                bool on = (m >= thr_rate);
                if (!on && c > 0 && c + 1 < n_channels && m >= 0.5 * thr_rate) {
                    on = (mag(c - 1) >= thr_rate && mag(c + 1) >= thr_rate);
                }
                run_mask[c] = on;
            }

            cands.clear();
            std::size_t c = 0;
            while (c < n_channels) {
                if (!run_mask[c]) {
                    ++c;
                    continue;
                }
                double w_sum = 0.0;
                double z_sum = 0.0;
                double best_mag = -1.0;
                double best_amp = 0.0;
                while (c < n_channels && run_mask[c]) {
                    const double v = rate[base + c];
                    const double w = std::abs(v);
                    w_sum += w;
                    z_sum += static_cast<double>(c) * w;
                    if (w > best_mag) {
                        best_mag = w;
                        best_amp = v;
                    }
                    ++c;
                }
                const double z_c = depth_of(z_sum / w_sum);
                cands.push_back(RidgePoint{t, t_s, z_c, best_amp, w_sum});
            }
            if (cands.empty()) continue;

            order.resize(cands.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&cands](std::size_t i, std::size_t j) {
                if (cands[i].weight != cands[j].weight) return cands[i].weight > cands[j].weight;
                return cands[i].z_m < cands[j].z_m;
            });

            active.clear();
            for (std::size_t i = 0; i < tracks.size(); ++i) {
                const auto& last = tracks[i].pts.back();
                if (t > last.t && t - last.t <= 2) active.push_back(i);
            }

            std::vector<bool> matched(active.size(), false);
            for (std::size_t oi = 0; oi < order.size(); ++oi) {
                const auto& cand = cands[order[oi]];
                std::size_t best_k = active.size();
                double best_dist = std::numeric_limits<double>::infinity();
                for (std::size_t k = 0; k < active.size(); ++k) {
                    if (matched[k]) continue;
                    const auto& tr = tracks[active[k]];
                    const auto& last = tr.pts.back();
                    const double dt_gap = cand.t_s - last.t_s;
                    double pred = last.z_m;
                    double gate = std::max(2.5 * depth_step_m, 40.0 * dt_gap);
                    if (tr.pts.size() >= 2) {
                        // Velocidade em janela curta (5 passos quando madura) reduz
                        // jitter e impede que um hit estacionário sequestre um
                        // flanco móvel no instante em que os dois se separam.
                        const std::size_t back = std::min<std::size_t>(
                            tr.pts.size() >= 5 ? 5 : 2, tr.pts.size() - 1);
                        const auto& ref = tr.pts[tr.pts.size() - 1 - back];
                        const double dt_prev = last.t_s - ref.t_s;
                        gate = std::max(1.5 * depth_step_m, 25.0 * dt_gap);
                        if (dt_prev > 0.0) {
                            const double vel = (last.z_m - ref.z_m) / dt_prev;
                            pred = last.z_m + vel * dt_gap;
                            if (tr.pts.size() >= 5 && std::abs(vel) < 0.5) {
                                gate = std::min(gate, 1.0 * depth_step_m);
                            }
                        }
                    }
                    gate = std::min(gate, max_jump_base * static_cast<double>(t - last.t));
                    const double dist = std::abs(cand.z_m - pred);
                    if (dist <= gate && dist < best_dist) {
                        best_dist = dist;
                        best_k = k;
                    }
                }
                if (best_k < active.size()) {
                    tracks[active[best_k]].pts.push_back(cand);
                    matched[best_k] = true;
                } else {
                    RidgeTrack tr;
                    tr.pts.push_back(cand);
                    tracks.push_back(std::move(tr));
                }
            }
        }

        std::vector<RidgeTrack> kept;
        kept.reserve(tracks.size());
        for (auto& tr : tracks) {
            if (tr.pts.size() >= std::max<std::size_t>(2, cfg.min_track_points)) {
                fit_track(tr);
                if (tr.valid) kept.push_back(std::move(tr));
            }
        }
        tracks = std::move(kept);
        track_used.assign(tracks.size(), false);
    }
};

inline bool push_if_valid(std::vector<FracturePatternResult>& out,
                          const FractureMorphologyConfig& cfg,
                          FracturePatternResult&& det) {
    if (det.confidence >= cfg.min_confidence && det.confidence <= 1.0 &&
        std::isfinite(det.depth_md) && std::isfinite(det.time_s) &&
        std::isfinite(det.width_m) && std::isfinite(det.height_m) &&
        std::isfinite(det.top_md) && std::isfinite(det.bottom_md)) {
        out.push_back(std::move(det));
        return true;
    }
    return false;
}

/**
 * @brief Detector 1: banda persistente cuja largura é compatível com o gauge.
 *
 * Avalia primeiro a persistência em dε/dt (onde ridges móveis não deixam
 * rastro permanente) e, em seguida, apenas os canais inativos em dε/dt cuja
 * anomalia de strain persiste (bandas de degrau estático). Isso evita que a
 * esteira de strain permanente deixada por lóbulos móveis alargue uma banda
 * ativa além do limite compatível com o gauge.
 */
inline void detect_convergence_band(const MorphologyContext& ctx,
                                    std::vector<FracturePatternResult>& out) {
    const auto& cfg = ctx.cfg;
    const double min_w = std::max(cfg.band_min_abs_width_m, cfg.band_min_gauge_ratio * cfg.gauge_length_m);
    const double max_w = std::min(cfg.band_max_abs_width_m, cfg.band_max_gauge_ratio * cfg.gauge_length_m);
    if (max_w < min_w) return;

    std::vector<double> p_rate(ctx.n_channels, 0.0);
    std::vector<double> p_strain(ctx.n_channels, 0.0);
    std::vector<double> snr_rate(ctx.n_channels, 0.0);
    std::vector<double> snr_strain(ctx.n_channels, 0.0);

    for (std::size_t c = 0; c < ctx.n_channels; ++c) {
        if (!ctx.valid_channel[c]) continue;
        std::size_t n_rate = 0;
        std::size_t n_strain = 0;
        double sum_rate = 0.0;
        double sum_strain = 0.0;
        for (std::size_t t = 0; t < ctx.n_times; ++t) {
            const double r = std::abs(ctx.rate[t * ctx.n_channels + c]);
            if (r >= ctx.thr_rate) {
                ++n_rate;
                sum_rate += r;
            }
            const double a = std::abs(ctx.strain_anom[t * ctx.n_channels + c]);
            if (std::isfinite(a) && a >= ctx.thr_strain) {
                ++n_strain;
                sum_strain += a;
            }
        }
        p_rate[c] = static_cast<double>(n_rate) / static_cast<double>(ctx.n_times);
        p_strain[c] = static_cast<double>(n_strain) / static_cast<double>(ctx.n_times);
        if (n_rate > 0) snr_rate[c] = (sum_rate / static_cast<double>(n_rate)) / ctx.noise_rate;
        if (n_strain > 0) snr_strain[c] = (sum_strain / static_cast<double>(n_strain)) / ctx.noise_strain;
    }

    auto scan_runs = [&](const std::vector<bool>& mask,
                         const std::vector<double>& persist,
                         const std::vector<double>& snr_ch,
                         bool is_rate) {
        std::size_t c = 0;
        while (c < ctx.n_channels) {
            if (!mask[c]) {
                ++c;
                continue;
            }
            const std::size_t a = c;
            while (c < ctx.n_channels && mask[c]) ++c;
            const std::size_t b = c - 1;
            const double width_m = static_cast<double>(b - a + 1) * ctx.depth_step_m;
            if (width_m < min_w || width_m > max_w) continue;

            double min_p = 1.0;
            double max_snr = 0.0;
            double snr_acc = 0.0;
            std::size_t t_first = ctx.n_times;
            std::size_t t_last = 0;
            for (std::size_t k = a; k <= b; ++k) {
                min_p = std::min(min_p, persist[k]);
                max_snr = std::max(max_snr, snr_ch[k]);
                snr_acc += snr_ch[k];
                for (std::size_t t = 0; t < ctx.n_times; ++t) {
                    const bool hit = is_rate
                        ? (std::abs(ctx.rate[t * ctx.n_channels + k]) >= ctx.thr_rate)
                        : (std::abs(ctx.strain_anom[t * ctx.n_channels + k]) >= ctx.thr_strain);
                    if (hit) {
                        t_first = std::min(t_first, t);
                        t_last = std::max(t_last, t);
                    }
                }
            }
            const double mean_snr = snr_acc / static_cast<double>(b - a + 1);
            if (mean_snr < cfg.min_snr) continue;

            FracturePatternResult det;
            det.pattern = FracturePattern::ConvergenceBand;
            det.confidence = clamp01(0.35 * clamp01(min_p / 0.8) +
                                     0.65 * clamp01(mean_snr / (4.0 * cfg.min_snr)));
            det.top_md = ctx.depth_of(static_cast<double>(a));
            det.bottom_md = ctx.depth_of(static_cast<double>(b));
            det.depth_md = 0.5 * (det.top_md + det.bottom_md);
            det.width_m = width_m;
            det.height_m = det.bottom_md - det.top_md;
            det.time_s = (t_first <= t_last) ? 0.5 * (ctx.time_of(t_first) + ctx.time_of(t_last)) : 0.0;
            det.snr = max_snr;
            push_if_valid(out, cfg, std::move(det));
        }
    };

    std::vector<bool> mask_rate(ctx.n_channels, false);
    std::vector<bool> mask_strain_only(ctx.n_channels, false);
    for (std::size_t c = 0; c < ctx.n_channels; ++c) {
        if (!ctx.valid_channel[c]) continue;
        mask_rate[c] = (p_rate[c] >= cfg.band_min_persistence);
        mask_strain_only[c] = (!mask_rate[c] && p_strain[c] >= cfg.band_min_persistence);
    }
    scan_runs(mask_rate, p_rate, snr_rate, true);
    scan_runs(mask_strain_only, p_strain, snr_strain, false);
}

/**
 * @brief Detector 2: heart shape — par de lóbulos convergindo para um vértice.
 */
inline void detect_heart_shape(MorphologyContext& ctx,
                               std::vector<FracturePatternResult>& out) {
    ctx.ensure_tracks();
    const auto& cfg = ctx.cfg;
    const double tol_s = std::max(cfg.heart_vertex_tol_s, 3.0 * ctx.dt_s);
    const double z_min = -2.0 * ctx.depth_step_m;
    const double z_max = ctx.depth_of(static_cast<double>(ctx.n_channels - 1)) + 2.0 * ctx.depth_step_m;

    double best_score = -1.0;
    FracturePatternResult best_det;
    std::size_t best_i = 0;
    std::size_t best_j = 0;

    for (std::size_t i = 0; i < ctx.tracks.size(); ++i) {
        const auto& a = ctx.tracks[i];
        if (std::abs(a.corr) < cfg.heart_min_corr) continue;
        if (std::abs(a.slope) < cfg.heart_min_slope_ms || std::abs(a.slope) > cfg.heart_max_slope_ms) continue;
        for (std::size_t j = i + 1; j < ctx.tracks.size(); ++j) {
            const auto& b = ctx.tracks[j];
            if (std::abs(b.corr) < cfg.heart_min_corr) continue;
            if (std::abs(b.slope) < cfg.heart_min_slope_ms || std::abs(b.slope) > cfg.heart_max_slope_ms) continue;
            if (a.slope * b.slope >= 0.0) continue;

            const auto& down = (a.slope > 0.0) ? a : b; // z cresce com t (vem de cima)
            const auto& up = (a.slope > 0.0) ? b : a;   // z decresce com t (vem de baixo)
            const double denom = down.slope - up.slope;
            if (std::abs(denom) < 1e-9) continue;
            const double t_hit = (up.intercept - down.intercept) / denom;
            const double z_hit = down.intercept + down.slope * t_hit;
            if (z_hit < z_min || z_hit > z_max) continue;

            const double overlap_start = std::max(down.t_start, up.t_start);
            const double overlap_end = std::min(down.t_end, up.t_end);
            if (overlap_end - overlap_start < ctx.dt_s * 2.0) continue;

            const double z_down_start = down.intercept + down.slope * overlap_start;
            const double z_up_start = up.intercept + up.slope * overlap_start;
            const double sep_start = z_up_start - z_down_start;
            if (sep_start < std::max(cfg.heart_min_initial_sep_m, 2.0 * ctx.depth_step_m) ||
                sep_start > cfg.heart_max_initial_sep_m) {
                continue;
            }
            // Ambos os lóbulos devem persistir até a vizinhança do vértice e
            // o encontro não pode ocorrer muito antes do fim do par (ex.: X).
            if (t_hit < overlap_end - tol_s || t_hit > overlap_end + 2.0 * tol_s) continue;
            if (down.t_end < t_hit - tol_s || up.t_end < t_hit - tol_s) continue;

            const double z_down_end = down.intercept + down.slope * down.t_end;
            const double z_up_end = up.intercept + up.slope * up.t_end;
            const double sep_end = std::abs(z_up_end - z_down_end);
            if (sep_end > 0.35 * sep_start) continue;

            const double rmse_lim = std::max(2.0 * ctx.depth_step_m, 1.0);
            if (down.rmse_m > rmse_lim || up.rmse_m > rmse_lim) continue;

            const double snr = 0.5 * (down.mean_abs_amp + up.mean_abs_amp) / ctx.noise_rate;
            const double closure = clamp01(1.0 - sep_end / sep_start);
            const double corr_mean = 0.5 * (std::abs(down.corr) + std::abs(up.corr));
            const double score = closure * corr_mean;
            if (score <= best_score) continue;

            best_score = score;
            best_i = (a.slope > 0.0) ? i : j;
            best_j = (a.slope > 0.0) ? j : i;
            best_det.pattern = FracturePattern::HeartShape;
            best_det.confidence = clamp01(0.45 * corr_mean + 0.35 * closure + 0.20 * clamp01(snr / (4.0 * cfg.min_snr)));
            best_det.depth_md = std::clamp(z_hit, z_min, z_max);
            best_det.time_s = std::clamp(t_hit, 0.0, ctx.t_max_s + tol_s);
            best_det.width_m = sep_start;
            best_det.top_md = std::min({z_down_start, z_up_start, z_down_end, z_up_end, z_hit});
            best_det.bottom_md = std::max({z_down_start, z_up_start, z_down_end, z_up_end, z_hit});
            best_det.height_m = best_det.bottom_md - best_det.top_md;
            best_det.snr = snr;
        }
    }

    if (best_score > 0.0) {
        ctx.track_used[best_i] = true;
        ctx.track_used[best_j] = true;
        ctx.has_heart = true;
        ctx.hit_time_s = best_det.time_s;
        ctx.hit_depth_m = best_det.depth_md;
        push_if_valid(out, cfg, std::move(best_det));
    }
}

/**
 * @brief Detector 3: blue wings — flancos compressivos simétricos pós-hit.
 */
inline void detect_blue_wings(MorphologyContext& ctx,
                              std::vector<FracturePatternResult>& out) {
    ctx.ensure_tracks();
    const auto& cfg = ctx.cfg;
    const double tol_s = std::max(cfg.heart_vertex_tol_s, 3.0 * ctx.dt_s);

    double best_score = -1.0;
    FracturePatternResult best_det;
    std::size_t best_i = 0;
    std::size_t best_j = 0;

    for (std::size_t i = 0; i < ctx.tracks.size(); ++i) {
        if (ctx.track_used[i]) continue;
        const auto& a = ctx.tracks[i];
        if (std::abs(a.corr) < cfg.wings_min_corr) continue;
        for (std::size_t j = i + 1; j < ctx.tracks.size(); ++j) {
            if (ctx.track_used[j]) continue;
            const auto& b = ctx.tracks[j];
            if (std::abs(b.corr) < cfg.wings_min_corr) continue;
            if (a.slope * b.slope >= 0.0) continue;

            // Independe da ordem de criação das trilhas: left diverge para z
            // menor (slope < 0) e right para z maior (slope > 0).
            const auto& left = (a.slope < 0.0) ? a : b;
            const auto& right = (a.slope < 0.0) ? b : a;
            if (left.slope >= -cfg.wings_min_slope_ms || right.slope <= cfg.wings_min_slope_ms) continue;
            if (std::abs(left.slope) > cfg.heart_max_slope_ms ||
                std::abs(right.slope) > cfg.heart_max_slope_ms) continue;

            const double denom = left.slope - right.slope;
            if (std::abs(denom) < 1e-9) continue;
            const double t_div = (right.intercept - left.intercept) / denom;
            const double z_div = left.intercept + left.slope * t_div;
            if (t_div > left.t_start + tol_s || t_div > right.t_start + tol_s) continue;
            if (t_div < -tol_s || t_div > ctx.t_max_s) continue;
            if (z_div < -2.0 * ctx.depth_step_m ||
                z_div > ctx.depth_of(static_cast<double>(ctx.n_channels - 1)) + 2.0 * ctx.depth_step_m) {
                continue;
            }

            if (ctx.has_heart) {
                if (std::abs(t_div - ctx.hit_time_s) > 2.0 * tol_s ||
                    std::abs(z_div - ctx.hit_depth_m) > std::max(4.0 * ctx.depth_step_m, 0.35 * cfg.wings_min_sep_m)) {
                    continue;
                }
            }

            const double z_left_end = left.intercept + left.slope * left.t_end;
            const double z_right_end = right.intercept + right.slope * right.t_end;
            const double sep_end = z_right_end - z_left_end;
            if (sep_end < cfg.wings_min_sep_m) continue;
            if (left.mean_abs_amp <= 0.0 || right.mean_abs_amp <= 0.0) continue;

            const double amp_ratio = left.mean_abs_amp / right.mean_abs_amp;
            if (amp_ratio < 0.25 || amp_ratio > 4.0) continue;
            const double slope_ratio = std::abs(left.slope / right.slope);
            if (slope_ratio < 0.25 || slope_ratio > 4.0) continue;

            // Verifica o sinal compressivo em relação ao strain acumulado no hit.
            const auto c_hit = static_cast<std::size_t>(std::clamp(
                std::llround(z_div / ctx.depth_step_m), 0LL,
                static_cast<long long>(ctx.n_channels - 1)));
            const auto t_hit_idx = static_cast<std::size_t>(std::clamp(
                std::llround(t_div / ctx.dt_s), 0LL,
                static_cast<long long>(ctx.n_times - 1)));
            double center_strain = 0.0;
            for (std::size_t dt_off = 0; dt_off < 4 && t_hit_idx + dt_off < ctx.n_times; ++dt_off) {
                const double v = ctx.strain_anom[(t_hit_idx + dt_off) * ctx.n_channels + c_hit];
                if (std::isfinite(v)) center_strain += v;
            }
            center_strain *= 0.25;
            if (cfg.wings_require_compressive && std::abs(center_strain) >= ctx.thr_strain) {
                if (left.mean_amp * right.mean_amp <= 0.0 || left.mean_amp * center_strain >= 0.0) continue;
            } else if (left.mean_amp * right.mean_amp < 0.0) {
                continue;
            }

            const double snr = 0.5 * (left.mean_abs_amp + right.mean_abs_amp) / ctx.noise_rate;
            const double corr_mean = 0.5 * (std::abs(left.corr) + std::abs(right.corr));
            const double sym = clamp01(std::min(amp_ratio, 1.0 / amp_ratio));
            const double score = corr_mean * sym;
            if (score <= best_score) continue;

            best_score = score;
            best_i = i;
            best_j = j;
            best_det.pattern = FracturePattern::BlueWings;
            best_det.confidence = clamp01(0.50 * corr_mean + 0.25 * sym + 0.25 * clamp01(snr / (4.0 * cfg.min_snr)));
            best_det.depth_md = z_div;
            best_det.time_s = std::clamp(t_div, 0.0, ctx.t_max_s);
            best_det.width_m = sep_end;
            best_det.top_md = std::min(z_left_end, z_div);
            best_det.bottom_md = std::max(z_right_end, z_div);
            best_det.height_m = best_det.bottom_md - best_det.top_md;
            best_det.snr = snr;
        }
    }

    if (best_score > 0.0) {
        ctx.track_used[best_i] = true;
        ctx.track_used[best_j] = true;
        if (!ctx.has_heart) {
            ctx.hit_time_s = best_det.time_s;
            ctx.hit_depth_m = best_det.depth_md;
        }
        push_if_valid(out, cfg, std::move(best_det));
    }
}

/**
 * @brief Estima o instante do hit principal a partir da energia de strain rate.
 */
inline double estimate_main_hit_time(const MorphologyContext& ctx) {
    if (ctx.has_heart) return ctx.hit_time_s;
    double best_e = 0.0;
    std::size_t best_t = ctx.n_times / 2;
    for (std::size_t t = 0; t < ctx.n_times; ++t) {
        double e = 0.0;
        for (std::size_t c = 0; c < ctx.n_channels; ++c) {
            if (ctx.valid_channel[c]) e += std::abs(ctx.rate[t * ctx.n_channels + c]);
        }
        if (e > best_e) {
            best_e = e;
            best_t = t;
        }
    }
    return ctx.time_of(best_t);
}

/**
 * @brief Detector 4: antena — ridge oblíquo significativo antes do hit, sem heart prévio.
 */
inline void detect_antenna(MorphologyContext& ctx,
                           std::vector<FracturePatternResult>& out) {
    ctx.ensure_tracks();
    const auto& cfg = ctx.cfg;
    const double tol_s = std::max(cfg.heart_vertex_tol_s, 3.0 * ctx.dt_s);
    const double t_hit = estimate_main_hit_time(ctx);
    const double rmse_lim = std::max(cfg.antenna_max_rmse_m, 2.0 * ctx.depth_step_m);

    double best_score = -1.0;
    FracturePatternResult best_det;
    for (std::size_t i = 0; i < ctx.tracks.size(); ++i) {
        if (ctx.track_used[i]) continue;
        const auto& tr = ctx.tracks[i];
        const double abs_slope = std::abs(tr.slope);
        if (abs_slope < cfg.antenna_min_slope_ms || abs_slope > cfg.heart_max_slope_ms) continue;
        if (std::abs(tr.corr) < cfg.antenna_min_corr || tr.rmse_m > rmse_lim) continue;

        // Rejeita se já houve um heart antes deste ridge.
        if (ctx.has_heart && ctx.hit_time_s < tr.t_end - tol_s) continue;
        // Deve preceder o hit principal (ou terminar nele, sem par convergente).
        if (tr.t_mean > t_hit + tol_s) continue;

        const double z_first = tr.pts.front().z_m;
        const double z_last = tr.pts.back().z_m;
        const double span_m = std::abs(z_last - z_first);
        if (span_m < 2.0 * ctx.depth_step_m) continue;

        const double snr = tr.mean_abs_amp / ctx.noise_rate;
        const double score = std::abs(tr.corr) * clamp01(span_m / (10.0 * ctx.depth_step_m));
        if (score <= best_score) continue;

        best_score = score;
        best_det.pattern = FracturePattern::Antenna;
        best_det.confidence = clamp01(0.55 * std::abs(tr.corr) +
                                      0.25 * clamp01(1.0 - tr.rmse_m / (rmse_lim + 1e-9)) +
                                      0.20 * clamp01(snr / (4.0 * cfg.min_snr)));
        best_det.depth_md = tr.z_mean;
        best_det.time_s = tr.t_mean;
        best_det.width_m = std::max(ctx.depth_step_m, 2.0 * tr.rmse_m);
        best_det.top_md = std::min(z_first, z_last);
        best_det.bottom_md = std::max(z_first, z_last);
        best_det.height_m = best_det.bottom_md - best_det.top_md;
        best_det.snr = snr;
    }

    if (best_score > 0.0) {
        push_if_valid(out, cfg, std::move(best_det));
    }
}

/**
 * @brief Localiza a janela ativa de injeção [t_on, t_off] pelo envelope espacial.
 */
inline std::pair<std::size_t, std::size_t> find_active_window(const MorphologyContext& ctx,
                                                              std::size_t t_begin,
                                                              std::size_t t_end) {
    if (t_begin >= t_end || t_end > ctx.n_times) return {0, 0};
    std::vector<double> energy(t_end - t_begin, 0.0);
    double max_e = 0.0;
    for (std::size_t t = t_begin; t < t_end; ++t) {
        double e = 0.0;
        for (std::size_t c = 0; c < ctx.n_channels; ++c) {
            if (ctx.valid_channel[c]) e += std::abs(ctx.rate[t * ctx.n_channels + c]);
        }
        energy[t - t_begin] = e;
        max_e = std::max(max_e, e);
    }
    if (max_e <= 0.0) return {0, 0};
    const double lim = 0.20 * max_e;
    std::size_t first = t_begin;
    while (first < t_end && energy[first - t_begin] < lim) ++first;
    std::size_t last = t_end;
    while (last > first && energy[last - 1 - t_begin] < lim) --last;
    if (last - first < 2) return {0, 0};
    return {first, last};
}

/**
 * @brief Detector 5: break line — inversão local de sinal dentro de banda ativa.
 */
inline void detect_break_line(const MorphologyContext& ctx,
                              std::vector<FracturePatternResult>& out) {
    const auto& cfg = ctx.cfg;
    std::size_t t_end = ctx.n_times;
    if (std::isfinite(cfg.shutin_time_s)) {
        const auto t_shut = static_cast<std::size_t>(std::llround(cfg.shutin_time_s / ctx.dt_s));
        t_end = std::min(t_end, t_shut);
    }
    if (t_end < 4) return;
    const auto [t_on, t_off] = find_active_window(ctx, 0, t_end);
    if (t_off - t_on < 3) return;

    std::vector<double> mean_rate(ctx.n_channels, 0.0);
    std::vector<double> mean_strain(ctx.n_channels, 0.0);
    const double inv_n = 1.0 / static_cast<double>(t_off - t_on);
    for (std::size_t c = 0; c < ctx.n_channels; ++c) {
        if (!ctx.valid_channel[c]) continue;
        double acc_r = 0.0;
        double acc_s = 0.0;
        std::size_t n_s = 0;
        for (std::size_t t = t_on; t < t_off; ++t) {
            acc_r += ctx.rate[t * ctx.n_channels + c];
            const double a = ctx.strain_anom[t * ctx.n_channels + c];
            if (std::isfinite(a)) {
                acc_s += a;
                ++n_s;
            }
        }
        mean_rate[c] = acc_r * inv_n;
        mean_strain[c] = (n_s > 0) ? acc_s / static_cast<double>(n_s) : 0.0;
    }

    struct SignRun {
        std::size_t first = 0;
        std::size_t last = 0;
        double sign = 0.0;
    };

    // Procura uma faixa interna de sinal oposto ladeada por dois trechos ativos
    // do sinal dominante (estrutura +...+ / -...- / +...+ ou o inverso).
    auto scan_inversions = [&](const std::vector<double>& profile,
                               double thr,
                               double noise,
                               bool is_rate) -> bool {
        std::vector<SignRun> runs;
        std::size_t c = 0;
        while (c < ctx.n_channels) {
            if (!ctx.valid_channel[c] || std::abs(profile[c]) < thr) {
                ++c;
                continue;
            }
            const std::size_t a = c;
            const double s = (profile[c] > 0.0) ? 1.0 : -1.0;
            while (c < ctx.n_channels && ctx.valid_channel[c] &&
                   std::abs(profile[c]) >= thr && ((profile[c] > 0.0) == (s > 0.0))) {
                ++c;
            }
            runs.push_back(SignRun{a, c - 1, s});
        }
        if (runs.size() < 3) return false;

        const double max_break_w = cfg.break_max_width_gauge_ratio * cfg.gauge_length_m;
        const double min_band_w = cfg.band_min_gauge_ratio * cfg.gauge_length_m;
        const double snr_lim = is_rate ? cfg.break_min_snr : cfg.min_snr;

        for (std::size_t k = 1; k + 1 < runs.size(); ++k) {
            const auto& mid = runs[k];
            if (runs[k - 1].sign == mid.sign || runs[k + 1].sign == mid.sign) continue;

            const double w_left = static_cast<double>(runs[k - 1].last - runs[k - 1].first + 1) * ctx.depth_step_m;
            const double w_mid = static_cast<double>(mid.last - mid.first + 1) * ctx.depth_step_m;
            const double w_right = static_cast<double>(runs[k + 1].last - runs[k + 1].first + 1) * ctx.depth_step_m;
            if (w_mid > max_break_w || w_mid >= w_left + w_right) continue;
            if (w_left + w_mid + w_right < min_band_w) continue;

            double min_snr = std::numeric_limits<double>::infinity();
            double frac_same = 0.0;
            for (std::size_t j = mid.first; j <= mid.last; ++j) {
                min_snr = std::min(min_snr, std::abs(profile[j]) / noise);
                if (is_rate) {
                    std::size_t n_same = 0;
                    for (std::size_t t = t_on; t < t_off; ++t) {
                        if (ctx.rate[t * ctx.n_channels + j] * mid.sign > 0.0) ++n_same;
                    }
                    frac_same += static_cast<double>(n_same) * inv_n;
                } else {
                    frac_same += 1.0;
                }
            }
            frac_same /= static_cast<double>(mid.last - mid.first + 1);
            if (min_snr < snr_lim || frac_same < 0.6) continue;

            FracturePatternResult det;
            det.pattern = FracturePattern::BreakLine;
            det.confidence = clamp01(0.50 * clamp01(frac_same) +
                                     0.50 * clamp01(min_snr / (4.0 * snr_lim)));
            det.top_md = ctx.depth_of(static_cast<double>(mid.first));
            det.bottom_md = ctx.depth_of(static_cast<double>(mid.last));
            det.depth_md = 0.5 * (det.top_md + det.bottom_md);
            det.width_m = w_mid;
            det.height_m = det.bottom_md - det.top_md;
            det.time_s = 0.5 * (ctx.time_of(t_on) + ctx.time_of(t_off - 1));
            det.snr = min_snr;
            return push_if_valid(out, cfg, std::move(det));
        }
        return false;
    };

    // Evita detecção duplicada da mesma descontinuidade nos dois domínios.
    if (!scan_inversions(mean_rate, ctx.thr_rate, ctx.noise_rate, true)) {
        scan_inversions(mean_strain, ctx.thr_strain, ctx.noise_strain, false);
    }
}

/**
 * @brief Detector 6: reversão global do strain rate após shut-in.
 *
 * Compara a taxa média pré-shut-in (durante a injeção ativa) com a taxa média
 * pós-shut-in: ambas devem ter SNR significativo e sinais opostos, enquanto o
 * strain acumulado no shut-in preserva o sinal da deformação injetada.
 */
inline void detect_post_shutin_reversal(const MorphologyContext& ctx,
                                        std::vector<FracturePatternResult>& out) {
    const auto& cfg = ctx.cfg;
    if (!std::isfinite(cfg.shutin_time_s) || cfg.shutin_time_s < 0.0) return;
    const auto t_shut = static_cast<std::size_t>(std::llround(cfg.shutin_time_s / ctx.dt_s));
    if (t_shut < 3 || t_shut >= ctx.n_times) return;

    const auto [t_on, t_off] = find_active_window(ctx, 0, t_shut);
    if (t_off - t_on < 2 || t_off < t_shut / 2) return;
    const std::size_t pre_begin = (t_off > t_on) ? t_on : 0;
    const std::size_t pre_len = t_shut - pre_begin;
    if (pre_len < 2) return;
    const std::size_t post_len = std::max<std::size_t>(2, std::min(t_shut, ctx.n_times - t_shut));
    const std::size_t post_end = std::min(ctx.n_times, t_shut + post_len);
    if (post_end - t_shut < 2) return;

    const double inv_pre = 1.0 / static_cast<double>(pre_len);
    const double inv_post = 1.0 / static_cast<double>(post_end - t_shut);
    const double thr = cfg.reversal_min_snr * ctx.noise_rate;

    std::vector<double> r_pre(ctx.n_channels, 0.0);
    std::vector<double> r_post(ctx.n_channels, 0.0);
    std::vector<bool> active(ctx.n_channels, false);
    std::size_t n_active = 0;
    std::size_t n_rev = 0;
    double sum_snr = 0.0;
    double z_acc = 0.0;
    std::size_t c_top = ctx.n_channels;
    std::size_t c_bot = 0;

    for (std::size_t c = 0; c < ctx.n_channels; ++c) {
        if (!ctx.valid_channel[c]) continue;
        double pre = 0.0, post = 0.0;
        for (std::size_t t = pre_begin; t < t_shut; ++t) pre += ctx.rate[t * ctx.n_channels + c];
        for (std::size_t t = t_shut; t < post_end; ++t) post += ctx.rate[t * ctx.n_channels + c];
        r_pre[c] = pre * inv_pre;
        r_post[c] = post * inv_post;
        if (std::abs(r_pre[c]) < thr) continue;
        active[c] = true;
        ++n_active;

        if (std::abs(r_post[c]) < thr || r_pre[c] * r_post[c] >= 0.0) continue;

        // Strain acumulado no shut-in deve preservar o sinal da injeção.
        double eps_shut = 0.0;
        std::size_t n_eps = 0;
        const std::size_t w0 = (t_shut >= 2) ? t_shut - 2 : 0;
        for (std::size_t t = w0; t < t_shut; ++t) {
            const double v = ctx.strain_anom[t * ctx.n_channels + c];
            if (std::isfinite(v)) {
                eps_shut += v;
                ++n_eps;
            }
        }
        if (n_eps == 0) continue;
        eps_shut /= static_cast<double>(n_eps);
        if (std::abs(eps_shut) < ctx.thr_strain || eps_shut * r_pre[c] <= 0.0) continue;

        ++n_rev;
        sum_snr += std::min(std::abs(r_pre[c]), std::abs(r_post[c])) / ctx.noise_rate;
        z_acc += ctx.depth_of(static_cast<double>(c));
        c_top = std::min(c_top, c);
        c_bot = std::max(c_bot, c);
    }

    if (n_active < 2 || n_rev < 2) return;
    const double frac = static_cast<double>(n_rev) / static_cast<double>(n_active);
    if (frac < cfg.reversal_min_channel_fraction) return;

    const double mean_snr = sum_snr / static_cast<double>(n_rev);
    FracturePatternResult det;
    det.pattern = FracturePattern::PostShutinReversal;
    det.confidence = clamp01(0.55 * clamp01(frac) + 0.45 * clamp01(mean_snr / (4.0 * cfg.reversal_min_snr)));
    det.top_md = ctx.depth_of(static_cast<double>(c_top));
    det.bottom_md = ctx.depth_of(static_cast<double>(c_bot));
    det.depth_md = z_acc / static_cast<double>(n_rev);
    det.width_m = static_cast<double>(n_rev) * ctx.depth_step_m;
    det.height_m = det.bottom_md - det.top_md;
    det.time_s = cfg.shutin_time_s;
    det.snr = mean_snr;
    push_if_valid(out, cfg, std::move(det));
}

/**
 * @brief Dispatch em tempo de compilação de cada detector via `if constexpr`.
 */
template <FracturePattern P>
void run_detector(MorphologyContext& ctx, std::vector<FracturePatternResult>& out) {
    if constexpr (FracturePatternTraits<P>::requires_shutin) {
        if (!std::isfinite(ctx.cfg.shutin_time_s)) return;
        detect_post_shutin_reversal(ctx, out);
    } else if constexpr (P == FracturePattern::ConvergenceBand) {
        detect_convergence_band(ctx, out);
    } else if constexpr (P == FracturePattern::HeartShape) {
        detect_heart_shape(ctx, out);
    } else if constexpr (P == FracturePattern::BlueWings) {
        detect_blue_wings(ctx, out);
    } else if constexpr (P == FracturePattern::Antenna) {
        detect_antenna(ctx, out);
    } else if constexpr (P == FracturePattern::BreakLine) {
        detect_break_line(ctx, out);
    }
}

inline void validate_detection_inputs(std::size_t data_size,
                                      std::size_t n_times,
                                      std::size_t n_channels,
                                      double dt_s,
                                      double depth_step_m,
                                      const FractureMorphologyConfig& cfg) {
    if (!(dt_s > 0.0) || !std::isfinite(dt_s)) {
        throw std::invalid_argument("detect_fracture_patterns: dt_s deve ser finito e > 0");
    }
    if (!(depth_step_m > 0.0) || !std::isfinite(depth_step_m)) {
        throw std::invalid_argument("detect_fracture_patterns: depth_step_m deve ser finito e > 0");
    }
    if (!(cfg.gauge_length_m > 0.0) || !std::isfinite(cfg.gauge_length_m)) {
        throw std::invalid_argument("detect_fracture_patterns: gauge_length_m deve ser finito e > 0");
    }
    if (std::isinf(cfg.shutin_time_s) || cfg.shutin_time_s < 0.0) {
        throw std::invalid_argument("detect_fracture_patterns: shutin_time_s deve ser >= 0 ou NaN");
    }
    if (n_channels != 0 && n_times > std::numeric_limits<std::size_t>::max() / n_channels) {
        throw std::invalid_argument("detect_fracture_patterns: shape excessivamente grande");
    }
    if (data_size != n_times * n_channels) {
        throw std::invalid_argument("detect_fracture_patterns: tamanho de strain incompatível com o shape");
    }
}

template <FloatingPoint T, FracturePattern... Patterns>
FractureMorphologyResult detect_impl(std::span<const T> strain,
                                     std::size_t n_times,
                                     std::size_t n_channels,
                                     double dt_s,
                                     double depth_step_m,
                                     const FractureMorphologyConfig& cfg) {
    validate_detection_inputs(strain.size(), n_times, n_channels, dt_s, depth_step_m, cfg);

    FractureMorphologyResult result;
    result.n_times = n_times;
    result.n_channels = n_channels;

    auto rate = compute_strain_rate<T>(strain, n_times, n_channels, dt_s, cfg.smoothing);
    if (n_times < 4 || n_channels < 2 || strain.empty()) {
        result.strain_rate = std::move(rate);
        result.baseline.assign(n_channels, 0.0);
        return result;
    }

    MorphologyContext ctx(strain, n_times, n_channels, dt_s, depth_step_m, cfg, std::move(rate));
    if (!ctx.has_signal) {
        result.strain_rate = std::move(ctx.rate);
        result.baseline = std::move(ctx.baseline);
        return result;
    }

    auto& detections = result.detections;
    detections.reserve(sizeof...(Patterns));
    // Fold expression: executa em sequência os detectores registrados em compilação.
    (run_detector<Patterns>(ctx, detections), ...);

    // Ordem determinística: tempo, depois profundidade, depois código do padrão.
    std::sort(detections.begin(), detections.end(),
              [](const FracturePatternResult& a, const FracturePatternResult& b) {
                  if (a.time_s != b.time_s) return a.time_s < b.time_s;
                  if (a.depth_md != b.depth_md) return a.depth_md < b.depth_md;
                  return static_cast<std::uint8_t>(a.pattern) < static_cast<std::uint8_t>(b.pattern);
              });

    result.strain_rate = std::move(ctx.rate);
    result.baseline = std::move(ctx.baseline);
    return result;
}

} // namespace detail

/**
 * @brief Detecta os seis padrões morfológicos de fraturamento em um campo de strain.
 *
 * @tparam T Tipo de ponto flutuante da entrada (`float` ou `double`)
 * @tparam Patterns Lista opcional de padrões a executar (padrão: todos os seis)
 * @param strain Campo 2D row-major (tempo × canal) de strain geomecânico arbitrário
 * @param n_times Número de amostras temporais
 * @param n_channels Número de canais/profundidades
 * @param dt_s Intervalo real entre traces (s), finito e > 0
 * @param depth_step_m Espaçamento entre canais (m), finito e > 0
 * @param cfg Limiares e parâmetros morfológicos (gauge_length_m > 0)
 * @return Agregado move-only com detecções, strain rate e baseline por canal
 */
template <FloatingPoint T,
          FracturePattern... Patterns>
FractureMorphologyResult detect_fracture_patterns(
    std::span<const T> strain,
    std::size_t n_times,
    std::size_t n_channels,
    double dt_s,
    double depth_step_m,
    const FractureMorphologyConfig& cfg = {}) {
    if constexpr (sizeof...(Patterns) == 0) {
        return detail::detect_impl<T,
                                   FracturePattern::ConvergenceBand,
                                   FracturePattern::HeartShape,
                                   FracturePattern::BlueWings,
                                   FracturePattern::Antenna,
                                   FracturePattern::BreakLine,
                                   FracturePattern::PostShutinReversal>(
            strain, n_times, n_channels, dt_s, depth_step_m, cfg);
    } else {
        return detail::detect_impl<T, Patterns...>(
            strain, n_times, n_channels, dt_s, depth_step_m, cfg);
    }
}

} // namespace alakoro::fracture
