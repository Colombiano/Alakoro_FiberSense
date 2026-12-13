/**
 * @file heritage_survey.hpp
 * @brief Núcleo C++20 de planejamento de instalação de fibra óptica em
 * patrimônio (SHM/DSS/DAS) a partir de ortofotos processadas.
 *
 * Roteamento ótimo em grafo de grade com 8-conectividade e estado expandido
 * (célula × setor de rumo de chegada × contador de passos retos, 8 setores).
 * O RAIO MÍNIMO DE CURVATURA da fibra é imposto por um MODELO DE ORÇAMENTO
 * DE CURVATURA: uma curva de θ radianos exige um trecho reto de arco ≥ R·θ
 * (comprimento de arco = raio × ângulo), i.e. pelo menos
 * n_min(θ) = ceil(R·θ / passo_m) passos retos desde a última curva, onde t
 * é o contador de passos retos (limitado a T = n_min(π/4) — acima disso o
 * estado é equivalente). A saída da origem é livre em qualquer rumo, com
 * t = 1 após o primeiro passo. Curvas abaixo do raio mínimo causam perda
 * óptica macrobending/microbending (atenuação crescente em curvaturas com
 * raio da ordem de centímetros).
 *
 * Por que o orçamento (e não "dθ ≤ dx/R por passo"): com rumos quantizados
 * em 45°, a menor curva disponível é π/4; quando passo_m/R < π/4 a restrição
 * por passo proibiria QUALQUER curva — só as 8 semirretas exatas da origem
 * seriam alcançáveis (destinos "inalcançáveis" por linha reta ± dobras
 * suaves). O orçamento aproxima a restrição física contínua
 * ∫dθ ≤ ∫ds / R com resolução angular efetiva ≈ passo_m/R rad por passo.
 * Recomenda-se passo_m ≥ R·π/32 (T ≤ 8 passos retos por curva de 45°,
 * ≈ 5,6°/passo); o teto de segurança T ≤ 64 (passo_m ≥ R·π/256, resolução
 * ≈ 0,7°) rejeita grades finas demais para o raio dado (CL-01).
 *
 * O custo de cada aresta combina:
 *   1. Criticidade SHM normalizada para [0,1] (fissuras, deformações,
 *      vulnerabilidade por elemento) — o caminho é atraído para zonas
 *      críticas com peso `peso_criticidade`;
 *   2. Bônus de PERPENDICULARIDADE às fissuras: o DAS/DSS integra a
 *      deformação axial ao longo do gauge length L_G (Dean, Cuny & Hartog,
 *      2017; Shragge et al., 2022 — S19), de modo que uma fibra que CRUZA a
 *      fissura na perpendicular maximiza a sensibilidade à abertura da
 *      fissura, enquanto um trecho paralelo à fissura a enxerga como
 *      deformação uniforme e quase não gera sinal. O mapa
 *      `orientacao_fissuras` armazena o ângulo da TANGENTE da fissura [rad]
 *      (ex.: da esqueletização) e o bônus usa |sin(rumo − orientacao)|,
 *      máximo quando rumo ⊥ tangente.
 *
 * Dois modos de operação:
 *   - Com destino: Dijkstra clássico (Hart, Nilsson & Raphael, 1968, A*
 *     com heurística nula) até assentar o destino, respeitando o teto de
 *     comprimento `comprimento_max_m` (carretel/atenuação);
 *   - Sem destino ("máxima cobertura"): expande a árvore de caminhos mínimos
 *     até o teto de comprimento e retorna o melhor prefixo por criticidade
 *     acumulada por metro (Σ criticidade / comprimento).
 *
 * Recursos C++20:
 *   - concepts (FloatingPoint, FuncaoCustoAresta) para o roteador genérico
 *   - std::span views zero-copy na entrada (criticidade/orientação/densidade)
 *   - dispatch em tempo de compilação da função de custo (com/sem fissuras)
 *   - tabela estado→valor híbrida (vector denso / unordered_map esparso)
 *   - resultado agregado move-only `noexcept` (ResultadoPlanejamentoHeranca)
 *   - guards std::isfinite (CL-01) e proteção contra divisão por zero
 *     (normalização min-max degenerada, comprimento nulo)
 */

#pragma once

#include "alakoro/concepts.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace alakoro::heritage {

/**
 * @brief Parâmetros físicos e de ponderação do planejamento de instalação.
 *
 * Todos os comprimentos em metros [m], ângulos em radianos [rad].
 * Validação em `valida_parametros()`.
 */
struct ParametrosPlanejamentoHeranca {
    double passo_m = 1.0;                     ///< Distância real por célula da grade [m] (> 0)
    double comprimento_max_m = 1000.0;        ///< Comprimento máximo da fibra (carretel/atenuação) [m] (> 0)
    double raio_minimo_curvatura_m = 0.35;    ///< Raio mínimo de curvatura da fibra [m] (> 0)
    double peso_criticidade = 0.8;            ///< 0..1 — atração do caminho por criticidade alta
    double peso_perpendicularidade = 0.5;     ///< >= 0 — bônus por cruzar fissuras na perpendicular
    std::size_t max_iteracoes = 2000000;      ///< Teto de segurança de expansões do Dijkstra (> 0)
};

/**
 * @brief Resultado agregado do roteamento (move-only).
 *
 * `caminho` é a sequência de células (linha, coluna) da grade, da origem ao
 * destino (modo destino) ou ao melhor ponto de cobertura quando
 * `destino_alcancado` é falso (modo máxima cobertura). Destinos inalcançáveis
 * sob o orçamento de curvatura lançam exceção em vez de gerar caminho
 * degenerado (ver `planeja_heranca`).
 */
struct ResultadoPlanejamentoHeranca {
    std::vector<std::pair<std::size_t, std::size_t>> caminho;  ///< Células (linha, coluna), origem → fim
    double comprimento_m = 0.0;                                ///< Comprimento real do caminho [m]
    double criticidade_media = 0.0;                            ///< Média da criticidade normalizada [0,1] ao longo do caminho
    double custo_total = 0.0;                                  ///< Custo acumulado da função objetivo (adimensional)
    std::size_t iteracoes = 0;                                 ///< Expansões realizadas pelo Dijkstra
    bool destino_alcancado = false;                            ///< true se o destino foi assentado

    ResultadoPlanejamentoHeranca() = default;
    ResultadoPlanejamentoHeranca(ResultadoPlanejamentoHeranca&&) noexcept = default;
    ResultadoPlanejamentoHeranca& operator=(ResultadoPlanejamentoHeranca&&) noexcept = default;
    ResultadoPlanejamentoHeranca(const ResultadoPlanejamentoHeranca&) = delete;
    ResultadoPlanejamentoHeranca& operator=(const ResultadoPlanejamentoHeranca&) = delete;
};

namespace detail {

/// @brief Número de setores de rumo (8-conectividade).
inline constexpr std::size_t kSetores = 8;
/// @brief Setor virtual da origem (sem rumo de chegada): transições livres.
inline constexpr std::size_t kSetorOrigem = kSetores;
/// @brief Fatores (setor, t) por célula: 8 setores + estado de origem.
inline constexpr std::size_t kFatoresPorCelula = kSetores + 1;
/// @brief Teto de segurança do contador de passos retos (estados com t > T são equivalentes).
inline constexpr std::size_t kTetoContador = 64;
/**
 * @brief Teto de estados para tabela densa (vector); acima, esparso
 * (unordered_map), com memória proporcional aos estados assentados.
 * 4·10⁶ estados × 4 tabelas × 8 B ≈ 128 MB no pior caso denso.
 */
inline constexpr std::size_t kLimiteEstadosDenso = 4'000'000;

/// @brief Deslocamentos (dlin, dcol) dos 8 vizinhos, sentido horário a partir de E.
inline constexpr std::pair<int, int> kVizinhos8[kSetores] = {
    {0, 1},   // 0: E
    {-1, 1},  // 1: NE
    {-1, 0},  // 2: N
    {-1, -1}, // 3: NW
    {0, -1},  // 4: W
    {1, -1},  // 5: SW
    {1, 0},   // 6: S
    {1, 1},   // 7: SE
};

/**
 * @brief Rumo do setor d [rad], convenção de imagem (linha cresce para baixo):
 * atan2(−dlin, dcol) — E = 0, N = +π/2.
 */
[[nodiscard]] inline double rumo_setor(std::size_t d) noexcept {
    return std::atan2(-static_cast<double>(kVizinhos8[d].first),
                      static_cast<double>(kVizinhos8[d].second));
}

/**
 * @brief Menor diferença angular absoluta entre dois setores [rad], em [0, π].
 */
[[nodiscard]] inline double delta_rumo(std::size_t a, std::size_t b) noexcept {
    double d = std::abs(rumo_setor(a) - rumo_setor(b));
    if (d > std::numbers::pi_v<double>) {
        d = 2.0 * std::numbers::pi_v<double> - d;
    }
    return d;
}

/**
 * @brief Tabela estado→valor com armazenamento denso (std::vector) ou esparso
 * (std::unordered_map), escolhido automaticamente pelo nº de estados.
 *
 * Denso — acesso O(1) sem hashing — quando o produto
 * células × 9 × (T+1) é ≤ `kLimiteEstadosDenso`; esparsa acima disso,
 * limitando a memória ao nº de estados efetivamente assentados pelo Dijkstra
 * (grades grandes com contador T alto). O valor `kVazio` representa a
 * ausência de entrada no modo esparso.
 */
template <typename T, T kVazio>
class TabelaEstados {
public:
    explicit TabelaEstados(std::size_t n_estados) {
        if (n_estados <= kLimiteEstadosDenso) {
            vetor_.assign(n_estados, kVazio);
            modo_denso_ = true;
        }
    }
    [[nodiscard]] T get(std::size_t id) const {
        if (modo_denso_) {
            return vetor_[id];
        }
        const auto it = mapa_.find(id);
        return it == mapa_.end() ? kVazio : it->second;
    }
    void set(std::size_t id, T valor) {
        if (modo_denso_) {
            vetor_[id] = valor;
        } else {
            mapa_[id] = valor;
        }
    }

private:
    bool modo_denso_ = false;
    std::vector<T> vetor_;
    std::unordered_map<std::size_t, T> mapa_;
};

/**
 * @brief Concept para funções de custo de aresta usadas pelo roteador.
 *
 * A função recebe (célula destino, setor de rumo da aresta, comprimento do
 * passo [m]) e devolve o custo da aresta (adimensional, >= 0).
 */
template <typename F>
concept FuncaoCustoAresta = requires(F f, std::size_t celula, std::size_t setor, double passo) {
    { f(celula, setor, passo) } -> std::convertible_to<double>;
};

/**
 * @brief Roteador genérico em grafo de grade com estado (setor, contador de
 * passos retos) e orçamento de curvatura.
 *
 * Metaprogramação: o custo da aresta é injetado como functor genérico
 * (restrito por `FuncaoCustoAresta`), permitindo instanciações otimizadas em
 * tempo de compilação para "com fissuras" e "sem fissuras" sem custo de
 * indireção por aresta.
 *
 * Modelo de transição (setor s, contador t, vizinho d):
 *   - saída da origem (setor virtual): qualquer d, t → 1 (o 1º passo conta);
 *   - d == s (reto): t → min(t+1, T);
 *   - curva θ = ∠(s, d): permitida sse t ≥ n_min(θ) = ceil(R·θ/passo_m);
 *     ao curvar, t → 1 (o passo da curva conta como passo reto para a
 *     próxima contagem).
 *
 * @param linhas Número de linhas da grade (>= 1)
 * @param colunas Número de colunas da grade (>= 1)
 * @param origem Índice linear da célula de origem
 * @param destino Índice linear do destino, ou nullopt para modo cobertura
 * @param params Parâmetros validados do planejamento (T <= kTetoContador)
 * @param criticidade_normalizada Mapa normalizado para [0,1] (mesmo shape da grade)
 * @param custo_aresta Functor (célula, setor, passo_m) -> custo >= 0
 * @throws std::runtime_error Destino inalcançável sob o orçamento de curvatura
 *         ou dentro de `comprimento_max_m` (modo destino), ou nenhuma célula
 *         alcançável (modo cobertura degenerado)
 */
template <FuncaoCustoAresta F>
[[nodiscard]] ResultadoPlanejamentoHeranca roteador_em_grade(
    std::size_t linhas, std::size_t colunas, std::size_t origem,
    std::optional<std::size_t> destino,
    const ParametrosPlanejamentoHeranca& params,
    std::span<const double> criticidade_normalizada,
    F&& custo_aresta) {
    const std::size_t n_celulas = linhas * colunas;
    const double raiz2 = std::numbers::sqrt2;

    // Orçamento de curvatura: curva de θ rad exige arco reto ≥ R·θ [m],
    // i.e. n_min(θ) = ceil(R·θ / passo_m) passos retos desde a última curva.
    const double raio = params.raio_minimo_curvatura_m;
    const double dx = params.passo_m;
    const auto n_min = [raio, dx](double theta) -> std::size_t {
        return static_cast<std::size_t>(std::ceil(raio * theta / dx - 1.0e-12));
    };
    const std::size_t teto = std::max<std::size_t>(
        1, n_min(std::numbers::pi_v<double> / 4.0));  // <= kTetoContador (validado)

    const std::size_t n_estados = n_celulas * kFatoresPorCelula * (teto + 1);
    // Id linear: célula-major dentro de cada fator (setor, t) —localidade espacial.
    const auto id_estado = [n_celulas, teto](std::size_t celula, std::size_t setor,
                                             std::size_t t) {
        return (setor * (teto + 1) + t) * n_celulas + celula;
    };
    const auto linha_de = [colunas](std::size_t celula) { return celula / colunas; };
    const auto coluna_de = [colunas](std::size_t celula) { return celula % colunas; };

    constexpr double kInf = std::numeric_limits<double>::infinity();
    TabelaEstados<double, kInf> dist(n_estados);
    TabelaEstados<double, 0.0> comprimento(n_estados);
    TabelaEstados<double, 0.0> soma_crit(n_estados);
    TabelaEstados<std::int64_t, static_cast<std::int64_t>(-1)> pai(n_estados);

    using Item = std::pair<double, std::size_t>;  // (custo, estado)
    std::priority_queue<Item, std::vector<Item>, std::greater<>> fila;

    const std::size_t estado_origem = id_estado(origem, kSetorOrigem, 0);
    dist.set(estado_origem, 0.0);
    soma_crit.set(estado_origem, criticidade_normalizada[origem]);
    fila.push({0.0, estado_origem});

    std::size_t iteracoes = 0;
    std::size_t estado_destino_assentado = std::numeric_limits<std::size_t>::max();
    // Melhor prefixo do modo cobertura: maior criticidade acumulada por metro.
    double melhor_pontuacao = -1.0;
    std::size_t estado_melhor_cobertura = estado_origem;

    const auto reconstruir = [&](std::size_t estado_final) {
        ResultadoPlanejamentoHeranca res;
        std::size_t e = estado_final;
        while (e != std::numeric_limits<std::size_t>::max()
               && pai.get(e) != static_cast<std::int64_t>(-1)) {
            const std::size_t celula = e % n_celulas;
            res.caminho.emplace_back(linha_de(celula), coluna_de(celula));
            e = static_cast<std::size_t>(pai.get(e));
        }
        res.caminho.emplace_back(linha_de(origem), coluna_de(origem));
        std::reverse(res.caminho.begin(), res.caminho.end());
        res.comprimento_m = comprimento.get(estado_final);
        res.custo_total = dist.get(estado_final);
        const double n = static_cast<double>(res.caminho.size());
        res.criticidade_media = (n > 0.0) ? soma_crit.get(estado_final) / n : 0.0;
        res.iteracoes = iteracoes;
        res.destino_alcancado = destino.has_value() && (estado_final % n_celulas) == *destino;
        return res;
    };

    while (!fila.empty()) {
        const auto [custo, estado] = fila.top();
        fila.pop();
        if (custo > dist.get(estado) + 1.0e-12) {
            continue;  // entrada obsoleta da fila de prioridade
        }
        if (++iteracoes > params.max_iteracoes) {
            throw std::runtime_error(
                "planeja_rota_heranca: teto de iterações (" + std::to_string(params.max_iteracoes) +
                ") atingido; aumente max_iteracoes ou reduza a grade");
        }
        const std::size_t celula = estado % n_celulas;
        const std::size_t fator = estado / n_celulas;  // setor*(T+1) + t
        const std::size_t setor_chegada = fator / (teto + 1);
        const std::size_t t_reto = fator % (teto + 1);

        if (destino.has_value() && celula == *destino) {
            estado_destino_assentado = estado;
            break;  // primeiro assentamento do destino é ótimo (Dijkstra)
        }

        // Modo cobertura: candidata o prefixo assentado dentro do teto de comprimento.
        if (!destino.has_value()) {
            const double comp = comprimento.get(estado);
            if (comp > 0.0 && comp <= params.comprimento_max_m + 1.0e-12) {
                const double pontuacao = soma_crit.get(estado) / comp;
                if (pontuacao > melhor_pontuacao) {
                    melhor_pontuacao = pontuacao;
                    estado_melhor_cobertura = estado;
                }
            }
        }

        // Poda: descendentes só crescem em comprimento; fora do teto, não expande.
        if (comprimento.get(estado) > params.comprimento_max_m + 1.0e-12) {
            continue;
        }

        const std::size_t lin = linha_de(celula);
        const std::size_t col = coluna_de(celula);
        for (std::size_t d = 0; d < kSetores; ++d) {
            const auto [dlin, dcol] = kVizinhos8[d];
            const auto l2 = static_cast<std::ptrdiff_t>(lin) + dlin;
            const auto c2 = static_cast<std::ptrdiff_t>(col) + dcol;
            if (l2 < 0 || c2 < 0 || l2 >= static_cast<std::ptrdiff_t>(linhas)
                || c2 >= static_cast<std::ptrdiff_t>(colunas)) {
                continue;
            }
            // Orçamento de curvatura: saída livre da origem; reto incrementa t
            // (cap T); curva de θ exige t >= n_min(θ) e reinicia t em 1.
            std::size_t t_novo;
            if (setor_chegada == kSetorOrigem) {
                t_novo = 1;  // o primeiro passo a partir da origem já conta
            } else if (d == setor_chegada) {
                t_novo = std::min(t_reto + 1, teto);
            } else {
                if (t_reto < n_min(delta_rumo(setor_chegada, d))) {
                    continue;  // orçamento de curvatura insuficiente
                }
                t_novo = 1;
            }
            const std::size_t celula_v = static_cast<std::size_t>(l2) * colunas
                                       + static_cast<std::size_t>(c2);
            const double passo = (dlin == 0 || dcol == 0)
                ? params.passo_m
                : params.passo_m * raiz2;
            const double novo_comprimento = comprimento.get(estado) + passo;
            if (novo_comprimento > params.comprimento_max_m + 1.0e-12) {
                continue;
            }
            const std::size_t estado_v = id_estado(celula_v, d, t_novo);
            const double novo_custo = custo + custo_aresta(celula_v, d, passo);
            if (novo_custo < dist.get(estado_v) - 1.0e-12) {
                dist.set(estado_v, novo_custo);
                comprimento.set(estado_v, novo_comprimento);
                soma_crit.set(estado_v, soma_crit.get(estado) + criticidade_normalizada[celula_v]);
                pai.set(estado_v, static_cast<std::int64_t>(estado));
                fila.push({novo_custo, estado_v});
            }
        }
    }

    if (estado_destino_assentado != std::numeric_limits<std::size_t>::max()) {
        return reconstruir(estado_destino_assentado);
    }
    if (destino.has_value()) {
        throw std::runtime_error(
            "planeja_rota_heranca: destino inalcançável sob a restrição de curvatura "
            "(raio mínimo " + std::to_string(raio) + " m com passo " + std::to_string(dx) +
            " m) ou dentro de comprimento_max_m (" + std::to_string(params.comprimento_max_m) +
            " m); aumente passo_m, reduza raio_minimo_curvatura_m ou aproxime a "
            "origem/destino de uma zona navegável");
    }
    if (estado_melhor_cobertura == estado_origem) {
        // Modo cobertura degenerado: nem um único passo pôde ser dado.
        throw std::runtime_error(
            "planeja_rota_heranca: nenhuma célula alcançável a partir da origem dentro "
            "de comprimento_max_m (" + std::to_string(params.comprimento_max_m) +
            " m); aumente comprimento_max_m ou revise passo_m");
    }
    return reconstruir(estado_melhor_cobertura);
}

/**
 * @brief Normaliza a criticidade para [0,1] por min-max com guards (CL-01).
 *
 * @throws std::invalid_argument Se houver valor não finito (NaN/inf).
 * @throws std::invalid_argument Se o mapa estiver vazio.
 */
[[nodiscard]] inline std::vector<double> normaliza_criticidade(std::span<const double> criticidade) {
    if (criticidade.empty()) {
        throw std::invalid_argument("planeja_rota_heranca: criticidade não pode ser vazia");
    }
    double vmin = std::numeric_limits<double>::max();
    double vmax = -std::numeric_limits<double>::max();
    for (const double v : criticidade) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "planeja_rota_heranca: criticidade contém valor não finito (NaN ou infinito)");
        }
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
    }
    std::vector<double> normalizada(criticidade.size());
    const double amplitude = vmax - vmin;
    if (amplitude <= 0.0) {
        // Mapa constante: sem contraste, tudo neutro (proteção divisão por zero).
        std::fill(normalizada.begin(), normalizada.end(), 0.0);
    } else {
        const double inv = 1.0 / amplitude;
        for (std::size_t i = 0; i < criticidade.size(); ++i) {
            normalizada[i] = (criticidade[i] - vmin) * inv;
        }
    }
    return normalizada;
}

/**
 * @brief Valida os parâmetros do planejamento (CL-01 / CL-15).
 *
 * Inclui o teto do contador de passos retos: T = ceil(R·(π/4)/passo_m) ≤ 64.
 * Acima disso a grade é fina demais para o raio mínimo (resolução angular
 * passo_m/R < π/256 rad ≈ 0,7°) e o estado explodiria sem benefício físico.
 */
inline void valida_parametros(const ParametrosPlanejamentoHeranca& p) {
    if (!(p.passo_m > 0.0) || !std::isfinite(p.passo_m)) {
        throw std::invalid_argument("planeja_rota_heranca: passo_m deve ser finito e > 0 [m]");
    }
    if (!(p.comprimento_max_m > 0.0) || !std::isfinite(p.comprimento_max_m)) {
        throw std::invalid_argument(
            "planeja_rota_heranca: comprimento_max_m deve ser finito e > 0 [m]");
    }
    if (!(p.raio_minimo_curvatura_m > 0.0) || !std::isfinite(p.raio_minimo_curvatura_m)) {
        throw std::invalid_argument(
            "planeja_rota_heranca: raio_minimo_curvatura_m deve ser finito e > 0 [m]");
    }
    const double resolucao = p.raio_minimo_curvatura_m * (std::numbers::pi_v<double> / 4.0)
                             / p.passo_m;
    if (std::ceil(resolucao - 1.0e-12) > static_cast<double>(kTetoContador)) {
        throw std::invalid_argument(
            "planeja_rota_heranca: grade de planejamento muito fina para o raio mínimo de "
            "curvatura (T = ceil(R·(π/4)/passo_m) > " + std::to_string(kTetoContador) +
            ", resolução angular passo_m/raio ≈ " +
            std::to_string(p.passo_m / p.raio_minimo_curvatura_m) +
            " rad); aumente passo_m ou reduza raio_minimo_curvatura_m");
    }
    if (!(p.peso_criticidade >= 0.0) || p.peso_criticidade > 1.0 || !std::isfinite(p.peso_criticidade)) {
        throw std::invalid_argument("planeja_rota_heranca: peso_criticidade deve estar em [0, 1]");
    }
    if (!(p.peso_perpendicularidade >= 0.0) || !std::isfinite(p.peso_perpendicularidade)) {
        throw std::invalid_argument(
            "planeja_rota_heranca: peso_perpendicularidade deve ser finito e >= 0");
    }
    if (p.max_iteracoes == 0) {
        throw std::invalid_argument("planeja_rota_heranca: max_iteracoes deve ser > 0");
    }
}

} // namespace detail

/**
 * @brief Comprimento de uma polilinha plana em metros.
 *
 * Soma das distâncias euclidianas entre vértices consecutivos. Usada para
 * medir rotas convertidas de células de grade para coordenadas reais e por
 * exportadores (GUI/GeoJSON).
 *
 * @tparam T Tipo de ponto flutuante dos vértices
 * @param pontos_m Vértices (x, y) em metros [m]; vazio ou com 1 ponto ⇒ 0
 * @return Comprimento total [m] (>= 0)
 */
template <FloatingPoint T>
[[nodiscard]] double comprimento_polilinha(std::span<const std::pair<T, T>> pontos_m) {
    double total = 0.0;
    for (std::size_t i = 1; i < pontos_m.size(); ++i) {
        const double dx = static_cast<double>(pontos_m[i].first) - static_cast<double>(pontos_m[i - 1].first);
        const double dy = static_cast<double>(pontos_m[i].second) - static_cast<double>(pontos_m[i - 1].second);
        total += std::hypot(dx, dy);
    }
    return total;
}

// Declaração antecipada (sem argumentos default — eles vivem na definição).
[[nodiscard]] ResultadoPlanejamentoHeranca planeja_heranca(
    std::span<const double> criticidade, std::size_t linhas, std::size_t colunas,
    std::pair<std::size_t, std::size_t> origem,
    std::optional<std::pair<std::size_t, std::size_t>> destino,
    const ParametrosPlanejamentoHeranca& params,
    std::span<const double> orientacao_fissuras,
    std::span<const double> densidade_fissuras);

/**
 * @brief Planeja a rota de instalação da fibra em grade de criticidade.
 *
 * Dijkstra em grafo de grade 8-conectivo com estado (célula, setor de rumo,
 * contador de passos retos t) e ORÇAMENTO DE CURVATURA: curva de θ rad só é
 * permitida com t ≥ n_min(θ) = ceil(R·θ / passo_m) passos retos desde a
 * última curva (arco = raio × ângulo); ao curvar, t → 1. A saída da origem é
 * livre em qualquer rumo (t = 1 após o primeiro passo) e t é limitado a
 * T = n_min(π/4) — estados com mais passos retos são equivalentes. Resolução
 * angular efetiva ≈ passo_m / R rad por passo; recomenda-se
 * passo_m ≥ R·π/32 (T ≤ 8) para suavidade ≤ ~6°/passo, e o teto T ≤ 64
 * (validado) rejeita grades finas demais para o raio dado. Custo da aresta:
 *
 *     custo = passo_arco × (1 − peso_criticidade × crit_normalizada)
 *             × max(0, 1 − peso_perp × densidade × |sin(rumo − orientacao)|)
 *
 * com a criticidade normalizada internamente para [0,1] (min-max; mapa
 * constante ⇒ neutro) e o bônus de perpendicularidade avaliado na célula
 * destino da aresta. A tangente da fissura segue o mapa
 * `orientacao_fissuras` [rad]; o bônus é máximo quando a fibra cruza a
 * fissura na perpendicular (gauge length do DAS/DSS, Dean et al. 2017).
 *
 * Limitações físicas (CL-15):
 *   - Rumos quantizados em 8 setores (resolução angular de 45° por curva);
 *     o orçamento aproxima ∫dθ ≤ ∫ds/R, com erro de discretização de até
 *     π/4 − passo_m/R rad por curva quando passo_m/R < π/4;
 *   - Não há modelo de obstáculos proibidos: células de criticidade nula têm
 *     custo base (o mapa só cria descontos, não barreiras);
 *   - O mapa representa uma superfície plana; fachadas não planares exigem
 *     a extensão 3D (nuvem de pontos ODM/PDAL — etapa futura).
 *
 * @param criticidade Mapa row-major (linhas × colunas) de criticidade SHM
 *        (qualquer escala finita; NaN/inf rejeitados — CL-01)
 * @param linhas Número de linhas da grade (>= 1)
 * @param colunas Número de colunas da grade (>= 1)
 * @param origem Célula inicial (linha, coluna), dentro da grade
 * @param destino Célula final (linha, coluna); nullopt ativa o modo máxima
 *        cobertura (melhor prefixo por criticidade acumulada por metro)
 * @param params Parâmetros físicos/ponderação (ver `valida_parametros`)
 * @param orientacao_fissuras Mapa [rad] do ângulo da tangente da fissura,
 *        mesma shape; vazio ⇒ bônus desativado
 * @param densidade_fissuras Mapa [0,1] de densidade de fissuras, mesma shape;
 *        vazio ⇒ bônus desativado. Exatamente um dos dois fornecido ⇒ erro.
 * @return Sequência de células (linha, coluna) da origem ao fim da rota
 * @throws std::invalid_argument Shapes inválidos, valores não finitos,
 *         parâmetros fora da faixa, origem/destino fora da grade ou T > 64
 * @throws std::runtime_error Destino inalcançável sob o orçamento de curvatura
 *         ou dentro de `comprimento_max_m`; ou ao atingir `max_iteracoes`
 */
[[nodiscard]] inline std::vector<std::pair<std::size_t, std::size_t>> planeja_rota_heranca(
    std::span<const double> criticidade, std::size_t linhas, std::size_t colunas,
    std::pair<std::size_t, std::size_t> origem,
    std::optional<std::pair<std::size_t, std::size_t>> destino,
    const ParametrosPlanejamentoHeranca& params,
    std::span<const double> orientacao_fissuras = {},
    std::span<const double> densidade_fissuras = {}) {
    auto resultado = planeja_heranca(criticidade, linhas, colunas, origem, destino, params,
                                     orientacao_fissuras, densidade_fissuras);
    return std::move(resultado.caminho);
}

/**
 * @brief Versão detalhada de `planeja_rota_heranca` (métricas do roteamento).
 *
 * Mesma semântica, mas retorna o resultado agregado move-only com
 * comprimento real, criticidade média, custo total, iterações e indicação de
 * destino alcançado (útil para a GUI e para testes de regressão).
 */
[[nodiscard]] inline ResultadoPlanejamentoHeranca planeja_heranca(
    std::span<const double> criticidade, std::size_t linhas, std::size_t colunas,
    std::pair<std::size_t, std::size_t> origem,
    std::optional<std::pair<std::size_t, std::size_t>> destino,
    const ParametrosPlanejamentoHeranca& params,
    std::span<const double> orientacao_fissuras = {},
    std::span<const double> densidade_fissuras = {}) {
    detail::valida_parametros(params);
    if (linhas == 0 || colunas == 0) {
        throw std::invalid_argument("planeja_rota_heranca: grade deve ter linhas, colunas >= 1");
    }
    if (criticidade.size() != linhas * colunas) {
        throw std::invalid_argument(
            "planeja_rota_heranca: criticidade deve ter shape (linhas, colunas) row-major");
    }
    const auto dentro_da_grade = [linhas, colunas](std::pair<std::size_t, std::size_t> celula,
                                                   const char* nome) {
        if (celula.first >= linhas || celula.second >= colunas) {
            throw std::invalid_argument(
                std::string("planeja_rota_heranca: ") + nome + " fora da grade");
        }
    };
    dentro_da_grade(origem, "origem");
    if (destino.has_value()) {
        dentro_da_grade(*destino, "destino");
    }

    const bool tem_orientacao = !orientacao_fissuras.empty();
    const bool tem_densidade = !densidade_fissuras.empty();
    if (tem_orientacao != tem_densidade) {
        throw std::invalid_argument(
            "planeja_rota_heranca: forneça orientacao_fissuras e densidade_fissuras juntos "
            "(ou nenhum dos dois)");
    }
    if (tem_orientacao) {
        if (orientacao_fissuras.size() != linhas * colunas
            || densidade_fissuras.size() != linhas * colunas) {
            throw std::invalid_argument(
                "planeja_rota_heranca: mapas de fissura devem ter a mesma shape da criticidade");
        }
        for (std::size_t i = 0; i < orientacao_fissuras.size(); ++i) {
            if (!std::isfinite(orientacao_fissuras[i])) {
                throw std::invalid_argument(
                    "planeja_rota_heranca: orientacao_fissuras contém valor não finito");
            }
            const double d = densidade_fissuras[i];
            if (!std::isfinite(d) || d < 0.0 || d > 1.0) {
                throw std::invalid_argument(
                    "planeja_rota_heranca: densidade_fissuras deve estar em [0, 1] e ser finita");
            }
        }
    }

    std::vector<double> crit_norm = detail::normaliza_criticidade(criticidade);
    const std::size_t origem_idx = origem.first * colunas + origem.second;
    std::optional<std::size_t> destino_idx;
    if (destino.has_value()) {
        destino_idx = destino->first * colunas + destino->second;
    }
    if (destino_idx.has_value() && *destino_idx == origem_idx) {
        ResultadoPlanejamentoHeranca res;
        res.caminho.emplace_back(origem);
        res.criticidade_media = crit_norm[origem_idx];
        return res;
    }

    const double peso_crit = params.peso_criticidade;
    // Instanciações do roteador genérico (sem / com mapas de fissura).
    if (tem_orientacao) {
        const double peso_perp = params.peso_perpendicularidade;
        const auto custo = [&crit_norm, &orientacao_fissuras, &densidade_fissuras, peso_crit, peso_perp](
                               std::size_t celula, std::size_t setor, double passo) -> double {
            double fator = 1.0 - peso_crit * crit_norm[celula];
            const double dens = densidade_fissuras[celula];
            if (dens > 0.0) {
                // Bônus máximo quando rumo ⊥ tangente da fissura (|sin| = 1):
                // gauge length do DAS/DSS integra a abertura da fissura.
                const double alinhamento = std::sin(detail::rumo_setor(setor) - orientacao_fissuras[celula]);
                fator *= std::max(0.0, 1.0 - peso_perp * dens * std::abs(alinhamento));
            }
            return passo * fator;
        };
        return detail::roteador_em_grade(linhas, colunas, origem_idx, destino_idx, params,
                                         std::span<const double>(crit_norm), custo);
    }
    const auto custo = [&crit_norm, peso_crit](std::size_t celula, std::size_t, double passo) -> double {
        return passo * (1.0 - peso_crit * crit_norm[celula]);
    };
    return detail::roteador_em_grade(linhas, colunas, origem_idx, destino_idx, params,
                                     std::span<const double>(crit_norm), custo);
}

} // namespace alakoro::heritage
