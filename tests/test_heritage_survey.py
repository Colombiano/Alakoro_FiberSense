"""
Alakoro FiberSense — Testes do núcleo C++20 de planejamento heritage
(roteamento de instalação de fibra óptica em patrimônio a partir de ortofotos).

Valida o Dijkstra em grade 8-conectiva com estado de rumo (raio mínimo de
curvatura dx/R por passo, saída livre da origem), a atração por criticidade
normalizada [0,1], o bônus de perpendicularidade às fissuras (gauge length
do DAS/DSS — Dean et al., 2017), o modo máxima cobertura sem destino, o teto
de iterações e as validações de fronteira (CL-01: guards std::isfinite).
"""

import math

import numpy as np
import pytest

from alakoro_core import comprimento_polilinha, planeja_rota_heranca


def _rota_para_pontos_m(rota, passo_m):
    """Converte células (linha, coluna) em vértices (x, y) [m] para a polilinha."""
    return np.array([(float(c) * passo_m, float(l) * passo_m) for (l, c) in rota], dtype=float)


def _rumos_rad(rota):
    """Rumo de cada segmento [rad], mesma convenção do C++ (atan2(−Δlin, Δcol))."""
    return [math.atan2(-(l1 - l0), c1 - c0) for (l0, c0), (l1, c1) in zip(rota, rota[1:])]


def _delta_rumo_max_rad(rota):
    """Maior mudança de rumo entre passos consecutivos [rad], em [0, π]."""
    angulos = _rumos_rad(rota)
    if len(angulos) < 2:
        return 0.0
    deltas = []
    for a, b in zip(angulos, angulos[1:]):
        d = abs(a - b) % (2.0 * math.pi)
        deltas.append(min(d, 2.0 * math.pi - d))
    return max(deltas)


# Tabela (dlin, dcol) dos 8 setores, na mesma ordem do C++ (sentido horário a partir de E).
_VIZINHOS8 = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]


def _setor_de(p0, p1):
    """Setor (0..7) do passo p0→p1, na convenção do núcleo C++."""
    d = (p1[0] - p0[0], p1[1] - p0[1])
    return _VIZINHOS8.index(d)


def _delta_angular_setores(a, b):
    """Menor diferença angular entre setores [rad], em [0, π] (espelha delta_rumo)."""

    def rumo(s):
        dr, dc = _VIZINHOS8[s]
        return math.atan2(-dr, dc)

    d = abs(rumo(a) - rumo(b)) % (2.0 * math.pi)
    return min(d, 2.0 * math.pi - d)


def _assert_orcamento_curvatura(rota, passo_m, raio_m):
    """Replica o modelo do contador: curva de θ rad exige t ≥ ceil(R·θ/passo_m)
    passos retos desde a última curva (t = 1 após o primeiro passo da origem;
    reto incrementa t até o cap T = ceil(R·(π/4)/passo_m))."""
    setores = [_setor_de(a, b) for a, b in zip(rota, rota[1:])]
    if not setores:
        return
    teto = max(1, math.ceil(raio_m * (math.pi / 4.0) / passo_m - 1e-12))
    t = 1  # saída livre da origem: t = 1 após o primeiro passo
    for i in range(1, len(setores)):
        s_ant, s = setores[i - 1], setores[i]
        if s == s_ant:
            t = min(t + 1, teto)
            continue
        theta = _delta_angular_setores(s_ant, s)
        n_min = math.ceil(raio_m * theta / passo_m - 1e-12)
        assert t + 1e-9 >= n_min, f"curva de {theta:.4f} rad com t={t} passos retos < n_min={n_min}"
        t = 1


def _grade_l(linhas=60, colunas=60):
    """Grade com corredor em L de largura 1 e criticidade alta, com GAP de 2
    células logo após o canto do L.

    A "armadilha" é o canto: arredondar a curva em 45° exige um passo
    diagonal sobre o GAP (custo cheio), que sai mais caro que a curva fechada
    de 90° totalmente dentro do corredor. Assim, com raio pequeno (curva de
    90° liberada) a rota ótima fecha o canto em um passo; com raio grande
    (apenas ±45°) ela é forçada a contornar pelo gap, e a garantia
    max|Δrumo| <= dx/R fica mensurável.
    """
    crit = np.zeros((linhas, colunas))
    crit[20:46, 29] = 1.0  # braço vertical (coluna 29, linhas 20..45)
    crit[20, 32:56] = 1.0  # braço horizontal com gap (linha 20, colunas 32..55)
    return crit


class TestRoteamentoCorredor:
    def test_rota_passa_pelo_corredor_e_comprimento_bate_com_passo(self):
        linhas = colunas = 60
        passo_m = 0.5
        crit = np.zeros((linhas, colunas))
        crit[28:31, :] = 1.0  # corredor horizontal de largura 3
        origem = (29, 0)
        destino = (29, 59)

        rota = planeja_rota_heranca(
            crit,
            origem=origem,
            destino=destino,
            passo_m=passo_m,
            peso_criticidade=0.9,
            comprimento_max_m=1000.0,
        )

        assert rota[0] == origem
        assert rota[-1] == destino
        assert all(28 <= lin <= 30 for lin, _ in rota), "rota saiu do corredor de criticidade alta"
        n_passos = len(rota) - 1
        medido = comprimento_polilinha(_rota_para_pontos_m(rota, passo_m))
        # Caminho reto ⇒ exato; tolerância de 1 célula como especificado.
        assert medido == pytest.approx(n_passos * passo_m, abs=passo_m)

    def test_destino_alem_do_teto_lanca_excecao(self):
        linhas = colunas = 60
        passo_m = 1.0
        crit = np.zeros((linhas, colunas))
        origem = (30, 2)
        destino = (30, 57)  # ~55 m reto; teto de 40 m torna o destino inalcançável
        with pytest.raises(RuntimeError, match="inalcançável"):
            planeja_rota_heranca(
                crit,
                origem=origem,
                destino=destino,
                passo_m=passo_m,
                comprimento_max_m=40.0,
            )


class TestRaioMinimoCurvatura:
    def test_raio_grande_limita_mudanca_de_rumo_a_dtheta_max(self):
        passo_m = 1.0
        raio_m = 1.2  # dtheta_max = dx / R ≈ 0,833 rad (~47,7°)
        rota = planeja_rota_heranca(
            _grade_l(),
            origem=(45, 29),
            destino=(20, 55),
            passo_m=passo_m,
            raio_minimo_curvatura_m=raio_m,
            peso_criticidade=0.9,
            comprimento_max_m=200.0,
        )
        assert rota[-1] == (20, 55), "destino não alcançado com raio grande"
        assert _delta_rumo_max_rad(rota) <= passo_m / raio_m + 1e-9

    def test_raio_pequeno_permite_curvas_mais_fechadas(self):
        passo_m = 1.0
        rota = planeja_rota_heranca(
            _grade_l(),
            origem=(45, 29),
            destino=(20, 55),
            passo_m=passo_m,
            raio_minimo_curvatura_m=0.5,
            peso_criticidade=0.9,
            comprimento_max_m=200.0,
        )
        assert rota[-1] == (20, 55)
        # O caminho ótimo fecha o canto do L em 90° em um passo (custo 6,9),
        # enquanto qualquer rota só com curvas de 45° precisa contornar o gap
        # a preço cheio (custo ≈ 8,1) — proibida no caso de raio grande.
        assert _delta_rumo_max_rad(rota) >= math.pi / 2 - 1e-9

    def test_raio_muito_pequeno_ainda_permite_45_e_90_graus(self):
        # dtheta_max = 1/0.4 = 2,5 rad: curvas de 45°/90° liberadas (o mapa é
        # neutro, peso_criticidade=0, então o caminho reto é o único ótimo).
        crit = np.zeros((20, 20))
        rota = planeja_rota_heranca(
            crit,
            origem=(10, 2),
            destino=(10, 17),
            passo_m=1.0,
            raio_minimo_curvatura_m=0.4,
            peso_criticidade=0.0,
            comprimento_max_m=100.0,
        )
        assert all(lin == 10 for lin, _ in rota)
        assert rota[-1] == (10, 17)


class TestContadorDePassosRetos:
    """Modelo do orçamento de curvatura (bug repro: passo_m/R < π/4)."""

    PASSO = 0.1
    RAIO = 0.35  # T = ceil(R·(π/4)/passo) = 3 passos retos por curva de 45°

    @pytest.mark.parametrize("destino", [(10, 0), (0, 10), (5, 12), (15, 8)])
    def test_destinos_fora_das_semirretas_sao_alcancados(self, destino):
        grade = np.zeros((30, 30))
        rota = planeja_rota_heranca(
            grade,
            origem=(15, 15),
            destino=destino,
            passo_m=self.PASSO,
            comprimento_max_m=1e6,
            raio_minimo_curvatura_m=self.RAIO,
            peso_criticidade=0.5,
            peso_perpendicularidade=0.0,
            max_iteracoes=5_000_000,
        )
        assert rota[0] == (15, 15)
        assert rota[-1] == destino, f"destino {destino} não alcançado"
        # Comprimento razoável (sem voltas absurdas) e orçamento respeitado.
        distancia = math.hypot(destino[0] - 15, destino[1] - 15)
        assert (len(rota) - 1) <= 3.0 * distancia + 6
        _assert_orcamento_curvatura(rota, self.PASSO, self.RAIO)

    def test_comprimento_atinge_destino_com_orcamento_fino(self):
        # Mesmo cenário do repro original: destino a ~15,8 células, agora com
        # rota real (não [(15,15)] degenerada).
        grade = np.zeros((30, 30))
        rota = planeja_rota_heranca(
            grade,
            origem=(15, 15),
            destino=(10, 0),
            passo_m=self.PASSO,
            comprimento_max_m=1e6,
            raio_minimo_curvatura_m=self.RAIO,
            peso_criticidade=0.5,
            peso_perpendicularidade=0.0,
            max_iteracoes=5_000_000,
        )
        assert len(rota) >= 2
        assert rota[-1] == (10, 0)

    def test_nao_regressao_curvas_livres_quando_passo_sobre_R_grande(self):
        # passo_m/R = 1.0/0.35 ≈ 2,86 ≥ π/4 ⇒ regime de curvas livres (T = 1):
        # o roteador segue o corredor como antes, sem exigir passos retos.
        linhas = colunas = 60
        passo_m = 1.0
        crit = np.zeros((linhas, colunas))
        crit[28:31, :] = 1.0
        rota = planeja_rota_heranca(
            crit,
            origem=(29, 0),
            destino=(29, 59),
            passo_m=passo_m,
            raio_minimo_curvatura_m=0.35,
            peso_criticidade=0.9,
            comprimento_max_m=1000.0,
        )
        assert rota[-1] == (29, 59)
        assert all(28 <= lin <= 30 for lin, _ in rota)
        _assert_orcamento_curvatura(rota, passo_m, 0.35)

    def test_destino_so_com_curvas_proibidas_lanca_excecao(self):
        # Grade 6×6: nenhuma semirreta da origem chega a (0,1) e a maior reta
        # possível tem 2 passos < T=3 — só curvas proibidas alcançam o destino.
        grade = np.zeros((6, 6))
        with pytest.raises(RuntimeError, match="inalcançável"):
            planeja_rota_heranca(
                grade,
                origem=(2, 2),
                destino=(0, 1),
                passo_m=self.PASSO,
                comprimento_max_m=1e6,
                raio_minimo_curvatura_m=self.RAIO,
                peso_criticidade=0.0,
                max_iteracoes=5_000_000,
            )

    def test_teto_de_comprimento_sem_rota_valida_lanca_excecao(self):
        grade = np.zeros((30, 30))
        with pytest.raises(RuntimeError, match="inalcançável"):
            planeja_rota_heranca(
                grade,
                origem=(15, 15),
                destino=(10, 0),
                passo_m=self.PASSO,
                comprimento_max_m=1.6,
                raio_minimo_curvatura_m=self.RAIO,
                peso_criticidade=0.0,
                max_iteracoes=5_000_000,
            )

    def test_teto_contador_maior_que_64_lanca_valueerror_com_dica(self):
        grade = np.zeros((30, 30))
        with pytest.raises(ValueError, match="aumente passo_m ou reduza raio_minimo_curvatura_m"):
            planeja_rota_heranca(
                grade,
                origem=(15, 15),
                destino=(10, 0),
                passo_m=0.003,  # T = ceil(0.35·(π/4)/0.003) = 92 > 64
                raio_minimo_curvatura_m=0.35,
                peso_criticidade=0.0,
            )


class TestPerpendicularidadeFissuras:
    def test_bonus_puxa_cruzamento_perpendicular_a_fissura(self):
        linhas, colunas, passo_m = 3, 40, 1.0
        crit = np.zeros((linhas, colunas))
        orient = np.zeros((linhas, colunas))
        dens = np.zeros((linhas, colunas))
        # Linha 0: fissuras horizontais (tangente 0) — ir para leste é PARALELO (sem bônus).
        dens[0, :] = 1.0
        orient[0, :] = 0.0
        # Linha 1: fissuras verticais (tangente π/2) — ir para leste é PERPENDICULAR (bônus máximo).
        dens[1, :] = 1.0
        orient[1, :] = math.pi / 2
        origem, destino = (0, 0), (0, 39)

        rota_sem_bonus = planeja_rota_heranca(
            crit,
            origem=origem,
            destino=destino,
            passo_m=passo_m,
            peso_perpendicularidade=0.0,
            orientacao_fissuras=orient,
            densidade_fissuras=dens,
        )
        assert all(lin == 0 for lin, _ in rota_sem_bonus)

        rota_com_bonus = planeja_rota_heranca(
            crit,
            origem=origem,
            destino=destino,
            passo_m=passo_m,
            peso_perpendicularidade=0.9,
            orientacao_fissuras=orient,
            densidade_fissuras=dens,
        )
        assert rota_com_bonus[0] == origem
        assert rota_com_bonus[-1] == destino
        assert any(
            lin == 1 for lin, _ in rota_com_bonus
        ), "bônus de perpendicularidade não puxou o cruzamento para a linha de fissuras verticais"

    def test_mapa_sozinho_rejeitado(self):
        crit = np.zeros((10, 10))
        with pytest.raises(ValueError):
            planeja_rota_heranca(
                crit,
                origem=(0, 0),
                destino=(9, 9),
                orientacao_fissuras=np.zeros((10, 10)),
            )


class TestCoberturaSemDestino:
    def test_modo_cobertura_respeita_teto_e_visita_maior_criticidade(self):
        linhas = colunas = 60
        passo_m = 1.0
        crit = np.zeros((linhas, colunas))
        crit[6:15, 44:53] = 1.0  # blob A: criticidade máxima (~48 m da origem)
        crit[44:53, 44:53] = 0.6  # blob B: criticidade média
        origem = (29, 4)
        comprimento_max_m = 75.0

        rota = planeja_rota_heranca(
            crit,
            origem=origem,
            destino=None,
            passo_m=passo_m,
            comprimento_max_m=comprimento_max_m,
            peso_criticidade=1.0,
        )

        assert rota[0] == origem
        assert len(rota) >= 2
        medido = comprimento_polilinha(_rota_para_pontos_m(rota, passo_m))
        assert medido <= comprimento_max_m + 1e-9
        visitadas = set(rota)
        assert any(
            6 <= l <= 14 and 44 <= c <= 52 for (l, c) in visitadas
        ), "cobertura não visitou a região de maior criticidade"


class TestValidacaoDeEntrada:
    def _grade_basica(self):
        return np.zeros((20, 20))

    def test_array_1d_rejeitado(self):
        with pytest.raises(ValueError):
            planeja_rota_heranca(np.zeros(20), origem=(0, 0), destino=(9, 9))

    def test_nan_na_criticidade_rejeitado_por_cl01(self):
        crit = self._grade_basica()
        crit[10, 10] = np.nan
        with pytest.raises(ValueError, match="não finito|finito"):
            planeja_rota_heranca(crit, origem=(0, 0), destino=(19, 19))

    def test_inf_na_criticidade_rejeitado(self):
        crit = self._grade_basica()
        crit[3, 3] = np.inf
        with pytest.raises(ValueError):
            planeja_rota_heranca(crit, origem=(0, 0), destino=(19, 19))

    def test_origem_fora_da_grade_rejeitada(self):
        with pytest.raises(ValueError, match="origem"):
            planeja_rota_heranca(self._grade_basica(), origem=(20, 0), destino=(19, 19))

    def test_destino_fora_da_grade_rejeitado(self):
        with pytest.raises(ValueError, match="destino"):
            planeja_rota_heranca(self._grade_basica(), origem=(0, 0), destino=(0, 20))

    def test_shape_de_mapa_de_fissura_diferente_rejeitado(self):
        with pytest.raises(ValueError):
            planeja_rota_heranca(
                self._grade_basica(),
                origem=(0, 0),
                destino=(19, 19),
                orientacao_fissuras=np.zeros((19, 20)),
                densidade_fissuras=np.zeros((20, 20)),
            )

    def test_densidade_fora_de_0_a_1_rejeitada(self):
        dens = np.zeros((20, 20))
        dens[5, 5] = 1.5
        with pytest.raises(ValueError, match="densidade"):
            planeja_rota_heranca(
                self._grade_basica(),
                origem=(0, 0),
                destino=(19, 19),
                orientacao_fissuras=np.zeros((20, 20)),
                densidade_fissuras=dens,
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"passo_m": 0.0},
            {"passo_m": -1.0},
            {"passo_m": float("nan")},
            {"comprimento_max_m": 0.0},
            {"raio_minimo_curvatura_m": 0.0},
            {"peso_criticidade": 1.5},
            {"peso_criticidade": -0.1},
            {"peso_perpendicularidade": -1.0},
        ],
    )
    def test_parametros_fora_da_faixa(self, kwargs):
        with pytest.raises(ValueError):
            planeja_rota_heranca(self._grade_basica(), origem=(0, 0), destino=(19, 19), **kwargs)

    def test_teto_de_iteracoes_lanca_runtime_error(self):
        with pytest.raises(RuntimeError, match="teto"):
            planeja_rota_heranca(
                np.zeros((60, 60)),
                origem=(0, 0),
                destino=(59, 59),
                max_iteracoes=3,
            )


class TestComprimentoPolilinha:
    def test_linha_reta_3_4_5(self):
        pontos = np.array([[0.0, 0.0], [3.0, 4.0]])
        assert comprimento_polilinha(pontos) == pytest.approx(5.0)

    def test_l_de_90_graus(self):
        pontos = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        assert comprimento_polilinha(pontos) == pytest.approx(2.0)

    def test_ponto_unico_e_zero(self):
        assert comprimento_polilinha(np.array([[2.0, 2.0]])) == pytest.approx(0.0)

    def test_diagonal_soma_euclidiana(self):
        pontos = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
        assert comprimento_polilinha(pontos) == pytest.approx(2.0 * math.sqrt(2.0))

    def test_shape_invalido_rejeitado(self):
        with pytest.raises(ValueError):
            comprimento_polilinha(np.zeros((3, 3)))


class TestCalibracaoLua:
    def test_calibracao_lua_planning_aplicada_na_config(self):
        pytest.importorskip("lupa")
        from alakoro.heritage.planejamento import ConfigPlanejamentoHeranca
        from alakoro.processing.calibration import aplica_calibracao, carrega_calibracao_lua

        cal = carrega_calibracao_lua("examples/calibracao_heritage_planning.lua")
        cfg = ConfigPlanejamentoHeranca()
        aplicados = aplica_calibracao(cfg, cal["planning"])

        assert aplicados["passo_m"] == 0.05
        assert aplicados["peso_criticidade"] == 0.85
        assert cfg.passo_m == 0.05
        assert cfg.peso_perpendicularidade == 0.6
        kwargs = cfg.para_parametros()
        rota = planeja_rota_heranca(np.zeros((10, 10)), origem=(0, 0), destino=(9, 9), **kwargs)
        assert rota[0] == (0, 0)
        assert rota[-1] == (9, 9)
