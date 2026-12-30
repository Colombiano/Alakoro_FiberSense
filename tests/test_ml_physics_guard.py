"""
Testes da Fase 10 — ML híbrido físico-guidado (guarda física pós-modelo)

- Paridade C++/NumPy do gate físico (vereditos idênticos, NaN-safe)
- GuardaFisica: atributos de classe calibráveis (Lua, CL-12) e filtrar
- Integração predict_event/predict_flow (kwarg guarda=, não-destrutiva)
- SignatureValidator.medir_falsos_positivos / comparar_guarda_fisica
- Exemplo examples/calibracao_ml_hibrido.lua
- Docstrings NumPy (Napoleon) com unidades físicas
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

import alakoro.ml.physics_guard as physics_guard
from alakoro.ml.physics_guard import GuardaFisica
from alakoro.simulation import AcquisitionConfig, WellGeometry
from alakoro.validation.signature_validator import SignatureValidator

EXEMPLO_LUA = (
    Path(__file__).resolve().parents[1] / "examples" / "calibracao_ml_hibrido.lua"
)

DT_S, DZ_M = 0.004, 1.0


def _patch_evento_coerente(n_t=128, n_z=24):
    """Pulsos gaussianos (σ=2 amostras) com atraso de 1 amostra por canal:
    o par de canais vizinhos ao pico tem lag 2 → v = dz/(dt·2) = 125 m/s."""
    t = np.arange(n_t)
    pulso = np.exp(-0.5 * ((t - 64) / 2.0) ** 2)
    data = np.zeros((n_t, n_z))
    for c in range(n_z):
        data[:, c] = np.roll(pulso, c)
    return data


def _patch_termico_escada(n_t=128, n_z=24):
    """Perfil em escada com passo 0.03 °C a cada 2 canais: gradiente médio
    0.015–0.0225 °C/m dentro da faixa geotérmica plausível [0.015, 0.045]."""
    vals = np.array([0.03 * ((z + 12) // 2) for z in range(n_z)])
    return np.tile(vals, (n_t, 1))


def _patch_ruido_puro(n_t=64, n_z=64):
    """Ruído gaussiano puro (seed 0): contraste local ~1.8σ < 2σ."""
    rng = np.random.default_rng(0)
    return rng.normal(size=(n_t, n_z))


def _patch_misto(n_t=64, n_z=64):
    """Evento coerente aprovado nas colunas 8..23 sobre fundo de ruído 0.2σ;
    a região das colunas 38..58 é ruído puro (contraste < 2σ, reprovada)."""
    rng = np.random.default_rng(0)
    data = 0.2 * rng.normal(size=(n_t, n_z))
    t = np.arange(n_t)
    for c in range(8, 24):
        data[:, c] += np.exp(-0.5 * ((t - (40 + c)) / 2.0) ** 2)
    return data


def _assert_vereditos_iguais(a, b):
    """Compara dois vereditos do gate, NaN-safe (medidas indeterminadas)."""
    for chave in ("aprovada", "velocidade_aparente_m_s",
                  "gradiente_local_cpm", "contraste_sigma"):
        va, vb = a[chave], b[chave]
        if isinstance(va, float) and np.isnan(va) and np.isnan(vb):
            continue
        if isinstance(va, float) and np.isinf(va):
            assert va == vb, chave  # ±inf idênticos (zona morta)
            continue
        if isinstance(va, float):
            assert va == pytest.approx(vb, rel=1e-12, abs=1e-12), chave
        else:
            assert va == vb, chave
    assert a["violacoes"] == b["violacoes"]
    assert len(a["motivos"]) == len(b["motivos"])


class TestParidadeCppNumpy:
    """Fase 10 — fallback NumPy espelhado: vereditos idênticos aos do C++20."""

    def _avalia_cpp(self, dados, loc_t, loc_z, e_termica):
        lim = GuardaFisica()._limiares()
        return physics_guard._cpp_avalia(
            np.ascontiguousarray(dados, dtype=np.float64),
            DT_S, DZ_M, loc_t, loc_z, e_termica, lim)

    def _avalia_numpy(self, dados, loc_t, loc_z, e_termica):
        lim = GuardaFisica()._limiares()
        return physics_guard._avalia_numpy(
            np.ascontiguousarray(dados, dtype=np.float64),
            DT_S, DZ_M, loc_t, loc_z, e_termica, lim)

    def test_evento_coerente_velocidade_125(self):
        dados = _patch_evento_coerente()
        r = self._avalia_cpp(dados, 76, 12, False)
        assert r["aprovada"] is True
        assert r["velocidade_aparente_m_s"] == pytest.approx(125.0, rel=1e-9)
        assert r["violacoes"] == []

    def test_termica_gradiente_plausivel_aprovada(self):
        dados = _patch_termico_escada()
        r = self._avalia_cpp(dados, 64, 12, True)
        assert r["aprovada"] is True
        assert 0.015 <= abs(r["gradiente_local_cpm"]) <= 0.045
        assert r["violacoes"] == []

    def test_coluna_constante_gradiente_termico(self):
        dados = np.full((128, 24), 50.0)
        r = self._avalia_cpp(dados, 64, 12, True)
        assert r["aprovada"] is False
        assert r["gradiente_local_cpm"] == pytest.approx(0.0)
        assert r["violacoes"] == ["GradienteTermico"]

    def test_ruido_puro_contraste_local(self):
        dados = _patch_ruido_puro()
        r = self._avalia_cpp(dados, 32, 32, False)
        assert r["aprovada"] is False
        assert r["contraste_sigma"] < 2.0
        assert r["violacoes"] == ["ContrasteLocal"]

    @pytest.mark.parametrize(
        "dados,loc_t,loc_z,e_termica",
        [
            (_patch_evento_coerente(), 76, 12, False),
            (_patch_evento_coerente(), 0, 0, False),      # bordas
            (_patch_evento_coerente(), 127, 23, False),   # bordas opostas
            (_patch_termico_escada(), 64, 12, True),
            (_patch_termico_escada(), 64, 12, False),     # gradiente não medido
            (np.full((128, 24), 50.0), 64, 12, True),     # zona morta: contraste inf
            (_patch_ruido_puro(), 32, 32, False),
            (_patch_ruido_puro(), 32, 32, True),
            (np.tile(np.linspace(0.0, 5.0, 24), (128, 1)), 64, 12, True),  # rampa pura
        ],
    )
    def test_fallback_numpy_espelhado(self, dados, loc_t, loc_z, e_termica):
        r_cpp = self._avalia_cpp(dados, loc_t, loc_z, e_termica)
        r_np = self._avalia_numpy(dados, loc_t, loc_z, e_termica)
        _assert_vereditos_iguais(r_cpp, r_np)

    def test_fallback_forcado_mesmos_vereditos(self, monkeypatch):
        dados = _patch_evento_coerente()
        monkeypatch.setattr(physics_guard, "_CPP_FISICA_DISPONIVEL", False)
        guarda = GuardaFisica()
        pred = {"event": True, "location": (76, 12)}
        r = guarda.avalia(pred, dados, DT_S, DZ_M)
        assert r["backend"] == "numpy"
        assert r["aprovada"] is True
        assert r["velocidade_aparente_m_s"] == pytest.approx(125.0, rel=1e-9)


class TestGuardaFisica:
    """Atributos de classe calibráveis (CL-12) e separação aceitas/rejeitadas."""

    def test_atributos_de_classe_padrao(self):
        assert GuardaFisica.velocidade_som_fibra_m_s == 5000.0
        assert GuardaFisica.velocidade_plausivel_max_m_s == 1500.0
        assert GuardaFisica.gradiente_termico_min_cpm == 0.015
        assert GuardaFisica.gradiente_termico_max_cpm == 0.045
        assert GuardaFisica.contraste_sigma_minimo == 2.0
        assert GuardaFisica.janela_canais == 10

    def test_limite_absoluto_som_da_fibra(self):
        """|v| entre o plausível e o som da fibra reprova como VelocidadePlausivel."""
        dados = _patch_evento_coerente()
        guarda = GuardaFisica()
        guarda.velocidade_plausivel_max_m_s = 100.0  # 125 m/s > 100 m/s
        r = guarda.avalia({"location": (76, 12)}, dados, DT_S, DZ_M)
        assert r["aprovada"] is False
        assert r["violacoes"] == ["VelocidadePlausivel"]

    def test_instancia_sobrescreve_classe(self):
        guarda = GuardaFisica()
        guarda.contraste_sigma_minimo = 0.5
        lim = guarda._limiares()
        assert lim["contraste_sigma_minimo"] == 0.5
        assert GuardaFisica.contraste_sigma_minimo == 2.0  # classe intacta

    def test_aplica_calibracao_thresholds(self):
        from alakoro.processing.calibration import aplica_calibracao

        guarda = GuardaFisica()
        aplicados = aplica_calibracao(
            guarda, {"thresholds": {"contraste_sigma_minimo": 0.5}})
        assert aplicados["contraste_sigma_minimo"] == 0.5
        assert guarda.contraste_sigma_minimo == 0.5
        assert GuardaFisica.contraste_sigma_minimo == 2.0

    def test_filtrar_aceitas_rejeitadas(self):
        dados = _patch_misto()
        guarda = GuardaFisica()
        predicoes = [
            {"event": True, "location": (55, 15)},   # coerente: aprovada
            {"event": True, "location": (32, 48)},   # ruído puro: ContrasteLocal
            {"event": False, "confidence": 0.1},     # sem evento: ignorada
        ]
        r = guarda.filtrar(predicoes, dados, DT_S, DZ_M)
        assert r["n_predicoes"] == 2
        assert r["n_rejeitadas"] == 1
        assert len(r["aceitas"]) == 1
        assert len(r["rejeitadas"]) == 1
        assert r["aceitas"][0]["veredito_fisico"]["aprovada"] is True
        assert r["aceitas"][0]["veredito_fisico"]["velocidade_aparente_m_s"] == \
            pytest.approx(125.0, rel=1e-9)
        assert r["rejeitadas"][0]["veredito_fisico"]["violacoes"] == ["ContrasteLocal"]
        # não-destrutiva: a predição original não ganha veredito nem muda event
        assert "veredito_fisico" not in predicoes[0]
        assert predicoes[0]["event"] is True

    def test_location_fora_do_dominio_valueerror(self):
        dados = _patch_misto()
        guarda = GuardaFisica()
        predicoes = [{"event": True, "location": (10, 999)}]
        with pytest.raises(ValueError, match="fora do domínio"):
            guarda.filtrar(predicoes, dados, DT_S, DZ_M)

    def test_dados_com_nan_valueerror(self):
        dados = _patch_misto()
        dados[0, 0] = np.nan
        guarda = GuardaFisica()
        with pytest.raises(ValueError, match="NaN"):
            guarda.avalia({"location": (55, 15)}, dados, DT_S, DZ_M)

    def test_sem_location_keyerror(self):
        guarda = GuardaFisica()
        with pytest.raises(KeyError, match="location"):
            guarda.avalia({"event": True}, _patch_misto(), DT_S, DZ_M)


class TestIntegracaoAPI:
    """predict_event/predict_flow com guarda= — não-destrutiva, regressão sem."""

    def _modelo_e_patch_evento(self):
        import torch
        from alakoro.ml import EventCNN

        model = EventCNN(input_shape=(64, 16), n_classes=2)
        rng = np.random.default_rng(1)
        patch = rng.normal(size=(64, 16)).astype(np.float32)
        patch[20:40, 5:10] += 5.0  # evento localizado
        return model, patch

    def test_predict_event_com_guarda(self):
        from alakoro.ml import predict_event

        model, patch = self._modelo_e_patch_evento()
        r = predict_event(
            model, patch, threshold=0.0,
            guarda=GuardaFisica(), sample_rate_hz=250.0,
        )
        assert r["event"] is True
        assert "veredito_fisico" in r
        veredito = r["veredito_fisico"]
        assert "aprovada" in veredito and "backend" in veredito
        assert "velocidade_aparente_m_s" in veredito
        assert "contraste_sigma" in veredito
        # dt_s derivado: 1/250 = 0.004 s (unidades de amostra: dz_m = 1.0)
        assert veredito["contraste_sigma"] >= 2.0  # evento de amplitude 5σ

    def test_predict_event_sem_guarda_regressao(self):
        model, patch = self._modelo_e_patch_evento()
        from alakoro.ml import predict_event

        r = predict_event(model, patch, threshold=0.0)
        assert "veredito_fisico" not in r
        assert set(r.keys()) == {"event", "confidence", "location"}

    def test_predict_event_guarda_sem_sample_rate(self):
        model, patch = self._modelo_e_patch_evento()
        from alakoro.ml import predict_event

        with pytest.raises(ValueError, match="sample_rate_hz"):
            predict_event(model, patch, threshold=0.0, guarda=GuardaFisica())

    def test_predict_event_sem_evento_nao_avalia(self):
        model, patch = self._modelo_e_patch_evento()
        from alakoro.ml import predict_event

        r = predict_event(model, patch, threshold=2.0,
                          guarda=GuardaFisica(), sample_rate_hz=250.0)
        assert r["event"] is False
        assert "veredito_fisico" not in r  # sem localização: nada a medir

    def test_predict_flow_com_guarda(self):
        import torch  # noqa: F401  (garante o extra ml presente)
        from alakoro.ml import FlowRegressor, predict_flow

        model = FlowRegressor(input_shape=(64, 16), n_zones=4)
        rng = np.random.default_rng(0)
        das = rng.normal(size=(64, 16)).astype(np.float32)
        dts = rng.normal(size=(64, 16)).astype(np.float32)
        r = predict_flow(model, das, dts, guarda=GuardaFisica(),
                         sample_rate_hz=250.0)
        assert len(r["zones"]) == 4
        for zona in r["zones"]:
            assert "rate" in zona
            assert "veredito_fisico" in zona
            assert zona["veredito_fisico"]["backend"] in ("cpp", "numpy")
        # sem guarda: regressão (só zone/rate)
        r2 = predict_flow(model, das, dts)
        assert all(set(z.keys()) == {"zone", "rate"} for z in r2["zones"])

    def test_predict_flow_guarda_sem_sample_rate(self):
        from alakoro.ml import FlowRegressor, predict_flow

        model = FlowRegressor(input_shape=(64, 16), n_zones=4)
        das = np.zeros((64, 16), dtype=np.float32)
        dts = np.zeros((64, 16), dtype=np.float32)
        with pytest.raises(ValueError, match="sample_rate_hz"):
            predict_flow(model, das, dts, guarda=GuardaFisica())


@pytest.fixture
def well():
    return WellGeometry(depth_top=0, depth_bottom=3000, n_channels=3000)


@pytest.fixture
def acq():
    return AcquisitionConfig(sampling_rate_hz=1000, trace_interval_s=2.0,
                             duration_s=3600)


@pytest.fixture
def validator(well, acq):
    return SignatureValidator(well, acq)


class TestMedirFalsosPositivos:
    def test_duas_verdadeiras_uma_falsa(self, validator):
        sig_data = {"parameters": {"leak_depth_m": 1500.0}}
        predicoes = [
            {"event": True, "depth_m": 1500.0},
            {"event": True, "depth_m": 1503.0},
            {"event": True, "depth_m": 2000.0},
        ]
        r = validator.medir_falsos_positivos(predicoes, sig_data)
        assert r["n_predicoes"] == 3
        assert r["n_verdadeiras"] == 2
        assert r["n_falsos_positivos"] == 1
        assert r["taxa_falsos_positivos"] == pytest.approx(1.0 / 3.0)
        assert r["taxa_recall"] == pytest.approx(1.0)
        assert r["tolerancia_m"] == 5.0
        assert r["grounds_truth_m"] == [1500.0]

    def test_profundidade_via_location(self, validator):
        sig_data = {"parameters": {"leak_depth_m": 1500.0}}
        d_idx = int(np.argmin(np.abs(validator.well.depth_array - 1500.0)))
        predicoes = [{"event": True, "location": (0, d_idx)}]
        r = validator.medir_falsos_positivos(predicoes, sig_data)
        assert r["n_verdadeiras"] == 1
        assert r["taxa_falsos_positivos"] == 0.0

    def test_ground_truth_lista_e_recall_parcial(self, validator):
        sig_data = {"parameters": {"zone_depths_m": [1000.0, 2500.0]}}
        predicoes = [{"depth_m": 1002.0}]  # cobre só o primeiro gt
        r = validator.medir_falsos_positivos(predicoes, sig_data)
        assert r["taxa_recall"] == pytest.approx(0.5)
        assert r["taxa_falsos_positivos"] == 0.0

    def test_gt_ausente_valueerror(self, validator):
        sig_data = {"parameters": {"snr_db": 10.0}}
        with pytest.raises(ValueError, match="leak_depth_m"):
            validator.medir_falsos_positivos([{"depth_m": 1.0}], sig_data)

    def test_predicao_sem_profundidade_valueerror(self, validator):
        sig_data = {"parameters": {"leak_depth_m": 1500.0}}
        with pytest.raises(ValueError, match="depth_m"):
            validator.medir_falsos_positivos([{"event": True}], sig_data)

    def test_lista_vazia(self, validator):
        sig_data = {"parameters": {"leak_depth_m": 1500.0}}
        r = validator.medir_falsos_positivos([], sig_data)
        assert r["n_predicoes"] == 0
        assert r["taxa_falsos_positivos"] == 0.0


class TestCompararGuardaFisica:
    def _sig_data(self):
        return {"parameters": {"leak_depth_m": 1500.0}}

    def test_sem_guarda_so_antes(self, validator):
        predicoes = [{"event": True, "depth_m": 1500.0}]
        r = validator.comparar_guarda_fisica(predicoes, self._sig_data())
        assert r["depois"] is None
        assert r["n_rejeitadas_pela_guarda"] == 0
        assert r["reducao_falsos_positivos_pct"] is None
        assert r["antes"]["n_predicoes"] == 1

    def test_com_guarda_reduz_falsos_positivos(self, validator):
        dados = _patch_misto()
        # 1 verdadeira no evento coerente (aprovada) + 1 falsa em ruído (reprovada)
        predicoes = [
            {"event": True, "location": (55, 15), "depth_m": 1500.0},
            {"event": True, "location": (32, 48), "depth_m": 2000.0},
        ]
        r = validator.comparar_guarda_fisica(
            predicoes, self._sig_data(),
            guarda=GuardaFisica(), dados=dados, dt_s=DT_S, dz_m=DZ_M,
        )
        assert r["antes"]["n_falsos_positivos"] == 1
        assert r["depois"]["n_falsos_positivos"] == 0
        assert r["n_rejeitadas_pela_guarda"] == 1
        assert r["reducao_falsos_positivos_pct"] == pytest.approx(100.0)

    def test_fp_antes_zero_reducao_nan(self, validator):
        dados = _patch_misto()
        predicoes = [
            {"event": True, "location": (55, 15), "depth_m": 1500.0},
            {"event": True, "location": (32, 48), "depth_m": 1503.0},
        ]
        r = validator.comparar_guarda_fisica(
            predicoes, self._sig_data(),
            guarda=GuardaFisica(), dados=dados, dt_s=DT_S, dz_m=DZ_M,
        )
        assert r["antes"]["n_falsos_positivos"] == 0
        assert np.isnan(r["reducao_falsos_positivos_pct"])

    def test_guarda_sem_dados_valueerror(self, validator):
        with pytest.raises(ValueError, match="dados"):
            validator.comparar_guarda_fisica(
                [], self._sig_data(), guarda=GuardaFisica(), dt_s=DT_S, dz_m=DZ_M)

    def test_guarda_sem_dt_dz_valueerror(self, validator):
        with pytest.raises(ValueError, match="dt_s"):
            validator.comparar_guarda_fisica(
                [], self._sig_data(), guarda=GuardaFisica(),
                dados=_patch_misto())


class TestCalibracaoLua:
    def test_exemplo_calibra_guarda_fisica(self):
        lupa = pytest.importorskip("lupa")
        assert lupa is not None
        from alakoro.processing.calibration import (
            aplica_calibracao,
            carrega_calibracao_lua,
        )

        cal = carrega_calibracao_lua(str(EXEMPLO_LUA))
        guarda = GuardaFisica()
        aplicados = aplica_calibracao(guarda, cal)
        assert aplicados["velocidade_som_fibra_m_s"] == pytest.approx(5000.0)
        assert aplicados["velocidade_plausivel_max_m_s"] == pytest.approx(1500.0)
        assert aplicados["gradiente_termico_min_cpm"] == pytest.approx(0.015)
        assert aplicados["gradiente_termico_max_cpm"] == pytest.approx(0.045)
        assert aplicados["contraste_sigma_minimo"] == pytest.approx(2.0)
        assert aplicados["janela_canais"] == 10
        # nenhum atributo espúrio; classe intacta
        assert GuardaFisica.contraste_sigma_minimo == 2.0
        assert not hasattr(guarda, "limiar_delta_t_xf")


SECOES_NUMPY = ("Parameters", "Returns", "Raises", "Notes")


class TestDocstringsPhysicsGuard:
    def _doc(self, obj):
        texto = inspect.getdoc(obj) or ""
        assert texto.strip(), f"{obj!r} está sem docstring"
        return texto

    def test_secoes_numpy_sublinhado_exato(self):
        alvos = [GuardaFisica, GuardaFisica.avalia, GuardaFisica.filtrar]
        for alvo in alvos:
            texto = self._doc(alvo)
            linhas = texto.splitlines()
            for i, linha in enumerate(linhas[:-1]):
                if linha.strip() in SECOES_NUMPY:
                    assert linhas[i + 1].strip() == "-" * len(linha.strip()), (
                        f"{alvo.__qualname__}: sublinhado inválido em '{linha.strip()}'"
                    )

    def test_unidades_fisicas_documentadas(self):
        assert "m/s" in self._doc(GuardaFisica)
        assert "°C/m" in self._doc(GuardaFisica)
        texto_avalia = self._doc(GuardaFisica.avalia)
        assert "m/s" in texto_avalia and " s" in texto_avalia and "m" in texto_avalia
        texto_filtrar = self._doc(GuardaFisica.filtrar)
        assert " s" in texto_filtrar and "m" in texto_filtrar
        assert "°C/m" in texto_filtrar
