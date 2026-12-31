"""
Alakoro FiberSense — Guarda física pós-modelo da Fase 10 (ML híbrido físico-guidado)
Post-model physics gate for the physics-guided hybrid ML pipeline

Autor/Author: Luiz Paulo Colombiano
Licença/License: MIT

Camada Python sobre o gate físico C++20 `alakoro::ml_physics::avalia_predicao`
(binding `alakoro_core.avalia_predicao_fisica_d`): cada predição de evento é
confrontada com o patch onde foi detectada — velocidade aparente por correlação
cruzada entre canais vizinhos (limite absoluto: o som na fibra, ~5000 m/s),
gradiente térmico plausível [0.015, 0.045] °C/m (só para eventos térmicos) e
contraste local robusto (pico vs 1.4826·MAD do fundo) ≥ 2σ. Medidas
indeterminadas são NaN e **nunca** violações. Inclui fallback NumPy espelhado
(bit a bit nas medidas) quando a extensão compilada não está disponível; o
retorno é um dict padronizado independente do backend.

The Python layer over the C++20 post-model physics gate, with a mirrored NumPy
fallback and a backend-independent standardized dict.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

try:  # Fase 10 — núcleo C++20 ml_physics
    from alakoro_core import avalia_predicao_fisica_d as _cpp_avalia

    _CPP_FISICA_DISPONIVEL = True
except ImportError:  # pragma: no cover - extensão C++ opcional
    _cpp_avalia = None
    _CPP_FISICA_DISPONIVEL = False

# Nomes estáveis das restrições (mesma ordem do enum C++ RestricaoViolada).
_NOMES_RESTRICOES = ("VelocidadeSom", "VelocidadePlausivel", "GradienteTermico", "ContrasteLocal")

_EPS_STD = 1e-12
_CORR_MIN = 1e-6


def _valida_entrada(dados: np.ndarray, dt_s: float, dz_m: float, loc_t: int, loc_z: int, lim: Dict) -> np.ndarray:
    """Validações CL-01 (PT): dados 2D finitos, passos positivos e loc no domínio."""
    arr = np.asarray(dados, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("dados deve ser um array 2D (tempo, canal)")
    n_t, n_z = arr.shape
    if n_t < 2:
        raise ValueError(f"dados deve ter n_t >= 2 amostras temporais, got {n_t}")
    if n_z < 3:
        raise ValueError(f"dados deve ter n_z >= 3 canais, got {n_z}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("dados contém NaN ou Inf (CL-01: exigidas amostras finitas)")
    if not np.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"dt_s deve ser finito e > 0 [s], got {dt_s}")
    if not np.isfinite(dz_m) or dz_m <= 0.0:
        raise ValueError(f"dz_m deve ser finito e > 0 [m], got {dz_m}")
    if not (0 <= loc_t < n_t):
        raise ValueError(f"loc_t {loc_t} fora do domínio [0, {n_t})")
    if not (0 <= loc_z < n_z):
        raise ValueError(f"loc_z {loc_z} fora do domínio [0, {n_z})")
    if int(lim["janela_canais"]) < 2:
        raise ValueError("janela_canais deve ser >= 2 canais")
    for chave in (
        "velocidade_som_fibra_m_s",
        "velocidade_plausivel_max_m_s",
        "gradiente_termico_min_cpm",
        "gradiente_termico_max_cpm",
        "contraste_sigma_minimo",
    ):
        if not np.isfinite(lim[chave]) or lim[chave] < 0.0:
            raise ValueError(f"{chave} deve ser finito e não negativo, got {lim[chave]}")
    if not lim["velocidade_som_fibra_m_s"] > lim["velocidade_plausivel_max_m_s"] > 0.0:
        raise ValueError("velocidade_som_fibra_m_s deve ser maior que velocidade_plausivel_max_m_s > 0")
    if not 0.0 < lim["gradiente_termico_min_cpm"] < lim["gradiente_termico_max_cpm"]:
        raise ValueError("gradiente_termico_min_cpm deve estar em (0, gradiente_termico_max_cpm)")
    return arr


def _avalia_numpy(
    dados: np.ndarray, dt_s: float, dz_m: float, loc_t: int, loc_z: int, e_termica: bool, lim: Dict
) -> Dict:
    """
    Fallback NumPy espelhado do gate C++ (mesmas medidas, NaN e violações).

    Replica exatamente o contrato de `alakoro::ml_physics::avalia_predicao`:
    correlação cruzada demeanada normalizada por L·σa·σb (viés de sobreposição
    fixo, molde np.correlate full), diferenças centrais médias para o gradiente
    e contraste pico vs 1.4826·MAD do fundo excluída a amostra do pico.
    """
    dados = np.ascontiguousarray(dados, dtype=np.float64)
    n_t, n_z = dados.shape
    loc_t, loc_z = int(loc_t), int(loc_z)
    janela = int(lim["janela_canais"])

    violacoes: List[str] = []
    motivos: List[str] = []
    velocidade = np.nan
    gradiente = np.nan
    contraste = np.nan

    def registra(restricao: str, motivo: str) -> None:
        violacoes.append(restricao)
        motivos.append(motivo)

    # ─── 1. Velocidade aparente por correlação cruzada (sempre) ───
    if loc_z > 0 and loc_z + 1 < n_z:
        z_a, z_b = loc_z - 1, loc_z + 1
    elif loc_z > 0:
        z_a, z_b = n_z - 2, n_z - 1
    else:
        z_a, z_b = 0, 1
    w_t = min(janela, n_t // 4)
    t0 = loc_t - w_t if loc_t >= w_t else 0
    t1 = min(n_t - 1, loc_t + w_t)
    a = dados[t0 : t1 + 1, z_a] - dados[t0 : t1 + 1, z_a].mean()  # noqa: E203
    b = dados[t0 : t1 + 1, z_b] - dados[t0 : t1 + 1, z_b].mean()  # noqa: E203
    sa, sb = float(np.sqrt((a * a).sum())), float(np.sqrt((b * b).sum()))
    if sa > _EPS_STD and sb > _EPS_STD:
        L = t1 - t0 + 1
        norm = L * sa * sb
        melhor_corr, melhor_lag = -np.inf, 0
        for lag in range(-(L - 1), L):
            lap = L - abs(lag)
            i_lo = max(0, -lag)
            soma = float((a[i_lo : i_lo + lap] * b[i_lo + lag : i_lo + lag + lap]).sum())  # noqa: E203
            corr = soma / norm
            if corr > melhor_corr:
                melhor_corr, melhor_lag = corr, lag
        # lag 0 (evento estático) ou correlação ~0: indeterminado, sem violação.
        if melhor_lag != 0 and melhor_corr > _CORR_MIN:
            velocidade = (1.0 if melhor_lag > 0 else -1.0) * dz_m / (dt_s * abs(melhor_lag))
            modulo = abs(velocidade)
            if modulo > lim["velocidade_som_fibra_m_s"]:
                registra(
                    "VelocidadeSom",
                    f"velocidade aparente {modulo} m/s excede o som na fibra "
                    f"({lim['velocidade_som_fibra_m_s']} m/s)",
                )
            elif modulo > lim["velocidade_plausivel_max_m_s"]:
                registra(
                    "VelocidadePlausivel",
                    f"velocidade aparente {modulo} m/s acima do plausível para "
                    f"eventos de poço ({lim['velocidade_plausivel_max_m_s']} m/s)",
                )

    # ─── Janela espacial comum (gradiente e contraste) ───
    z_lo = loc_z - janela if loc_z >= janela else 0
    z_hi = min(n_z - 1, loc_z + janela)

    # ─── 2. Gradiente térmico (apenas e_termica) ───
    if e_termica:
        soma, cnt = 0.0, 0
        for z in range(z_lo, z_hi + 1):
            if 1 <= z < n_z - 1:
                soma += (dados[loc_t, z + 1] - dados[loc_t, z - 1]) / (2.0 * dz_m)
                cnt += 1
        gradiente = soma / cnt if cnt > 0 else np.nan
        if (
            not np.isfinite(gradiente)
            or abs(gradiente) < lim["gradiente_termico_min_cpm"]
            or abs(gradiente) > lim["gradiente_termico_max_cpm"]
        ):
            registra(
                "GradienteTermico",
                f"gradiente térmico local {gradiente} °C/m fora da faixa "
                f"geotérmica plausível [{lim['gradiente_termico_min_cpm']}, "
                f"{lim['gradiente_termico_max_cpm']}] °C/m",
            )

    # ─── 3. Contraste local (sempre) ───
    janela_vals = dados[loc_t, z_lo : z_hi + 1]  # noqa: E203
    idx_pico = int(np.argmax(np.abs(janela_vals)))
    pico = float(np.abs(janela_vals[idx_pico]))
    fundo = np.delete(janela_vals, idx_pico)
    med = float(np.median(fundo))
    sigma = float(1.4826 * np.median(np.abs(fundo - med)))
    if np.isfinite(sigma) and sigma > 0.0:
        contraste = pico / sigma
    elif pico > 0.0:
        contraste = np.inf  # pico em zona morta: fundo sem dispersão
    else:
        contraste = 0.0  # janela uniformemente nula: sem evidência
    if np.isfinite(contraste) and contraste < lim["contraste_sigma_minimo"]:
        registra(
            "ContrasteLocal",
            f"contraste local {contraste} σ abaixo do mínimo "
            f"{lim['contraste_sigma_minimo']} σ (evento sem evidência local)",
        )

    return {
        "aprovada": len(violacoes) == 0,
        "velocidade_aparente_m_s": float(velocidade),
        "gradiente_local_cpm": float(gradiente),
        "contraste_sigma": float(contraste),
        "violacoes": violacoes,
        "motivos": motivos,
        "backend": "numpy",
    }


class GuardaFisica:
    """Gate físico pós-modelo: a física dispõe sobre cada predição do ML.

    Envolve o núcleo C++20 `alakoro::ml_physics::avalia_predicao` (binding
    `alakoro_core.avalia_predicao_fisica_d`) com fallback NumPy espelhado.
    O modelo propõe (tipo, localização, confiança); a guarda mede velocidade
    aparente, gradiente térmico e contraste local no patch e **informa** o
    veredito — quem decide o que fazer com a predição é o consumidor (a guarda
    nunca altera a confiança nem o rótulo do modelo).

    Os limiares são atributos de classe em português (domínio da calibração),
    podendo ser sobrescritos por instância — inclusive via
    `alakoro.processing.calibration.aplica_calibracao` com um dict vindo de
    `carrega_calibracao_lua` (ex.: `examples/calibracao_ml_hibrido.lua`, CL-12).
    / Post-model physics gate wrapping the C++20 core with a NumPy fallback;
    thresholds are class attributes, overridable per instance (Lua calibration).

    Atributos / Attributes (calibráveis / calibratable):
    velocidade_som_fibra_m_s : float
        Rejeição absoluta: |v aparente| nunca excede o som na fibra [m/s].
    velocidade_plausivel_max_m_s : float
        Limite plausível para eventos de poço [m/s].
    gradiente_termico_min_cpm : float
        Piso da faixa geotérmica plausível [°C/m].
    gradiente_termico_max_cpm : float
        Teto da faixa geotérmica plausível [°C/m].
    contraste_sigma_minimo : float
        Contraste local mínimo do pico vs o fundo robusto [σ, adimensional].
    janela_canais : int
        Meia-janela espacial (canais) do gradiente/contraste e janela temporal
        da correlação [amostra/canal].
    """

    velocidade_som_fibra_m_s: float = 5000.0  # m/s (rejeição absoluta)
    velocidade_plausivel_max_m_s: float = 1500.0  # m/s (limite plausível de poço)
    gradiente_termico_min_cpm: float = 0.015  # °C/m (faixa geotérmica)
    gradiente_termico_max_cpm: float = 0.045  # °C/m (faixa geotérmica)
    contraste_sigma_minimo: float = 2.0  # σ robustos (pico vs MAD)
    janela_canais: int = 10  # canais (≥ 2)

    def _limiares(self) -> Dict:
        """Monta o dict de limiares a partir dos atributos (instância vence classe)."""
        return {
            "velocidade_som_fibra_m_s": float(self.velocidade_som_fibra_m_s),
            "velocidade_plausivel_max_m_s": float(self.velocidade_plausivel_max_m_s),
            "gradiente_termico_min_cpm": float(self.gradiente_termico_min_cpm),
            "gradiente_termico_max_cpm": float(self.gradiente_termico_max_cpm),
            "contraste_sigma_minimo": float(self.contraste_sigma_minimo),
            "janela_canais": int(self.janela_canais),
        }

    def avalia(self, predicao: Dict, dados: np.ndarray, dt_s: float, dz_m: float, e_termica: bool = False) -> Dict:
        """Avalia uma predição contra o patch onde foi detectada.

        Extrai `(loc_t, loc_z)` de `predicao["location"]` (índices de amostra
        tempo/canal), monta o dict de limiares dos atributos da guarda e delega
        ao núcleo C++20 ou ao fallback NumPy espelhado. Medidas indeterminadas
        (evento estático, correlação ~0, evento não térmico) são NaN e **nunca**
        viram violação.

        Parameters
        ----------
        predicao : dict
            Predição com `"location": (t_index, d_index)` em índices de amostra
            (contrato de `predict_event`).
        dados : np.ndarray
            Patch 2D `(n_times, n_channels)` onde a predição foi detectada,
            todas as amostras finitas (CL-01).
        dt_s : float
            Passo temporal dos dados [ s].
        dz_m : float
            Espaçamento entre canais [m].
        e_termica : bool, opcional
            `True` = evento térmico: mede o gradiente térmico local e permite a
            violação `GradienteTermico`. Padrão `False`.

        Returns
        -------
        dict
            `{"aprovada": bool, "velocidade_aparente_m_s": float em m/s (NaN se
            indeterminada), "gradiente_local_cpm": float em °C/m (NaN se não
            térmico), "contraste_sigma": float em σ robustos, "violacoes":
            [nomes], "motivos": [PT], "backend": "cpp" | "numpy"}`.

        Raises
        ------
        ValueError
            Se dados não forem 2D finitos com `n_t >= 2`, `n_z >= 3`,
            `dt_s`/`dz_m` não positivos, `location` fora do domínio ou limiares
            inconsistentes (CL-01, mensagens PT).
        KeyError
            Se `predicao` não contiver a chave `"location"`.
        """
        if "location" not in predicao:
            raise KeyError(
                'predicao deve conter "location": (t_index, d_index) em índices '
                "de amostra (contrato de predict_event)"
            )
        loc_t, loc_z = predicao["location"]
        lim = self._limiares()
        arr = _valida_entrada(dados, float(dt_s), float(dz_m), int(loc_t), int(loc_z), lim)

        if _CPP_FISICA_DISPONIVEL:
            out = dict(
                _cpp_avalia(
                    np.ascontiguousarray(arr, dtype=np.float64),
                    float(dt_s),
                    float(dz_m),
                    int(loc_t),
                    int(loc_z),
                    bool(e_termica),
                    lim,
                )
            )
            out["backend"] = "cpp"
            return out
        return _avalia_numpy(arr, float(dt_s), float(dz_m), int(loc_t), int(loc_z), bool(e_termica), lim)

    def filtrar(
        self, predicoes: List[Dict], dados: np.ndarray, dt_s: float, dz_m: float, e_termica: bool = False
    ) -> Dict:
        """Separa predições de evento em aceitas/rejeitadas pela física.

        Aplica `avalia` em cada predição com `predicao["event"] == True` (as
        demais são ignoradas — sem localização, não há o que medir). Cada
        predição avaliada ganha a chave `"veredito_fisico"` com o dict do
        veredito; o rótulo `"event"` original **não** é alterado (a guarda
        informa, o consumidor decide).

        Parameters
        ----------
        predicoes : list of dict
            Predições no contrato de `predict_event` (chaves `"event"` e,
            quando `event=True`, `"location"`).
        dados : np.ndarray
            Patch 2D `(n_times, n_channels)` comum onde as predições foram
            detectadas, amostras finitas.
        dt_s : float
            Passo temporal dos dados [ s].
        dz_m : float
            Espaçamento entre canais [m].
        e_termica : bool, opcional
            `True` = eventos térmicos (ativa a verificação de gradiente
            [°C/m]). Padrão `False`.

        Returns
        -------
        dict
            `{"aceitas": [predições aprovadas com "veredito_fisico"],
            "rejeitadas": [predições reprovadas com "veredito_fisico"],
            "n_predicoes": int (eventos avaliados), "n_rejeitadas": int}`.
        """
        aceitas: List[Dict] = []
        rejeitadas: List[Dict] = []
        for predicao in predicoes:
            if not predicao.get("event"):
                continue
            veredito = self.avalia(predicao, dados, dt_s, dz_m, e_termica=e_termica)
            predicao = dict(predicao)
            predicao["veredito_fisico"] = veredito
            if veredito["aprovada"]:
                aceitas.append(predicao)
            else:
                rejeitadas.append(predicao)
        return {
            "aceitas": aceitas,
            "rejeitadas": rejeitadas,
            "n_predicoes": len(aceitas) + len(rejeitadas),
            "n_rejeitadas": len(rejeitadas),
        }


__all__ = ["GuardaFisica"]
