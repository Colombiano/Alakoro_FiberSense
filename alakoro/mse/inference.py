"""
Alakoro FiberSense — Motor de Inferência MSE
MSE Inference Engine

Regras determinísticas sobre os arrays DTS/DSS/DAS que emitem eventos
semânticos da ontologia (alakoro.ontology.events):

- DSS: pico de deformação por proeminência sobre baseline robusto (MAD)
  em posição fixa -> PropagacaoFissuraEvento (com taxa de creep);
- DSS: gradiente espacial sustentado da taxa temporal de deformação
  (polyfit robusto sobre série median-filtrada) -> RecalqueEvento;
- DSS + DTS: correlação do residual na fissura com ΔT (inclinação na
  faixa do CTE da alvenaria, 2–12 µε/K) -> AberturaFissuraTermicaEvento;
- DAS: envoltória de Hilbert + STA/LTA na banda 50–500 Hz ->
  EventoAcusticoFissura (maior confiança com degrau residual);
- DAS: deriva da frequência fundamental (Welch no primeiro vs último
  terço da série) -> DanoModalEvento;
- DTS: mediana temporal + mediana móvel espacial -> offset local
  persistente -> AnomaliaTermicaEvento;
- Correção térmica do DSS pela cross-sensibilidade Brillouin
  (≈ 20 µε/°C) usando o DTS como referência.

Passo final de fusão multimodal: eventos de classes distintas e de
modalidades de sensor distintas convergindo para a mesma posição
(raio RAIO_FUSAO_M) recebem o mesmo `correlation_id` e elevam a
confiança do evento de fissura — corroboração por mecanismos físicos
independentes (abertura em strain DSS + emissão acústica mecânica DAS
+ ponte térmica DTS) reduz falsos positivos de qualquer regra isolada.

Robustez NaN/Inf (espírito do achado CL-01 da auditoria legada):
arrays são validados em 2D (ValueError claro), valores Inf são
convertidos para NaN na entrada de `inferir`, e todas as regras usam
estatísticas nan-safe (np.nanmedian/np.nanmax/np.nanmean). Canais
totalmente NaN são ignorados silenciosamente (sem crash e sem evento
fantasma); eventos das demais posições permanecem intactos.

Deterministic rules over DTS/DSS/DAS arrays that emit semantic ontology
events: DSS strain-peak prominence with creep rate, DSS sustained
settlement-gradient rates, DSS thermal crack-opening correlation,
DAS Hilbert envelope + STA/LTA, DAS modal-frequency drift (modal
damage), DTS persistent local offset, Brillouin thermal correction,
and a final multimodal fusion pass that shares `correlation_id` among
cross-modality events converging at the same position.
"""

import uuid
import warnings
from contextlib import contextmanager
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from ..ontology.events import (
    AberturaFissuraTermicaEvento,
    AnomaliaTermicaEvento,
    DanoModalEvento,
    Event,
    EventoAcusticoFissura,
    PropagacaoFissuraEvento,
    RecalqueEvento,
)
from .hygrothermal import DecomposicaoDSS, decompoe_deformacao_dss
from .materials import resolver_material
from .signatures import OMEGA_DIURNO_RAD_S, RAZAO_OMEGA_ANUAL, funcao_nucleo_mse
from .structures import ConfigAquisicaoMSE, GeometriaEstrutura

_SEGUNDOS_POR_DIA: float = 86400.0


@contextmanager
def _sem_avisos_nan():
    """Suprime RuntimeWarnings de agregações nan-safe (fatias all-NaN) /
    Suppresses RuntimeWarnings from nan-safe aggregations (all-NaN slices).

    Canais totalmente inválidos são cenário de uso legítimo (CL-01): as
    regras os ignoram silenciosamente em vez de inundar o usuário com
    avisos de bibliotecas NumPy/SciPy.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


class MotorInferenciaMSE:
    """Motor de inferência determinística para MSE / Deterministic SHM inference engine.

    Parameters
    ----------
    geometria : GeometriaEstrutura, opcional
        Geometria usada para converter índices de posição em metros e resolver
        material/orientação por trecho (alvenaria vs. madeira).
    acq : ConfigAquisicaoMSE, opcional
        Configuração de aquisição (taxas, passo espacial).
    passo_espacial_m : float, opcional
        Passo espacial (m) usado quando não há geometria.

    Notes
    -----
    Quando `dts` e `dss` são fornecidos juntos a `inferir`, o DSS é
    primeiramente corrigido pela cross-sensibilidade térmica Brillouin
    (regra `corrige_temperatura_dss`), pois o strain aparente de 20 µε/°C
    mascararia a proeminência da fissura. A regressão térmica da abertura
    usa o residual *após* a correção: a inclinação remanescente na faixa
    do CTE (2–12 µε/K) isola a abertura real da fissura do strain
    aparente do cabo.

    Para estruturas de madeira (ou mistas alvenaria+madeira), `inferir` aceita
    `ur_pct` (umidade relativa) e `material`/`orientacao`: nesse modo,
    `decompoe_deformacao_dss` remove a higroexpansão da madeira antes das
    regras de fissura e recalque (Anaf et al., 2020; Glass & Zelinka, 2021).
    Para DAS, `JANELA_ESPACIAL_AE_M` ativa STA/LTA por janela espacial local
    (evita diluir eventos em vigas discretas) e a análise modal exige pico
    espectral confiável (SNR ≥ `SNR_MIN_PICO_MODAL_DB` e estabilidade entre
    sub-janelas), rejeitando ruído quando a frequência real está fora da banda.

    A fusão multimodal final (`_fundir_multimodal`) eleva a confiança de
    eventos de fissura corroborados por modalidades independentes: o
    mesmo mecanismo físico (fissura ativa) deixa assinaturas coerentes no
    strain (DSS), na acústica (DAS) e na temperatura (DTS); a convergência
    espacial dentro de RAIO_FUSAO_M é evidência independente e por isso
    eleva `confidence` para ≥ 0.9, `severity` para "High" e compartilha
    um `correlation_id` entre os eventos do grupo.
    """

    LIMIAR_EXCESSO_PICO_UE: float = 100.0
    LIMIAR_OFFSET_TERMICO_K: float = 1.5
    FATOR_MAD: float = 8.0
    JANELA_STA_S: float = 0.2
    JANELA_LTA_S: float = 5.0
    LIMIAR_STA_LTA: float = 3.0
    LIMIAR_DEGRAU_UE: float = 20.0
    FAIXA_DAS_HZ: Tuple[float, float] = (50.0, 500.0)
    # AE em vigas discretas de madeira: None = média global legada; float = largura [m]
    JANELA_ESPACIAL_AE_M: Optional[float] = None
    FILTRAR_BANDA_DAS: bool = False
    # Recalque diferencial: gradiente sustentado de taxa (µε/dia)
    LIMIAR_RECALQUE_UE_DIA: float = 2.0
    FATOR_MAD_REC: float = 3.0
    # Piso de recalque em trechos de madeira (creep mecanossorptivo, Eurocode 5)
    LIMIAR_RECALQUE_MADEIRA_UE_DIA: float = 10.0
    CORRELACAO_MAX_UR_RECALQUE: float = 0.5
    # Abertura térmica de fissura: inclinação na faixa do CTE da alvenaria
    CORRELACAO_TERMICA_MIN: float = 0.6
    CTE_MIN_UE_K: float = 1.0
    CTE_MAX_UE_K: float = 12.0
    CTE_MAX_MADEIRA_TRANSV_UE_K: float = 60.0
    # Decomposição higroscópica (madeira)
    TAU_HIGRO_PADRAO_S: float = 12.0 * 3600.0
    BETA_UR_MAX: float = 800.0
    # Dano modal: deriva da frequência fundamental (torres/naves históricas)
    FAIXA_MODAL_HZ: Tuple[float, float] = (0.5, 10.0)
    LIMIAR_DESVIO_MODAL_PCT: float = 1.0
    JANELA_WELCH_MODAL_S: float = 60.0
    JANELA_MODAL_M: Optional[Tuple[float, float]] = None
    SNR_MIN_PICO_MODAL_DB: float = 12.0
    # Fusão multimodal por corroboração espacial
    RAIO_FUSAO_M: float = 2.0

    def __init__(
        self,
        geometria: Optional[GeometriaEstrutura] = None,
        acq: Optional[ConfigAquisicaoMSE] = None,
        passo_espacial_m: Optional[float] = None,
    ):
        self.geometria = geometria
        self.acq = acq
        if passo_espacial_m is None and acq is not None:
            passo_espacial_m = acq.passo_espacial_m
        self.passo_espacial_m = float(passo_espacial_m or 0.25)

    # ─────────────────────────────────────────────────────────
    # API PRINCIPAL / MAIN API
    # ─────────────────────────────────────────────────────────

    def inferir(
        self,
        dts: Optional[np.ndarray] = None,
        dss: Optional[np.ndarray] = None,
        das: Optional[np.ndarray] = None,
        fs_das_hz: Optional[float] = None,
        fs_dss_hz: Optional[float] = None,
        ur_pct: Optional[np.ndarray] = None,
        material: Optional[str] = None,
        orientacao: str = "longitudinal",
        beta_ue_rh: Optional[float] = None,
        tau_higro_s: Optional[float] = None,
    ) -> List[Event]:
        """Executa as regras de inferência sobre as modalidades disponíveis.

        Parameters
        ----------
        dts : np.ndarray, opcional
            Campo DTS (n_t, n_z) em °C.
        dss : np.ndarray, opcional
            Campo DSS (n_t, n_z) em µε.
        das : np.ndarray, opcional
            Campo DAS (n_t, n_z) em µε.
        fs_das_hz : float, opcional
            Taxa de amostragem do DAS (Hz). Default: da configuração ou 1000 Hz.
        fs_dss_hz : float, opcional
            Taxa de amostragem do DSS (Hz). Default: da configuração ou 1/60 Hz.
        ur_pct : np.ndarray, opcional
            Umidade relativa ambiente [%] 1D `(n_t,)` ou 2D `(n_t, n_z)`. Quando
            fornecida em estrutura de madeira, ativa a remoção da higroexpansão
            antes das regras de fissura e recalque.
        material : str, opcional
            Material global (ex.: 'madeira_tropical'). Se None, resolve por trecho
            a partir de `self.geometria` (default 'tijolo').
        orientacao : str
            Orientação da fibra em relação aos veios ('longitudinal' padrão).
        beta_ue_rh : float, opcional
            Ganho higroscópico fixo [µε/%UR]; None estima por regressão conjunta.

        Returns
        -------
        list[Event]
            Eventos da ontologia com posições em metros; eventos corroborados
            por modalidades distintas na mesma posição compartilham `correlation_id`.

        Notes
        -----
        Arrays devem ser 2D (n_t, n_z); caso contrário levanta ValueError.
        Valores Inf são convertidos para NaN e tratados como dados ausentes.
        """
        eventos: List[Event] = []
        if dss is not None:
            dss = self._sanitizar("dss", dss)
            dss_bruto = dss  # antes da correção térmica: usado na regressão de abertura
            fs_dss = float(fs_dss_hz or (self.acq.fs_dss_hz if self.acq is not None else 1.0 / 60.0))
            dts_dss: Optional[np.ndarray] = None
            if dts is not None:
                dts_dss = self._interpolar_para_eixo(self._sanitizar("dts", dts), dss.shape[0])
            materiais = self._resolver_materiais(dss.shape[1], material)
            tem_madeira = any(resolver_material(m, usar_cpp=False).is_ortotropico for m in materiais)
            if ur_pct is not None or tem_madeira:
                dec = self.decompoe_dss(
                    dss,
                    dts=dts_dss,
                    ur_pct=ur_pct,
                    fs_dss_hz=fs_dss,
                    material=materiais,
                    orientacao=orientacao,
                    beta_ue_rh=beta_ue_rh,
                    tau_higro_s=tau_higro_s,
                )
                eventos.extend(
                    self._detectar_fissura_dss(
                        dec.mecanico_ue,
                        fs_dss,
                        dts=dts_dss,
                        dss_bruto=dss_bruto,
                        materiais=materiais,
                    )
                )
                eventos.extend(
                    self._detectar_recalque(
                        dec.mecanico_ue,
                        fs_dss,
                        materiais=materiais,
                        ur_bruto=ur_pct,
                    )
                )
            else:
                if dts_dss is not None:
                    dss, _ = self.corrige_temperatura_dss(dss, dts_dss)
                eventos.extend(self._detectar_fissura_dss(dss, fs_dss, dts=dts_dss, dss_bruto=dss_bruto))
                eventos.extend(self._detectar_recalque(dss, fs_dss))
        if das is not None:
            das = self._sanitizar("das", das)
            fs = float(fs_das_hz or (self.acq.fs_das_hz if self.acq is not None else 1000.0))
            eventos.extend(self._detectar_emissao_acustica(das, fs))
            eventos.extend(self._detectar_dano_modal(das, fs))
        if dts is not None:
            dts = self._sanitizar("dts", dts)
            eventos.extend(self._detectar_anomalia_termica(dts))
        self._fundir_multimodal(eventos)
        return eventos

    def _resolver_materiais(self, n_z: int, material: Optional[object]) -> List[str]:
        """Resolve o material por canal a partir do argumento (str ou lista) ou da geometria."""
        if material is not None:
            if isinstance(material, str):
                return [material] * n_z
            lista = list(material)  # type: ignore[arg-type]
            if len(lista) != n_z:
                raise ValueError(f"material por canal deve ter {n_z} elementos; recebido {len(lista)}")
            return lista
        if self.geometria is not None:
            return self.geometria.material_em(self._posicoes(n_z))
        return ["tijolo"] * n_z

    def decompoe_dss(
        self,
        dss: np.ndarray,
        dts: Optional[np.ndarray] = None,
        ur_pct: Optional[np.ndarray] = None,
        fs_dss_hz: Optional[float] = None,
        material: Optional[object] = None,
        orientacao: str = "longitudinal",
        beta_ue_rh: Optional[float] = None,
        tau_higro_s: Optional[float] = None,
    ) -> DecomposicaoDSS:
        """Decompõe DSS em ε_cabo_termico + ε_higroscopico + ε_mecanico.

        Usa os materiais/orientações da geometria quando não especificados.
        `tau_higro_s` sobrescreve `TAU_HIGRO_PADRAO_S` quando informado.
        Retorna `DecomposicaoDSS` (ver `alakoro.mse.hygrothermal`).
        """
        dss = self._sanitizar("dss", dss)
        n_z = dss.shape[1]
        fs_dss = float(fs_dss_hz or (self.acq.fs_dss_hz if self.acq is not None else 1.0 / 60.0))
        materiais = self._resolver_materiais(n_z, material)
        if material is None and self.geometria is not None and orientacao == "longitudinal":
            orientacoes = self.geometria.orientacao_em(self._posicoes(n_z))
        else:
            orientacoes = [orientacao] * n_z
        tau = float(tau_higro_s) if tau_higro_s is not None else float(self.TAU_HIGRO_PADRAO_S)
        dts_dss = None
        if dts is not None:
            dts_arr = np.asarray(dts, dtype=float)
            if dts_arr.ndim == 2 and dts_arr.shape[1] != n_z:
                raise ValueError("dts e dss devem ter o mesmo número de canais")
            dts_dss = self._interpolar_para_eixo(self._sanitizar("dts", dts_arr), dss.shape[0])
        return decompoe_deformacao_dss(
            dss,
            dts=dts_dss,
            ur_pct=ur_pct,
            material=materiais,
            orientacao=orientacoes,
            tau_higro_s=tau,
            fs_dss_hz=fs_dss,
            beta_ue_rh=beta_ue_rh,
            beta_ur_max=self.BETA_UR_MAX,
        )

    def corrige_temperatura_dss(
        self, dss: np.ndarray, dts: np.ndarray, coef: float = 20e-6
    ) -> Tuple[np.ndarray, float]:
        """Remove o strain aparente térmico do DSS (cross-sensibilidade Brillouin) /
        Removes apparent thermal strain from DSS (Brillouin cross-sensitivity).

        Subtrai `coef · ΔT` (em µε) de todo o traço, usando o DTS como
        referência de temperatura: ΔT(t, z) = dts(t, z) − nanmediana_z(dts).
        Assume-se que o DTS cubra ciclos térmicos completos (ou que já
        esteja referenciado à linha de base), de modo que a mediana
        temporal aproxime a temperatura de referência por posição.

        Tolerante a NaN: posições com dados ausentes propagam NaN apenas
        localmente; o residual (MAD global) usa estatísticas nan-safe.
        """
        dss = np.asarray(dss, dtype=float)
        dts = np.asarray(dts, dtype=float)
        if dss.ndim != 2 or dts.ndim != 2:
            raise ValueError("dss e dts devem ser 2D (n_t, n_z)")
        if dts.shape[0] != dss.shape[0]:
            dts = self._interpolar_para_eixo(dts, dss.shape[0])
        with _sem_avisos_nan():
            delta_t = dts - np.nanmedian(dts, axis=0, keepdims=True)
            corrigido = dss - coef * delta_t * 1e6
            residual = float(1.4826 * np.nanmedian(np.abs(corrigido - np.nanmedian(corrigido))))
        return corrigido, residual

    # ─────────────────────────────────────────────────────────
    # REGRAS POR MODALIDADE / PER-MODALITY RULES
    # ─────────────────────────────────────────────────────────

    def _detectar_fissura_dss(
        self,
        dss: np.ndarray,
        fs_dss_hz: float,
        dts: Optional[np.ndarray] = None,
        dss_bruto: Optional[np.ndarray] = None,
        materiais: Optional[List[str]] = None,
    ) -> List[Event]:
        """Pico de deformação por proeminência espacial sobre baseline robusto /
        Strain peak by spatial prominence over a robust baseline.

        A proeminência de cada posição é medida contra a mediana espacial
        da energia residual (|dss − mediana temporal|), o que torna a regra
        imune a componentes térmicas uniformes ao longo da fibra. Em cada
        pico: (i) estima a taxa de creep (ajuste linear com o harmônico
        diário em conjunto, `_taxa_coluna_ue_dia`, µε/dia) para o
        `PropagacaoFissuraEvento`; (ii) se `dts` foi fornecido, regressão
        do residual vs ΔT local — correlação > 0.6 e inclinação no CTE da
        alvenaria (2–12 µε/K) caracterizam abertura térmica da fissura
        (`AberturaFissuraTermicaEvento`).

        A regressão térmica roda sobre o residual *espacialmente
        diferencial* do DSS bruto (mediana espacial por instante removida):
        o strain aparente do cabo é uniforme ao longo da fibra e se anula
        na diferenciação, restando apenas a abertura real da fissura —
        robusto mesmo quando o coeficiente de correção Brillouin é
        impreciso (é exatamente o papel da fibra de referência folgada).
        """
        n_t, n_z = dss.shape
        with _sem_avisos_nan():
            residuo = dss - np.nanmedian(dss, axis=0, keepdims=True)
            # Duas morfologias de fissura: (i) dinâmica — energia do residual
            # temporal (creep, abertura térmica, episódios); (ii) estática —
            # proeminência espacial do nível DC (degrau permanente de abertura,
            # a assinatura clássica de fissura em Brillouin). A máscara pega o
            # máximo das duas, para não perder degraus sem dinâmica temporal.
            energia_temporal = np.nanmax(np.abs(residuo), axis=0)
            nivel_dc = np.nanmedian(dss, axis=0)
            nivel_dc = nivel_dc - np.nanmedian(nivel_dc)
            energia = np.maximum(energia_temporal, np.abs(nivel_dc))
        fundo = float(np.nanmedian(energia))
        escala = float(1.4826 * np.nanmedian(np.abs(energia - fundo)))
        limiar = max(self.LIMIAR_EXCESSO_PICO_UE, self.FATOR_MAD * escala)
        posicoes = self._posicoes(n_z)
        if materiais is not None:
            # Em modo madeira/misto, `dss` já teve a higroexpansão removida.
            base_termica = dss
        else:
            base_termica = dss_bruto if dss_bruto is not None else dss
        with _sem_avisos_nan():
            residuo_espacial = base_termica - np.nanmedian(base_termica, axis=1, keepdims=True)
        eventos: List[Event] = []
        for grupo in self._grupos_contiguos(np.where(energia - fundo > limiar)[0]):
            i_pk = grupo[int(np.nanargmax(energia[grupo]))]
            excesso = float(energia[i_pk] - fundo)
            taxa = self._taxa_coluna_ue_dia(residuo[:, i_pk], fs_dss_hz)
            abertura = float(max(np.nanmax(np.abs(residuo[:, i_pk])), abs(float(nivel_dc[i_pk]))))
            eventos.append(
                PropagacaoFissuraEvento(
                    posicao_fissura_m=float(posicoes[i_pk]),
                    abertura_ue=abertura,
                    taxa_ue_dia=taxa,
                    confidence=float(min(0.99, 0.5 + excesso / (2.0 * limiar))),
                    severity="High" if excesso > 2.0 * limiar else "Medium",
                )
            )
            if dts is not None:
                cte_max = None
                if materiais is not None and resolver_material(materiais[i_pk], usar_cpp=False).is_ortotropico:
                    cte_max = max(self.CTE_MAX_UE_K, self.CTE_MAX_MADEIRA_TRANSV_UE_K)
                evento_termico = self._abertura_termica(
                    residuo_espacial[:, i_pk], dts[:, i_pk], float(posicoes[i_pk]), cte_max_ue_k=cte_max
                )
                if evento_termico is not None:
                    eventos.append(evento_termico)
        return eventos

    def _detectar_recalque(
        self,
        dss: np.ndarray,
        fs_dss_hz: float,
        materiais: Optional[List[str]] = None,
        ur_bruto: Optional[np.ndarray] = None,
    ) -> List[RecalqueEvento]:
        """Recalque diferencial: gradiente espacial sustentado da taxa de deformação.

        Para cada posição, a taxa temporal (µε/dia) é estimada por ajuste
        linear com o harmônico diário em conjunto. O padrão de recalque é um
        gradiente espacial sustentado — posições cuja taxa se afasta da
        mediana global por mais que max(piso_material, 3·MAD) são sinalizadas.
        Em trechos de madeira aplica-se `LIMIAR_RECALQUE_MADEIRA_UE_DIA` e,
        se `ur_bruto` estiver disponível, rejeita-se taxas explicadas pela UR.
        """
        n_z = dss.shape[1]
        if n_z < 5:
            return []
        taxas = self._taxas_posicoes_ue_dia(dss, fs_dss_hz)
        validas = np.isfinite(taxas)
        if int(validas.sum()) < 5:
            return []
        with _sem_avisos_nan():
            mediana = float(np.nanmedian(taxas))
            eixo = np.arange(n_z, dtype=float)
            preenchido = taxas.copy()
            preenchido[~validas] = np.interp(eixo[~validas], eixo[validas], taxas[validas])
            janela = max(5, ((n_z // 5) | 1))
            local = median_filter(preenchido, size=janela, mode="nearest")
            desvios = preenchido - local
            mad = float(1.4826 * np.nanmedian(np.abs(desvios - np.nanmedian(desvios))))
            suavizado = np.convolve(preenchido, np.ones(5) / 5.0, mode="same")
        limiar = max(self.LIMIAR_RECALQUE_UE_DIA, self.FATOR_MAD_REC * mad)
        with np.errstate(invalid="ignore"):
            excesso = np.where(validas, np.abs(suavizado - mediana), 0.0)
        if materiais is None:
            limiares_z = np.full(n_z, limiar)
        else:
            pisos = np.array(
                [
                    (
                        self.LIMIAR_RECALQUE_MADEIRA_UE_DIA
                        if resolver_material(m, usar_cpp=False).is_ortotropico
                        else self.LIMIAR_RECALQUE_UE_DIA
                    )
                    for m in materiais
                ]
            )
            limiares_z = np.maximum(limiar, np.maximum(pisos, self.FATOR_MAD_REC * mad))
        posicoes = self._posicoes(n_z)
        eventos = []
        grupos = self._grupos_com_fenda(self._grupos_contiguos(np.where(excesso > limiares_z)[0]), fenda_max=3)
        ur_2d = self._prepara_ur_para_correlacao(ur_bruto, dss.shape) if ur_bruto is not None else None
        for grupo in grupos:
            i_pk = grupo[int(np.argmax(excesso[grupo]))]
            if ur_2d is not None and self._taxa_explicada_por_ur(dss, ur_2d, i_pk, excesso[i_pk], limiares_z[i_pk]):
                continue
            limiar_i = float(limiares_z[i_pk])
            eventos.append(
                RecalqueEvento(
                    posicao_m=float(posicoes[i_pk]),
                    taxa_ue_dia=float(suavizado[i_pk]),
                    confidence=float(min(0.99, 0.5 + excesso[i_pk] / (2.0 * limiar_i))),
                    severity="High" if excesso[i_pk] > 2.0 * limiar_i else "Medium",
                )
            )
        return eventos

    @staticmethod
    def _prepara_ur_para_correlacao(ur_bruto: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """Normaliza UR 1D/2D para `(n_t, n_z)` para checagem de correlação."""
        ur = np.asarray(ur_bruto, dtype=float)
        n_t, n_z = shape
        if ur.ndim == 1:
            if ur.shape[0] != n_t:
                ur = np.interp(np.linspace(0, 1, n_t), np.linspace(0, 1, ur.shape[0]), ur)
            return ur[:, None] * np.ones((1, n_z))
        return ur

    def _taxa_explicada_por_ur(
        self, dss_mec: np.ndarray, ur_2d: np.ndarray, i_pk: int, excesso: float, limiar: float
    ) -> bool:
        """Verifica se a taxa candidata a recalque ainda correlaciona com a UR ambiente."""
        if i_pk >= ur_2d.shape[1] or excesso > 2.0 * limiar:
            return False
        x = ur_2d[:, i_pk]
        y = dss_mec[:, i_pk]
        valido = np.isfinite(x) & np.isfinite(y)
        if int(valido.sum()) < 16 or float(np.std(x[valido])) < 1e-9:
            return False
        with _sem_avisos_nan():
            r = float(np.corrcoef(x[valido], y[valido])[0, 1])
        return bool(np.isfinite(r) and abs(r) > self.CORRELACAO_MAX_UR_RECALQUE)

    def _detectar_emissao_acustica(self, das: np.ndarray, fs_hz: float) -> List[EventoAcusticoFissura]:
        """Bursts impulsivos via envoltória de Hilbert + STA/LTA (global ou por janela espacial).

        Com `JANELA_ESPACIAL_AE_M` definido, calcula o STA/LTA em janelas
        deslizantes de canais vizinhos (`mse_sta_lta_espacial_d`), evitando que
        a média sobre dezenas de metros de fibra dilua eventos restritos a uma
        viga de madeira (Zhu et al., 2022). Sem `JANELA_ESPACIAL_AE_M`, mantém
        exatamente a agregação global legada.
        """
        n_t, n_z = das.shape
        colunas_nan = ~np.isfinite(das).any(axis=0)
        das_proc = das.copy()
        das_proc[:, colunas_nan] = 0.0
        f_lo, f_hi = self.FAIXA_DAS_HZ
        if self.FILTRAR_BANDA_DAS and 0.0 < f_lo < f_hi < 0.5 * fs_hz and n_t > 12 * int(round(fs_hz / max(f_lo, 1.0))):
            sos = butter(4, [f_lo, f_hi], btype="bandpass", fs=fs_hz, output="sos")
            das_proc = sosfiltfilt(sos, das_proc, axis=0)
        envelope = np.abs(hilbert(das_proc, axis=0))
        n_sta = max(2, int(round(self.JANELA_STA_S * fs_hz)))
        n_lta = max(n_sta + 1, int(round(self.JANELA_LTA_S * fs_hz)))
        razao_map: Optional[np.ndarray] = None
        if self.JANELA_ESPACIAL_AE_M is not None and self.JANELA_ESPACIAL_AE_M > 0.0:
            dx_m = (
                self.geometria.comprimento_fibra_m / max(1, n_z - 1)
                if self.geometria is not None
                else self.passo_espacial_m
            )
            janela_canais = max(1, int(round(self.JANELA_ESPACIAL_AE_M / max(dx_m, 1e-9))))
            razao_map = self._sta_lta_espacial(envelope, janela_canais, n_sta, n_lta)
            razao = np.nanmax(razao_map, axis=1)
        else:
            with _sem_avisos_nan():
                energia_t = np.nanmean(envelope, axis=1)
            energia_t = np.nan_to_num(energia_t, nan=0.0)
            razao = self._sta_lta(energia_t, n_sta, n_lta)
        disparos = self._grupos_contiguos(np.where(razao > self.LIMIAR_STA_LTA)[0])
        posicoes = self._posicoes(n_z)
        n_antes = max(2, n_t // 10)
        dur_total_s = n_t / fs_hz
        taxa_h = len(disparos) * 3600.0 / max(dur_total_s, 1e-9)
        eventos = []
        for disparo in disparos:
            i_trig = disparo[int(np.argmax(razao[disparo]))]
            i_ini = max(0, i_trig - n_sta)
            i_fim = min(n_t, i_trig + max(n_sta, int(0.5 * fs_hz)))
            with _sem_avisos_nan():
                z_janela = np.nanmean(envelope[i_ini:i_fim, :], axis=0)
            candidatos = np.where(~colunas_nan)[0]
            if razao_map is not None:
                i_z_map = int(np.argmax(razao_map[i_trig, :]))
                raio = max(1, int(np.ceil(janela_canais)))
                candidatos = np.array([c for c in candidatos if abs(c - i_z_map) <= raio], dtype=int)
            if candidatos.size == 0:
                continue
            i_z = int(candidatos[int(np.nanargmax(z_janela[candidatos]))])
            with _sem_avisos_nan():
                degrau = float(np.nanmean(das[-n_antes:, i_z]) - np.nanmean(das[:n_antes, i_z]))
            with np.errstate(invalid="ignore"):
                energia = float(np.nansum(das[i_ini:i_fim, i_z] ** 2))
            confianca = 0.6 + min(0.14, float(razao[i_trig]) * 0.01)
            tem_degrau = degrau > self.LIMIAR_DEGRAU_UE
            if tem_degrau:
                confianca += 0.25
            eventos.append(
                EventoAcusticoFissura(
                    posicao_m=float(posicoes[i_z]),
                    energia=energia,
                    taxa_eventos_h=float(taxa_h),
                    confidence=float(min(0.99, confianca)),
                    severity="High" if tem_degrau else "Medium",
                )
            )
        return eventos

    def _sta_lta_espacial(self, envelope: np.ndarray, janela_canais: int, n_sta: int, n_lta: int) -> np.ndarray:
        """Mapa STA/LTA por janela espacial via C++20 ou fallback NumPy."""
        n_t, n_z = envelope.shape
        if n_t < n_lta + n_sta:
            return np.zeros((n_t, n_z))
        fn = funcao_nucleo_mse("mse_sta_lta_espacial_d")
        if fn is not None:
            try:
                return np.asarray(fn(envelope, int(janela_canais), int(n_sta), int(n_lta)), dtype=float)
            except (TypeError, ValueError):
                pass
        razao = np.zeros((n_t, n_z))
        meia = janela_canais // 2
        for zc in range(n_z):
            z0 = max(0, zc - meia)
            z1 = min(n_z, zc + meia + 1)
            media = np.nan_to_num(np.mean(envelope[:, z0:z1], axis=1), nan=0.0)
            razao[:, zc] = self._sta_lta(media, n_sta, n_lta)
        return razao

    def _detectar_dano_modal(self, das: np.ndarray, fs_hz: float) -> List[DanoModalEvento]:
        """Dano modal: deriva da frequência fundamental com validação de pico espectral.

        Compara a PSD de Welch do primeiro e do último terço da série (global
        ou restrita a `JANELA_MODAL_M`). Só emite `DanoModalEvento` se ambos os
        terços apresentarem um pico modal confiável (SNR ≥ `SNR_MIN_PICO_MODAL_DB`
        e estabilidade entre sub-janelas), evitando medir ruído quando a
        frequência real está fora de `FAIXA_MODAL_HZ` (Baraccani et al., 2020;
        Komarizadehasl et al., 2024).
        """
        n_t, n_z = das.shape
        n_janela = int(round(self.JANELA_WELCH_MODAL_S * fs_hz))
        if n_janela < 16 or n_t < 3 * n_janela:
            return []
        pos_ref: Optional[float] = None
        bloco = das
        if self.JANELA_MODAL_M is not None:
            pos = self._posicoes(n_z)
            mascara_z = (pos >= self.JANELA_MODAL_M[0]) & (pos <= self.JANELA_MODAL_M[1])
            if mascara_z.any():
                bloco = das[:, mascara_z]
                pos_ref = float(np.median(pos[mascara_z]))
        serie = np.nanmean(bloco, axis=1)
        if not np.isfinite(serie).any():
            return []
        serie = np.nan_to_num(serie, nan=0.0)
        n_janela_efetiva = max(n_janela, int(round((8.0 / max(self.FAIXA_MODAL_HZ[0], 0.05)) * fs_hz)))
        terço = n_t // 3
        pico_inicial = self._analisar_pico_modal_welch(serie[:terço], fs_hz, n_janela_efetiva)
        pico_final = self._analisar_pico_modal_welch(serie[2 * terço :], fs_hz, n_janela_efetiva)  # noqa: E203
        if pico_inicial is None or pico_final is None:
            return []
        f_inicial, snr_inicial, _ = pico_inicial
        f_final, snr_final, fwhm_final = pico_final
        if f_inicial <= 0.0:
            return []
        variacao_pct = 100.0 * (f_final - f_inicial) / f_inicial
        if abs(variacao_pct) <= self.LIMIAR_DESVIO_MODAL_PCT:
            return []
        return [
            DanoModalEvento(
                frequencia_hz=float(f_final),
                variacao_relativa_pct=float(variacao_pct),
                confidence=float(min(0.99, 0.5 + abs(variacao_pct) / 5.0)),
                severity="High" if abs(variacao_pct) > 2.0 else "Medium",
                posicao_m=pos_ref,
                snr_pico_db=float(min(snr_inicial, snr_final)),
                fwhm_hz=float(fwhm_final),
            )
        ]

    def _detectar_anomalia_termica(self, dts: np.ndarray) -> List[AnomaliaTermicaEvento]:
        """Offset local persistente no DTS / Persistent local offset in DTS.

        Mediana temporal por posição (persistência) comparada a uma mediana
        móvel espacial (referência da parede): |offset| > 1.5 K indica ponte
        térmica (fissura aberta, infiltração). Posições com NaN produzem
        offset NaN e são simplesmente não selecionadas.
        """
        n_t, n_z = dts.shape
        with _sem_avisos_nan():
            mediana_t = np.nanmedian(dts, axis=0)
        janela = 21 if n_z >= 21 else (n_z if n_z % 2 == 1 else n_z - 1)
        suave = mediana_t if janela < 3 else median_filter(mediana_t, size=janela, mode="nearest")
        with np.errstate(invalid="ignore"):
            offset = mediana_t - suave
        posicoes = self._posicoes(n_z)
        eventos = []
        for grupo in self._grupos_contiguos(np.where(np.abs(offset) > self.LIMIAR_OFFSET_TERMICO_K)[0]):
            i_pk = grupo[int(np.nanargmax(np.abs(offset[grupo])))]
            eventos.append(
                AnomaliaTermicaEvento(
                    posicao_m=float(posicoes[i_pk]),
                    offset_k=float(offset[i_pk]),
                    confidence=float(min(0.99, abs(offset[i_pk]) / (2.0 * self.LIMIAR_OFFSET_TERMICO_K))),
                    severity="Medium",
                )
            )
        return eventos

    # ─────────────────────────────────────────────────────────
    # FUSÃO MULTIMODAL / MULTIMODAL FUSION
    # ─────────────────────────────────────────────────────────

    def _fundir_multimodal(self, eventos: List[Event]) -> None:
        """Agrupa eventos por proximidade espacial e corrobora a fissura /
        Groups events by spatial proximity and corroborates the crack.

        Eventos de modalidades de sensor distintas (DTS/DSS/DAS) convergindo
        para a mesma posição (raio RAIO_FUSAO_M) são evidência física
        independente do mesmo mecanismo: o grupo recebe um `correlation_id`
        comum e a confiança dos eventos de fissura sobe para ≥ 0.9 com
        severidade "High". Executado in-place ao final de `inferir`.
        """
        posicionados = [(ev, pos) for ev in eventos for pos in [self._posicao_evento(ev)] if pos is not None]
        n = len(posicionados)
        visitado = [False] * n
        for i in range(n):
            if visitado[i]:
                continue
            grupo = [i]
            visitado[i] = True
            for j in range(i + 1, n):
                if visitado[j]:
                    continue
                if any(abs(posicionados[j][1] - posicionados[k][1]) <= self.RAIO_FUSAO_M for k in grupo):
                    grupo.append(j)
                    visitado[j] = True
            membros = [posicionados[k][0] for k in grupo]
            modalidades = {self._modalidade_evento(ev) for ev in membros}
            modalidades.discard(None)
            if len(membros) < 2 or len(modalidades) < 2:
                continue
            correlation_id = uuid.uuid4().hex
            for ev in membros:
                ev.correlation_id = correlation_id
            for ev in membros:
                if isinstance(ev, (PropagacaoFissuraEvento, AberturaFissuraTermicaEvento)):
                    ev.confidence = max(float(ev.confidence or 0.0), 0.9)
                    ev.severity = "High"

    # ─────────────────────────────────────────────────────────
    # UTILITÁRIOS / UTILITIES
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _sanitizar(nome: str, arr: np.ndarray) -> np.ndarray:
        """Valida 2D e converte Inf -> NaN (tratados como dados ausentes) /
        Validates 2D and converts Inf to NaN (handled as missing data)."""
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"{nome} deve ser um array 2D (n_t, n_z); recebido shape {arr.shape}")
        return np.where(np.isinf(arr), np.nan, arr)

    @staticmethod
    def _interpolar_para_eixo(arr: np.ndarray, n_alvo: int) -> np.ndarray:
        """Interpola um campo (n_t, n_z) para n_alvo amostras temporais /
        Interpolates a (n_t, n_z) field onto n_alvo time samples.

        Usa interpolação linear por posição (mesma origem e duração
        assumidas); sem custo quando o eixo já coincide.
        """
        if arr.shape[0] == n_alvo:
            return arr
        eixo_origem = np.linspace(0.0, 1.0, arr.shape[0])
        eixo_alvo = np.linspace(0.0, 1.0, n_alvo)
        return np.apply_along_axis(lambda col: np.interp(eixo_alvo, eixo_origem, col), 0, arr)

    def _taxa_tendencia_ue_dia(self, coluna: np.ndarray, t_s: np.ndarray, filtrar: bool = True) -> float:
        """Taxa de tendência (µε/dia) com o harmônico diário ajustado em conjunto /
        Trend rate (µε/dia) with the daily harmonic jointly fitted.

        Base [sen ωt, cos ωt, t, 1] por mínimos quadrados (mediana temporal
        opcional antes do ajuste, para robustez a impulsos). Um seno de ~1
        período é fortemente correlacionado com uma reta: projetar o
        harmônico antes do ajuste linear (ou estimar a tendência sobre a
        série crua) transfere parte da tendência real ao seno e sufoca taxas
        de creep/recalque — o ajuste conjunto separa os dois sem viés. Para
        campanhas ≥ 10 dias o harmônico anual também entra na base.
        Retorna NaN para séries com poucas amostras válidas.
        """
        n = coluna.shape[0]
        valido = np.isfinite(coluna)
        if int(valido.sum()) < max(8, n // 4):
            return float("nan")
        y = coluna.copy()
        if int(valido.sum()) < n:
            y[~valido] = np.interp(t_s[~valido], t_s[valido], y[valido])
        if filtrar:
            janela = min(n, max(5, ((n // 100) | 1)))
            y = median_filter(y, size=janela, mode="nearest")
        omega = OMEGA_DIURNO_RAD_S
        base = [np.sin(omega * t_s), np.cos(omega * t_s)]
        indice_tendencia = 2
        if t_s[-1] >= 10.0 * _SEGUNDOS_POR_DIA:
            omega_a = omega * RAZAO_OMEGA_ANUAL
            base += [np.sin(omega_a * t_s), np.cos(omega_a * t_s)]
            indice_tendencia = 4
        base += [t_s / _SEGUNDOS_POR_DIA, np.ones_like(t_s)]
        A = np.column_stack(base)
        with _sem_avisos_nan():
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(coef[indice_tendencia])

    def _taxas_posicoes_ue_dia(self, dss: np.ndarray, fs_dss_hz: float) -> np.ndarray:
        """Taxa de deformação (µε/dia) por posição / Strain rate (µε/dia) per position.

        Cada série temporal é median-filtrada (janela ~1/100 da campanha,
        robustez a impulsos) e ajustada conjuntamente com o harmônico diário
        (`_taxa_tendencia_ue_dia`); canais com menos de 25% de amostras
        válidas ficam com taxa NaN (ignorados pelas regras).
        """
        n_t, n_z = dss.shape
        t_s = np.arange(n_t, dtype=float) / float(fs_dss_hz)
        taxas = np.full(n_z, np.nan)
        for j in range(n_z):
            taxas[j] = self._taxa_tendencia_ue_dia(dss[:, j], t_s, filtrar=True)
        return taxas

    def _taxa_coluna_ue_dia(self, coluna: np.ndarray, fs_dss_hz: float) -> float:
        """Taxa de creep (µε/dia) de uma única série temporal /
        Creep rate (µε/dia) of a single time series (NaN se inválida)."""
        n = coluna.shape[0]
        t_s = np.arange(n, dtype=float) / float(fs_dss_hz)
        return self._taxa_tendencia_ue_dia(coluna, t_s, filtrar=True)

    @staticmethod
    def _ajuste_linear(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Ajuste linear y = s·x + b suprimindo warnings numéricos /
        Linear fit y = s·x + b with numeric warnings suppressed."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s, b = np.polyfit(x, y, 1)
        return float(s), float(b)

    def _abertura_termica(
        self, residual: np.ndarray, dts_coluna: np.ndarray, posicao_m: float, cte_max_ue_k: Optional[float] = None
    ) -> Optional[AberturaFissuraTermicaEvento]:
        """Regressão do residual da fissura vs ΔT local / Crack residual vs local ΔT regression.

        Inclinação na faixa [CTE_MIN_UE_K, cte_max_ue_k] µε/K (padrão CTE_MAX_UE_K
        para alvenaria; ampliada para madeira transversal) e correlação de
        Pearson acima de CORRELACAO_TERMICA_MIN caracterizam abertura térmica real.
        """
        delta_t = dts_coluna - np.nanmedian(dts_coluna)
        valido = np.isfinite(residual) & np.isfinite(delta_t)
        if int(valido.sum()) < 8:
            return None
        x, y = delta_t[valido], residual[valido]
        if float(np.nanmax(x) - np.nanmin(x)) < 1e-9:
            return None  # ΔT sem variância: correlação térmica indefinida
        inclinacao, _ = self._ajuste_linear(x, y)
        with _sem_avisos_nan():
            pearson = float(np.corrcoef(x, y)[0, 1])
        if not np.isfinite(pearson):
            return None
        teto_cte = self.CTE_MAX_UE_K if cte_max_ue_k is None else float(cte_max_ue_k)
        if pearson > self.CORRELACAO_TERMICA_MIN and self.CTE_MIN_UE_K <= inclinacao <= teto_cte:
            amplitude_t = float((np.nanmax(delta_t) - np.nanmin(delta_t)) / 2.0)
            return AberturaFissuraTermicaEvento(
                posicao_m=posicao_m,
                variacao_termica_c=amplitude_t,
                confidence=float(min(0.99, 0.5 + 0.5 * pearson)),
                severity="Medium",
            )
        return None

    def _pico_modal_welch(self, segmento: np.ndarray, fs_hz: float, n_janela: int) -> Optional[float]:
        """Frequência do pico dominante do PSD de Welch na faixa modal (API legada)."""
        nperseg = min(int(n_janela), segmento.shape[0])
        if nperseg < 16:
            return None
        freqs, psd = welch(segmento, fs=fs_hz, nperseg=nperseg, noverlap=nperseg // 2)
        faixa = (freqs >= self.FAIXA_MODAL_HZ[0]) & (freqs <= self.FAIXA_MODAL_HZ[1])
        if not faixa.any():
            return None
        return float(freqs[faixa][int(np.argmax(psd[faixa]))])

    def _analisar_pico_modal_welch(
        self, segmento: np.ndarray, fs_hz: float, n_janela: int
    ) -> Optional[Tuple[float, float, float]]:
        """Pico modal confiável: retorna (f_interp_hz, snr_db, fwhm_hz) ou None.

        Rejeita picos de ruído/ruído tonal exigindo:
        1. Proeminência espectral SNR >= `SNR_MIN_PICO_MODAL_DB` sobre a mediana
           local da PSD em [0,5·f_p, 2·f_p] (ruído branco Welch raramente supera
           ~10–11 dB na média espacial, enquanto modos reais superam 20–40 dB);
        2. Estabilidade de frequência entre as duas metades do segmento quando
           o SNR é moderado (< 25 dB);
        3. Largura de meia-potência (FWHM) >= 1 bin espectral (rejeita espúrios
           de bin único), com interpolação parabólica em log-PSD.
        """
        n = segmento.shape[0]
        nperseg = min(int(n_janela), n)
        if nperseg < 16 or n < 32:
            return None
        freqs, psd = welch(segmento, fs=fs_hz, nperseg=nperseg, noverlap=nperseg // 2)
        f_lo, f_hi = float(self.FAIXA_MODAL_HZ[0]), float(self.FAIXA_MODAL_HZ[1])
        faixa = (freqs >= f_lo) & (freqs <= f_hi)
        if int(faixa.sum()) < 7:
            return None
        df = float(freqs[1] - freqs[0])
        psd_banda = psd[faixa]
        indices = np.where(faixa)[0]
        i_rel = int(np.argmax(psd_banda))
        # Pico a < 2 bins da borda indica modo fora da banda vazando pelo lóbulo da janela.
        if i_rel < 2 or i_rel >= psd_banda.size - 2:
            return None
        i_pk = int(indices[i_rel])
        f_pk = float(freqs[i_pk])
        p_pk = float(psd[i_pk])
        if p_pk <= 0.0 or f_pk <= 0.0:
            return None

        viz = (
            (freqs >= max(f_lo, 0.5 * f_pk))
            & (freqs <= min(f_hi, 2.0 * f_pk))
            & (np.abs(freqs - f_pk) > max(0.15 * f_pk, 2.0 * df))
        )
        piso = float(np.median(psd[viz])) if viz.any() else float(np.median(psd[faixa]))
        snr_db = 10.0 * float(np.log10(p_pk / max(piso, 1e-24)))
        if snr_db < self.SNR_MIN_PICO_MODAL_DB:
            return None

        if snr_db < 25.0 and n >= 64:
            meio = n // 2
            np_sub = min(nperseg, meio)
            sub_freqs = []
            for parte in (segmento[:meio], segmento[meio:]):
                f_s, p_s = welch(parte, fs=fs_hz, nperseg=np_sub, noverlap=np_sub // 2)
                m_s = (f_s >= f_lo) & (f_s <= f_hi)
                if m_s.any():
                    sub_freqs.append(float(f_s[m_s][int(np.argmax(p_s[m_s]))]))
            if len(sub_freqs) == 2 and abs(sub_freqs[0] - sub_freqs[1]) > max(2.5 * df, 0.05 * f_pk):
                return None

        f_interp = f_pk
        if 0 < i_pk < psd.shape[0] - 1:
            y0, y1, y2 = np.log(np.maximum(psd[i_pk - 1 : i_pk + 2], 1e-30))  # noqa: E203
            denom = float(y0 - 2.0 * y1 + y2)
            if denom < 0.0:
                desloc = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                f_interp = f_pk + desloc * df

        nivel_meia = piso + 0.5 * (p_pk - piso)
        i_esq = i_pk
        while i_esq > 0 and psd[i_esq - 1] > nivel_meia:
            i_esq -= 1
        i_dir = i_pk
        while i_dir < psd.shape[0] - 1 and psd[i_dir + 1] > nivel_meia:
            i_dir += 1
        fwhm = max(df, float(freqs[i_dir] - freqs[i_esq]))
        if fwhm < df:
            return None
        return float(f_interp), float(snr_db), float(fwhm)

    @staticmethod
    def _posicao_evento(ev: Event) -> Optional[float]:
        """Posição espacial de um evento (m), quando aplicável / Event spatial position (m), if any."""
        pos = getattr(ev, "posicao_m", None)
        if pos is None:
            pos = getattr(ev, "posicao_fissura_m", None)
        return None if pos is None else float(pos)

    @staticmethod
    def _modalidade_evento(ev: Event) -> Optional[str]:
        """Modalidade de sensor de origem do evento / Source sensor modality of the event."""
        if isinstance(ev, (EventoAcusticoFissura, DanoModalEvento)):
            return "das"
        if isinstance(ev, (PropagacaoFissuraEvento, AberturaFissuraTermicaEvento, RecalqueEvento)):
            return "dss"
        if isinstance(ev, AnomaliaTermicaEvento):
            return "dts"
        return None

    def _posicoes(self, n_z: int) -> np.ndarray:
        """Eixo espacial em metros para n_z canais / Spatial axis in meters for n_z channels."""
        if self.geometria is not None:
            return self.geometria.eixo_posicoes(n_z)
        return np.arange(n_z, dtype=float) * self.passo_espacial_m

    def _sta_lta(self, traco: np.ndarray, n_sta: int, n_lta: int) -> np.ndarray:
        """Razão STA/LTA (1D) com fallback NumPy / STA/LTA ratio (1D) with NumPy fallback.

        Usa `alakoro_core.mse_sta_lta` quando disponível; caso contrário,
        versão vetorizada pura em NumPy (janelas STA e LTA com mesma origem).
        """
        fn = funcao_nucleo_mse("mse_sta_lta")
        if fn is not None:
            try:
                return np.asarray(fn(traco.tolist(), n_sta, n_lta), dtype=float)
            except (TypeError, ValueError):
                pass  # fallback NumPy
        n = traco.shape[0]
        acumulado = np.concatenate(([0.0], np.cumsum(traco)))
        sta = (acumulado[n_sta:] - acumulado[: n + 1 - n_sta]) / n_sta
        lta = (acumulado[n_lta:] - acumulado[: n + 1 - n_lta]) / n_lta
        razao = np.zeros(n)
        fim = n - n_lta + 1
        with np.errstate(invalid="ignore", divide="ignore"):
            razao[n_sta : n_sta + fim] = sta[:fim] / np.maximum(lta[:fim], 1e-12)  # noqa: E203
        return np.nan_to_num(razao, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _grupos_contiguos(indices: np.ndarray) -> List[np.ndarray]:
        """Agrupa índices com diferença unitária / Groups indices with unit spacing."""
        if indices.size == 0:
            return []
        cortes = np.where(np.diff(indices) > 1)[0] + 1
        return [grupo for grupo in np.split(indices, cortes) if grupo.size > 0]

    @staticmethod
    def _grupos_com_fenda(grupos: List[np.ndarray], fenda_max: int) -> List[np.ndarray]:
        """Funde grupos separados por fendas curtas / Merges groups split by short gaps.

        O gradiente sustentado de recalque é uma região contínua; fendas de
        poucas posições (ruído de estimativa na fronteira do limiar) não
        devem fragmentar o padrão em eventos espúrios.
        """
        if not grupos:
            return []
        fundidos = [grupos[0]]
        for grupo in grupos[1:]:
            if grupo[0] - fundidos[-1][-1] <= fenda_max + 1:
                fundidos[-1] = np.concatenate([fundidos[-1], grupo])
            else:
                fundidos.append(grupo)
        return fundidos
