"""
Alakoro FiberSense — Modelos de ML (CL-15 / ML:I-03)

Arquiteturas PyTorch (`torch>=2.0`, extra opcional `[ml]`) para dados DFOS:
  - `EventCNN`: classificação de eventos em patches 2D
  - `UNet2D`: segmentação espacial-temporal pixel a pixel
  - `FlowRegressor`: regressão de fluxo por zona com regras físicas ternárias

Convenção de tensores: `float32` em `(batch, canais, n_time, n_distance)`,
com tempo em segundos [s] e distância/profundidade em metros [m] nas grades
de origem (DAS em µε/s ou unidade sintética; DTS em °C).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EventCNN(nn.Module):
    """CNN 2D leve para classificação de eventos em patches DAS (CL-15).

    Entrada: `(batch, 1, n_time, n_distance)` `float32`.
    Saída: `(batch, n_classes)` logits `float32` (aplicar `softmax` para probabilidades).

    Notas
    -----
    Três blocos `Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)` reduzem cada
    dimensão espacial/temporal por 8×. `n_time` e `n_distance` devem ser
    múltiplos de 8 e iguais a `input_shape` usado na inicialização (o tamanho
    da camada densa `fc1` é fixado a partir de `input_shape`).
    """

    def __init__(self,
                 input_shape: Tuple[int, int] = (128, 32),
                 n_classes: int = 2,
                 dropout: float = 0.3):
        """Inicializa a CNN de classificação.

        Parameters
        ----------
        input_shape : tuple of int, opcional
            Shape `(n_time, n_distance)` do patch de entrada (padrão `(128, 32)`).
            Ambas as dimensões devem ser múltiplos de 8 (>= 8).
        n_classes : int, opcional
            Número de classes de eventos (>= 2; padrão `2`: background/evento).
        dropout : float, opcional
            Probabilidade de dropout na camada densa, em `[0.0, 1.0)`
            (padrão `0.3`).
        """
        super().__init__()
        self.input_shape = input_shape

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)

        # Calcula tamanho do flatten
        with torch.no_grad():
            dummy = torch.zeros(1, 1, *input_shape)
            flattened = self._forward_conv(dummy).view(1, -1).shape[1]

        self.fc1 = nn.Linear(flattened, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executa a classificação de um lote de patches DAS.

        Parameters
        ----------
        x : torch.Tensor
            Tensor `float32` de shape `(batch, 1, n_time, n_distance)` em
            unidade DAS (ex.: µε/s), com `(n_time, n_distance) == input_shape`.

        Returns
        -------
        torch.Tensor
            Logits `float32` de shape `(batch, n_classes)`.
        """
        x = self._forward_conv(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class UNet2D(nn.Module):
    """U-Net 2D para segmentação espacial-temporal de eventos em patches DAS (CL-15).

    Entrada: `(batch, 1, n_time, n_distance)` `float32`.
    Saída: `(batch, n_classes, n_time, n_distance)` logits `float32` por pixel
    (aplicar `sigmoid` quando `n_classes == 1` ou `softmax` quando `> 1`).

    Notas
    -----
    Encoder com 3 poolings 2×2 e decoder simétrico com `ConvTranspose2d`.
    Para que `_crop_concat` preserve o alinhamento exato entre bypass e
    upsampling, `n_time` e `n_distance` devem ser **múltiplos de 8** (>= 8).
    """

    def __init__(self,
                 input_shape: Tuple[int, int] = (128, 32),
                 n_classes: int = 1):
        """Inicializa a U-Net 2D.

        Parameters
        ----------
        input_shape : tuple of int, opcional
            Shape `(n_time, n_distance)` em amostras (padrão `(128, 32)`);
            dimensões múltiplas de 8.
        n_classes : int, opcional
            Número de mapas de saída por pixel (>= 1; padrão `1` para máscara
            binária de evento).
        """
        super().__init__()
        self.input_shape = input_shape

        # Encoder
        self.enc1 = self._block(1, 32)
        self.enc2 = self._block(32, 64)
        self.enc3 = self._block(64, 128)

        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = self._block(128, 256)

        # Decoder
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = self._block(256, 128)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self._block(128, 64)
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = self._block(64, 32)

        self.out = nn.Conv2d(32, n_classes, kernel_size=1)

    def _block(self, in_ch: int, out_ch: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Segmenta um lote de patches DAS pixel a pixel.

        Parameters
        ----------
        x : torch.Tensor
            Tensor `float32` de shape `(batch, 1, n_time, n_distance)`.

        Returns
        -------
        torch.Tensor
            Logits `float32` de shape `(batch, n_classes, n_time, n_distance)`.
        """
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.upconv3(b)
        d3 = self._crop_concat(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.upconv2(d3)
        d2 = self._crop_concat(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.upconv1(d2)
        d1 = self._crop_concat(d1, e1)
        d1 = self.dec1(d1)

        return self.out(d1)

    def _crop_concat(self, upsampled: torch.Tensor, bypass: torch.Tensor) -> torch.Tensor:
        """Corta o bypass centralmente para combinar com `upsampled` e concatena no eixo de canais."""
        diff_h = bypass.size(2) - upsampled.size(2)
        diff_w = bypass.size(3) - upsampled.size(3)
        bypass = bypass[:, :, diff_h // 2:bypass.size(2) - (diff_h - diff_h // 2),
                              diff_w // 2:bypass.size(3) - (diff_w - diff_w // 2)]
        return torch.cat([upsampled, bypass], dim=1)


class FlowRegressor(nn.Module):
    """CNN/MLP híbrido para perfilagem de fluxo a partir de perfis DTS + DAS (CL-15).

    Entrada: `(batch, 2, n_time, n_distance)` `float32` — canal 0: DAS
    (µε/s ou unidade sintética), canal 1: DTS (°C), alinhados na mesma grade.
    Saída: `(batch, n_zones)` `float32` — taxa de fluxo predita por zona.

    A camada de inferência física pós-modelo (ML:F-04) aplica as regras
    ternárias de discriminação de fluxo sobre features já extraídas. Os
    limiares são atributos de classe em português (domínio da calibração),
    podendo ser sobrescritos por instância — inclusive via
    `alakoro.processing.calibration.aplica_calibracao`. / The post-model
    physical inference layer applies the ternary flow-discrimination rules.

    Matriz de decisão / Decision matrix (`physical_inference`):
    | anomalia térmica | energia de banda | v > mín | discriminação   | direção |
    |------------------|------------------|---------|-----------------|---------|
    | sim              | sim              | sim     | hydraulic       | down    |
    | sim              | sim              | não     | inconclusive    | up/none |
    | sim              | não              | *       | thermal         | none    |
    | não              | *                | *       | inconclusive    | none    |

    Notas
    -----
    - `forward` realiza dois poolings 2×2 (`n_time` e `n_distance` múltiplos
      de 4) e sua saída `rate` está na **unidade do alvo de treinamento**
      (ex.: m³/s, bbl/d ou escala normalizada); não há conversão de unidade
      embutida no modelo.
    - Justificativa dos limiares padrão: `velocidade_minima_m_s = 0.0` m/s
      rejeita refluxo (`v <= 0`); `banda_discriminacao_hz = (15.0, 100.0)` Hz
      cobre a banda de ruído hidráulico/turbulento de fluxo em DAS;
      `razao_energia_banda_minima = 0.3` exige ≥ 30% da energia na banda;
      `anomalia_sigma = 3.0` (3σ) limita falsos positivos térmicos de fundo.
    """

    # Limiares das regras ternárias (sobrescritos por instância/calibração)
    velocidade_minima_m_s: float = 0.0       # m/s (limiar de direção; v > 0 = descendo)
    banda_discriminacao_hz: Tuple[float, float] = (15.0, 100.0)  # Hz (banda hidráulica)
    razao_energia_banda_minima: float = 0.3  # fração adimensional [0, 1] da energia na banda
    anomalia_sigma: float = 3.0              # desvios-padrão (σ) acima da média do canal

    def __init__(self,
                 input_shape: Tuple[int, int] = (128, 32),
                 n_zones: int = 4):
        """Inicializa o regressor de fluxo por zona.

        Parameters
        ----------
        input_shape : tuple of int, opcional
            Shape `(n_time, n_distance)` das grades DAS/DTS alinhadas
            (padrão `(128, 32)`); dimensões múltiplas de 4 (>= 4).
        n_zones : int, opcional
            Número de zonas de fluxo na saída (>= 1; padrão `4`).
        """
        super().__init__()
        self.input_shape = input_shape

        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 2, *input_shape)
            flattened = self.conv(dummy).view(1, -1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(flattened, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_zones),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Prediz a taxa de fluxo por zona a partir do stack DAS + DTS.

        Parameters
        ----------
        x : torch.Tensor
            Tensor `float32` de shape `(batch, 2, n_time, n_distance)` com
            canal 0 = DAS e canal 1 = DTS alinhados.

        Returns
        -------
        torch.Tensor
            Tensor `float32` de shape `(batch, n_zones)` com a taxa predita
            por zona na unidade do alvo de treinamento.

        Raises
        ------
        ValueError
            Se `x` não tiver 4 dimensões ou o eixo de canais for diferente de 2.
        """
        if x.ndim != 4 or x.size(1) != 2:
            raise ValueError(
                f"FlowRegressor expects input (batch, 2, n_time, n_distance), "
                f"got {tuple(x.shape)}. The 2 channels are DAS and DTS aligned "
                "on common grids (see alakoro.processing.multimodal_alignment)."
            )
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def physical_inference(self, features: dict) -> dict:
        """Inferência física pós-modelo (ML:F-04) por regras ternárias de fluxo.

        Aplica a matriz de decisão da classe sobre features já extraídas de
        DAS+DTS, sem executar a rede neural. / Post-model physical inference
        applying the ternary flow-discrimination rules.

        Parameters
        ----------
        features : dict
            Dicionário com as chaves:
            - `"apparent_velocity_ms"` (`float`, m/s; `NaN`/`None` = indeterminada);
            - `"band_energy_ratio"` (`float` em `[0, 1]`; fração da energia
              espectral dentro de `banda_discriminacao_hz`);
            - `"thermal_anomaly"` (`bool`) ou `"thermal_anomaly_sigma"`
              (`float`, em desvios-padrão σ; comparado com `anomalia_sigma`).

        Returns
        -------
        dict
            `{"direction": "down" | "up" | "none",
            "discrimination": "hydraulic" | "thermal" | "inconclusive",
            "velocity_ms": float | None}` — velocidade em m/s (`None` se ausente
            ou não finita). Ver a matriz de decisão na docstring da classe.
        """
        velocity = features.get("apparent_velocity_ms")
        velocity = None if velocity is None else float(velocity)

        if "thermal_anomaly" in features:
            anomaly = bool(features["thermal_anomaly"])
        else:
            anomaly = float(features.get("thermal_anomaly_sigma", 0.0)) >= float(self.anomalia_sigma)

        band_ratio = float(features.get("band_energy_ratio", 0.0))
        band_ok = band_ratio >= float(self.razao_energia_banda_minima)

        v_positive = velocity is not None and np.isfinite(velocity) \
            and velocity > float(self.velocidade_minima_m_s)

        if anomaly and band_ok and v_positive:
            discrimination = "hydraulic"
        elif anomaly and not band_ok:
            discrimination = "thermal"
        else:
            discrimination = "inconclusive"

        if v_positive:
            direction = "down"
        elif velocity is not None and np.isfinite(velocity) \
                and velocity < -float(self.velocidade_minima_m_s):
            direction = "up"
        else:
            direction = "none"

        return {
            "direction": direction,
            "discrimination": discrimination,
            "velocity_ms": velocity if velocity is not None and np.isfinite(velocity) else None,
        }
