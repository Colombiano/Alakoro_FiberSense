"""
Gera fotos sintéticas de uma fachada 8×6 m para validar a toolchain
fotogramétrica (COLMAP+OpenMVS ou ODM) sem dados reais.

Parede plana texturizada (tijolos de tom aleatório + speckle de alto
contraste) em z=0; 8 câmeras pinhole em arco à frente, centrados no **centro
da parede** (4, 3) — o erro clássico é centrar as câmeras na origem do
muro, e então cada foto sai metade vazia e o SfM registra só 3-4 imagens.
Cada câmera **aponta para o centro da parede** (look-at): geometria
convergente — com todas as câmeras sem rotação (raios paralelos, translação
pura) o SfM degenera e o COLMAP triangula 0 pontos (validado em execução
real em 2026-12-29).
Renderização por interseção raio-plano + ruído gaussiano leve; textura rica
é essencial (com textura pobre o SfM falha com ~20 matches/par).

Uso:
    python examples/gera_fotos_fachada_sintetica.py /var/tmp/fotos
    python -m alakoro.heritage.fotogrametria  # ou a GUI: 📷 Gerar ortofoto

Referência: quirks da validação real em `docs/planejamento_heritage_ortofotos.md`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: sem cobertura (extra heritage)
    raise ImportError(
        "Este exemplo precisa do extra heritage: pip install opencv-python-headless"
    ) from exc

LARGURA_M, ALTURA_M = 8.0, 6.0
N_FOTOS = 8
LARGURA_PX, ALTURA_PX = 1600, 1200
FOCAL_PX = 1400.0
SEMENTE = 42


def textura_parede(rng: np.random.Generator, px_por_m: int = 200) -> np.ndarray:
    """Textura procedural rica em contraste (tijolos aleatórios + speckle)."""
    tw, th = int(LARGURA_M * px_por_m), int(ALTURA_M * px_por_m)
    base = (rng.normal(0.55, 0.06, (th, tw)) * 255).astype(np.uint8)
    altura_tijolo, largura_tijolo = px_por_m // 8, px_por_m // 4
    for lin in range(0, th, altura_tijolo):
        off = (largura_tijolo // 2) if (lin // altura_tijolo) % 2 else 0
        for col in range(off, tw, largura_tijolo):
            tom = int(rng.uniform(90, 200))
            cv2.rectangle(
                base,
                (col + 2, lin + 2),
                (min(col + largura_tijolo - 2, tw - 1), min(lin + altura_tijolo - 2, th - 1)),
                tom,
                -1,
            )
    # rachaduras finas e janela: features lineares/blobs para o SfM
    cv2.line(base, (tw // 5, th // 8), (tw // 5 + 30, th * 7 // 8), 30, 3)
    cv2.line(base, (tw * 3 // 5, th // 4), (tw * 3 // 5 - 40, th * 3 // 4), 25, 2)
    cv2.rectangle(base, (tw // 2 - 100, th // 3), (tw // 2 + 100, th // 2), 20, -1)
    # speckle quebra a ambiguidade da textura repetitiva
    base = np.clip(
        base.astype(np.int16) + rng.integers(-30, 30, base.shape), 0, 255
    ).astype(np.uint8)
    return base


def gera_fotos(diretorio: Path) -> list[Path]:
    """Renderiza as 8 fotos no ``diretorio`` e retorna os caminhos.

    Cada câmera aponta para o centro da parede (look-at) — sem essa rotação
    (raios todos paralelos ao eixo z) o SfM degenera e o COLMAP triangula
    0 pontos, mesmo com matches abundantes (validado em 2026-12-29).
    """
    rng = np.random.default_rng(SEMENTE)
    textura = textura_parede(rng)
    th, tw = textura.shape
    diretorio.mkdir(parents=True, exist_ok=True)

    # arco de câmeras em frente ao CENTRO da parede (4, 3), todas olhando
    # para o alvo (4, 3, 0): base ortonormal (frente/direita/baixo) por câmera
    alvo = np.array([LARGURA_M / 2, ALTURA_M / 2, 0.0])
    caminhos = []
    for i in range(N_FOTOS):
        t = i / (N_FOTOS - 1)
        cx = LARGURA_M / 2 + (-2.0 + 4.0 * t)
        cy = ALTURA_M / 2 + (-1.2 + 2.4 * (i % 3) / 2 + rng.uniform(-0.15, 0.15))
        cz = 7.0 + 1.5 * np.sin(np.pi * t) + rng.uniform(-0.2, 0.2)

        frente = alvo - np.array([cx, cy, cz])
        frente /= np.linalg.norm(frente)
        direita = np.cross(frente, [0.0, 1.0, 0.0])
        direita /= np.linalg.norm(direita)
        baixo = np.cross(direita, frente)

        u, v = np.meshgrid(np.arange(LARGURA_PX), np.arange(ALTURA_PX))
        x_n = (u - LARGURA_PX / 2) / FOCAL_PX
        y_n = (v - ALTURA_PX / 2) / FOCAL_PX
        # raio no mundo: centro + s·direção, com s tal que z = 0 (plano do muro)
        mx = frente[0] + x_n * direita[0] + y_n * baixo[0]
        my = frente[1] + x_n * direita[1] + y_n * baixo[1]
        mz = frente[2] + x_n * direita[2] + y_n * baixo[2]
        s = -cz / np.where(np.abs(mz) < 1.0e-9, -1.0e-9, mz)
        X = cx + s * mx
        Y = cy + s * my
        dentro = (X >= 0) & (X < LARGURA_M) & (Y >= 0) & (Y < ALTURA_M)
        tx = (X / LARGURA_M * (tw - 1)).astype(np.float32)
        ty = ((1 - Y / ALTURA_M) * (th - 1)).astype(np.float32)
        img = cv2.remap(textura, tx, ty, cv2.INTER_LINEAR, borderValue=40)
        img[~dentro] = rng.normal(45, 8, int((~dentro).sum())).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255)
        caminho = diretorio / f"fachada_{i:02d}.jpg"
        cv2.imwrite(str(caminho), img.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        caminhos.append(caminho)
    return caminhos


if __name__ == "__main__":
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("fotos_fachada")
    for c in gera_fotos(destino):
        print(c)
