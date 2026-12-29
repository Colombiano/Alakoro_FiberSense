-- Benchmark fotogramétrico do Alakoro FiberSense (Fase 6).
-- Configuração lida por alakoro.heritage.benchmark_fotogrametria.carrega_config_benchmark.
--
-- Uso:
--   python -m alakoro.heritage.benchmark_fotogrametria  # (exemplo abaixo)
--   ou via API: benchmark_reconstrucao(cfg=carrega_config_benchmark("examples/benchmark_fotogrametria.lua"))
--
-- Métodos disponíveis: "colmap-cpu", "colmap-cuda", "odm-cpu", "odm-gpu".
-- Métodos sem dependência (binário CUDA, docker --gpus all) são pulados com
-- aviso registrado no relatório — nunca derrubam o benchmark.

return {
  -- Diretório com as fotos da fachada (ex.: geradas por
  -- examples/gera_fotos_fachada_sintetica.py):
  dataset = "fotos_fachada",

  -- Repetições por método (tempo total ≈ repetições × tempo do pipeline):
  repeticoes = 2,

  -- Métodos a medir (relatório com média/desvio/speedup por método):
  metodos = { "colmap-cpu", "colmap-cuda", "odm-cpu", "odm-gpu" },

  -- Diretório de trabalho (saídas parciais de cada método ficam em
  -- <saida>/<metodo>):
  saida = "saida_benchmark",

  -- ODM: repassar --gpus all ao docker run no método "odm-gpu"
  -- (requer nvidia-container-toolkit configurado no daemon):
  usar_gpu_odm = true,
}
