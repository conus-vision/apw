"""Run the same full-model workload sequentially on four storage variants."""
from llama_vram_test import run

if __name__=='__main__':
 for mode in ['original','native','ans4096','ans16384']:
  run(mode,tokens=64,trials=2)
