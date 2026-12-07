# QA machine specification

All 500 answers in this directory (100 QASPER dev questions × 5 systems) were
generated on one laptop on December 6, 2026. The answer files were written
between 13:16 and 14:08 EST. The runtime-recorded fields come from the answer
manifests (`answers/*-answers.manifest.json`, `model_identity`). The hardware and OS
fields were read from the same machine on December 7, 2026. The OS was last updated
on September 6, 2026, and Ollama 0.40.16 was installed on November 17, 2026, so both
were unchanged during the run.

## Hardware and OS

| Item | Value |
|---|---|
| Machine | MacBook Pro (Mac17,2) |
| Chip | Apple M5, 10-core CPU (4 performance + 6 efficiency), 10-core GPU (Metal 4) |
| Memory | 32 GB unified memory |
| OS | macOS 26.6.2 (build 25G83), arm64 |

## Model server (recorded at run time)

| Item | Value |
|---|---|
| Server | Ollama 0.40.16, local (`127.0.0.1:11434`), Homebrew build |
| Model | `qwen3:8b`, digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` |
| Format | GGUF, 8.2B parameters, Q4_K_M quantization, model context length 40,960 |
| Generation settings | temperature 0, seed 0, non-thinking, `num_ctx` 16384, `num_predict` 512, raw prompt, truncation/context shift disabled, timeout 180 s, one attempt (see `qa-freeze.json`) |
| Client | Python 3.11.16; `scripts/generate_answers.py` (standard library only) |

Ollama's CPU/GPU layer split was not recorded.

## Execution

- Requests were sent one at a time, with no batching or concurrent requests.
- The systems ran in this order: BM25, Dense, RRF, Always-rerank, Adaptive. Consecutive answer files were written 12–14 minutes apart.
- Retrieval rankings were precomputed. Generation time therefore excludes retrieval and reranking, whose latency is timed separately on this machine in `results/member3-rerank-v1/end-to-end-*.json`.

## Measured generation cost (mean per answer, from `qa-summary.json`)

| System | Prompt tokens | Output tokens | Request latency |
|---|---:|---:|---:|
| BM25 | 2,206 | 75 | 7.36 s |
| Dense | 2,118 | 79 | 7.17 s |
| RRF | 2,268 | 87 | 7.83 s |
| Always-rerank | 2,300 | 90 | 8.06 s |
| Adaptive | 2,305 | 90 | 8.03 s |
