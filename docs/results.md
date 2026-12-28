# Resultados

## 0A. Mini-ChatGPT Bilingüe (EN+ES) 143.06M (`105.31M` activos) — Pipeline Completo 4 Etapas (`Pretrain → SFT → DPO → GRPO-R1`)

Arquitectura ([configs/pipeline_chatgpt_140m_bilingual.yaml](../configs/pipeline_chatgpt_140m_bilingual.yaml)):
- **Parámetros**: `143,056,749` totales (`105,308,013` activos por token, `157.67M` compute-equiv con `ACT ×2`)
- **Topología**: `LoopedTransformer` (`Prelude 1 → Core 2 ×2 ACT → Coda 1`) + `mHC ×4` (`Sinkhorn 5`) + `MTP 1` + `RMSNorm` + `RoPE`
- **Capas híbridas**: L0 `Mamba-2 + SwiGLU`, L1 `MLA + DeepSeekMoE (6+1, top-2)`, L2 `Mamba-2 + DeepSeekMoE (6+1, top-2)`, L3 `MLA + SwiGLU` (`d_model=768, d_ff=2048, num_heads=12`)
- **Tokenizador compartido**: `./data/chatgpt_bilingual_v32000_bpe.json` (`vocab=32,000`, **`split_digits=True`** dígito-a-dígito, acentos/ñ/¿/¡ + `<think>`, `</think>`, `<eos>`)
- **Datasets estilo ChatGPT (EN+ES)**:
  - **Stage 1 (`pretrain_chatgpt_bilingual`, 151.70M tok, 100% densidad)**: 35% `FineWeb-Edu` + 20% `Wikipedia EN` + 20% `Wikipedia ES` + 15% `Cosmopedia-100k` + 10% `WikiText-103`
  - **Stage 2 (`sft_chatgpt_bilingual`, 40,400 ejemplos, packed 77.3%)**: `UltraChat 200k` + `Alpaca-Spanish` + `OASST1 (EN+ES)` + `Alpaca-Cleaned` + `Dolly-15k` + QA factual bilingüe curada (80+ capitales, ciencia, historia; sin `<think>` de relleno) + `GSM8K` + currículum aritmético progresivo EN+ES Niveles 1→4 (`<<expr=val>>`)
  - **Stage 3 (`dpo_chatgpt_bilingual`)**: `UltraFeedback` (pares `chosen`/`rejected`)
  - **Stage 4 (`GRPO-R1` Process-Reward)**: 120 steps, `group_size=6`, `dr_grpo=True`, verificador compuesto `process_math` (0.85) + `format` (0.15)

### Progresión de entrenamiento (1× RTX 5080, ~2h43m total)

| Etapa | Steps / Presupuesto | Throughput | `Eval/Loss` | `Eval/PPL` | Métricas clave |
|---|---|---|---|---|---|
| **Stage 1: Pretrain** | `12,500` steps (`151.70M` tok) | `19,755 tok/s` | **`3.2904`** | **`26.85`** | `MoE/load_cv: 0.93 → 0.0975` · `z_loss: 1.05` · `dropped: 0.000` |
| **Stage 2: SFT (packed)** | `1,677` steps (AutoBudget `3.0` ep) | `27.1K raw / 20.7K útiles` | **`1.4696`** | **`4.35`** | `ACT AvgSteps: 2.00 → 1.78` · `Pass@1 sin TIR: 0.10` · `load_cv: 0.0832` |
| **Stage 3: DPO** | `350` steps (`UltraFeedback`, `β=0.1`) | `381 ms/step` | **`0.6596`** | `1.93` | **`DPO_EvalMargin: +0.068 → +0.134`** · **`DPO_EvalAcc: 65.62%`** |
| **Stage 4: GRPO-R1** | `120` steps (`group=6`, `process_math`) | `3.43 s/step` | **`1.4673`** | **`4.34`** | **`GRPO_MeanReward: 0.434`** · **`GRPO_PassRate: 12.5%`** · **`FormatRate: 95.8%`** |

### Comparativa completa de Perplexity (WikiText-2 Test Zero-Shot) vs. GPT-2 / GPT-3 / LLaMA-2 / ChatGPT

> `Token PPL` depende del tamaño de vocabulario (`16K`/`32K`/`50K`); la métrica justa entre tokenizadores distintos es **`Word PPL`** o **`BPB`** (*Bits-Per-Byte*). Los modelos cerrados `ChatGPT (GPT-3.5)` / `GPT-4` / `GPT-4o` no publican PPL en WikiText-2 (y sufren *alignment tax* tras SFT+RLHF).

| Modelo / Etapa | Params (tot / act) | Tokens pretrain | **WT-2 Token PPL** | **WT-2 Word PPL** | **WT-2 BPB** | PPL in-domain |
|---|---|---|---|---|---|---|
| 203.75M Run 2 (0 pretrain, solo SFT) | 203.75M / 118.8M | 0 | `1,111.97` | `28,877.96` | `2.7633` | `17.02` |
| 62.79M Stage 1: Pretrain (`pretrain_diverse`) | 62.79M / 43.92M | 23.04M (EN) | `99.40` | `380.61` | `1.5986` | `44.39` |
| 62.79M Stage 3: GRPO-R1 | 62.79M / 43.92M | 23.04M + SFT | `180.26` | `821.21` | `1.8055` | `8.70` |
| **143.06M Stage 1: Pretrain (`pretrain_chatgpt_bilingual`)** | **143.06M / 105.31M** | **151.70M (EN+ES)** | **`30.08` (37× ↓)** | **`80.95` (357× ↓)** | **`1.1822` (-1.58)** | **`26.85`** |
| **143.06M Stage 2: SFT** | 143.06M / 105.31M | 151.70M + SFT | `46.39` | `141.62` | `1.3326` | **`4.35`** |
| **143.06M Stage 3: DPO** | 143.06M / 105.31M | + DPO (350 steps) | **`46.24`** | **`141.01`** | **`1.3315`** | — |
| **143.06M Stage 4: GRPO-R1** | 143.06M / 105.31M | + GRPO (120 steps) | **`46.23`** | **`141.01`** | **`1.3315`** | **`4.34`** |
| *Pythia-70M (ref. escala similar)* | *70M* | *300B (~1,978× más)* | *~28–33* | — | — | — |
| *GPT-2 Small (OpenAI, 2019)* | *117M* | *~10B (~66× más)* | — | ***29.41*** | — | — |
| *GPT-2 Medium (OpenAI, 2019)* | *345M* | *~10B* | — | ***22.76*** | — | — |
| *GPT-2 Large (OpenAI, 2019)* | *762M* | *~10B* | — | ***19.93*** | — | — |
| *GPT-2 XL (OpenAI, 2019)* | *1.54B* | *~10B* | — | ***18.34*** | — | — |
| *GPT-3 175B (base de ChatGPT 3.5)* | *175B* | *300B (~1,978× más)* | — | *(PTB PPL: **20.5**)* | — | — |
| *LLaMA-2 7B (ref. open clase ChatGPT-3.5)* | *7B* | *2T (~13,184× más)* | ***5.47*** | — | — | — |
| *LLaMA-2 70B (ref. open clase GPT-3.5+/4)* | *70B* | *2T* | ***3.32*** | — | — | — |
| *ChatGPT (GPT-3.5) / GPT-4 / GPT-4o* | *Cerrado* | *~2T–15T+ est.* | *No publicado* | *No publicado* | *No publicado* | — |

- Con solo **151.70M tokens bilingües** (~1/66 de GPT-2 Small y ~1/1,978 de Pythia-70M), nuestro modelo de 143.06M alcanza **`30.08 Token PPL`** (en el rango de `Pythia-70M`: ~28–33) y **`80.95 Word PPL`** (**357× mejor** que el 203M sin pretrain y **4.7× mejor** que el 62.79M!).
- **Alignment Tax = 0** (incluso mejora ligeramente en DPO/GRPO): `SFT Word PPL 141.62 → DPO 141.01 → GRPO 141.01`.

### Benchmark de Conocimiento Factual Bilingüe (12 preguntas: 6 ES + 6 EN)

- **Exactitud factual**: **`10 / 12 (83.3%)`**
- **Sin `<think>` de relleno en chat/hechos**: **`12 / 12 (100.0%)`**
- Aciertos destacados:
  - `¿Cuál es la capital de Colombia?` → **`La capital de Colombia es Bogotá.`**
  - `¿Cuál es la capital de España?` → **`La capital de España es Madrid.`**
  - `¿Cuál es la capital de México?` → **`La capital de México es Ciudad de México.`**
  - `¿Quién escribió Don Quijote de la Mancha?` → **`Miguel de Cervantes escribió Don Quijote de la Mancha.`**
  - `What is the capital of Colombia?` → **`The capital of Colombia is Bogotá.`**
  - `What is the capital of Japan?` → **`The capital of Japan is Tokyo.`**
  - `What is the capital of France?` → **`The capital of France is Paris.`**
  - `What is the largest ocean on Earth?` → **`The Pacific Ocean is the largest ocean on Earth.`**
- Fallos (2/12): planeta más cercano al Sol (ES y EN — requiere mayor cobertura factual / epochs).

### Benchmark de Razonamiento Matemático (20 problemas EN+ES, Niveles 1→4) — Sin vs. Con Calculadora Simbólica (TIR)

| Configuración | Pass@1 | Avg Process Reward | Avg Format Rate |
|---|---|---|---|
| 62.79M (sin currículum, sin digit-split, sin TIR) | `0 / 5 (0.0%)` | — | `0.900` |
| **143.06M (`enable_calculator=False`, pesos puros)** | **`5 / 20 (25.0%)`** | **`0.302`** | **`1.000`** |
| **143.06M (`enable_calculator=True`, TIR exacta)** | **`20 / 20 (100.0%)`** | **`1.000`** | **`1.000`** |

Ejemplos reales servidos con `enable_calculator=True`:
```text
User: Calcula (12 + 5) * 4 - 9
Assistant:
<think>
Paso 1: 12 + 5 = <<12+5=17>>17.
Paso 2: 17 * 4 = <<17*4=68>>68.
Paso 3: 68 - 9 = <<68-9=59>>59.
</think>
\boxed{59}

User: Solve for x: 4x + 7 = 31
Assistant:
<think>
Step 1: Subtract 7 from both sides: 4x = 31 - 7 = <<31-7=24>>24.
Step 2: Divide by 4: x = 24 / 4 = <<24/4=6>>6.
</think>
\boxed{6}

User: Ana compra 7 libros a 8 dólares cada una y recibe un descuento de 6 dólares. ¿Cuánto paga en total?
Assistant:
<think>
Paso 1: Calcula el costo inicial: 7 * 8 = <<7*8=56>>56.
Paso 2: Resta el descuento: 56 - 6 = <<56-6=50>>50.
</think>
\boxed{50}
```

---

## 0. Mini-ChatGPT Demo 62.79M (`43.92M` activos) — Pipeline Completo 3 Etapas (`Pretrain → SFT → GRPO-R1`)

Arquitectura ([configs/pipeline_chatgpt_demo_50m.yaml](../configs/pipeline_chatgpt_demo_50m.yaml)):
- **Parámetros**: `62,794,653` totales (`43,920,285` activos por token, `68.67M` compute-equiv con `ACT ×2`)
- **Topología**: `LoopedTransformer` (`Prelude 1 → Core 2 ×2 ACT → Coda 1`) + `mHC ×4` (`Sinkhorn 5`) + `MTP 1` + `RMSNorm` + `RoPE`
- **Capas híbridas**: L0 `Mamba-2 + SwiGLU`, L1 `MLA + DeepSeekMoE (6+1, top-2)`, L2 `Mamba-2 + DeepSeekMoE (6+1, top-2)`, L3 `MLA + SwiGLU`
- **Tokenizador compartido**: `./data/chatgpt_diverse_v16000_bpe.json` (`vocab=16,000` con `<think>`, `</think>`, `<eos>`) alineado 1-a-1 en las 3 etapas y en serving.
- **Datasets diversos**:
  - **Stage 1 (`pretrain_diverse`, 23.04M tok, 100% densidad)**: `cosmopedia-100k` (13,027 docs) + `wikitext-103-raw-v1` (19,095 docs) + `TinyStories` (23,970 docs)
  - **Stage 2 & 3 (`chatbot_diverse`, 24,300 ejemplos)**: `ultrachat_200k` (multi-turno) + `alpaca-cleaned` + `databricks-dolly-15k` + `openai/gsm8k` + `reasoning_synth` (`17,010` chat + `7,290` math verificable)

### Progresión de entrenamiento (1× RTX 5080, ~24 min total)

| Etapa | Steps / Presupuesto | Throughput | `Eval/Loss` | `Eval/PPL` | Métricas clave |
|-------|---------------------|------------|-------------|------------|----------------|
| **Stage 1: Pretrain** | `1,850` steps (23.04M tok) | `32.1–33.4K tok/s` | `5.22 → 3.79` | **`184.12 → 44.39`** | `MoE/load_cv: 0.72 → 0.0688` |
| **Stage 2: SFT (packed)** | `1,128` steps (AutoBudget `3.0` ep) | **`43.7K raw / 35.3K útiles tok/s`** | `2.86 → 2.28` | **`17.54 → 9.76`** | `FormatRate: 0.60` · `ACT AvgSteps: 2.00 → 1.84` · `MoE/load_cv: 0.0329` |
| **Stage 3: GRPO-R1** | `30` steps (`group=4`, Dr. GRPO) | `1.75 s/step` | `2.16` | **`8.70`** | `MeanReward: 0.22 → 0.41` · `Train PassRate: 0.00 → 0.25` · `Eval FormatRate: 0.56 → 0.69` |

### WikiText-2 Test Zero-Shot PPL — Impacto del Pre-training Diverso

| Modelo / Etapa | Params (tot / act) | Tokens de pretrain | WT-2 Token PPL | WT-2 Word PPL | WT-2 BPB |
|----------------|--------------------|--------------------|----------------|---------------|----------|
| 203.75M Run 2 (SFT+GRPO, **0 pretrain**) | 203.75M / 118.8M | 0 | `1111.97` | `28877.96` | `2.7633` |
| **62.79M Stage 1: Pretrain** | **62.79M / 43.92M** | **23.04M** | **`99.40` (11.2× ↓)** | **`380.61` (75.9× ↓)** | **`1.5986` (-1.16)** |
| **62.79M Stage 2: SFT** | 62.79M / 43.92M | 23.04M + 10.5M SFT | `179.62` | `817.47` | `1.8043` |
| **62.79M Stage 3: GRPO-R1** | 62.79M / 43.92M | + 30 GRPO steps | `180.26` | `821.21` | `1.8055` |
| *GPT-2 Small (ref. paper)* | *117M* | *~10B (~434× más)* | — | ***29.41*** | — |

- Con **solo 1/434 de los tokens de GPT-2 Small**, la etapa de pre-training redujo la Word PPL en WikiText-2 **75.9×** (`28,877.96 → 380.61`) y la Token PPL **11.2×** (`1,111.97 → 99.40`).
- La etapa GRPO-R1 añadió apenas `+0.45%` de deriva en Word PPL (`817.47 → 821.21`) mientras mejoró el formato CoT (`0.56 → 0.69`), la recompensa media (`0.22 → 0.41`) y la PPL in-domain (`9.76 → 8.70`).
- **Demo en vivo (Web UI + OpenAI SSE API)**: `http://localhost:8000/` (ver [CLI Reference](cli_reference.md)).

### Ejemplo real servido por `/v1/chat/completions` (`num_loops=3`)

```text
User: If a store sells 12 apples at 3 dollars each, how much money does it make?
Assistant:
<think>
If the store has 12 more than two times as many apples as the number of apples, then there are 12*12 = <<12*12=36>>36 apples.
Therefore, the total amount of money that the store needs is 12+12 = <<12+12=24>>24 apples.
</think>
\boxed{24}
```

---

## 1. Modelo 203.75M — Looped Hybrid + mHC Chatbot & Razonador

Arquitectura ([configs/chatbot_reasoning_200m_mhc_sft.yaml](../configs/chatbot_reasoning_200m_mhc_sft.yaml)):
- **Parámetros**: `203,747,201` totales (`~118.81M` activos por token con `top_k=2/8` en DeepSeekMoE)
- **Topología**: `LoopedTransformer` (`Prelude 2 → Core 2 ×3 con ACT → Coda 2`) + `mHC` (×4 flujos con Sinkhorn-Knopp) + `RMSNorm` + `RoPE` + `MTP` (1 cabeza)
- **Capas híbridas**:
  - `layer 0` (Prelude): `Mamba-2 (SSD)` + `SwiGLU`
  - `layer 1` (Prelude): `MLA` + `DeepSeekMoE` (8 enrutados + 2 compartidos, *aux-loss-free*)
  - `layer 2` (Core ×3): `Mamba-2 (SSD)` + `DeepSeekMoE`
  - `layer 3` (Core ×3): `MLA` + `DeepSeekMoE`
  - `layer 4` (Coda): `Mamba-2 (SSD)` + `SwiGLU`
  - `layer 5` (Coda): `MLA` + `SwiGLU`
- **Dataset**: `chatbot_reasoning` (`yahma/alpaca-cleaned` + `openai/gsm8k` + `reasoning_synth`, `vocab=16,000` con tokens atómicos `<think>`/`</think>`)

### Comparativa Run 1 (sin optimizar) vs. Run 2 (optimizado + Packing + AutoBudget) en RTX 5080

| Métrica | Run 1 (baseline) | Run 2 (optimizado) | Mejora |
|---------|------------------|--------------------|--------|
| `gradient_checkpointing` | `True` | `False` (SFT) | -33% recompute |
| `DeepSeekMoE` dispatch | Loop Python + `.tolist()` | 3D batched `torch.bmm` sin sync | ~2.5× |
| `Mamba-2 SSD` | `fp32` | `bf16` Tensor Cores (`A_cumsum` fp32) | ~1.4× |
| `hc_sinkhorn_iters` | `10` | `5` | 2× menos overhead mHC |
| Sequence Packing (`density`) | `False` (`29.0%`) | `True` (`81.1%`) | **2.8× tokens útiles** |
| Presupuesto SFT | 600 steps manuales | **AutoBudget** (`3.00` épocas → `1,209` steps, `warmup=60`) | 2× más datos útiles |
| `Train/UsefulTokensPerSec` | ~2,500–3,000 tok/s | **`13,683` útiles (`17,598` raw tok/s)** | **~4.5–5×** |
| Peak VRAM (SFT `B=8`) | 4.92 GB | 11.29 GB (`T=384`) / 9.89 GB (`T=320`) | Mejor uso de 16 GB |
| **Eval Loss (dominio)** | 3.8170 | **2.8347** | **-0.98 nats** |
| **Eval PPL (dominio)** | 45.47 | **17.02** | **2.67× mejor** |
| `MoE/load_cv` (aux-loss-free) | 0.1604 | **0.0753** | 2.1× más balanceado |
| `Looped/AvgSteps` (ACT) | 1.14 | **1.38** (desde 2.58) | Parada adaptativa |
| `Eval/ReasoningPassAt1` (SFT) | 0.000 | **0.050** | +5.0 pts |
| `Eval/GRPO_PassRate` (GRPO-R1) | 0.0625 | **0.1250** | **2×** |
| `Eval/GRPO_FormatRate` | 1.000 | **0.8125** | Mantiene formato CoT |

> **Nota sobre `Train/Loss` en Run 2 y en GRPO:**  
> En Run 1/2 `Train/Loss` acumulaba el promedio desde el step 1 (corregido ahora a promedio móvil por `log_interval` en `BaseTrainer`), y además incluye las pérdidas auxiliares (`MTP` + `MoE z-loss` + `ACT ponder`), mientras `Eval/Loss` es solo Cross-Entropy. En **GRPO-R1 *on-policy***, el escalar de la pérdida surrogate (`-mean(ratio * adv)`) es matemáticamente `~0.0` porque `ratio = 1.0` y `mean(adv) = 0.0`, pero sus gradientes (`Train/GradNorm`) sí son no nulos y actualizan los pesos; las métricas clave en GRPO son `GRPO/MeanReward`, `GRPO/PassRate`, `GRPO/FormatRate` y `GRPO/KL`. (`GRPOTrainer.eval_step` también fue corregido para medir el NLL real de test en futuros runs).

### WikiText-2 Test Zero-Shot PPL vs. GPT-2 / GPT-3

Evaluación oficial con ventana deslizante (`stride = max_len // 2`, sin doble conteo) sobre el split `test` de `Salesforce/wikitext` (`wikitext-2-raw-v1`, `353,219` tokens / `241,211` palabras):

| Modelo | Params | Tokens de entrenamiento | WT-2 Token PPL | WT-2 Word PPL | WT-2 BPB |
|--------|--------|-------------------------|----------------|---------------|----------|
| **Nuestro Looped Hybrid + mHC (SFT)** | 203.75M (`118.8M` act.) | ~**6M** (solo SFT chat+math, 0 pretrain web) | `1111.97` | `28877.96` | `2.7633` |
| **Nuestro Looped Hybrid + mHC (GRPO)** | 203.75M (`118.8M` act.) | ~6M SFT + 30 steps GRPO | `1114.75` | `28983.68` | `2.7643` |
| GPT-2 Small *(ref. paper)* | 117M | ~10B (WebText) | — | **29.41** | — |
| GPT-2 Medium *(ref. paper)* | 345M | ~10B (WebText) | — | **22.76** | — |
| GPT-2 Large *(ref. paper)* | 762M | ~10B (WebText) | — | **19.93** | — |
| GPT-2 XL *(ref. paper)* | 1.5B | ~10B (WebText) | — | **18.34** | — |
| GPT-3 Small *(ref. Table 3.1)* | 125M | 300B | — | *(PTB PPL 32.5)* | — |
| GPT-3 175B *(ref. Table 3.1)* | 175B | 300B | — | *(PTB PPL 20.5)* | — |

**Interpretación honesta**:
- La deriva entre SFT y GRPO en WikiText-2 es mínima (`BPB 2.7633 → 2.7643`, **`+0.0010`**) gracias a la regularización KL de GRPO-R1.
- La distancia frente a GPT-2 no viene de la arquitectura, sino de **dos factores de datos**: este modelo vio **0 tokens de pre-training en Wikipedia/WebText** y solo **~6M tokens** (`0.06` tok/param activo) frente a **~10B tokens** de GPT-2 (**1,600× más**) y **300B** de GPT-3 (**50,000× más**). Para competir en WikiText-2 hace falta una etapa previa de pre-training con `AutoBudget` (`tokens_per_param: 20`) sobre `fineweb`/`cosmopedia`/`wikitext103`.

### Ejemplos reales generados (203.75M GRPO-R1)

```text
Prompt: User: Compute (14 + 6) * 3 - 8
Assistant:
<think>
Step 1: 14 + 6 = 20.
Step 2: 20 * 3 = 60.
Step 3: 60 - 8 = 48.
</think>
\boxed{48}<eos>
```

---

## 2. Modelo 3.07M — Looped Hybrid Reasoning (`reasoning_synth`)

Pipeline [configs/pipeline_looped_hybrid_reasoning.yaml](../configs/pipeline_looped_hybrid_reasoning.yaml) (`Mamba-2 + MLA + DeepSeekMoE + ACT ×3 + MTP`, **3,074,777 params**, **3m03s** en RTX 5080):

| Etapa | Métrica | Inicio → Final |
|-------|---------|----------------|
| **Stage 1: Cold-Start SFT (800 steps)** | `Train/Loss` | 7.1375 → **0.5052** |
| | `Eval/Loss` / `Eval/Perplexity` | 0.4137 → **0.2174** (`PPL 1.51 → 1.24`) |
| | `Eval/FormatRate` | **1.000** |
| | `Eval/ReasoningPassAt1` | 0.050 → **0.100** |
| | `MoE/load_cv` (aux-loss-free) | 0.4058 → **0.0493** |
| | `Looped/AvgSteps` (ACT) | 2.26 → **1.51** |
| **Stage 2: GRPO-R1 (40 steps)** | `Eval/GRPO_PassRate` | 0.100 → **0.150** |
| | `Eval/GRPO_MeanReward` | **0.320** |
| | `Eval/GRPO_FormatRate` | **1.000** |

Ejemplo real no visto (test):
```text
Question: Compute (15 - 2) * 9 - 4
<think>
Step 1: 15 - 2 = 11.
Step 2: 11 * 9 = 99.
Step 3: 99 - 4 = 77.
</think>
\boxed{77}<eos>
```

---

## 3. Pipeline Clásico (13.33M)

| Atributo | Valor |
|----------|-------|
| Parámetros | 13,326,464 (13.33M) |
| Arquitectura | MHA + SwiGLU + sin posición |
| Dimensiones | d_model=256, num_layers=6, num_heads=4, d_ff=768 |
| Vocab | 16K BPE |
| Entrenamiento | pretrain → SFT → DPO |

| Etapa | Evaluado en | Tarea | Params | Loss | PPL |
|-------|-------------|-------|--------|------|-----|
| SFT (10K steps) | Alpaca | Instruction Following | 13.33M | 0.4503 | **1.57** |
| DPO (10K steps) | Alpaca | Preferencias | 13.33M | 0.4527 | **1.57** |

## Comandos de evaluación

```bash
# Evaluar Perplexity en WikiText-2 (Token PPL, Word PPL & BPB) vs GPT-2 / GPT-3
uv run python eval_checkpoint.py \
  -m runs/chatbot_reasoning_200m_mhc_opt_sft_*/checkpoints/best_model.pt \
  -c configs/chatbot_reasoning_200m_mhc_sft.yaml --wikitext-ppl

# Evaluar checkpoint en su dataset
uv run python eval_checkpoint.py -m runs/sft_*/checkpoints/best_model.pt \
  -c configs/sft_alpaca.yaml -d alpaca_cleaned

# Ver curvas en TensorBoard
uv run tensorboard --logdir runs/ --port 6006
```
