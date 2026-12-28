# Catálogo de Datasets (39 registrados)

Todos los datasets HuggingFace se descargan automáticamente (con soporte de `streaming` y límite `max_raw_docs` para corpora masivos). `reasoning_synth` se genera localmente de forma determinista y sin descargas. La suite **`chatgpt_bilingual`** (`pretrain_chatgpt_bilingual`, `sft_chatgpt_bilingual`, `dpo_chatgpt_bilingual`) comparte el mismo tokenizador BPE 32K **dígito-a-dígito** (`split_digits=True`, `chatgpt_bilingual_v32000_bpe.json`) y alinea embeddings 1-a-1 en las 4 etapas `Pretrain → SFT → DPO → GRPO-R1 → Serving`. `pretrain_diverse` y `chatbot_diverse` comparten `chatgpt_diverse_v{vocab_size}_bpe.json`. `sft_chatgpt_bilingual`, `chatbot_diverse` y `chatbot_reasoning` soportan **sequence packing** (`dataset.packing: true`).

## Pre-training (14)

| Nombre | ID | Fuente / HF Path | Notas |
|--------|----|------------------|-------|
| **Pretrain ChatGPT Bilingual (EN+ES)** | `pretrain_chatgpt_bilingual` | 35% `fineweb-edu` + 20% `wikipedia EN` + 20% `wikipedia ES` + 15% `cosmopedia-100k` + 10% `wikitext-103` | Streaming baja RAM, 100% densidad, BPE 32K `split_digits=True` |
| **Pretrain Diverse (EN)** | `pretrain_diverse` | 45% `cosmopedia-100k` + 35% `wikitext-103-raw-v1` + 20% `TinyStories` | Streaming multi-dominio, 100% densidad, cacheado, BPE compartido |
| TinyShakespeare | `tinyshakespeare` | local/auto | Char/BPE rápido |
| WikiText-2 | `wikitext2` | HuggingFace | Benchmark LM clásico |
| WikiText-103 | `wikitext103` | HuggingFace | Corpus LM medio |
| TinyStories | `tinystories` | `roneneldan/TinyStories` | 2.1M cuentos |
| FineWeb | `fineweb` | HuggingFace | Sample web alta calidad |
| OpenWebText | `openwebtext` | `Skylion007/openwebtext` | Streaming |
| Cosmopedia | `cosmopedia` | `HuggingFaceTB/cosmopedia-100k` | Texto sintético educativo |
| SmolLM-Corpus | `smollm_corpus` | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | Streaming |
| PG-19 | `pg19` | `deepmind/pg19` | Libros contexto largo (streaming) |
| C4 (en) | `c4_en` | `allenai/c4` (`en`) | Streaming |
| Wikipedia (en) | `wikipedia` | `wikimedia/wikipedia` (`20231101.en`) | Streaming |
| The Stack Smol | `the_stack_smol` | `bigcode/the-stack-smol` | Código fuente (streaming) |

## SFT / Chat / Code (9)

| Nombre | ID | Fuente / HF Path | Notas |
|--------|----|------------------|-------|
| **SFT ChatGPT Bilingual (EN+ES)** | `sft_chatgpt_bilingual` | `ultrachat_200k` + `alpaca-spanish` + `oasst1 (EN+ES)` + `alpaca-cleaned` + `dolly-15k` + QA factual bilingüe (80+ capitales/ciencia) + `gsm8k` + currículum math Niveles 1→4 (`<<expr=val>>`) | Sin `<think>` de relleno, packing opcional, BPE 32K `split_digits=True` |
| **Chatbot Diverse (EN)** | `chatbot_diverse` | 30% `ultrachat_200k` + 25% `alpaca-cleaned` + 15% `dolly-15k` + 15% `gsm8k` + 15% `reasoning_synth` | Multi-turno + `<think>...</think>`, packing opcional, BPE compartido con `pretrain_diverse` |
| Alpaca Cleaned | `alpaca_cleaned` | `yahma/alpaca-cleaned` | 52K instrucciones |
| OpenAssistant | `oasst1` | HuggingFace | 88K conversaciones |
| Dolly | `dolly` | HuggingFace | 15K instrucciones |
| UltraChat 200K | `ultrachat` | `HuggingFaceH4/ultrachat_200k` | Chat multi-turno |
| SlimOrca | `slimorca` | `Open-Orca/SlimOrca` | Razonamiento e instrucción |
| OpenHermes 2.5 | `openhermes` | `teknium/OpenHermes-2.5` | Instrucción diversa |
| CodeAlpaca 20K | `codealpaca` | `sahil2801/CodeAlpaca-20k` | Generación de código |

## Reasoning / Chain-of-Thought (11)

| Nombre | ID | Fuente / HF Path | Formato |
|--------|----|------------------|---------|
| Chatbot + Reasoning | `chatbot_reasoning` | `alpaca-cleaned` + `gsm8k` + `reasoning_synth` | Chat unificado `User:/Assistant:` + `<think>...</think>` + packing opcional |
| Reasoning Synth | `reasoning_synth` | Determinista local (sin descarga) | `<think>...</think>\n\boxed{ans}` (5 familias multipaso; válido para SFT y GRPO) |
| GSM8K | `gsm8k` | `openai/gsm8k` | GRPO math |
| GSM8K CoT | `gsm8k_cot` | `openai/gsm8k` | SFT + GRPO con `<think>...</think>` y `\boxed{}` |
| MATH | `math` | `hendrycks/math` | Math avanzada (`answer_num` extraído) |
| MBPP | `mbpp` | `google-research-datasets/mbpp` | Código Python + tests unitarios |
| OpenR1-Math | `openr1_math` | `open-r1/OpenR1-Math-220k` | Trazas R1 `<think>...</think>` |
| Bespoke-Stratos | `bespoke_stratos` | `bespokelabs/Bespoke-Stratos-17k` | Razonamiento destilado R1 |
| MetaMathQA | `metamathqa` | `meta-math/MetaMathQA` | Preguntas matemáticas aumentadas |
| NuminaMath-CoT | `numina_math` | `AI-MO/NuminaMath-CoT` | Olimpiadas y CoT matemático |
| Orca-Math | `orca_math` | `microsoft/orca-math-word-problems-200k` | Word problems |

## Alignment / Preference (5)

| Nombre | ID | Fuente / HF Path | Notas |
|--------|----|------------------|-------|
| **DPO ChatGPT Bilingual** | `dpo_chatgpt_bilingual` | `argilla/ultrafeedback-binarized-preferences-cleaned` | Formato `User:/Assistant:`, BPE 32K `split_digits=True` compartido |
| UltraFeedback | `ultrafeedback` | `argilla/ultrafeedback-binarized-preferences-cleaned` | 61K pares |
| Anthropic HH-RLHF | `hh_rlhf` | HuggingFace | 170K pares |
| Orca DPO Pairs | `orca_dpo` | `Intel/orca_dpo_pairs` | Preferencias de razonamiento |
| HelpSteer2 | `helpsteer2` | `nvidia/HelpSteer2` | Pares ordenados por `helpfulness` |

## Uso

Todos los tokenizadores BPE incluyen automáticamente los tokens especiales atómicos:
`<pad>`, `<unk>`, `<bos>`, `<eos>`, `<think>`, `</think>`, `<answer>`, `</answer>`.

```bash
uv run python run.py list
```
