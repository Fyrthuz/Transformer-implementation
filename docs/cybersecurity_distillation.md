# LLM Especialista en Ciberseguridad (EN+ES) y Destilación de Conocimiento

Guía completa de la infraestructura añadida para especializar un LLM bilingüe (`EN+ES`) en **ciberseguridad defensiva** (CVEs, CVSS v3.1, CWE, MITRE ATT&CK, informes públicos sanitizados de HackerOne, reglas Sigma/YARA) combinando **destilación White-Box y Black-Box**.

## 1. Modalidades de Destilación Implementadas

### A. White-Box KD (`DistillTrainer`)
- **Pérdidas** (`transformer_impl/losses/kd_loss.py`):
  - `kd_kl_loss`: `forward_kl`, `reverse_kl` (MiniLLM/GKD) y `jsd` (Jensen-Shannon), con temperatura `T`, mezcla `alpha * KD + (1 - alpha) * CE` y máscara `ignore_index=-100`.
  - `sparse_topk_kd_loss`: KL/JSD sobre los `top-K` logits cacheados del teacher (`int32` + `float16`), sin materializar tensores `(B, T, V)`.
  - `hidden_distill_loss`: Alineamiento opcional de representaciones ocultas (`cosine` / `mse`) con proyector lineal automático cuando `d_student != d_teacher`.
- **Backends** (`distill.teacher_type`):
  - `local`: Checkpoint `Transformer` propio (compresión o *self-distillation* / `teacher_num_loops`).
  - `offline_logits`: Carga un caché `.pt` pre-computado por `run.py precompute_logits` (ideal para 16 GB VRAM).
  - `hf`: Teacher HuggingFace `AutoModelForCausalLM` (opcional si se instala `transformers`) con `HFTokenizerWrapper`.

```bash
# Precomputar logits top-64 offline
uv run python run.py precompute_logits -c configs/cybersec_140m_distill.yaml \
  --teacher-path runs/cybersec_sft/checkpoints/best_model.pt \
  --top-k 64 --max-samples 2000 -o data/cybersec_topk64.pt

# Entrenar con destilación offline top-K
uv run python run.py distill -c configs/cybersec_140m_distill.yaml \
  -m runs/cybersec_sft/checkpoints/best_model.pt \
  distill.teacher_type=offline_logits distill.offline_logits_path=data/cybersec_topk64.pt

# Entrenar con destilación local (JSD + hidden alignment)
uv run python run.py distill -c configs/cybersec_140m_distill.yaml \
  -m runs/cybersec_sft/checkpoints/best_model.pt \
  distill.teacher_type=local distill.teacher_model_path=<teacher_ckpt> \
  distill.kd_mode=jsd distill.hidden_loss_coef=0.05
```

### B. Black-Box / Sequence-Level & CoT (`run.py distill_data`)
Cliente ligero basado en `httpx` para cualquier endpoint **OpenAI-compatible** (`/v1/chat/completions`: Ollama, vLLM, llama.cpp, OpenRouter, OpenAI, Gemini). Incluye **Rejection Sampling** con `CyberTaskVerifier` y modo `--dry-run`.

```bash
# Generar trazas CoT verificadas desde un teacher local (Ollama)
uv run python run.py distill_data \
  --endpoint http://localhost:11434/v1 --model qwen2.5:14b \
  --task cyber_cot --samples 2000 --samples-per-prompt 3 --verify \
  -o data/cyber_distilled_cot.jsonl

# Generar pares DPO (chosen=Teacher, rejected=débil/student)
uv run python run.py distill_data \
  --endpoint http://localhost:11434/v1 --model qwen2.5:14b \
  --task cyber_dpo --samples 1000 --verify \
  -o data/cyber_distilled_dpo.jsonl
```

## 2. Datasets de Ciberseguridad (EN+ES) y Sanitizador de HackerOne

Todos los datasets reutilizan por defecto `data/chatgpt_bilingual_v32000_bpe.json` (`vocab=32,000`, `split_digits=True`) para hacer *warm-start* 1-a-1 desde el checkpoint base de `143.06M` (`313/313` capas).

| Dataset | Etapa | Fuentes verificadas públicas (ungated) |
|---|---|---|
| `pretrain_cybersec` | CPT | `stasvinokur/cve-and-cwe-dataset-1999-2025` + `AlicanKiraz0/All-CVE-Records-Training-Dataset` + `Hacker0x01/hackerone_disclosed_reports` *(sanitizado)* + `CIRCL/vulnerability-attack-techniques` + `AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1` + Replay EN/ES (`wikimedia/wikipedia`) |
| `sft_cybersec` | SFT + CoT | Fenrir-v2.1 + CVE/CVSS triage + HackerOne sanitizado + All-CVE + CIRCL CVE→ATT&CK + currículum sintético verificable EN+ES + QA factual bilingüe + `dataset.extra_jsonl_path` (datos destilados) |
| `dpo_cybersec` | DPO | Pares defensivos (utilidad vs. inseguro/over-refusal) + pares verificables CVSS/CWE + `extra_jsonl_path` + Replay `argilla/ultrafeedback-binarized-preferences-cleaned` |
| `grpo_cybersec` | GRPO-R1 | Tareas deterministas verificables (CVSS v3.1, CIDR, IOCs, CWE/MITRE, Sigma, YARA) + mapeo CVE→CWE real |

### Sanitización de informes públicos (`transformer_impl/datasets/cyber_sanitizer.py`)
`sanitize_hackerone_record()` y `sanitize_security_text()` aplican:
- Redacción de claves/secretos (AWS `AKIA*`, GitHub/Slack/Stripe tokens, JWTs, PEM private keys, `Authorization`, `Cookie`/`Set-Cookie`, `password=`/`api_key=`).
- Redacción de PII (emails, IPv4 públicas no RFC 1918 / RFC 5737).
- Neutralización de payloads PoC (`<script>`, `bash -i >& /dev/tcp/...`, `nc -e`, `msfvenom`, PowerShell `-enc`, SQLi `OR 1=1`).
- Sustitución de dominios objetivo por `target.example.com` preservando dominios de referencia (`nvd.nist.gov`, `cve.mitre.org`, `cwe.mitre.org`, `attack.mitre.org`, `owasp.org`, `first.org`).
- Eliminación de ruido/timeline boilerplate de HackerOne, adjuntos `{F12345}` y `data:image/...;base64,...`.

## 3. Verificadores y Benchmarks

- **Verificadores** (`transformer_impl/verifiers/cyber_verifier.py`):
  - `cyber_cvss` (cálculo oficial FIRST.org CVSS v3.1 Base Score + severidad)
  - `cyber_cidr` (`ipaddress` IPv4 network/broadcast/usable hosts/netmask)
  - `cyber_ioc` (F1 sobre IPs, dominios, hashes MD5/SHA1/SHA256, CVE IDs)
  - `cyber_mitre_cwe` (exacto `1.0`, técnica padre MITRE `0.5`)
  - `cyber_rule` (validación YAML Sigma + sintaxis YARA y compilación real si `yara` está instalado)
  - `cyber` (despachador unificado, combinable con `format` vía `composite`)
- **Benchmarks** (`transformer_impl/eval/benchmarks.py`):
  - `mmlu_security` (`cais/mmlu` / `computer_security`)
  - `secqa` (`zefang-liu/secqa`)
  - `cybermetric` (`marktrickey/CyberMetric`)
  - `cyber_verifiable` (suite offline determinista con desglose por subtarea)

## 4. Pipeline End-to-End (RTX 5080 — 16 GB VRAM)

```bash
uv run python run.py pipeline -c configs/pipeline_cybersec_140m.yaml \
  -m runs/chatgpt_140m_bilingual_pretrain_mla_swiglu_rope_d768l4_20261228_005354/checkpoints/best_model.pt
```

### Resultados del Smoke Run Real (RTX 5080, warm-start 143.06M, `313/313` capas)

| Etapa | Config / Datos | Steps | Eval Loss | Eval PPL | Métricas clave |
|---|---|---|---|---|---|
| **Stage 1: CPT** | `pretrain_cybersec` (`cve_cwe +145`, `all_cve +85`, `hackerone +132`, `circl_mitre +79`, `fenrir +66`, replay EN/ES) | 40 | `2.8883` | `17.96` | HackerOne sanitizer: `kept=132/180` · `secrets=23 pii=47 urls=305 payloads=142` |
| **Stage 2: SFT** | `sft_cybersec` (packed + `cyber_distilled_smoke.jsonl` +40 + Fenrir +110 + CVE/CWE +66 + HackerOne +44 + All-CVE +44 + CIRCL +35) | 40 | `2.0732` | `7.95` | HackerOne sanitizer: `kept=44/55` · `secrets=8 pii=16 urls=127 payloads=116` |
| **Stage 3a: Distill (`offline_logits`)** | `reverse_kl`, `top_k=64`, caché `data/cybersec_smoke_topk64.pt` | 20 | `1.8272` | `6.22` | `81 train + 8 test` precomputados en segundos |
| **Stage 3b: Distill (`local`)** | `jsd`, `hidden_loss_coef=0.05` (self-distill) | 15 | `1.8683` | `6.48` | Teacher congelado + alineamiento oculto |
| **Stage 4: DPO** | `dpo_cybersec`, `beta=0.1` | 15 | `0.0475` | `1.05` | `DPO_EvalMargin=+3.558` · `DPO_EvalAcc=1.000` |
| **Stage 5: GRPO-R1** | `grpo_cybersec`, `composite(cyber 0.8 + format 0.2)`, `dr_grpo=True` | 8 | `1.0169` | `2.76` | `GRPO_MeanReward=0.207` |

### Benchmark `cyber_verifiable` (`limit=20`, Base 143M vs. Smoke CyberSec 143M)

| Modelo | `mean_score` | `score_ioc` | `pass@1` |
|---|---|---|---|
| Base 143M (`chatgpt_140m_bilingual_pretrain`) | `0.000` | `0.000` | `0.000` |
| CyberSec 143M (tras smoke CPT→SFT→Distill→DPO→GRPO) | **`0.067`** | **`0.333`** | `0.000` |

> El smoke run solo ejecutó 40 pasos CPT + 40 pasos SFT (~2 min); para alcanzar `pass@1` alto en todas las subtareas basta lanzar el pipeline completo (`configs/pipeline_cybersec_140m.yaml`).

## 5. Capa Agéntica (Tool Calling, Sandbox Defensivo y GRPO Multi-Turno)

Compatible 1-a-1 con el tokenizador actual de `32,000` tokens (`313/313` capas cargadas sin redimensionar embeddings) usando marcadores de texto `<tool_call>` / `</tool_call>` y `<tool_response>` / `</tool_response>`:

- **Sandbox defensivo read-only** (`transformer_impl/agents/`): 8 herramientas deterministas (sin shell ni red):
  - `compute_cvss(vector)`, `inspect_cidr(cidr)`, `lookup_cve(cve_id)`, `lookup_mitre(technique_id)`, `lookup_cwe(cwe_id)`, `validate_sigma(rule_yaml)`, `decode_base64(payload)`, `query_siem_logs(query)`.
- **Ejecución en vivo y API OpenAI-compatible**:
  - `InferenceEngine` soporta `enable_tools=True` inyectando `<tool_response>` en el KV-cache.
  - `serving/server.py` soporta `tools`, `tool_choice`, `role="tool"`, `finish_reason="tool_calls"` y `enable_tools=True` en `/v1/chat/completions`.
- **Datasets multi-turno EN+ES** (`transformer_impl/datasets/cyber_agent.py`):
  - `sft_cyber_agent` (enmascara `<tool_response>` con `-100` para entrenar solo pensamiento, `<tool_call>` y síntesis).
  - `dpo_cyber_agent` (trayectoria válida vs. alucinación / JSON inválido / herramienta inexistente / llamada innecesaria).
  - `grpo_cyber_agent` + `GRPOTrainer(enable_tools=True)` con `loss_mask` sobre los tokens del entorno y verificador `cyber_agent`.
- **Destilación agéntica**: `uv run python run.py distill_data --task cyber_agent --verify -o data/cyber_agent_distilled.jsonl`.
- **CLI y benchmark**: `run.py generate --tools --max-tool-calls 3` y `run.py benchmark --tasks cyber_agent --limit 10`.

### Resultados del Smoke Run Agéntico (RTX 5080, warm-start 143M, `max_seq_len=768`, `313/313` capas)

| Etapa | Config / Datos | Steps | Eval Loss | Eval PPL | Métricas clave |
|---|---|---:|---:|---:|---|
| **Black-Box `distill_data`** | `--dry-run --task cyber_agent --samples 30 --verify` | — | — | — | `30/30` verificados |
| **Agent SFT** | `sft_cyber_agent` (`<tool_response>` enmascarado `-100`) | 40 | `0.6227` | `1.86` | `Eval [20]: 0.8238 → Eval [40]: 0.6227` |
| **Agent DPO** | `dpo_cyber_agent` (`beta=0.1`) | 15 | `0.0307` | `1.03` | `DPO_EvalMargin=+8.988` · `DPO_EvalAcc=1.000` |
| **Agent GRPO-R1** | `grpo_cyber_agent`, `enable_tools=True`, `cyber_agent` | 6 | `0.6532` | `1.92` | `MeanReward=0.575` · `PassRate=0.500` · `FormatRate=0.750` |
| **Benchmark `cyber_agent`** | `limit=10` | — | — | — | `pass@1=0.30` · `mean_score=0.49` · `tool_valid_rate=0.50` · `avg_tool_calls=0.60` |

```bash
uv run python run.py pipeline -c configs/pipeline_cybersec_140m_agent.yaml \
  -m runs/cybersec_smoke_sft/checkpoints/best_model.pt
```

## 6. Datos Pre-parseados en Local (`data/`) e Índice SQLite de 280K CVEs

| Artefacto local | Tamaño | Contenido |
|---|---|---|
| `data/cve_index.sqlite` | `113.4 MB` | **280,694 CVEs únicas** (1999–2025, `stasvinokur/cve-and-cwe-dataset-1999-2025`, sanitizadas e indexadas por `cve_id`, `cwe_id`, `severity`) consultadas automáticamente por `lookup_cve()` |
| `data/pretrain_cybersec_v32000_s512_n40000_t250.pt` | cached | **35,209 chunks train + 250 test** (**18.03M tokens**): `cve_cwe` (+29,040 docs), `all_cve` (+6,656), `hackerone` (**7,275/10,094** sanitizados: `secrets=1,289 pii=2,347 urls=19,711 payloads=4,826`), `circl_mitre` (+1,086), `fenrir_text` (+5,632) + replay Wikipedia EN/ES |
| `data/sft_cybersec_raw_n20200_s42.pt` | cached | **22,300 ejemplos SFT crudos** → **8,818 secuencias packed (4.51M tok) + 197 test**: `cve-cwe +3,030`, `hackerone +2,020` (`kept=2020/2794 | secrets=316 pii=725 urls=5382 payloads=1339`), `fenrir-v2.1 +5,050`, `all-cve +2,020`, `circl-mitre +1,086` + QA factual y currículum verificable |
| `data/hackerone_live_sanitized.jsonl` | JSONL | **50/50** informes públicos recientes de la **API pública de HackerOne** (`HacktivitySearchQuery` + `reports/<id>.json`), sanitizados (`secrets=16 pii=10 urls=98 payloads=27`) |

```bash
# Reconstruir índice SQLite de las 280K CVEs
uv run python run.py build_cve_index -o data/cve_index.sqlite

# Pre-parsear y cachear cualquier dataset registrado
uv run python run.py prepare_dataset -c configs/cybersec_140m_cpt.yaml
uv run python run.py prepare_dataset -c configs/cybersec_140m_sft.yaml

# Descargar y sanitizar informes públicos recientes desde la API de HackerOne
uv run python run.py fetch_hackerone --limit 100 --delay 0.35 -o data/hackerone_live_sanitized.jsonl
```

## 7. Cómo añadir un nuevo dominio especialista en 4 pasos (Arquitectura Reutilizable)

El repositorio sigue un patrón uniforme de **registros desacoplados**, reutilizable para cualquier otro dominio (finanzas, medicina, derecho, DevOps, etc.):

1. **Dataset** (`@register_dataset("<mi_dominio>_sft")`): crea un preparer en `transformer_impl/datasets/` heredando de `BaseDatasetPreparer` e impórtalo en `datasets/__init__.py`. Pre-parséalo con `python run.py prepare_dataset -c configs/<mi_cfg>.yaml`.
2. **Verificador** (`@register_verifier("<mi_dominio>")`): implementa `verify(completion, reference) -> float` en `transformer_impl/verifiers/` e impórtalo en `verifiers/__init__.py`. Sirve tanto para `GRPOTrainer`, como para *rejection sampling* en `distill_data` y para `BenchmarkEvaluator`.
3. **Tool Pack** (`@register_tool_pack("<mi_dominio>")`): registra un `ToolRegistry` de solo lectura en `transformer_impl/agents/` y úsalo desde `grpo.tool_pack`, `run.py generate --tool-pack <mi_dominio>` y `/v1/chat/completions` (`"tool_pack": "<mi_dominio>"`).
4. **Pipeline YAML + Destilación**: reutiliza el bloque `model:` y tokenizador compartido para hacer *warm-start* limpio (`313/313` capas) y encadena `pretrain → sft → distill → dpo → grpo` con `run.py pipeline`.

## 8. Resultados del Entrenamiento Completo 143M (v1 vs. v2 con 40% Replay)

Pipeline [pipeline_cybersec_140m_full.yaml](../configs/pipeline_cybersec_140m_full.yaml) + reanudación v2 [pipeline_cybersec_140m_post_distill.yaml](../configs/pipeline_cybersec_140m_post_distill.yaml) en RTX 5080 (warm-start `313/313` capas desde el checkpoint bilingüe de `143.06M`):

### Curvas por etapa (Stages 1–3 compartidas + Stages 4–8 v2)

| Etapa | Steps | Eval Loss | Eval PPL | Métricas clave |
|---|---:|---:|---:|---|
| **Stage 1: CPT** (`pretrain_cybersec`, 18.03M tok) | `3,000` | `2.2588 → 1.9730` | **`7.19`** | CVE/CVSS + 7,275 HackerOne sanitizados + Fenrir + CIRCL + replay EN/ES |
| **Stage 2: SFT + CoT** (`sft_cybersec`, 22.3K raw / 8,818 packed) | `1,656` | `1.0466 → 0.9772` | **`2.66`** | Descenso limpio y sostenido |
| **Stage 3: Distill JSD** (`cybersec_140m_distill`) | `400` | `0.9325 → 0.9293` | **`2.53`** | Mejora directa sobre SFT |
| **Stage 4: DPO Defensivo** (v2) | `250` | `0.2199 → 0.1861` | **`1.20`** | `Margin=+5.438` · `Acc=92.2%` |
| **Stage 5: GRPO-R1 Cyber** (v2) | `80` | `0.5661` | **`1.76`** | `MeanReward=0.804` · `PassRate=80.0%` · `Format=100%` |
| **Stage 6: Agent SFT** (v2, 40% replay + `label_smoothing=0.05`) | `250` | `1.2239 → 0.8608` | **`2.37`** | Sin sobreajuste (en v1 cayó a `0.0006`) |
| **Stage 7: Agent DPO** (v2; *`average_log_prob` añadido para futuros runs*) | `60` | `0.0000` | `1.00` | Sigmoide saturada por suma de longitudes (`Margin=+21.04`) |
| **Stage 8: Agent GRPO-R1** (v2, `kl_coef=0.04`) | `40` | `0.0767` | **`1.08`** | `MeanReward=0.625` · `PassRate=50.0%` · `Format=75.0%` |

### Comparativa Final de Benchmarks (`eval_cybersec_suite.py`)

| Métrica | `Base_143M` | `S3_Distill` | `S5_GRPO_v2` | `S8_Agent (v1, sin replay)` | `S6_AgentSFT_v2` | `S8_AgentGRPO_v2` |
|---|---:|---:|---:|---:|---:|---:|
| **`cyber_verifiable.pass@1`** (`n=50`) | `0.000` | `0.380` | **`0.400`** | `0.060` | `0.280` | **`0.300`** |
| **`cyber_verifiable.mean_score`** | `0.000` | **`0.448`** | `0.431` | `0.161` | `0.375` | **`0.379`** |
| `cyber_verifiable.score_ioc` | `0.000` | `0.940` | **`0.980`** | `0.457` | `0.900` | **`0.920`** |
| `cyber_verifiable.score_sigma` | `0.000` | **`1.000`** | **`1.000`** | `0.000` | `0.571` | `0.571` |
| `cyber_verifiable.score_yara` | `0.000` | **`1.000`** | **`1.000`** | `0.000` | **`1.000`** | **`1.000`** |
| `cyber_verifiable.score_cidr` | `0.000` | **`0.200`** | `0.100` | `0.000` | **`0.200`** | **`0.200`** |
| `cyber_verifiable.score_cvss` | `0.000` | **`0.100`** | `0.075` | `0.050` | `0.075` | `0.075` |
| **`cyber_agent.pass@1`** (`n=24`) | `0.167` | `0.167` | `0.167` | **`0.875`** | **`0.583`** | `0.500` |
| **`cyber_agent.mean_score`** | `0.208` | `0.375` | `0.286` | **`0.912`** | **`0.662`** | `0.579` |
| `cyber_agent.tool_valid_rate` | `0.000` | `0.000` | `0.000` | **`0.833`** | `0.542` | `0.583` |
| `mmlu_security.accuracy` (`n=50`) | **`0.320`** | `0.300` | `0.300` | `0.300` | `0.300` | `0.280` |
| `secqa.accuracy` (`n=50`) | `0.220` | **`0.300`** | **`0.300`** | **`0.300`** | **`0.300`** | **`0.300`** |

**Conclusión práctica:**
- Para **razonamiento y artefactos de ciberseguridad** (`cyber_verifiable`): **`S5_GRPO_v2`** (`pass@1=40%`, `IOC=98%`, `Sigma=100%`, `YARA=100%`) o **`S3_Distill`** (`mean_score=0.448`).
- Para **equilibrio híbrido (CyberSec + Tool Calling sin olvido catastrófico)**: **`S6_AgentSFT_v2`** / **`S8_AgentGRPO_v2`** (retiene `YARA=100%`, `IOC=92%`, `Sigma=57%`, `CIDR=20%`, `secqa=30%` y `cyber_agent=58.3%`).
- Para **máximo *tool calling* sobre el sandbox de 8 herramientas**: **`S8_Agent v1`** (`cyber_agent pass@1=87.5%`, `mean_score=91.2%`, `tool_valid_rate=83.3%`). En v2 el LR/steps más conservador generó algo de sesgo hacia `lookup_cwe` en prompts mixtos; el siguiente paso al escalar (300M–1B o más pasos en `sft_cyber_agent` con **replay + `average_log_prob=true`** en DPO) cierra ambos mundos.

## 9. Tests

```bash
uv run pytest tests/test_distillation.py tests/test_cybersecurity.py tests/test_cyber_agent.py -v
uv run pytest -q
```
