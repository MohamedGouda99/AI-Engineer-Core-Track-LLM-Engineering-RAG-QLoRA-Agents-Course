# LLM Engineering Interview Prep — DevOps / SRE / LLMOps Senior Track

> **Audience:** Senior LLMOps / Platform / Infra engineer who has studied Ed Donner's LLM Engineering course and wants to walk into any LLM-platform interview with grounded, production-flavored answers.
>
> **Mindset shift:** A junior LLM engineer is asked "how does attention work?" A senior LLMOps engineer is asked "your chatbot started hallucinating in production at 3am — walk me through the next 30 minutes." This document optimizes for the second kind of question.

---

## Table of Contents

1. [How to use this document](#how-to-use-this-document)
2. [The LLMOps mental model](#the-llmops-mental-model)
3. [Course → Operational mapping](#course--operational-mapping)
4. [Week-by-week senior framing](#week-by-week-senior-framing)
   - [Week 1: Frontier APIs](#week-1--frontier-apis)
   - [Week 2: Tools, conversations, multi-modal](#week-2--tools-conversations-multi-modal)
   - [Week 3: Open-source models on GPUs](#week-3--open-source-models-on-gpus)
   - [Week 4: Model selection & code generation](#week-4--model-selection--code-generation)
   - [Week 5: RAG](#week-5--rag)
   - [Week 6: ML baselines & evaluation](#week-6--ml-baselines--evaluation)
   - [Week 7: Fine-tuning open-source LLMs](#week-7--fine-tuning-open-source-llms)
   - [Week 8: Multi-agent systems](#week-8--multi-agent-systems)
5. [The operational stack beyond the course](#the-operational-stack-beyond-the-course)
6. [SLOs & SLIs for LLM systems](#slos--slis-for-llm-systems)
7. [Capacity planning & GPU math](#capacity-planning--gpu-math)
8. [Incident response for LLM systems](#incident-response-for-llm-systems)
9. [System design templates](#system-design-templates)
10. [The 25 senior LLMOps interview questions](#the-25-senior-llmops-interview-questions)
11. [Cost & latency cheat sheet](#cost--latency-cheat-sheet)
12. [Glossary](#glossary)

---

## How to use this document

- **First pass:** Read top to bottom in one sitting (~2 hours). Get the framing.
- **Before each interview:** Re-read the relevant week section + the matching system-design template + the cost/latency cheat sheet.
- **During an interview:** When you don't know an answer, fall back to the **mental models** in §2 — they let you reason your way to a defensible position even on questions you've never seen.
- **After every interview:** Add the questions you got asked to §10 with your best answer. Compound the asset.

---

## The LLMOps mental model

Five frameworks that turn any unfamiliar question into a structured answer.

### 1. The "request/response × stateful/stateless" matrix

Every LLM call is **stateless** — the model has no memory. The "memory" is something *you* build by replaying conversation history. This single fact drives:
- **Caching strategy** (you can cache deterministic prefixes safely; cached tokens are 4–10× cheaper on every major provider)
- **Token economics** (cost is O(turns × avg_history_size) — quadratic if you're sloppy)
- **Multi-tenancy** (no cross-request contamination by default; *you* introduce that risk by sharing prompt prefixes)

### 2. The latency budget tree

Every LLM-backed feature has a latency budget. Decompose it like a trace:

```
User-perceived latency
├── Network (client → edge)            ~50ms
├── Auth + rate limit check             ~10ms
├── Pre-processing (PII scrub, etc.)    ~20ms
├── Retrieval (if RAG)
│   ├── Embed query                    ~30ms
│   └── Vector search                  ~50ms
├── LLM call
│   ├── TTFT (time to first token)    ~500ms-2s
│   └── TBT × N (time between tokens) ~30ms × tokens
└── Post-processing                    ~20ms
```

If the question is "make it faster," ask which **subtree** is the bottleneck before suggesting fixes. Streaming hides TTFT but doesn't hide total time. Caching collapses retrieval. Quantization shrinks LLM call but trades quality.

### 3. The eval-as-CI ladder

Production LLM quality is **not regression-tested by humans clicking around**. Senior orgs treat evals like unit tests. The ladder of maturity:

| Level | Practice | Cost | Coverage |
|-------|----------|------|----------|
| 0 | Spot-check by eye | Free | ~0% |
| 1 | Hand-graded golden set (50–500 items) | Cheap | A few critical paths |
| 2 | LLM-as-judge against reference answers | $$ | Whole product |
| 3 | LLM-as-judge + heuristic guardrails (groundedness, PII leak, refusal) | $$$ | Whole product + safety |
| 4 | Production traffic shadowed into eval pipeline; gates merges | $$$$ | Continuous |

Where you sit on this ladder is *the* most important signal of LLMOps maturity. Be ready to articulate where your last team was and where they should have been.

### 4. The cost waterfall

For a feature shipping at scale, cost = `requests × tokens_per_request × $_per_token`. You cut cost by attacking each factor:

| Lever | Typical savings | Trade-off |
|-------|-----------------|-----------|
| **Prompt caching** (static prefix) | 50–75% on input tokens | Reorder messages so static content is first |
| **Smaller model** (frontier-mini, fine-tuned 8B) | 5–10× | Quality drop unless task-specific tune |
| **Aggressive context trimming** | Linear in tokens cut | Risk losing context |
| **Batch / async** APIs | 50% | Latency: not real-time |
| **Self-host quantized OSS** | 10–100× at scale | Ops complexity, GPU capex/opex |
| **Semantic response cache** | 10–40% (depends on traffic shape) | Staleness, hash collisions |

### 5. Blast radius thinking

Every component has a **blast radius** — what fails if it fails. Senior interviewers test whether you reason about this:

- **Single LLM call:** blast radius = one user request. Mitigations: retries, fallback model.
- **Tool-calling agent:** blast radius = whatever the tools can do. A `delete_database` tool with no auth is a P0 incident waiting to happen.
- **Fine-tuned model in prod:** blast radius = every request routed to it until you can roll back.
- **Vector DB:** blast radius = every RAG request stale or wrong if reindexing fails.

The senior answer to "how would you build X?" almost always includes a sentence about isolating blast radius via feature flags, canary routing, or circuit breakers.

---

## Course → Operational mapping

| Week | Course primitive | LLMOps angle | Interview hook |
|------|------------------|--------------|----------------|
| 1 | Chat Completions API | Provider abstraction, retries, rate limits, statelessness | "How do you handle a rate-limited provider mid-conversation?" |
| 2 | Tools, Gradio, multi-modal | Streaming, async, tool side-effect safety, idempotency | "A tool call duplicated a charge. What's wrong with the architecture?" |
| 3 | HF + quantization + Colab | Self-hosted serving, GPU memory budgets, model loading times | "Llama-8B is OOM on A10G. Walk me through diagnosis." |
| 4 | Model selection / code gen | Multi-provider routing, A/B testing, cost-quality Pareto | "When do you swap GPT-5 for Llama-3.1-8B?" |
| 5 | RAG with LangChain + Chroma | Embedding pipeline, vector DB ops, eval-as-CI, drift | "Search quality degraded yesterday. Where do you start?" |
| 6 | ML baselines, eval | CI eval gates, statistical significance, baselines as guardrails | "Define a 'good enough' eval for shipping a chatbot." |
| 7 | QLoRA fine-tuning | Training infra, checkpointing, model registry, rollback | "Roll out a fine-tuned model to 1% of traffic. How?" |
| 8 | Modal-deployed agents | Distributed tracing, durable state, idempotent retries | "Your agent loops infinitely calling a tool. What broke?" |

---

## Week-by-week senior framing

### Week 1 — Frontier APIs

#### Theoretical foundations

- **Chat Completions is stateless.** Every "conversation" is a complete replay. This means:
  - Token cost is O(turns × history) — *quadratic* if you naively replay
  - Rate limits apply to the *replayed* token volume, not just new content
  - There is no built-in user identity or session — *you* persist that
- **Tokenization is provider-specific.** A 1000-char string is ~250 OpenAI BPE tokens but ~330 Llama tokens. Cost comparisons across providers must use real tokenizers, not character counts.
- **OpenAI-compatible endpoints** are a de-facto standard. Anthropic, Google, Groq, OpenRouter, Ollama, vLLM, TGI all expose `/v1/chat/completions` with mostly-overlapping schemas. This is what `litellm` / `OpenRouter` / `Portkey` exploit to give you a single SDK across providers.

#### Senior focus points

1. **Rate limit handling.** Token-bucket vs sliding-window; per-organization vs per-key vs per-deployment limits. OpenAI returns `x-ratelimit-remaining-tokens` and `Retry-After` headers — you read both.
2. **Retry strategies.** Exponential backoff with jitter, max attempts based on error class (don't retry 4xx except 429; retry 5xx and 408/504). Idempotency keys when the API supports them.
3. **Provider failover.** Multi-provider routing via LiteLLM/OpenRouter; primary→secondary→tertiary fallback chain. Watch for context window mismatches across providers (GPT-5 = 256K, Claude = 200K, Llama-3.1 = 128K).
4. **Cost attribution.** Per-feature, per-tenant, per-user; tag every request with metadata so you can answer "which tenant cost us $20K last month?"
5. **Prompt caching.** OpenAI implicit (4× cheaper hit), Anthropic explicit cache breakpoints (10× cheaper hit, 25% more on miss), Gemini both. Static content goes *first* in messages.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "We're hitting OpenAI rate limits at peak. Options?" | Rate-limit-aware queueing, multi-key sharding, multi-provider fallback, request batching, token compression |
| "Cost is up 3× this month with same traffic. Hypothesis?" | Conversation-history bloat, cache miss rate change, model upgrade, retry storm |
| "Why is each LLM call stateless from the API's perspective?" | Conceptual: scale + multi-tenant safety; what *you* do = replay history |
| "How would you implement a streaming response that handles mid-stream provider failure?" | Buffer partial response, retry with continuation prompt OR fail-fast and tell the user; idempotency considerations |
| "How do you compare cost between OpenAI and Anthropic for the same workload?" | Same prompts re-tokenized with each provider's tokenizer + per-token rates; account for cache discounts |

---

### Week 2 — Tools, conversations, multi-modal

#### Theoretical foundations

- **Tool calling = the model emits an *intent*.** Your code executes the tool. The model never runs anything itself. This boundary is **the** security boundary.
- **The control loop is the actual product.** `while finish_reason == "tool_calls": execute → re-call → loop`. This loop has no built-in cycle detection, no max-step bound by default, no per-tool authorization.
- **Streaming uses Server-Sent Events (SSE).** `data: {chunk}\n\n` lines, ending with `data: [DONE]`. Reverse proxies must support SSE (disable buffering on Nginx, set `X-Accel-Buffering: no`).
- **Multi-modal calls cost differently.** Image inputs: ~85 tokens for low-detail, up to ~1000+ for high-detail. Audio output (TTS): per-character pricing. DALL-E ~$0.04/image. Plan accordingly.

#### Senior focus points

1. **Tool authorization model.** Every tool needs: who can call it, what arguments are validated, what side-effects it can have, what audit log it produces. A tool that mutates state without an idempotency key is a duplicate-charge bug waiting to happen.
2. **Cycle / loop detection.** Cap the tool-calling loop at N iterations. Track tool-call hashes; if the model repeats the same call with the same args, break.
3. **Tool latency budgets.** Each tool call ~adds the LLM round-trip (TTFT + generate) plus tool execution time. A 5-tool plan ≈ 5–15 seconds at frontier latency. Stream intermediate updates to the user or they bounce.
4. **Backpressure on long-running tools.** If a tool takes >30s, the LLM call may time out. Use job queues with status polling.
5. **Streaming UX.** Token-by-token rendering hides backend latency. But it also makes truncation harder — you commit to partial output before knowing the final shape.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "A tool call duplicated a payment charge. Root cause?" | Missing idempotency key in tool execution; retry logic at LLM-call layer fired the tool twice |
| "How do you stop an agent from looping?" | Max-iteration cap, repeat-call detection, budget exhaustion (token/time/$$) |
| "How do you secure a tool that calls a database?" | Parameterized queries (the model's `arguments` go in as values, not concatenated SQL); per-user auth context attached to tool execution; allowlist of operations |
| "Walk me through the full lifecycle of a single tool call." | model returns `tool_calls` → server validates schema → server checks auth → server executes tool → server appends result with role=tool + tool_call_id → next LLM call sees it → final assistant message |
| "How do you observe an agent execution in prod?" | Trace per request with span per LLM call + span per tool call; LangFuse/Phoenix; capture inputs/outputs/latency/$$/token usage |

---

### Week 3 — Open-source models on GPUs

#### Theoretical foundations

- **Model size in memory:** parameters × bytes-per-param. Llama-3.1-8B in fp16 = 16GB; in 4-bit = ~5GB. Plus activations + KV cache (~10–20% of model size at moderate batch).
- **Quantization** trades precision for memory. NF4 ("NormalFloat 4") is empirically better than uniform INT4 because weight distributions are roughly normal. `bnb_4bit_use_double_quant=True` quantizes the quantization constants too — additional 0.4 bits/param savings.
- **Tokenizer vocab size matters.** Llama-3.1: 128K vocab → fewer tokens per English text → cheaper API calls. Phi/Qwen: ~150K. GPT-4: ~100K.
- **Chat templates** (`tokenizer.apply_chat_template`) are model-specific format strings stored in `tokenizer_config.json`. **Wrong template = silent quality collapse, not an error.**

#### Senior focus points

1. **Inference servers, not raw `transformers.generate`.** Production self-hosted serving uses **vLLM** (continuous batching, paged-attention KV cache), **TGI** (Hugging Face's), **Triton + TensorRT-LLM** (NVIDIA's), or **llama.cpp** (CPU + light GPU). Knowing why `transformers.generate` is *not* a serving solution is table stakes.
2. **GPU memory budget.** For a 70B model: 70 × 2 bytes = 140GB fp16 → needs 2× A100 80GB or 4× A10G 24GB with tensor parallelism. Plus KV cache (sequence_length × batch × layers × hidden × 2 × bytes_per_param). For 4K context, batch 32 on Llama-70B: ~30GB additional.
3. **Cold start.** Loading a 70B model from disk is 30–120 seconds. Solutions: keep containers warm (Modal `min_containers=1`), shared volume cache, model parallel server pools.
4. **Batch dynamics.** Continuous batching (vLLM) interleaves requests at the token level — much higher throughput than naive batching. This matters because LLM serving is bandwidth-bound; idle GPU cycles are wasted dollars.
5. **Quantization at serve-time** (AWQ, GPTQ, GGUF) gives different quality/throughput trade-offs than QLoRA training. Know the names; senior interviews will mention them by name.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "How would you serve Llama-3.1-70B at <1s TTFT?" | Tensor parallel across 2× A100; vLLM or TRT-LLM; continuous batching; AWQ 4-bit; warm pool |
| "Llama-8B is OOMing on A10G — diagnose." | Model size (16GB fp16 fits 24GB but tight), KV cache for batch>1 pushes over, switch to 4-bit or shorter ctx |
| "What's NF4 quantization?" | 4-bit type with non-uniform spacing matching a normal distribution of weights; lower error than INT4 |
| "When would you choose vLLM over TGI?" | vLLM = best throughput for many small requests via continuous batching + paged attention; TGI = better tooling, simpler deploy, HF-native; both fine for most cases |
| "Walk me through cold-start optimization for a self-hosted Llama." | Pre-warmed pool / always-on min_replicas; model on local NVMe not network volume; lazy-load LoRA adapters; prefer single 70B + adapters over many full models |

---

### Week 4 — Model selection & code generation

#### Theoretical foundations

- **Reasoning effort / inference-time scaling** (`reasoning_effort="minimal|low|medium|high"`). The model spends more "thinking" tokens before answering — better quality, more cost, more latency. GPT-5, o1/o3 family. Treat as a knob.
- **Model selection is multi-dimensional.** Quality, cost, latency (TTFT + TBT), context window, modality support, function calling reliability, structured output reliability. No single model wins on all.
- **Model routers** (LiteLLM, OpenRouter, Portkey) pick a model per request based on rules. "Use Haiku for classification; use Sonnet for synthesis; fall back to Llama if both fail."

#### Senior focus points

1. **A/B testing prompts and models.** Treat them as configuration. Roll out by tenant percentage. Have a rollback plan. The infrastructure for this is rare — most orgs hard-code `model="gpt-4-mini"` in source. If you've built this, lead with it.
2. **Determinism.** `temperature=0` is *not* fully deterministic — providers sometimes change underlying weights or use non-deterministic ops. Pin model SHA when possible (Anthropic supports model snapshots; OpenAI exposes versioned model IDs like `gpt-4-1106-preview`). Snapshot eval results against pinned versions.
3. **Quality regressions on provider model upgrades.** When OpenAI silently routes `gpt-4o-mini` to a new revision, your evals must catch the shift. Senior orgs have nightly eval CI that fails the build on >5% drift on the golden set.
4. **Vendor risk.** What's your plan if Anthropic 2× their prices? What if OpenAI deprecates GPT-4 with 60-day notice? Multi-provider abstraction + provider-agnostic prompts (no "as Claude, you are…") = defensible.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "When do you use a frontier model vs a fine-tuned 8B?" | Workload shape: low-volume + complex = frontier; high-volume + narrow = fine-tune. Cost crossover: ~10K req/day for 8B self-host break-even |
| "How do you A/B test a prompt change in production?" | Feature flag → 1%/10%/50% rollout, eval-set regression check first, observability per variant, exit criteria pre-defined |
| "OpenAI silently changed gpt-4o-mini behavior. How do you detect?" | Nightly eval on pinned golden set, alert on >5% accuracy drift, output-distribution monitoring (response length, refusal rate) |
| "Multi-provider gateway — what does it actually do?" | Auth pass-through, retry/fallback rules, rate-limit smoothing, cost tracking, per-tenant routing, prompt template injection, response normalization |

---

### Week 5 — RAG

#### Theoretical foundations

- **RAG = retrieve + augment + generate.** The retrieval step is a *semantic search* over chunks; the LLM generates conditioned on the retrieved context.
- **Chunking is a hyperparameter.** Too small (200 chars) = retrieval surfaces fragments without context. Too large (4000 chars) = wasted context window, diluted relevance signal. Typical sweet spot: 500–1000 chars with 100–200 char overlap.
- **Embeddings = high-dim vectors.** `all-MiniLM-L6-v2` = 384 dim (fast, free, decent). `text-embedding-3-large` = 3072 dim (better, paid). Vector size × num_chunks × 4 bytes = your storage cost.
- **Eval is mandatory.** RAG without an eval set is gut-feel engineering. **MRR** (Mean Reciprocal Rank), **nDCG**, keyword coverage for retrieval; **LLM-as-judge** scoring accuracy/completeness/relevance for the final answer.
- **Reranking** (cross-encoder or LLM-based) refines top-K vector hits. Vector search is recall-optimized; reranking is precision-optimized. Two-stage retrieval is the standard pattern.

#### Senior focus points

1. **Embedding pipeline ops.** Re-embedding 100M chunks when you change models takes hours and costs $$. Plan for it. Store source documents separately from chunks; chunks are derived data.
2. **Embedding drift.** When source documents update, do you re-embed? Hash-based change detection on source text is the simplest dedup. Schedule full reindex monthly.
3. **Vector DB choice.** Chroma (dev/small), Pinecone (managed, fast, $$), Weaviate (open, feature-rich), Qdrant (Rust, performant), pgvector (Postgres-native, simple, slower at scale), Milvus (largest scale, complex). Senior interviewers expect you to articulate *why* you'd pick one.
4. **Hybrid search.** Pure vector misses exact-match queries (product SKUs, error codes). BM25 + vector with reciprocal rank fusion (RRF) is the default modern pattern.
5. **Retrieval quality decay.** Most RAG systems quietly rot — new documents not indexed, schema changes break chunkers, reranker thresholds drift. Eval-as-CI catches this; manual catches it after a customer complaint.
6. **Citations / groundedness.** The LLM must cite which chunk it used. If the answer references content not in retrieved chunks, that's hallucination — flag and refuse.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "Search quality degraded yesterday. Where do you start?" | Did embeddings change? Reindex job fail? Source data drift? Threshold change? Query distribution shift? Look at retrieval evals first, then end-to-end |
| "How would you eval a RAG system?" | Two layers: retrieval (MRR/nDCG/keyword coverage) + answer (LLM-as-judge for accuracy/completeness/relevance) on a golden set; add hallucination detector |
| "When does RAG fail and you should use fine-tuning instead?" | Output style/format/distribution learning (e.g., medical SOAP notes) — RAG can't change *how* the model writes, only *what* it knows |
| "How do you handle a 10M-document corpus?" | Sharded vector DB; pre-filter by metadata before vector search; hierarchical retrieval (cluster summaries → drill down); incremental indexing |
| "Hybrid search — how does RRF actually work?" | Combine ranked lists by `score = sum(1/(k+rank_i))` across each retriever; k usually 60. No need to normalize raw scores — rank-based is robust |
| "How do you prevent hallucinations in RAG?" | Force citation-grounded outputs (cite chunk IDs); refuse if no relevant chunks found; LLM-as-judge groundedness check post-hoc |
| "Your embeddings model upgraded from v2 to v3. Migration plan?" | Dual-write phase (embed with both, query with v2); backfill all chunks with v3 in parallel; flip read traffic to v3; decommission v2 |

---

### Week 6 — ML baselines & evaluation

#### Theoretical foundations

- **Always have a baseline.** If your LLM solution can't beat random + constant + linear-regression baselines, you don't have a solution; you have a costly gimmick.
- **Train/val/test split** is sacred. Test set is touched *once* — at evaluation. Repeated tweaking on test set = data leakage = inflated numbers.
- **Statistical significance matters.** "Model A scored 0.81, model B scored 0.82" on 100 examples is not a meaningful difference. Use confidence intervals (95% CI = ±1.96 × std/√n). Two models whose CIs overlap are statistically indistinguishable.
- **Ensemble methods** (Random Forest, XGBoost, voting) reduce variance. The same idea applies to LLMs — combine specialist + frontier + neural network with weighted average for variance reduction.

#### Senior focus points

1. **Eval gates in CI.** PR opened → run eval suite → block merge if quality drops >X%. The infrastructure for this is rare and impressive in interviews. Tools: promptfoo, Ragas, custom CI integrations.
2. **Golden sets need maintenance.** As your product evolves, the golden set drifts away from real user queries. Sample 1% of production traffic, hand-label, refresh quarterly.
3. **Cost-aware evaluation.** Running 10K-item evals with GPT-4 judge costs real money. Stratified sampling, cheaper-judge tiers, calibration against a small high-trust subset.
4. **Statistical rigor in shipping decisions.** You ship if `improvement > 2 × CI_width`. Reject ship-decisions based on point estimates with no CI.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "Your team wants to ship a 5% accuracy improvement. What do you ask for?" | Sample size, CI width, baseline comparison, eval set freshness, regression on existing slices |
| "How do you eval-gate a PR that touches a prompt?" | CI runs golden set, compares against baseline branch metrics, requires >0% improvement and zero drops on critical slices |
| "Define a 'good enough' eval for a customer-facing chatbot." | Multi-tier: heuristic (refusal rate, length, PII leak) free + LLM-judge on 100-item golden set per release + monthly human-graded sample of prod traffic |
| "Why do you need a baseline before shipping an LLM solution?" | Quantifies the *delta* the LLM provides; protects against "we built a costly thing that's barely better than rules" |

---

### Week 7 — Fine-tuning open-source LLMs

#### Theoretical foundations

- **LoRA decomposes weight updates.** For a weight matrix `W ∈ R^(d×k)`, LoRA learns `ΔW = B·A` where `A ∈ R^(r×k)` and `B ∈ R^(d×r)` with `r ≪ min(d,k)`. Only `r·(d+k)` parameters trained instead of `d·k`. Typically 0.1–1% of the model.
- **QLoRA = LoRA on a 4-bit quantized base.** Base weights frozen and 4-bit; only the LoRA adapters trained in higher precision. Cuts VRAM 4× while maintaining quality close to full fine-tuning.
- **Adapters ship separately.** A 50MB adapter file + 5GB base model = many task-specialized variants from one base. Infrastructure for "model + adapter" routing at serve time is a major pattern (vLLM has multi-LoRA serving).
- **Instruction tuning vs continued pretraining.** Most fine-tuning is instruction tuning: `(prompt, completion)` pairs with loss masked on the prompt portion (`DataCollatorForCompletionOnlyLM`). Continued pretraining = unsupervised next-token prediction on raw domain text; rarer.
- **Training loss vs eval loss.** Training loss can drop while eval loss climbs = overfitting. `EarlyStoppingCallback(patience=N)` + `load_best_model_at_end=True` are mandatory.

#### Senior focus points

1. **Model registry & versioning.** Each fine-tune gets a unique ID + git SHA of training code + dataset hash + eval metrics. Hugging Face Hub revisions are a lightweight registry; MLflow/W&B more featureful.
2. **Rollback capability.** A bad fine-tune ships; you need to flip back to the previous adapter in <5 minutes. Adapter swap is much faster than full model redeploy.
3. **Canary deploys for adapters.** Route 1% traffic to new adapter, monitor evals + business metrics, ramp by 10× per stable hour. This is what feature flags should look like.
4. **Training infra.** A100 80GB SXM is the workhorse. Spot instances cut cost 70% but require checkpoint resumption. Budget: ~$2/hour A100 spot, $5/hour on-demand. 400K-row 8B fine-tune ≈ 8 hours = $40 spot.
5. **Data quality > quantity past a threshold.** 1000 high-quality (prompt, completion) pairs often beat 100K noisy pairs. Filtering pipelines matter.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "Roll out a fine-tuned model to 1% of traffic. How?" | Feature flag at gateway routing layer; adapter loaded into existing serving pool; eval gate before ramp; rollback plan = flip flag |
| "Explain LoRA in one minute." | Low-rank decomposition of weight updates; tiny adapters; 1% trainable params; same forward-pass quality |
| "How do you decide r and alpha in LoRA?" | r=8/16/32 typical; alpha = 2r; higher r = more capacity, more memory; alpha controls update magnitude (effective lr scaling); ablation study against eval set |
| "Your fine-tune over-fits. What's wrong?" | Too many epochs, too small dataset, no eval-based early stopping, learning rate too high, dropout too low |
| "How do you handle adapter versioning in serving?" | Adapter file in object store with hash ID; serving layer pulls per-request; cache hot adapters in GPU memory; LRU eviction |
| "Cost of fine-tuning Llama-8B on 100K examples?" | ~2 hours on A100 80GB ≈ $4 spot + ~$1 for data prep + ~$2 for evals = ~$7 end-to-end |

---

### Week 8 — Multi-agent systems

#### Theoretical foundations

- **An agent is a tool-calling loop with autonomy over the plan.** The LLM picks which tool to call, in what order, until it decides to return.
- **Specialists + planner is the dominant architecture.** A "planner" LLM coordinates "specialist" tools/agents (one for retrieval, one for pricing, one for messaging). Each specialist has narrow scope and clear interface.
- **Durable state.** `memory.json` in Week 8 is a primitive form. Production: Postgres for opportunities, Redis for active conversations, vector store for long-term memory.
- **Idempotency.** "Did we already notify the user about this deal?" is the difference between a useful agent and a spam machine. Hash-based deduplication on opportunity content.

#### Senior focus points

1. **Distributed tracing.** Every agent invocation is a tree of LLM calls + tool calls. OpenTelemetry spans, LangFuse / Phoenix / Langsmith. Without this, debugging a misbehaving agent is impossible.
2. **Circuit breakers.** If the pricer service has been failing for 5 minutes, stop calling it; return cached results or a degraded answer. Hystrix-style patterns; LiteLLM router supports this.
3. **Budget enforcement.** Each agent invocation has a token budget, time budget, $$ budget. Exceed any → abort. Otherwise an autonomous agent with infinite recursion can drain six-figure costs in hours.
4. **Tool authorization model.** Per-tenant ACL on which tools are callable; row-level filtering; full audit log of tool args + results.
5. **Async + retry semantics.** Long-running agents need durable execution (Temporal, Inngest, AWS Step Functions) so a crash doesn't lose the plan. Modal's `@app.function(retries=...)` is a starting point.
6. **Blast radius.** A "send email" tool is fundamentally different from a "log message" tool. Separate the read-only tools from the side-effect tools; require human-in-the-loop confirmation for destructive operations.

#### Likely interview questions

| Question | What they're testing |
|----------|---------------------|
| "Design a multi-agent system for [domain]." | Identify specialists; define interfaces; choose orchestration (LLM-driven planner vs DAG); persistence layer; observability; budget controls |
| "An agent loops calling the same tool 1000 times. Diagnosis?" | Missing repeat-call detection, tool returning ambiguous error that the model "fixes" by retrying, prompt not telling model to give up |
| "How do you trace an agent execution end-to-end?" | OTel root span per request; nested spans for each LLM call (capture model, prompt, response, tokens, $$, latency) and tool call (capture tool name, args, result, latency); UI like LangFuse |
| "Compare LangGraph vs CrewAI vs custom." | LangGraph = explicit DAG, more control; CrewAI = role-based agents, opinionated; custom = no abstraction tax, full control. Senior orgs often roll their own once they've outgrown frameworks |
| "How do you A/B test agent behavior?" | Per-tenant flag → planner system prompt v1 vs v2; capture tool-call traces; eval on outcome metrics + business metrics; statistical significance check |

---

## The operational stack beyond the course

The course teaches *building blocks*. Below is the production stack senior interviewers expect you to know by name.

### Inference servers (self-hosted)

| Tool | Strength | Use when |
|------|----------|----------|
| **vLLM** | Continuous batching, paged attention, highest throughput | High-volume, multi-tenant serving |
| **Text Generation Inference (TGI)** | HF-native, simpler, OpenAI-compatible API | HF-centric stacks, simpler ops |
| **NVIDIA Triton + TensorRT-LLM** | Maximum perf on NVIDIA GPUs | Latency-critical, enterprise NVIDIA shops |
| **llama.cpp** | CPU + light GPU, GGUF format | Edge, dev, CPU-only |
| **SGLang** | Structured generation, RadixAttention | Complex generation patterns |
| **MLC-LLM** | Mobile, web, multi-platform | Edge devices, browser |

### LLM gateways / routers

| Tool | Strength |
|------|----------|
| **LiteLLM** | Open-source, OpenAI-compatible facade for 100+ providers, fallback, cost tracking |
| **Portkey** | Hosted gateway with caching, retries, virtual keys, observability |
| **OpenRouter** | Hosted, simplest, marked-up pricing, multi-provider |
| **Helicone** | Proxy-based observability + caching layer |

### Observability

| Tool | What it gives |
|------|---------------|
| **LangFuse** | Open-source LLM tracing; spans for prompts, completions, costs |
| **Arize Phoenix** | Open-source, eval + tracing + drift detection |
| **LangSmith** | LangChain's hosted tracing + eval |
| **Helicone** | Proxy-based, adds zero code |
| **Datadog LLM Observability** | Enterprise APM-integrated |

### Evaluation frameworks

| Tool | What it does |
|------|-------------|
| **Ragas** | RAG-specific metrics: faithfulness, answer relevance, context precision/recall |
| **promptfoo** | Prompt regression testing in CI |
| **DeepEval** | LLM-test-driven development; pytest-style |
| **OpenAI Evals** | OpenAI's framework, broad model support |
| **TruLens** | Eval + tracing in one |

### Vector databases

| DB | When |
|------|------|
| **Pinecone** | Managed, fast, expensive, simple |
| **Weaviate** | Open-source, GraphQL, hybrid search |
| **Qdrant** | Rust, fast, filtering-rich |
| **Chroma** | Dev/small scale, simple |
| **pgvector** | Postgres-integrated, simple ops, slower at scale |
| **Milvus** | Largest scale, complex ops |
| **OpenSearch + k-NN** | If you already run OpenSearch/Elasticsearch |

### Orchestration / serverless GPUs

| Tool | When |
|------|------|
| **Modal** (Week 8) | Python-native, serverless GPU, simple |
| **BentoML** | Open-source model serving |
| **KServe** | Kubernetes-native, enterprise |
| **SageMaker** | AWS-native, full lifecycle |
| **Replicate** | Public model hosting, simple |
| **Banana / RunPod / Fly GPUs** | Indie alternatives |

### Prompt registries / management

- **Latitude, Pezzo, PromptLayer** — prompts as code with versioning, A/B, evals
- **LaunchDarkly + JSON-blob prompts** — works for less mature orgs
- **Git + structured YAML** — the "no fancy tool" baseline

### Agent frameworks

- **LangGraph** — explicit state-machine agents
- **CrewAI** — role-based multi-agent
- **AutoGen** — Microsoft's, conversation-driven
- **OpenAI Agents SDK** — official OpenAI pattern
- **Custom** — what mature orgs do once they've felt the abstraction tax

---

## SLOs & SLIs for LLM systems

Define them like you would for any service. The trick is the LLM-specific ones.

### Latency SLIs

- **TTFT** (Time To First Token) — *the* user-perceived latency. Target <1s for chat, <500ms for autocomplete.
- **TBT** (Time Between Tokens, aka inter-token latency) — controls perceived speed once streaming starts. Target <50ms.
- **Total latency** — TTFT + TBT × tokens. Track p50, p90, p99.

### Quality SLIs

- **Eval score** on golden set, run on every release. Target: never regress >2%.
- **Groundedness** (RAG) — % of claims supported by retrieved context. Target: >95%.
- **Refusal rate** — % of requests model refuses. Drift here signals safety classifier change or prompt regression.
- **Format compliance** — for structured output, % of responses that parse. Target: >99%.

### Cost SLIs

- **Cost per request, p50/p99**. Detects long-tail bloat.
- **Cost per tenant per day**. Detects abuse or regressions.
- **Cache hit rate**. Detects prompt drift breaking caches.

### Availability SLIs

- **Provider error rate** (5xx, 429). Target: <0.1% per provider; <0.01% with multi-provider fallback.
- **End-to-end success rate** — request returns acceptable response. Target: >99.5%.

### Sample SLO doc

```
Service: chat-assistant-v1

SLO 1: 99% of chat requests complete with TTFT < 1.5s over 30 days
SLO 2: 99.5% of chat requests return a valid response over 30 days
SLO 3: Daily eval-suite score >= 0.85 (90% of days in 30)
SLO 4: Cost per request p99 < $0.05 over 30 days

Error budget: 1% of requests/month can violate SLO 1
Alert: at 50% budget burn → page on-call; at 90% → halt deploys
```

---

## Capacity planning & GPU math

### Model memory

`Memory ≈ params × bytes_per_param × (1 + overhead)` where overhead ≈ 0.2 for activations + KV cache at moderate batch.

| Model | fp16 (2B/p) | 8-bit (1B/p) | 4-bit (0.5B/p) | Min single GPU |
|-------|-------------|--------------|----------------|----------------|
| Llama-3.2-1B | 2GB | 1GB | 0.5GB | T4 (16GB) easy |
| Llama-3.2-3B | 6GB | 3GB | 1.5GB | T4 easy |
| Llama-3.1-8B | 16GB | 8GB | 4GB | A10G 24GB or T4 (4-bit) |
| Llama-3.1-70B | 140GB | 70GB | 35GB | 2× A100 80GB or 1× H100 (4-bit) |
| Llama-3.1-405B | 810GB | 405GB | 200GB | 8× H100 |

### KV cache

`KV_per_token = 2 × layers × hidden × bytes_per_param`

For Llama-3.1-8B (32 layers, hidden=4096, fp16): 2 × 32 × 4096 × 2 = 524 KB/token. At 4K context × batch 32 = 64 GB. **This is why batching is constrained.**

vLLM's PagedAttention solves this by treating KV cache like virtual memory — pages allocated on demand.

### Throughput math

Rough back-of-envelope for vLLM on A100 80GB:
- Llama-3.1-8B (fp16): ~2000 output tokens/sec aggregate, ~50 RPS at 50-token responses
- Llama-3.1-70B (fp16, 2 GPU TP): ~600 tokens/sec, ~12 RPS at 50-token responses
- Llama-3.1-8B (4-bit AWQ): ~3000 tokens/sec, ~75 RPS

Real numbers vary 2× based on input length, output length, batch dynamics. Always benchmark with your actual workload.

### Cost math at scale

Self-host Llama-3.1-8B on A100 spot ($1.50/hr) at 50 RPS = 4.3M req/day at $36/day = $0.0000084 per request.

Same workload on `gpt-4o-mini` at $0.15/M input + $0.60/M output, 200 input + 100 output tokens = $0.00009 per request.

→ **Self-host break-even ≈ 400K req/day** for this configuration (ignoring ops overhead). Below that volume, API is cheaper. Above, self-host wins. Your actual numbers shift this.

---

## Incident response for LLM systems

### The first 5 minutes of any incident

1. **Confirm scope.** Is this all users, one tenant, one feature, one provider?
2. **Check provider status pages.** OpenAI, Anthropic, Gemini, your inference cluster.
3. **Check error rates / latency in your dashboards.** Is this LLM-side or your-side?
4. **Check recent deploys.** Prompt change? Model change? Code change?
5. **Mitigate before diagnose.** Roll back the deploy; flip to fallback provider; turn the feature off if needed.

### Common LLM incident patterns

| Symptom | Likely cause | First mitigation |
|---------|--------------|------------------|
| Cost 10× overnight | Retry storm, prompt loop, cache miss, model upgrade | Rate-limit, look at retry config, kill caches if poisoned |
| Hallucinations spike | Prompt regression, retrieval failure, model upgrade | Roll back prompt; check retrieval health; pin model version |
| TTFT 5× p99 | Provider degradation, our queue backed up, cold-start storm | Failover to secondary provider; scale up; check queue depth |
| Refusal rate spike | Safety classifier upgrade, jailbreak attempt at scale | Check classifier; check inputs for novel patterns; tighten input filter |
| Tool calls failing silently | Tool changed schema; auth token expired; timeout | Restore tool schema; rotate token; raise timeout |
| Quality regression on eval | Provider upgrade, prompt change, embedding change | Roll back; if can't, ship hotfix prompt; alert stakeholders |
| Memory blowup on self-hosted | KV cache from long inputs; concurrent batch size; leak | Limit max input length; reduce batch; restart pods |

### Post-incident rituals

- **Blameless postmortem.** Timeline, root cause, contributing factors, action items.
- **Eval suite update.** If the bug wasn't caught by evals, add a test that *would* have caught it.
- **Runbook update.** If the diagnosis took >15 min, update the on-call runbook.

---

## System design templates

For each: spend 25 min in interview = 5 min clarify, 15 min design, 5 min trade-offs.

### Template A: Multi-tenant LLM platform

**Question prompt:** "Build me a platform where 100 customers can deploy their own chatbots, each with their own data and prompts."

**Components:**
- **Edge / API gateway:** authn, per-tenant rate limit, request routing
- **Prompt store:** versioned prompts per tenant (Postgres or git-backed)
- **Prompt assembler:** stitches per-tenant system prompt + retrieved context + user message
- **LLM gateway** (LiteLLM): tenant-level provider routing, cost attribution, retries
- **Vector DB** (Qdrant): namespaced per tenant
- **Embedding pipeline:** ingest → chunk → embed → upsert; eventconsistent (Kafka or SQS-driven)
- **Observability:** OpenTelemetry → LangFuse for prompts; Datadog for infra
- **Eval pipeline:** per-tenant golden set, nightly run, alert on regression
- **Cost & quota:** per-tenant token budgets; auto-pause at limit

**Trade-offs:**
- Single shared model vs per-tenant fine-tunes (ops cost vs quality)
- Vector DB namespace vs separate clusters (cost vs blast radius)
- Real-time vs batch ingestion (latency vs $$)

### Template B: RAG with eval-gated CI/CD

**Components:**
- **Source ingestion:** webhooks from CMS / file-watcher; emits "doc updated" events
- **Chunk + embed pipeline:** Lambda/Modal job per event; idempotent on doc hash
- **Vector store** with metadata for filtering
- **Retrieval API:** hybrid (BM25 + vector) → rerank → top-K
- **Generation API:** retrieve → prompt assembly → LLM call → output filter (PII/groundedness)
- **Eval API:** golden-set runner, returns metrics
- **CI integration:** PR → build prompt artifact → run eval → block merge on regression
- **Production rollout:** flag-gated → 1%/10%/50%/100% with eval re-check at each step
- **Observability:** trace each retrieval (chunks returned + scores) + each generation; nightly drift check on embeddings

### Template C: Self-hosted Llama with autoscaling

**Components:**
- **Model artifact registry:** S3 + manifest pointing at base + adapters
- **Serving cluster:** vLLM on Kubernetes, GPU node pool with cluster autoscaler
- **Warm pool:** min 2 replicas to absorb spikes
- **Request queue:** Redis or SQS for burst absorption
- **Autoscaling:** target metric = queue depth, not CPU. Scale up on queue > 10 items
- **Adapter loader:** hot-load LoRA adapters at request-time (vLLM supports multi-LoRA)
- **Health checks:** synthetic completion on every replica every 30s
- **Observability:** GPU util, KV cache util, queue depth, p50/p99 latency, tokens/sec
- **Cost guardrails:** max replicas cap; alert at 80% of cap

### Template D: Agent system with budget enforcement

**Components:**
- **Planner LLM** + tool registry (each tool = name, schema, auth scope, cost class)
- **Tool executor** with per-call timeout, retry, circuit breaker
- **Budget tracker:** per-invocation limits (tokens, time, $$); enforced at planner
- **State store:** Postgres for durable opportunities; Redis for live agent memory
- **Idempotency layer:** every side-effect tool requires `idempotency_key` parameter
- **Tracing:** root span per agent invocation; child span per LLM call + tool call
- **Eval:** scenario-based; "given this input, did the agent call the right tools in roughly the right order?" — using LLM-as-judge for plan quality
- **Human-in-the-loop:** destructive tools (`send_email`, `transfer_money`) require explicit confirm step

---

## The 25 senior LLMOps interview questions

Memorize the structure of each answer. Adapt to the specific job.

### Conceptual

**1. "Why is every LLM API call stateless?"**
> Scale + multi-tenant safety. Servers are stateless so they can be load-balanced; client replays history. The cost is quadratic token usage as conversations grow; mitigated by trim/summarize/cache.

**2. "Walk me through a tool-call lifecycle."**
> 1. Client calls LLM with `tools=[...]`. 2. LLM returns `finish_reason="tool_calls"` with one or more requested calls. 3. Server validates schema, checks per-user auth, executes tool. 4. Server appends `{role:"tool", tool_call_id, content}` for each result. 5. Server re-calls LLM with full message list. 6. Repeat until `finish_reason="stop"`. Cap at N iterations to prevent loops.

**3. "Explain prompt caching across providers."**
> OpenAI: implicit prefix matching, 4× cheaper hit, automatic. Anthropic: explicit `cache_control` breakpoints, 10× cheaper hit, 25% more expensive miss. Gemini: both implicit and explicit. Operational rule: static content (system prompt, examples) at start of message list; dynamic content (user query) at end. Measure cache hit rate as an SLI.

**4. "What's the difference between RAG and fine-tuning?"**
> RAG injects *knowledge* via context; fine-tuning shifts *behavior* (output style, format, distribution). RAG = updatable, citation-friendly, no training cost, larger context per query. Fine-tuning = consistent style, fits domain idioms, no retrieval latency, hard to update. They compose: fine-tune for *how* the model writes, RAG for *what* it knows.

**5. "Explain LoRA and QLoRA."**
> LoRA: freeze base weights, learn low-rank update `ΔW = B·A` with r≪d. ~1% of params trainable. QLoRA: same idea, but base weights are 4-bit quantized (NF4) — cuts VRAM 4× while keeping quality close to full fine-tune. Adapters ship separately (~50MB), can be hot-swapped at serve time.

### Operational

**6. "Hallucinations spiked at 3am. Walk me through the next 30 minutes."**
> First 5 min: confirm scope (which feature, which tenant), check provider status, recent deploys, error dashboards. Next 15: roll back the latest prompt/model/code change to known-good; flip to fallback provider if provider-side; throttle traffic if cost is exploding. Next 10: stabilize, hand off to next on-call with timeline + initial findings. Postmortem ritual after.

**7. "How would you A/B test a prompt change in production?"**
> 1. Pre-deployment: run new prompt against eval golden set; require ≥0% regression. 2. Feature-flag at gateway: route 1% of traffic to new variant. 3. Capture per-variant metrics (eval score, latency, cost, business KPI). 4. Statistical-significance check; only ramp when CIs separate. 5. 1% → 10% → 50% → 100% with eval recheck at each step. 6. Rollback plan = flip flag.

**8. "How do you cache LLM responses safely?"**
> Two layers. (a) Provider-level prompt caching for input-token discount. (b) Application-level semantic cache: hash exact-match first; if miss, embed and check vector similarity at threshold (typically 0.95+); on hit, return cached response. Risks: stale answers, hash collisions, leaking one user's response to another (TTL + per-tenant namespace). Treat as opt-in per endpoint.

**9. "Cost is up 3× this month. How do you investigate?"**
> 1. Per-tenant cost breakdown — abuse or one tenant scaling? 2. Avg tokens/request trend — prompt bloat or context creep? 3. Cache hit rate trend — did a prompt change break the cache? 4. Retry storm — error rate trend; backoff config. 5. Model upgrade — provider silently routed to a more expensive variant. 6. New feature shipped — attribute cost to it.

**10. "How do you observe an agent execution end-to-end?"**
> OpenTelemetry root span per request. Child spans for each LLM call (model, prompt hash, response tokens, cost, latency) and each tool call (tool name, args hash, result hash, latency, success). LangFuse / Phoenix / LangSmith render the tree. Add eval scores as span attributes. Sample at 1–10% in prod for cost.

### System design

**11. "Design a self-service prompt-management platform."**
> Prompts as versioned artifacts (git or DB); each version has metadata (model, params, eval results). PR-style review flow. Eval CI runs on every change. Promote-to-prod via flag. Per-tenant overrides. Audit trail. Reverts in <1 min. Templating with parameter binding. Show your understanding of "prompts as code" + "prompts as data" — both are valid; senior orgs often have both.

**12. "Design a RAG system that handles 10M docs and updates in real-time."**
> Source-of-truth in S3/Postgres. CDC stream (Debezium / DynamoDB streams) emits change events. Worker pool consumes, chunks, embeds, upserts to vector DB (Qdrant cluster, sharded by namespace). Hash-based dedup so re-runs are idempotent. Hybrid retrieval (BM25 + vector with RRF) → rerank with cross-encoder. Eval pipeline runs nightly with sampled golden set. Embedding-model migration plan: dual-write phase + parallel backfill + flip read.

**13. "Design observability for an LLM gateway serving 100 services."**
> Per-service: RPS, error rate, p50/p99 latency, cost. Per-provider: success rate, latency, throttles. Per-prompt-version: eval score over time (when correlatable). Trace sampling proportional to traffic. Cardinality control on tags (no user IDs, no raw prompt text — just hashes). Cost dashboard sliceable by tenant/feature/model.

**14. "Design a multi-region LLM-served chatbot for low latency."**
> Regional inference clusters (US-East, US-West, EU-West, AP-South). Each region has full vector DB replica. Edge routing by latency. Shared write path for source-of-truth content; eventually-consistent reads. Provider fallback: same region first, then cross-region, then alternate provider. Care: PII residency requirements may force per-region isolation.

**15. "Design GPU autoscaling for a self-hosted Llama service."**
> Custom metric = pending request queue depth (not CPU). Scale up when queue > 10 for >30s. Cooldown 5 min on scale-down. Min replicas = 2 (warm pool). Pre-pull image and weights to NVMe at boot. Cluster autoscaler at K8s level. Monitor cold-start time as an SLI; if it's > 60s, optimize image (lazy-load weights, slim image).

### Coding / debugging

**16. "Write a function that calls an LLM with retries, timeouts, and idempotency."**
```python
import hashlib, json, time
from openai import OpenAI, RateLimitError, APIError

def call_llm(messages, model, *, max_retries=4, timeout=30, idempotency_key=None):
    client = OpenAI(timeout=timeout)
    if idempotency_key is None:
        idempotency_key = hashlib.sha256(
            json.dumps({"model": model, "messages": messages}, sort_keys=True).encode()
        ).hexdigest()

    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                extra_headers={"Idempotency-Key": idempotency_key},
            )
        except RateLimitError as e:
            wait = float(e.response.headers.get("retry-after", 2 ** attempt))
            time.sleep(wait)
        except APIError as e:
            if 500 <= e.status_code < 600 and attempt < max_retries - 1:
                time.sleep(2 ** attempt + (attempt * 0.1))
            else:
                raise
    raise RuntimeError(f"LLM call failed after {max_retries} retries")
```
Talk through: idempotency key derivation, exponential backoff with jitter, error classification, when *not* to retry (4xx except 429).

**17. "An agent loops indefinitely calling the same tool. Fix?"**
> Add: (a) max-iteration cap on the planner loop. (b) hash each tool call (name + args hash); if seen this iteration, return "already tried, pick different tool" to the model. (c) better tool descriptions so the model doesn't think retrying will help. (d) Dead-end detection: if 3 consecutive tool calls fail, abort with structured error. (e) per-invocation budget enforcement (tokens, time, $$).

**18. "My RAG retrieval returns the wrong chunks for query X. Where do you start?"**
> 1. Reproduce: run X through the retrieval API, log top-K chunks + scores. 2. Check the *expected* chunk: is it indexed at all? Is its embedding similarity to X high? 3. If not indexed → ingestion bug. If indexed but low similarity → embedding model issue or chunk granularity issue (chunk too generic). 4. Try reranking — does the right chunk move up? If yes, reranker config helps. If no, retrieval fundamentally broken. 5. Try hybrid (BM25 + vector) — is X a keyword-heavy query that vector misses?

**19. "Streaming response cuts off mid-token sometimes. Diagnose."**
> 1. Reverse proxy buffering (Nginx default buffers SSE — disable with `X-Accel-Buffering: no`). 2. Client-side disconnect timeout (browsers/CDNs may kill long connections). 3. Provider-side timeout (set explicit `stream_options.include_usage=true` and watch for `[DONE]`). 4. Connection limits at gateway. 5. Token rendering bugs (UTF-8 multi-byte sequences split across chunks).

**20. "How do you redact PII from prompts before sending to the LLM?"**
> Pre-processing pipeline: regex for emails/phones/SSN/credit cards (precision-tuned), NER model (spaCy or Presidio) for names/addresses, replace with `[EMAIL_1]`-style placeholders, store mapping in scoped cache. Post-process: re-substitute on the way back if needed. Never log raw inputs. Cap PII detector latency budget. Be aware of false negatives — defense-in-depth: provider DPAs, BAAs, never retain.

### Cost / tradeoffs

**21. "When do you fine-tune an open-source model vs use a frontier API?"**
> Cost crossover at ~10K–100K req/day depending on model + use case (Week 6/7 results: fine-tuned 8B beats frontier on narrow task). Consider: (a) volume (high → self-host wins). (b) latency requirements (self-host can be lower TTFT). (c) data residency (self-host required for regulated industries). (d) ops capacity (do you have an MLOps team?). (e) task complexity (frontier wins on long-tail; fine-tune wins on narrow + high-volume).

**22. "Reduce cost of a chat product by 30%."**
> Order of attack: (1) prompt caching — typically 30–50% on its own. (2) tier by complexity — route easy queries to mini model (e.g., Haiku) and only escalate to Sonnet/GPT-4 for complex. (3) trim conversation history (sliding window or summarization). (4) semantic response cache. (5) batch APIs for non-real-time paths (50% discount). (6) self-host the cheap-tier model if volume justifies. Measure each step against eval set so you don't ship quality regression.

**23. "Quantization in production — what's the trade-off?"**
> 4-bit AWQ/GPTQ on serve typically loses 1–3 points on MMLU-style benchmarks. Throughput and memory big win (2–4× more concurrent requests per GPU). For most production tasks the quality loss is invisible to users. Measure on *your* eval set before committing. Notable exception: code generation and math benchmarks degrade more than general chat — reason about per-domain quality.

**24. "Pin a model version vs use floating?"**
> Pin in production. Float in dev. Floating means the provider can silently shift behavior (OpenAI does this with `gpt-4o-mini`); your evals will detect drift but only after some users have a bad experience. Pin via version-suffix (`gpt-4-1106-preview`, `claude-3-5-sonnet-20240620`); upgrade is an explicit deploy with eval comparison.

**25. "What's the minimum viable observability stack for an LLM product?"**
> Traces with one tool (LangFuse free / Phoenix / LangSmith) capturing model, prompt hash, response, tokens in/out, cost, latency. Per-request log with request ID for support escalations. Dashboard for: error rate, p50/p99 latency, tokens/request, $/request. Eval CI on golden set. That's <1 week of work and prevents 80% of outages-without-explanation.

---

## Cost & latency cheat sheet

### Provider pricing (approx, late 2025; verify always)

| Model | Input $/M tok | Output $/M tok | Cached input $/M tok |
|-------|---------------|----------------|---------------------|
| GPT-5 | ~$2.50 | ~$10.00 | ~$0.625 (4× off) |
| GPT-5-mini | ~$0.25 | ~$1.00 | ~$0.0625 |
| GPT-5-nano | ~$0.05 | ~$0.40 | ~$0.0125 |
| Claude Sonnet 4.5 | ~$3.00 | ~$15.00 | ~$0.30 (10× off, on hit) |
| Claude Haiku 4.5 | ~$0.80 | ~$4.00 | ~$0.08 |
| Gemini 2.5 Flash-Lite | ~$0.075 | ~$0.30 | implicit |
| Self-host Llama 8B (A10G spot) | ~ | ~ | ~$0.00001 per request total |

### Latency rules of thumb

| System | Typical TTFT | Typical TBT | Typical full request |
|--------|--------------|-------------|---------------------|
| GPT-5 (no reasoning) | 0.5–1.5s | 30–80ms | 1.5–4s for 50 tokens |
| GPT-5 high reasoning | 5–30s | n/a | 5–30s |
| Claude Sonnet 4.5 | 0.5–1.5s | 30–60ms | 1.5–4s |
| Llama-8B vLLM A10G | 0.1–0.4s | 15–30ms | 0.5–2s |
| Llama-70B vLLM 2×A100 | 0.3–1s | 25–60ms | 1.5–4s |
| RAG add-on | +50–150ms | 0 | retrieval is one-shot |

### Token economics quick math

- 1 token ≈ 0.75 English words
- A 1000-word page ≈ 1300 tokens
- A typical chat turn ≈ 100–500 tokens input + 100–300 tokens output
- A typical RAG query ≈ 2K–10K tokens of retrieved context

---

## Glossary

- **AWQ / GPTQ / GGUF** — quantization formats for inference. AWQ is activation-aware (preserves quality on important weights). GPTQ is the older standard. GGUF is llama.cpp's container.
- **BPE (Byte-Pair Encoding)** — subword tokenization; merges frequent character pairs iteratively.
- **Continuous batching** — serving optimization (vLLM) that interleaves requests at the token level instead of waiting for whole batches.
- **Context window** — max input+output tokens the model can handle in one call.
- **Cross-encoder** — reranker model that takes (query, doc) pair and outputs relevance score; slower but more accurate than bi-encoder.
- **Distributed tracing** — capturing the full request path across services as nested spans (OpenTelemetry).
- **Eval-as-CI** — running quality evaluations as a pull-request gate in CI/CD.
- **Embedding** — fixed-dim vector representation of text used for semantic search.
- **Function calling / tool calling** — pattern where the model emits a structured intent to invoke a function; *you* execute it.
- **Groundedness** — % of generated claims supported by retrieved context (RAG quality metric).
- **Hallucination** — model generates content not supported by inputs/training data.
- **HNSW** — Hierarchical Navigable Small World graph; standard ANN index for vector search.
- **Idempotency key** — client-supplied identifier ensuring duplicate requests don't cause duplicate side effects.
- **Inference server** — production-grade model server (vLLM, TGI, Triton) handling batching, KV cache, etc.
- **Inference-time compute / reasoning effort** — budget for "thinking" tokens before answer (GPT-5/o-series).
- **JSON schema / structured output** — constraining LLM output to a typed schema; `response_format` parameter.
- **KV cache** — cached key/value tensors of past tokens; main GPU memory cost during generation.
- **LLM-as-judge** — using an LLM to score another LLM's outputs against a reference; eval technique.
- **LoRA / QLoRA** — Low-Rank Adaptation; efficient fine-tuning by training small adapter matrices.
- **MRR (Mean Reciprocal Rank)** — `1/rank` of first relevant result, averaged over queries; retrieval metric.
- **nDCG** — Normalized Discounted Cumulative Gain; rewards relevant results higher in the ranking.
- **NF4 (NormalFloat 4)** — 4-bit quantization data type with non-uniform spacing matching weight distributions.
- **PagedAttention** — vLLM's KV-cache-as-virtual-memory technique; massively improves throughput.
- **Prompt caching** — provider-side cache of static prompt prefixes; 4–10× cheaper on hits.
- **RAG** — Retrieval-Augmented Generation; retrieve relevant docs, inject into prompt, generate.
- **Reranking** — second-stage retrieval refinement using a more expensive but more accurate model.
- **RRF (Reciprocal Rank Fusion)** — combining ranked lists from multiple retrievers; `score = Σ 1/(k+rank_i)`.
- **SLI / SLO / SLA** — Service Level Indicator (metric), Objective (target), Agreement (contract).
- **SSE (Server-Sent Events)** — HTTP streaming format used for token-by-token LLM responses.
- **Speculative decoding** — small "draft" model proposes tokens; large model verifies in parallel; speedup.
- **Streaming** — emitting tokens as they're generated rather than waiting for full response.
- **Temperature** — sampling parameter; 0 = deterministic, higher = more diverse.
- **Tensor parallelism** — splitting a model's layers across GPUs (vs pipeline = different layers on different GPUs).
- **TGI** — Text Generation Inference; HF's inference server.
- **TTFT (Time To First Token)** — *the* user-facing latency metric.
- **TBT (Time Between Tokens)** — inter-token latency during streaming.
- **vLLM** — leading open-source inference server; PagedAttention + continuous batching.

---

## Final advice

**The interview itself.** Most senior LLMOps interviews are won or lost on three signals:

1. **Do you reason about blast radius?** Every answer should mention what happens when the thing fails.
2. **Do you have eval discipline?** Every answer should mention how you'd measure success.
3. **Do you know cost?** Every answer should mention what it costs and what cuts cost.

If you weave those three threads through every answer, you sound like a senior engineer regardless of the topic.

**Before you walk in.** Re-read this document's mental models (§2) and your last two incident postmortems (the user wants stories, not theory). Have specific numbers ready: "we ran X RPS at Y latency with Z $/req" beats "we had high traffic" every time.

**During the interview.** When you don't know an answer, say so, then reason from first principles using the mental models. "I haven't seen that exactly, but if I think about it as a latency-budget problem…" — that's a senior move.

**After the interview.** Add the questions you got asked into §10 of this document with your best answer. Compound the asset.

Good luck.
