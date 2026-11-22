PLAN ADDENDUM 1 (2026-11-22). Where this conflicts with docs/PLAN.md, this addendum wins.

A1. Hardware: the laptop has an RTX A2000 with 8 GB VRAM. Run the embedder and NLI model on the GPU when CUDA is available. A local LLM through Ollama is an optional fallback only.

A2. Reference code: never import from or copy code out of reference/gapverify. Use it only for sample papers, test fixtures and these lessons: Semantic Scholar returns newest citing papers first with unreliable future dates, so cap dates and flag date_suspect; a high NLI score on a passage that describes the source paper is a false positive and must be filtered; closure conditions that copy the gap sentence are too weak. Baseline B1 is rebuilt from scratch in eval/baselines: CLOSED at NLI entailment >= 0.80, PARTIALLY_ADDRESSED at >= 0.50, otherwise UNDETERMINED, with scores multiplied by 0.8 when the publication date is suspect.

A3. Scale and quota policy. Depth is a config setting with two profiles.
- fast (development): 100 discovery candidates per domain; top 10 passages scored per condition; no query expansion; 1 sample per LLM judgment; second opinion off.
- full (evaluation and demo cache): 200 discovery candidates per domain plus every gold source and closing paper; top 30 passages per condition; 4 LLM-written query expansions per condition; 3 samples per LLM judgment with majority vote, where disagreement gives UNDETERMINED; a second opinion from a different provider before any CLOSED or PARTIALLY_ADDRESSED verdict, where disagreement gives UNDETERMINED.
Only these judgments sample at temperature about 0.5; extraction stays at 0. Extra calls are spent in this order: second opinion, three samples, deeper retrieval and query expansion, wider E4 section coverage.

A4. Keys and quota scheduler. Each provider setting in .env takes a comma-separated list of keys. Each key belongs to a real team member's own account. The scheduler keeps a daily request and token budget per key, retires a key for the day when its limit or an HTTP 429 is hit, and moves to the next key or provider. Keys can be swapped in .env without code changes. Runs log provider and model, never keys. Every LLM call is cached. Models are pinned by ID, and final evaluation runs from the cache.

A5. Evaluation: E5 is run from the gold gap quote directly. E4 is scored separately on whether it recovers that quote from the source paper.

A6. Demo: the live demo runs on a prebuilt corpus snapshot and cached results. Evaluation tables come from stored run IDs.
