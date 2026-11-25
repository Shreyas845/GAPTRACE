PLAN ADDENDUM 3. Wins over PLAN.md and Addenda 1 and 2 on conflict.

C1. Contracts are frozen. Do not edit contracts/. If a change is truly needed, write it to docs/CONTRACT_PROPOSALS.md and work around it. If a field is missing, use the existing features/provenance fields.
C2. LLM output is never trusted. Every LLM call uses a versioned prompt file under prompts/ (name and version; the prompt hash goes into the cache key and into provenance), temperature 0, Pydantic-validated output, and at most one retry with the validation error fed back. After that the item is dropped and counted, never repaired by hand-written logic.
C3. Quote rule. Every quote an engine stores must be found in the paper's canonical text (whitespace-normalised, otherwise exact) and stored with start and end offsets. An LLM quote that cannot be found is dropped and counted as unverified. The stored-quote verification rate must be 100%; also report the drop rate.
C4. Privacy routing. Calls whose prompt contains the user's idea text are sensitivity=private and must never be routed to Google AI Studio. Public paper text may go to any provider. Implement in core/llm if missing, with a test.
C5. Provider roles: Groq for bulk extraction; Google AI Studio for long public text; OpenRouter for fallback and second opinions. A second opinion must come from a different provider than the first answer. A provider with no key is skipped and recorded.
C6. Quota safety. Every eval or build command has --max-calls (default 400 on the fast profile). When the cap or all provider quotas are reached, stop and report the partial result. Never loop, and never use a key that is not in .env.
C7. Stop rule. If the same step fails 3 times for the same cause, write BLOCKED.md (cause, what you tried), skip to the next part and continue.
C8. E1 and E4 only propose. They never assign a gap status or a novelty verdict. Author-stated gaps are candidates only.
C9. Never touch data/gold/test and never edit the CSVs in data/gold/dev. Print how many dev rows contain "HUMAN_VERIFIED: YES" in their notes and label every metric with that count. The dev gold is AI-assisted and partly unverified, so all metrics are provisional.
C10. Real or absent: never fabricate numbers, papers or quotes. Synthetic fixtures stay marked synthetic.
