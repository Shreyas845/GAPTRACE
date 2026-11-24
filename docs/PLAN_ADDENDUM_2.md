PLAN ADDENDUM 2 (2026-11-23). Wins over PLAN.md and Addendum 1 on conflict.

B1. Domains and seed queries, kept in data/snapshots/domains.yaml so they can be edited.
- scm (AI and ML methods in supply chain management): "demand forecasting machine learning supply chain"; "inventory optimization reinforcement learning"; "vehicle routing deep learning logistics"; "supplier risk prediction machine learning"; "supply chain disruption prediction".
- nlp (retrieval-augmented and efficient language models): "retrieval-augmented language model"; "retrieval-augmented generation"; "efficient transformer long context language model"; "language model calibration"; "internet-augmented language model".
Discovery is time-stratified: one slice per publication year from 2018 to the snapshot date.

B2. Snapshots. Snapshot id = "S-" plus the first 16 hex characters of SHA-256 over domain, snapshot as-of date, config hash and sorted paper IDs. A snapshot manifest (JSON) records counts per stage, open-access full-text share, parse failures and the quarantine list. Gold source and closing papers from data/gold/dev are force-included.

B3. Open access only. Fetch PDFs only from open-access locations (OpenAlex OA fields first, then arXiv). Never bypass paywalls. Record landing URL, direct PDF URL, access date, license when present and version type (preprint, accepted manuscript, publisher). arXiv: at most 1 request per 3 seconds, and honor Retry-After. Unpaywall stays deferred.

B4. API behaviour. OpenAlex with a contact email (a key only if its current docs require one). Semantic Scholar with a key if present, otherwise unauthenticated with caching. Crossref with a contact email. All calls go through httpx with disk cache, timeouts, retries with exponential backoff, pagination and graceful partial failure. Store provider IDs and raw responses. Keep provider-specific citation counts separate.

B5. Dates. For citing papers keep the date source. Cap implausible or future dates and set date_suspect. Semantic Scholar lists newest citers first, so page up to 1000 per paper (config) and sort papers with contexts first.

B6. Canonical text. Each parsed document has one immutable canonical text (pages joined with form feeds), stored by document_id in an internal table document_texts (not a contract). Chunk char_start and char_end are offsets into it, and every quote check resolves against it.

B7. Citation contexts. If storing them needs a contract change, stop and propose v1.1. Otherwise store each context as a Chunk with section "citation_context", linked to both papers through the existing IDs, and record the decision.

B8. Dedup. Normalized DOI, then provider IDs, then exact normalized title, then RapidFuzz candidates verified by author and year. Never merge on a fuzzy title score alone. Keep preprint and journal versions linked through version_links, not merged. Track retraction status from OpenAlex and Crossref.

B9. Retrieval defaults. Profile fast: fuse BM25 and dense with RRF, rerank the top 50, return the top 20. Profile full: rerank the top 100, return the top 30.
