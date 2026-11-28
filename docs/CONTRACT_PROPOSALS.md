# Contract proposals (for a future v1.1)

`contracts/` is frozen at v1.0 (Addendum 3 C1, D-086). Phase 3 needed the fields below. Until a
v1.1 is approved by Shreyas, each one is carried by an existing field (D-103). Accepting any of
these needs a `DECISIONS.md` entry and a schema-version bump (CLAUDE.md 5.2 rule 4).

| # | Contract | Proposed field | Type | Why | Phase 3 workaround |
| --- | --- | --- | --- | --- | --- |
| P-1 | Claim | `claim_type` | enum: problem, mechanism, contribution, evaluation_setting | E1 types each claim; E6 needs the type for gap alignment. | `IdeaProfile.constraints["e1"]["claim_types"][claim_id]` |
| P-2 | Claim | `span_start`, `span_end` | int, offsets into `IdeaProfile.text` | Every claim traces to an exact span of the idea text, which E1 verifies. | `IdeaProfile.constraints["e1"]["claim_spans"][claim_id] = [start, end]` |
| P-3 | IdeaProfile | `search_queries` | list[str], at most 6 | E1 proposes queries that E2 runs; they belong in the record that produced them. | `IdeaProfile.constraints["e1"]["search_queries"]` |
| P-4 | IdeaProfile | `formalization_method` | enum: llm, rule_baseline | Shows whether the LLM or the fallback produced the profile. | `IdeaProfile.constraints["e1"]["method"]` |
| P-5 | EvidenceRecord | `evidence_strength` | enum DEMONSTRATED, CLAIMED, PROPOSED (vocabulary 2.3) | COMPETITOR and CLOSURE_CANDIDATE evidence has a strength that E5/E6 rules read. | `rationale` contains `strength=<value>` |
| P-6 | EvidenceRecord | `claim_id`, `condition_id` | str or null | Competitor evidence is about one idea claim; closure evidence is about one frozen condition. | `rationale` contains `claim=<id>` or `condition=<id>` |
| P-7 | EvidenceRecord | `features` | dict[str, str or number or bool], versioned keys | A typed home for LLM/NLI features (CLAUDE.md 2.1 rule 11), e.g. `describes_source_paper`. | `rationale` holds `key=value` pairs |
| P-8 | EvidenceRecord | `restatement` | str or null | The restatement of an IMPLICIT gap is separate from a rationale. | `rationale` (IMPLICIT gaps only) |
| P-9 | Chunk | `parser_version` | str | Versioned parses (D-096): a chunk's offsets index the canonical text of one parser version. | internal column `chunks.parser_version` (not in the contract) |
| P-10 | ClaimAssessment | `anticipation` value `UNDETERMINED` | enum value | E6 abstains when evidence or coverage is inadequate (D-163); NONE_FOUND_IN_SCOPE should mean an adequate search found nothing. | internal E6 detail table holds UNDETERMINED; the contract record holds NONE_FOUND_IN_SCOPE with `search_scope` starting "UNDETERMINED:" |

Notes

- P-5 reuses an existing vocabulary (Evidence strength); P-1 and P-4 would add new vocabularies
  and need their exact spellings recorded in section 2.3 first.
- None of these changes a gap status or condition state rule; they only make features typed.
