"""Stage 3: find the passages in a citing paper most relevant to a gap-claim.

Pipeline: candidate passages (citation contexts from S2 + abstract sentences + optional full text)
 -> BM25 top-15  +  dense top-15  -> union -> cross-encoder rerank -> top-3.

Backends are pluggable so everything runs offline in tests:
  dense embedder default: TF-IDF cosine (no downloads). Real run: SentenceTransformerEmbedder("allenai/specter2_base"
  or "all-MiniLM-L6-v2"). Cross-encoder default: score fusion. Real run: CrossEncoderReranker(
  "cross-encoder/ms-marco-MiniLM-L-6-v2") needs `pip install sentence-transformers`.
In-memory numpy index is used instead of ChromaDB (a few hundred passages per claim; see docs/DECISIONS.md).
"""
from __future__ import annotations

import re

import numpy as np

from .ingestion import split_sentences


def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class TfidfEmbedder:
    """Offline fallback 'dense' retriever (lexical TF-IDF vectors; fit on the candidate pool + query)."""

    def rank(self, query: str, passages: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(passages + [query])
        q = v.transform([query]); P = v.transform(passages)
        return np.asarray((P @ q.T).todense()).ravel()


class SentenceTransformerEmbedder:
    def __init__(self, name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.m = SentenceTransformer(name)

    def rank(self, query: str, passages: list[str]) -> np.ndarray:
        e = self.m.encode([query] + passages, normalize_embeddings=True)
        return e[1:] @ e[0]


class CrossEncoderReranker:
    def __init__(self, name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.m = CrossEncoder(name)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        return np.asarray(self.m.predict([(query, p) for p in passages]))


def candidate_passages(citing: dict, fulltext: str | None = None) -> list[dict]:
    """Passages from a citing paper. Citation contexts are the most informative (they quote the engagement)."""
    out = [{"text": c.strip(), "source": "citation_context"} for c in citing.get("contexts", []) if c and c.strip()]
    if fulltext:
        out += [{"text": s, "source": "fulltext"} for s in split_sentences(fulltext)]
    else:
        out += [{"text": s, "source": "abstract"} for s in split_sentences(citing.get("abstract", ""))]
    seen, uniq = set(), []
    for p in out:
        if p["text"] not in seen:
            seen.add(p["text"]); uniq.append(p)
    return uniq


class HybridRetriever:
    def __init__(self, dense=None, reranker=None, k_dense=15, k_sparse=15, k_final=3):
        self.dense = dense or TfidfEmbedder()
        self.reranker = reranker
        self.k_dense, self.k_sparse, self.k_final = k_dense, k_sparse, k_final

    def retrieve(self, claim: str, citing: dict, fulltext: str | None = None) -> list[dict]:
        from rank_bm25 import BM25Okapi

        cands = candidate_passages(citing, fulltext)
        if not cands:
            return []
        texts = [c["text"] for c in cands]
        bm = np.asarray(BM25Okapi([_tok(t) or ["_"] for t in texts]).get_scores(_tok(claim)))
        de = np.asarray(self.dense.rank(claim, texts))
        top_bm = set(np.argsort(-bm)[: self.k_sparse].tolist())
        top_de = set(np.argsort(-de)[: self.k_dense].tolist())
        pool = sorted(top_bm | top_de)

        def norm(x):
            x = np.asarray(x, dtype=float)
            return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)

        if self.reranker is not None:
            final = np.asarray(self.reranker.score(claim, [texts[i] for i in pool]))
        else:  # reciprocal-style score fusion fallback
            final = 0.5 * norm(bm[pool]) + 0.5 * norm(de[pool])
        order = np.argsort(-final)[: self.k_final]
        abstract_only = all(c["source"] == "abstract" for c in cands)
        res = []
        for o in order:
            i = pool[o]
            res.append({**cands[i], "score": float(final[o]), "abstract_only": abstract_only})
        return res


def retrieve_for_claim(claim_id: str, claim: str, citing_papers: list[dict], retriever: HybridRetriever,
                       store=None, fulltexts: dict | None = None, max_papers: int = 40) -> list[dict]:
    """Retrieve top passages across citing papers; persist as evidence rows. Papers with citation contexts
    and influential citations are tried first (they engage with the source most)."""
    ranked = sorted(citing_papers, key=lambda c: (-len(c.get("contexts", [])), not c.get("influential", False)))
    items = []
    for cp in ranked[:max_papers]:
        for p in retriever.retrieve(claim, cp, (fulltexts or {}).get(cp["citing_id"])):
            item = {"claim_id": claim_id, "citing_paper_id": cp["citing_id"], "title": cp.get("title", ""),
                    "date": cp.get("date", ""), "url": cp.get("url", ""), "passage": p["text"],
                    "passage_source": p["source"], "retrieval_score": p["score"], "abstract_only": p["abstract_only"]}
            if store is not None:
                item["evidence_id"] = store.add_evidence(claim_id, cp["citing_id"], p["text"], p["source"],
                                                         p["score"], cp.get("url", ""), cp.get("title", ""),
                                                         cp.get("date", ""))
            items.append(item)
    return items


def content_terms(s: str) -> set[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return {t for t in _tok(s) if len(t) > 2 and t not in ENGLISH_STOP_WORDS}


def norm_term(t: str) -> str:
    """Light plural folding so 'documents'/'document' and 'probabilities'/'probability' match."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "is", "us")):
        return t[:-1]
    return t


class PooledIndex:
    """One BM25 + dense index over the passages of ALL citing papers of a source paper; built once, queried per
    gap-claim. Unlike HybridRetriever (scores min-max normalised inside each citing paper, so every paper's best
    sentence scores ~1), scores here are comparable across citing papers.

    Ranking is tiered: citation contexts first, then abstract sentences (docs/DECISIONS.md #5). A passage is only
    returned if, after dropping English stopwords and `stopwords` (e.g. generic research words), it shares
    >= `min_shared_terms` content terms with the query, OR shares at least one RARE term (in <= `rare_frac` of all
    pooled passages) from `key_text` (the words the claim is about). Passing means "candidate evidence", NOT that
    the passage addresses the gap.
    """

    def __init__(self, citing_papers: list[dict], dense=None, min_shared_terms: int = 2, stopwords=(),
                 rare_frac: float = 0.01):
        from collections import Counter

        from rank_bm25 import BM25Okapi

        self.dense = dense or TfidfEmbedder()
        self.min_shared_terms = min_shared_terms
        self.stop = {norm_term(w) for w in stopwords}
        self.cands = [{**p, "citing": cp} for cp in citing_papers for p in candidate_passages(cp)]
        self.texts = [c["text"] for c in self.cands]
        self.terms = [self.terms_of(t) for t in self.texts]
        self.df = Counter(w for ts in self.terms for w in ts)
        self.rare_max = max(1.0, rare_frac * len(self.texts))
        self.bm25 = BM25Okapi([[norm_term(w) for w in _tok(t)] or ["_"] for t in self.texts]) if self.texts else None

    def terms_of(self, s: str) -> set[str]:
        return {norm_term(t) for t in content_terms(s)} - self.stop

    def query(self, claim: str, k: int = 5, key_text: str | None = None) -> list[dict]:
        q = self.terms_of(claim)
        if not self.cands or not q:
            return []
        key = self.terms_of(key_text) & q if key_text else set()
        bm = np.asarray(self.bm25.get_scores(sorted(q)))
        de = np.asarray(self.dense.rank(" ".join(sorted(q)), self.texts))
        ok, why = [], {}
        for i, ts in enumerate(self.terms):
            shared = q & ts
            rare = sorted(w for w in shared & key if self.df[w] <= self.rare_max)
            if len(shared) >= self.min_shared_terms:
                why[i] = ("content_overlap", sorted(shared))
            elif rare:
                why[i] = ("rare_key_term", rare)
            else:
                continue
            ok.append(i)
        if not ok:
            return []

        def norm(x):
            x = np.asarray(x, dtype=float)
            return (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.ones_like(x)

        fused = 0.5 * norm(bm[ok]) + 0.5 * norm(de[ok])
        order = sorted(range(len(ok)), key=lambda j: (self.cands[ok[j]]["source"] != "citation_context", -fused[j]))
        res = []
        for j in order[:k]:
            i = ok[j]
            c = self.cands[i]
            rule, terms = why[i]
            res.append({"text": c["text"], "source": c["source"], "score": float(fused[j]), "bm25": float(bm[i]),
                        "dense": float(de[i]), "shared_terms": len(q & self.terms[i]), "matched_terms": terms,
                        "match_rule": rule, "abstract_only": c["source"] == "abstract", "citing": c["citing"]})
        return res
