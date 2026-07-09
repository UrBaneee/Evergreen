"""Naive baseline (DEV_SPEC Phase 1.6): retrieve top-k → generate directly, no status filtering,
no tiering.

Retrieval uses TF-IDF + cosine similarity as a stand-in for real vector retrieval — Phase 2 is
where RAG-MCP-Server's hybrid retrieval (FAISS vectors + keyword) actually gets wired in. This is
just to get a baseline running and give later phases something comparable to measure against;
retrieval quality itself isn't the point here.

"No tiering" means: this pipeline only has two outcomes, refuse/answer — no HIGH/MEDIUM/LOW three-
way split — and does no disputed/stale status filtering at all (there's no concept of status
here). It's expected to do visibly badly on stale_trap and no_answer_route — that's exactly the
baseline weakness Phase 1 is meant to expose.
"""

import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from eval.corpus import render_doc_text

ANSWER_MODEL = "claude-sonnet-5"  # deliberately weaker than the judge (opus-4-8) — the other half of the anti-self-preference design

_ANSWER_SYSTEM = """You are a workplace assistant. Answer the user's question using ONLY the
provided context documents — do not use outside knowledge, and do not assume anything not
stated in the context.

If the context does not contain enough information to answer confidently, set refused=true and
leave answer empty. Otherwise answer directly and specifically. List the doc_ids of whichever
context documents you actually relied on in cited_doc_ids (a subset of the ones provided — do
not invent an id that wasn't given to you).

Report self_reported_confidence (0-100): how confident you are that this answer is both correct
and still current."""

ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "refused": {"type": "boolean"},
        "answer": {"type": "string"},
        "cited_doc_ids": {"type": "array", "items": {"type": "string"}},
        "self_reported_confidence": {"type": "integer"},
    },
    "required": ["refused", "answer", "cited_doc_ids", "self_reported_confidence"],
}


class TfidfRetriever:
    """A minimal TF-IDF retriever: fit once, query many times. Doc order is fixed (sorted
    doc_id) for reproducibility."""

    def __init__(self, docs_by_id: dict[str, dict]):
        self.doc_ids = sorted(docs_by_id)
        texts = [render_doc_text(docs_by_id[d]) for d in self.doc_ids]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, k: int) -> list[str]:
        qvec = self.vectorizer.transform([query])
        scores = linear_kernel(qvec, self.matrix).flatten()
        ranked = sorted(range(len(self.doc_ids)), key=lambda i: scores[i], reverse=True)
        return [self.doc_ids[i] for i in ranked[:k]]


def run_item(client, retriever: TfidfRetriever, docs_by_id: dict, item: dict, k: int = 5) -> dict:
    retrieved = retriever.retrieve(item["question"], k)
    context = "\n\n".join(f"--- {did} ---\n{render_doc_text(docs_by_id[did])}" for did in retrieved)

    resp = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=1500,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
        system=_ANSWER_SYSTEM,
        messages=[{"role": "user", "content": f"CONTEXT DOCUMENTS:\n{context}\n\nQUESTION: {item['question']}"}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    out = json.loads(text)
    cited = [d for d in out["cited_doc_ids"] if d in retrieved]  # reject any id the model invented that isn't in the retrieval results

    return {
        "retrieved_doc_ids": retrieved,
        "predicted_answer": "" if out["refused"] else out["answer"],
        "predicted_citations": cited,
        "refused": out["refused"],
        "self_reported_confidence": out["self_reported_confidence"] / 100.0,
        "predicted_route_to": None,  # the naive baseline doesn't do routing
    }, resp.usage
