import hashlib
from dataclasses import dataclass, replace
from functools import lru_cache

BI_MODEL = "BAAI/bge-large-en-v1.5"
CROSS_MODEL = "BAAI/bge-reranker-v2-m3"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
BATCH = 64


@dataclass(frozen=True)
class Candidate:
    unit: int
    bi: float
    cross: float | None = None


@dataclass(frozen=True)
class Models:
    bi: object
    cross: object
    nli: object


def model_tag(names: tuple[str, str, str] | None = None) -> str:
    joined = "|".join(names or (BI_MODEL, CROSS_MODEL, NLI_MODEL))
    return hashlib.sha1(joined.encode()).hexdigest()[:8]


@lru_cache(maxsize=1)
def load_models(device: str | None = None) -> Models:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    cross = CrossEncoder(CROSS_MODEL, device=device, activation_fn=torch.nn.Identity())
    nli = CrossEncoder(NLI_MODEL, device=device)
    for model in (cross, nli):
        if model.model.device.type == "cuda":
            model.model.half()
    return Models(SentenceTransformer(BI_MODEL, device=device), cross, nli)


def retrieve(reqs: list[str], units: list[str], bi, k: int = 5) -> list[list[Candidate]]:
    if not units:
        return [[] for _ in reqs]
    if not reqs:
        return []
    encode = dict(
        batch_size=BATCH,
        normalize_embeddings=True,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    sims = bi.encode(reqs, **encode) @ bi.encode(units, **encode).T
    top = sims.topk(min(k, len(units)), dim=1)
    return [
        [Candidate(int(i), float(s)) for s, i in zip(row_s.tolist(), row_i.tolist(), strict=True)]
        for row_s, row_i in zip(top.values, top.indices, strict=True)
    ]


def rerank(
    reqs: list[str], units: list[str], candidates: list[list[Candidate]], cross
) -> list[list[Candidate]]:
    pairs = [(reqs[r], units[c.unit]) for r, cands in enumerate(candidates) for c in cands]
    if not pairs:
        return [list(c) for c in candidates]
    scores = iter(cross.predict(pairs, batch_size=BATCH, show_progress_bar=False).tolist())
    return [
        sorted((replace(c, cross=next(scores)) for c in cands), key=lambda c: -c.cross)
        for cands in candidates
    ]


def doc_similarity(candidates: list[list[Candidate]]) -> tuple[float | None, list[float | None]]:
    maxima = [max((c.bi for c in cands), default=None) for cands in candidates]
    present = [m for m in maxima if m is not None]
    return (sum(present) / len(present) if present else None), maxima
