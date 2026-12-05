import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache

BI_MODEL = "BAAI/bge-large-en-v1.5"
CROSS_MODEL = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
BATCH = 16
QWEN3_RERANKER = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "
QWEN3_EMBEDDING_PROMPT = (
    "Instruct: Given a job requirement, retrieve resume lines that show the candidate meets it\n"
    "Query: "
)
QUERY_PROMPTS = {
    "BAAI/bge-large-en-v1.5": BGE_QUERY_PROMPT,
    "mixedbread-ai/mxbai-embed-large-v1": BGE_QUERY_PROMPT,
    "Qwen/Qwen3-Embedding-0.6B": QWEN3_EMBEDDING_PROMPT,
    "sentence-transformers/all-MiniLM-L6-v2": "",
    "sentence-transformers/all-mpnet-base-v2": "",
}
RERANK_TASK = "Given a job requirement, judge whether the resume line shows the candidate meets it"
QWEN3_RERANKER_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
QWEN3_RERANKER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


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


def qwen3_reranker_pair(query: str, doc: str) -> tuple[str, str]:
    return (
        f"{QWEN3_RERANKER_PREFIX}<Instruct>: {RERANK_TASK}\n<Query>: {query}\n",
        f"<Document>: {doc}{QWEN3_RERANKER_SUFFIX}",
    )


CROSS_FORMAT: dict[str, Callable[[str, str], tuple[str, str]]] = {
    QWEN3_RERANKER: qwen3_reranker_pair,
}


def model_tag() -> str:
    names = "|".join((BI_MODEL, CROSS_MODEL, NLI_MODEL))
    return hashlib.sha1(names.encode()).hexdigest()[:8]


def query_prompt(name: str | None = None) -> str:
    return QUERY_PROMPTS.get(name or BI_MODEL, "")


def format_cross_pairs(
    pairs: list[tuple[str, str]], name: str | None = None
) -> list[tuple[str, str]]:
    fmt = CROSS_FORMAT.get(name or CROSS_MODEL)
    return [fmt(q, d) for q, d in pairs] if fmt else list(pairs)


def _cuda(device: str | None) -> bool:
    import torch

    return (device or ("cuda" if torch.cuda.is_available() else "cpu")).startswith("cuda")


def _left_padded(cross) -> None:
    tokenizer = getattr(cross, "tokenizer", None)
    if tokenizer is None:
        return
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    cross.model.config.pad_token_id = tokenizer.pad_token_id


@lru_cache(maxsize=1)
def load_models(device: str | None = None) -> Models:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    cross = CrossEncoder(CROSS_MODEL, device=device, activation_fn=torch.nn.Identity())
    nli = CrossEncoder(NLI_MODEL, device=device)
    for model in (cross, nli):
        if model.model.device.type == "cuda":
            model.model.to(torch.bfloat16)
    if CROSS_MODEL in CROSS_FORMAT:
        _left_padded(cross)
    half = {"model_kwargs": {"dtype": torch.bfloat16}} if _cuda(device) else {}
    return Models(SentenceTransformer(BI_MODEL, device=device, **half), cross, nli)


def retrieve(
    reqs: list[str], units: list[str], bi, k: int = 5, prompt: str | None = None
) -> list[list[Candidate]]:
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
    prompt = query_prompt() if prompt is None else prompt
    queries = bi.encode(reqs, **encode, **({"prompt": prompt} if prompt else {}))
    sims = queries @ bi.encode(units, **encode).T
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
    scores = iter(
        cross.predict(format_cross_pairs(pairs), batch_size=BATCH, show_progress_bar=False).tolist()
    )
    return [
        sorted((replace(c, cross=next(scores)) for c in cands), key=lambda c: -c.cross)
        for cands in candidates
    ]


def doc_similarity(candidates: list[list[Candidate]]) -> tuple[float | None, list[float | None]]:
    maxima = [max((c.bi for c in cands), default=None) for cands in candidates]
    present = [m for m in maxima if m is not None]
    return (sum(present) / len(present) if present else None), maxima
