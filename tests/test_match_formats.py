from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ats_analyzer import match
from ats_analyzer.match import (
    BGE_QUERY_PROMPT,
    CROSS_FORMAT,
    QWEN3_EMBEDDING_PROMPT,
    QWEN3_RERANKER,
    Candidate,
    format_cross_pairs,
    query_prompt,
    qwen3_reranker_pair,
    rerank,
    retrieve,
)


class FakeBi:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs.get("prompt", "<none>")))
        return torch.ones(len(texts), 3)


class FakeCross:
    def __init__(self):
        self.pairs = []

    def predict(self, pairs, **kwargs):
        self.pairs = list(pairs)
        return np.arange(len(self.pairs), dtype=float)


def test_default_models_are_the_8gb_set():
    assert match.BI_MODEL == "BAAI/bge-large-en-v1.5"
    assert match.CROSS_MODEL == "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
    assert match.NLI_MODEL == "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"


def test_query_prompts_match_each_model_card():
    assert query_prompt("BAAI/bge-large-en-v1.5") == (
        "Represent this sentence for searching relevant passages: "
    )
    assert query_prompt("mixedbread-ai/mxbai-embed-large-v1") == BGE_QUERY_PROMPT
    assert query_prompt("sentence-transformers/all-MiniLM-L6-v2") == ""
    assert query_prompt("sentence-transformers/all-mpnet-base-v2") == ""
    assert query_prompt("someone/unknown-model") == ""
    assert query_prompt("Qwen/Qwen3-Embedding-0.6B") == (
        "Instruct: Given a job requirement, retrieve resume lines that show the candidate "
        "meets it\nQuery: "
    )


def test_retrieve_prompts_only_the_requirements(monkeypatch):
    monkeypatch.setattr(match, "BI_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    bi = FakeBi()
    cands = retrieve(["Python"], ["Wrote Python", "Painted walls"], bi, k=2)
    assert bi.calls == [
        (["Python"], QWEN3_EMBEDDING_PROMPT),
        (["Wrote Python", "Painted walls"], "<none>"),
    ]
    assert len(cands[0]) == 2


def test_retrieve_sends_no_prompt_for_models_without_one(monkeypatch):
    monkeypatch.setattr(match, "BI_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    bi = FakeBi()
    retrieve(["Python"], ["Wrote Python"], bi)
    assert [prompt for _, prompt in bi.calls] == ["<none>", "<none>"]


def test_retrieve_accepts_an_explicit_prompt():
    bi = FakeBi()
    retrieve(["Python"], ["Wrote Python"], bi, prompt="Q: ")
    assert [prompt for _, prompt in bi.calls] == ["Q: ", "<none>"]


def test_plain_rerankers_get_plain_pairs(monkeypatch):
    monkeypatch.setattr(match, "CROSS_MODEL", "BAAI/bge-reranker-v2-m3")
    assert format_cross_pairs([("req", "line")]) == [("req", "line")]


def test_qwen3_reranker_pair_follows_the_model_card():
    query, doc = qwen3_reranker_pair("5 years of Python", "Wrote Python for 5 years")
    assert query == (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
        'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
        "<Instruct>: Given a job requirement, judge whether the resume line shows the "
        "candidate meets it\n<Query>: 5 years of Python\n"
    )
    assert doc == (
        "<Document>: Wrote Python for 5 years<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )
    assert CROSS_FORMAT[QWEN3_RERANKER] is qwen3_reranker_pair


def test_rerank_formats_pairs_for_the_configured_reranker(monkeypatch):
    monkeypatch.setattr(match, "CROSS_MODEL", QWEN3_RERANKER)
    cross = FakeCross()
    ranked = rerank(["req"], ["a", "b"], [[Candidate(0, 0.5), Candidate(1, 0.4)]], cross)
    assert cross.pairs == [qwen3_reranker_pair("req", "a"), qwen3_reranker_pair("req", "b")]
    assert [c.unit for c in ranked[0]] == [1, 0]


class FakeEncoder:
    built = {}

    def __init__(self, name, device=None, activation_fn=None):
        FakeEncoder.built[name] = self
        self.tokenizer = SimpleNamespace(
            padding_side="right", pad_token=None, eos_token="<eos>", pad_token_id=7
        )
        self.model = SimpleNamespace(
            device=SimpleNamespace(type="cpu"), config=SimpleNamespace(pad_token_id=None)
        )


def patch_loading(monkeypatch):
    sentence_args = []
    FakeEncoder.built = {}
    monkeypatch.setattr("sentence_transformers.CrossEncoder", FakeEncoder)
    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer",
        lambda *a, **k: sentence_args.append((a, k)),
    )
    match.load_models.cache_clear()
    return sentence_args


def test_bi_encoder_loads_in_bfloat16_on_cuda(monkeypatch):
    args = patch_loading(monkeypatch)
    try:
        match.load_models("cuda")
        match.load_models.cache_clear()
        match.load_models("cpu")
    finally:
        match.load_models.cache_clear()
    assert args[0][1]["model_kwargs"] == {"dtype": torch.bfloat16}
    assert "model_kwargs" not in args[1][1]


def test_qwen3_reranker_is_left_padded(monkeypatch):
    patch_loading(monkeypatch)
    monkeypatch.setattr(match, "CROSS_MODEL", QWEN3_RERANKER)
    try:
        match.load_models("cpu")
    finally:
        match.load_models.cache_clear()
    cross = FakeEncoder.built[QWEN3_RERANKER]
    assert cross.tokenizer.padding_side == "left"
    assert cross.tokenizer.pad_token == "<eos>"
    assert cross.model.config.pad_token_id == 7


def test_other_rerankers_keep_their_tokenizer(monkeypatch):
    patch_loading(monkeypatch)
    monkeypatch.setattr(match, "CROSS_MODEL", "BAAI/bge-reranker-v2-m3")
    try:
        match.load_models("cpu")
    finally:
        match.load_models.cache_clear()
    assert FakeEncoder.built[match.CROSS_MODEL].tokenizer.padding_side == "right"


def test_model_tag_covers_the_new_default():
    assert len(match.model_tag()) == 8


@pytest.mark.parametrize("name", list(match.QUERY_PROMPTS))
def test_every_listed_prompt_is_a_string(name):
    assert isinstance(match.QUERY_PROMPTS[name], str)
