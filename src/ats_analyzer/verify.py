from dataclasses import dataclass

TEMPLATE = "The candidate has experience with: {}"
FORMS = ("raw", "template")


@dataclass(frozen=True)
class Verdict:
    label: str
    unit: int | None
    entailment: float | None
    contradiction: float | None


def hypothesis(requirement: str, form: str) -> str:
    if form == "raw":
        return requirement
    if form == "template":
        return TEMPLATE.format(requirement)
    raise ValueError(f"unknown hypothesis form {form!r}, expected one of {FORMS}")


def nli_probs(pairs: list[tuple[str, str]], nli, batch_size: int = 64) -> list[dict[str, float]]:
    if not pairs:
        return []
    id2label = nli.model.config.id2label
    rows = nli.predict(
        pairs, batch_size=batch_size, apply_softmax=True, show_progress_bar=False
    ).tolist()
    return [{id2label[i].lower(): p for i, p in enumerate(row)} for row in rows]


def decide(
    units: list[int],
    probs: list[dict[str, float]],
    support_threshold: float = 0.5,
    contradiction_threshold: float = 0.5,
) -> Verdict:
    if not units:
        return Verdict("unsupported", None, None, None)
    best_e = max(range(len(units)), key=lambda i: probs[i]["entailment"])
    best_c = max(range(len(units)), key=lambda i: probs[i]["contradiction"])
    if probs[best_e]["entailment"] >= support_threshold:
        label, pick = "supported", best_e
    elif probs[best_c]["contradiction"] >= contradiction_threshold:
        label, pick = "contradicted", best_c
    else:
        label, pick = "unsupported", best_e
    return Verdict(label, units[pick], probs[pick]["entailment"], probs[pick]["contradiction"])
