from dataclasses import dataclass

TEMPLATE = "The candidate has experience with: {}"
FORMS = ("raw", "template")


@dataclass(frozen=True)
class Verdict:
    label: str
    unit: int | None
    entailment: float | None
    contradiction: float | None


def variant_key(form: str, window: int = 0) -> str:
    if form not in FORMS:
        raise ValueError(f"unknown hypothesis form {form!r}, expected one of {FORMS}")
    if window < 0:
        raise ValueError(f"premise window must be 0 or more, got {window}")
    return f"{form}+w{window}" if window else form


def variant_parts(key: str) -> tuple[str, int]:
    form, _, window = key.partition("+w")
    return form, int(window or 0)


def hypothesis(requirement: str, form: str) -> str:
    if form == "raw":
        return requirement
    if form == "template":
        return TEMPLATE.format(requirement)
    raise ValueError(f"unknown hypothesis form {form!r}, expected one of {FORMS}")


def nli_probs(pairs: list[tuple[str, str]], nli, batch_size: int = 16) -> list[dict[str, float]]:
    if not pairs:
        return []
    names = [str(name).lower() for _, name in sorted(nli.model.config.id2label.items())]
    if "entailment" not in names:
        raise ValueError(f"NLI model has no 'entailment' label, its labels are {names}")
    rows = nli.predict(
        pairs, batch_size=batch_size, apply_softmax=True, show_progress_bar=False
    ).tolist()
    return [_probs(names, row) for row in rows]


def _probs(names: list[str], row: list[float]) -> dict[str, float]:
    found = dict(zip(names, row, strict=True))
    if "not_entailment" in found:
        return {
            "entailment": found["entailment"],
            "neutral": found["not_entailment"],
            "contradiction": 0.0,
        }
    return found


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
