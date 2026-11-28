"""E7 rules (Addendum 6 B2): facts need a verified quote or a measured number, conclusions
need accepted facts, everything else is a labelled hypothesis; the weight-memory rule is
deterministic; ratings describe support per dimension and there is no composite score."""

from engines.e7_feasibility.rules import (
    RULES_VERSION,
    Item,
    Source,
    dimension_ratings,
    parameter_count,
    validate,
    weight_memory_conclusions,
)

QUOTES = {"q1": Source("q1", "We fine-tune a 65B parameter model on a single 48GB GPU.",
                       evidence_id="E-1"),
          "q2": Source("q2", "Training takes 24 hours on one GPU.", evidence_id="E-2")}
MEASURED = {"m:vram_gb": Source("m:vram_gb", "8.0", measured=True),
            "m:ram_gb": Source("m:ram_gb", "31.7", measured=True)}
SOURCES = {**QUOTES, **MEASURED}


def item(id_: str, label: str, text: str, source: str | None = None,
         depends_on: tuple[str, ...] = (), dimension: str = "compute") -> Item:
    return Item(id_, dimension, label, text, source, depends_on)


def test_rules_version() -> None:
    assert RULES_VERSION == "e7-rules-1"


def test_a_fact_with_a_verified_quote_is_kept() -> None:
    out = validate([item("i1", "FACT", "QLoRA fine-tunes a 65B model on one 48GB GPU.", "q1")],
                   SOURCES)
    assert out[0].label == "FACT" and out[0].reason is None


def test_a_fact_without_a_source_becomes_a_hypothesis() -> None:
    out = validate([item("i1", "FACT", "Most students have a GPU.")], SOURCES)
    assert out[0].label == "HYPOTHESIS" and out[0].reason == "fact_without_source"


def test_a_fact_citing_an_unknown_source_becomes_a_hypothesis() -> None:
    out = validate([item("i1", "FACT", "Data is public.", "q9")], SOURCES)
    assert out[0].label == "HYPOTHESIS" and out[0].reason == "unknown_source"


def test_a_number_missing_from_the_source_demotes_the_fact() -> None:
    out = validate([item("i1", "FACT", "Training takes 12 hours on one GPU.", "q2")], SOURCES)
    assert out[0].label == "HYPOTHESIS" and out[0].reason == "number_not_in_source"


def test_a_measured_number_is_a_fact() -> None:
    out = validate([item("i1", "FACT", "The laptop GPU has 8.0 GB of memory.", "m:vram_gb")],
                   SOURCES)
    assert out[0].label == "FACT"


def test_a_conclusion_needs_accepted_facts() -> None:
    items = [item("i1", "FACT", "The laptop GPU has 8.0 GB of memory.", "m:vram_gb"),
             item("i2", "FACT", "Most students have a GPU."),
             item("i3", "CONCLUSION", "Fits.", depends_on=("i1",)),
             item("i4", "CONCLUSION", "Also fits.", depends_on=("i1", "i2")),
             item("i5", "CONCLUSION", "No basis.")]
    out = {x.id: x for x in validate(items, SOURCES)}
    assert out["i3"].label == "CONCLUSION"
    assert out["i4"].label == "HYPOTHESIS" and out["i4"].reason == "conclusion_on_unaccepted_fact"
    assert out["i5"].label == "HYPOTHESIS" and out["i5"].reason == "conclusion_without_facts"


def test_hypotheses_stay_hypotheses() -> None:
    out = validate([item("i1", "HYPOTHESIS", "A 7B model may suffice.")], SOURCES)
    assert out[0].label == "HYPOTHESIS" and out[0].reason is None


def test_parameter_counts_are_read_from_quotes() -> None:
    assert parameter_count("a 65B parameter model") == 65e9
    assert parameter_count("LLaMA 7B and 13B models") is None  # ambiguous: two sizes
    assert parameter_count("with 340 million parameters") == 340e6
    assert parameter_count("a 1.5B-parameter model") == 1.5e9
    assert parameter_count("no size here") is None


def test_weight_memory_conclusion_is_computed_from_a_fact_and_the_measured_vram() -> None:
    facts = validate([item("i1", "FACT", "QLoRA fine-tunes a 65B model.", "q1")], SOURCES)
    out = weight_memory_conclusions(facts, SOURCES, vram_key="m:vram_gb")
    assert len(out) == 1 and out[0].label == "CONCLUSION" and out[0].dimension == "compute"
    assert set(out[0].depends_on) == {"i1", "m:vram_gb"}
    assert "130.0 GB at 16-bit" in out[0].text and "32.5 GB at 4-bit" in out[0].text
    assert "8.0 GB" in out[0].text and "do not fit" in out[0].text


def test_no_weight_conclusion_without_a_parameter_count_or_vram() -> None:
    facts = validate([item("i1", "FACT", "Training takes 24 hours on one GPU.", "q2")], SOURCES)
    assert weight_memory_conclusions(facts, SOURCES, vram_key="m:vram_gb") == []
    facts = validate([item("i1", "FACT", "QLoRA fine-tunes a 65B model.", "q1")], SOURCES)
    assert weight_memory_conclusions(facts, QUOTES, vram_key="m:vram_gb") == []


def test_ratings_describe_support_per_dimension_with_no_composite() -> None:
    items = validate([item("i1", "FACT", "The laptop GPU has 8.0 GB of memory.", "m:vram_gb"),
                      item("i2", "HYPOTHESIS", "Data may be scarce.", dimension="data")],
                     SOURCES)
    ratings = dimension_ratings(items, ("data", "compute", "methods", "time", "risk"))
    assert ratings["compute"][0] == "SUPPORTED_BY_FACTS"
    assert ratings["data"][0] == "HYPOTHESIS_ONLY"
    assert ratings["time"][0] == "NOT_ASSESSED"
    assert set(ratings) == {"data", "compute", "methods", "time", "risk"}  # no overall key
