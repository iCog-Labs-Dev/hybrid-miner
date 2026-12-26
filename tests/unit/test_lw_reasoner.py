"""Each lw-reasoner operator derives only what explicit evidence supports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybrid_miner.compare import compare_runs
from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.emission.symbols import atom_id, fact_head
from hybrid_miner.ingestion.petta_gate import _schema_atoms
from hybrid_miner.ontology import OntologyBundle
from hybrid_miner.reasoning import (
    Fact,
    ReasoningRules,
    alias_normalize,
    cardinality_decrease,
    contradiction_check,
    fsm_transition,
    program_desugar,
    temporal_order,
)
from hybrid_miner.reasoning.dispatch import run_operators

SIGNATURES = {
    "AffiliatedWith": ["Person", "Lab"],
    "Before": ["Event", "Event"],
    "During": ["Event", "Event"],
    "Pending": ["Task"],
    "Resolved": ["Task"],
    "Fulfills": ["Event", "Task"],
    "EdgeCount": ["Count", "Graph"],
    "OtherCount": ["Count", "Graph"],
    "DeletesEdge": ["Graph", "Graph"],
    "Decreased": ["Graph", "Graph"],
    "ForLoop": ["Node", "Node", "Node"],
    "While": ["Node", "Node"],
    "Pure": ["Node"],
}
BUNDLE = OntologyBundle.model_validate(
    {
        "contract_version": "ontology-bundle-v1",
        "bundle_id": "test",
        "bundle_version": "1",
        "ontology_versions": ["v1"],
        "types": sorted({kind for kinds in SIGNATURES.values() for kind in kinds}),
        "predicates": [
            {
                "name": name,
                "ontology_version": "v1",
                "argument_types": [[kind] for kind in kinds],
                "aliases": ["WorksAt"] if name == "AffiliatedWith" else [],
            }
            for name, kinds in SIGNATURES.items()
        ],
    }
)
RULES = ReasoningRules.model_validate(
    {
        "transitions": [
            {"state": "Pending", "event": "Fulfills", "next_state": "Resolved"}
        ],
        "measures": [
            {"measure": "EdgeCount", "step": "DeletesEdge", "result": "Decreased"}
        ],
        "rewrites": [
            {
                "source": "ForLoop",
                "target": "While",
                "arguments": [0, 2],
                "pure_arguments": [1],
            }
        ],
    }
)


def fact(source: str, *arguments: str, **changes: object) -> Fact:
    predicate = BUNDLE.canonical_predicate(source)
    values: dict[str, object] = {
        "polarity": "positive",
        "modality": "none",
        "hypothetical": False,
        "argument_types": tuple(SIGNATURES[predicate]),
        **changes,
    }
    head = fact_head(source, "v1", str(values["polarity"]), str(values["modality"]))
    atom = f"({head} {' '.join(arguments)})"
    return Fact(atom, source, predicate, arguments, evidence_ids=(atom,), **values)


def results(operator, *facts: Fact) -> list[str]:
    return [record.result_atom for record in operator(facts, BUNDLE, RULES)]


def test_records_name_premises_rule_result_and_cost() -> None:
    source = fact("WorksAt", "eve", "mit")
    (record,) = alias_normalize([source], BUNDLE, RULES)
    assert record.rule == "AliasNormalize"
    assert record.premises == (atom_id(source.atom),)
    assert record.source_evidence_ids == source.evidence_ids
    assert record.result_atom == "(AffiliatedWith@v1 eve mit)"
    assert record.ops == 2
    assert DerivationRecord.from_canonical_json(record.to_canonical_json()) == record


def test_alias_keeps_polarity_and_modality() -> None:
    assert results(
        alias_normalize,
        fact("WorksAt", "eve", "mit", polarity="negative"),
        fact("WorksAt", "eve", "mit", modality="permission"),
        fact("AffiliatedWith", "eve", "mit"),
    ) == [
        "(Negated-AffiliatedWith@v1 eve mit)",
        "(Permission-AffiliatedWith@v1 eve mit)",
    ]


def test_contradiction_joins_signs_across_aliases() -> None:
    positive = fact("WorksAt", "eve", "mit")
    negative = fact("AffiliatedWith", "eve", "mit", polarity="negative")
    assert results(contradiction_check, positive, negative) == [
        "(Contradicted-AffiliatedWith@v1 eve mit)"
    ]
    for harmless in (
        positive,
        fact("AffiliatedWith", "eve", "cern", polarity="negative"),
        fact("WorksAt", "eve", "mit", polarity="negative", modality="obligation"),
        fact("WorksAt", "eve", "mit", polarity="negative", hypothetical=True),
    ):
        assert results(contradiction_check, positive, harmless) == []


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        ([("Before", "a", "b"), ("Before", "b", "c")], ["(Before@v1 a c)"]),
        ([("During", "a", "b"), ("During", "b", "c")], ["(During@v1 a c)"]),
        ([("During", "a", "b"), ("Before", "b", "c")], ["(Before@v1 a c)"]),
        ([("Before", "a", "b"), ("During", "c", "b")], ["(Before@v1 a c)"]),
        ([("Before", "a", "b"), ("During", "b", "c")], []),
        ([("Before", "a", "b"), ("Before", "b", "a")], []),
        ([("Before", "a", "b"), ("Before", "c", "d")], []),
    ],
)
def test_temporal_composition(facts, expected) -> None:
    assert results(temporal_order, *(fact(*item) for item in facts)) == expected


def test_transition_needs_both_the_state_and_its_event() -> None:
    pending, event = fact("Pending", "t1"), fact("Fulfills", "e", "t1")
    assert results(fsm_transition, pending, event) == ["(Resolved@v1 t1)"]
    assert results(fsm_transition, pending) == []
    assert results(fsm_transition, pending, fact("Fulfills", "e", "t2")) == []
    denied = fact("Fulfills", "e", "t1", polarity="negative")
    assert results(fsm_transition, pending, denied) == []


def test_decrease_needs_one_count_per_side_of_an_explicit_step() -> None:
    old, new = fact("EdgeCount", "n-10", "g"), fact("EdgeCount", "n-8", "h")
    step = fact("DeletesEdge", "g", "h")
    assert results(cardinality_decrease, old, new, step) == ["(Decreased@v1 g h)"]
    assert results(cardinality_decrease, old, new) == []
    assert (
        results(cardinality_decrease, old, fact("OtherCount", "n-8", "h"), step) == []
    )
    assert results(cardinality_decrease, old, fact("EdgeCount", "few", "h"), step) == []
    conflicting = fact("EdgeCount", "n-12", "h")
    assert results(cardinality_decrease, old, new, conflicting, step) == []


def test_desugar_checks_types_and_purity() -> None:
    loop, pure = fact("ForLoop", "l", "cond", "body"), fact("Pure", "cond")
    assert results(program_desugar, loop, pure) == ["(While@v1 l body)"]
    assert results(program_desugar, loop) == []
    mistyped = fact(
        "ForLoop", "l", "cond", "body", argument_types=("Node", "Node", "Task")
    )
    assert results(program_desugar, mistyped, pure) == []


def test_rules_reject_unknown_predicates_and_positions() -> None:
    rewrite = {"source": "ForLoop", "target": "While", "arguments": [0, 9]}
    with pytest.raises(ValueError, match="arity"):
        ReasoningRules.model_validate({"rewrites": [rewrite]}).check(BUNDLE)
    rewrite = {"source": "ForLop", "target": "While", "arguments": [0]}
    with pytest.raises(ValueError, match="ForLop"):
        ReasoningRules.model_validate({"rewrites": [rewrite]}).check(BUNDLE)


def test_aliases_are_admissible_but_cannot_use_reserved_names() -> None:
    assert "(PredicateArity WorksAt@v1 2)" in _schema_atoms(BUNDLE)
    payload = BUNDLE.model_dump(mode="json")
    for alias in ("Negated-X", "Contradicted-X", "ProvisionalRelation"):
        payload["predicates"][0]["aliases"] = [alias]
        with pytest.raises(ValueError):
            OntologyBundle.model_validate(payload)


def _write_facts(folder: Path, *facts: Fact) -> dict[str, Path]:
    atoms, provenance = folder / "facts.metta", folder / "provenance.jsonl"
    atoms.write_text("".join(f.atom + "\n" for f in facts), encoding="utf-8")
    rows = [
        {
            "atom": f.atom,
            "evidence_id": f"ev:{index}",
            "assertion": {
                "predicate": f.source,
                "arguments": f.arguments,
                "argument_types": f.argument_types,
                "status": "extracted-hypothesis",
                "confidence": 0.9,
                "source_spans": [{"start": 0, "end": 1}],
            },
        }
        for index, f in enumerate(facts)
    ]
    provenance.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return {
        "atoms_path": atoms,
        "provenance_path": provenance,
        "derived_output_path": folder / "derived.metta",
        "derivations_output_path": folder / "derivations.jsonl",
    }


def test_budget_is_per_operator_and_truncation_is_reported(tmp_path) -> None:
    aliases = [fact("WorksAt", f"p{i}", "mit") for i in range(3)]
    paths = _write_facts(
        tmp_path, *aliases, fact("Before", "a", "b"), fact("Before", "b", "c")
    )
    run = run_operators(bundle=BUNDLE, **paths, ops_budget=4)
    assert run.exhausted == ("AliasNormalize",)
    assert run.derivations == 3  # two aliases and the temporal result


def test_comparison_separates_extracted_and_derived_atoms(tmp_path) -> None:
    facts = [
        fact("Before", *pair)
        for pair in (("a", "b"), ("b", "c"), ("a", "c"), ("c", "d"))
    ]
    paths = _write_facts(tmp_path, *facts)
    run_operators(bundle=BUNDLE, **paths)
    derived = paths["derived_output_path"].read_text(encoding="utf-8").splitlines()
    assert derived == ["(Before@v1 a d)", "(Before@v1 b d)"]
    records = tmp_path / "records.jsonl"
    records.write_text("", encoding="utf-8")
    report = compare_runs(
        s1_records=records,
        lw_reasoner_records=records,
        admitted_atoms=paths["atoms_path"],
        derivations=paths["derivations_output_path"],
    )
    assert report["predicates"] == {
        "Before@v1": {"extracted_only": 3, "derived_only": 2, "both": 1}
    }
    assert report["reasoning_ops"] == {"TemporalOrder": 9}
