"""Run the lw-reasoner over an emitted fact graph and write its traces."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.contracts.semantic_document import SemanticAssertion
from hybrid_miner.emission.symbols import fact_head
from hybrid_miner.ontology import OntologyBundle
from hybrid_miner.reasoning.primitives import (
    Fact,
    Operator,
    alias_normalize,
    cardinality_decrease,
    contradiction_check,
    fsm_transition,
    program_desugar,
    temporal_order,
)
from hybrid_miner.reasoning.rules import ReasoningRules

OPERATORS: dict[str, Operator] = {
    "AliasNormalize": alias_normalize,
    "ContradictionCheck": contradiction_check,
    "TemporalOrder": temporal_order,
    "FSMTransition": fsm_transition,
    "CardinalityDecrease": cardinality_decrease,
    "ProgramDesugar": program_desugar,
}


@dataclass(frozen=True, slots=True)
class ReasoningRun:
    derived_atoms: int
    derivations: int
    exhausted: tuple[str, ...]


def load_facts(
    provenance_path: Path, atoms: set[str], bundle: OntologyBundle
) -> list[Fact]:
    """Read typed facts from provenance, merging repeated evidence per atom.

    Rules and provisional relations have no catalog meaning to reason over.
    """

    occurrences: dict[str, list[tuple[str, SemanticAssertion]]] = {}
    for line in provenance_path.read_text(encoding="utf-8").splitlines():
        payload = json.loads(line) if line else {"kind": "rule"}
        if payload.get("kind") == "rule" or payload["atom"] not in atoms:
            continue
        assertion = SemanticAssertion.model_validate(payload["assertion"])
        if assertion.predicate != "ProvisionalRelation":
            occurrences.setdefault(payload["atom"], []).append(
                (payload["evidence_id"], assertion)
            )
    facts = []
    for atom, rows in occurrences.items():
        first = rows[0][1]
        checked = bundle.validate_assertion(first)
        if not checked.ok:
            raise ValueError(checked.errors[0])
        head, *arguments = atom[1:-1].split()
        version = bundle.predicate_version(first.predicate)
        if head != fact_head(
            first.predicate, version, first.polarity, first.modality
        ) or len(arguments) != len(first.arguments):
            raise ValueError(f"provenance disagrees with fact {atom!r}")
        facts.append(
            Fact(
                atom=atom,
                source=first.predicate,
                predicate=bundle.canonical_predicate(first.predicate),
                arguments=tuple(arguments),
                argument_types=first.argument_types,
                evidence_ids=tuple(evidence_id for evidence_id, _ in rows),
                polarity=first.polarity,
                modality=first.modality,
                hypothetical=all(a.factuality == "hypothetical" for _, a in rows),
            )
        )
    return facts


def run_operators(
    *,
    bundle: OntologyBundle,
    atoms_path: str | Path,
    provenance_path: str | Path,
    derived_output_path: str | Path,
    derivations_output_path: str | Path,
    rules: ReasoningRules | None = None,
    enabled: Sequence[str] = tuple(OPERATORS),
    ops_budget: int = 10_000,
) -> ReasoningRun:
    """Run operators in order; ``ops_budget`` caps the cost of each one."""

    if ops_budget < 1:
        raise ValueError("ops_budget must be a positive integer")
    if unknown := set(enabled) - OPERATORS.keys():
        raise ValueError(f"unknown operators: {', '.join(sorted(unknown))}")
    outputs = (Path(derived_output_path), Path(derivations_output_path))
    if any(path.exists() for path in outputs):
        raise FileExistsError("dispatch output already exists")
    rules = rules or ReasoningRules()
    rules.check(bundle)
    atoms = set(Path(atoms_path).read_text(encoding="utf-8").splitlines())
    facts = load_facts(Path(provenance_path), atoms, bundle)

    records: dict[str, DerivationRecord] = {}
    exhausted = []
    for name in enabled:
        spent = 0
        for record in OPERATORS[name](facts, bundle, rules):
            spent += record.ops
            if spent > ops_budget:
                exhausted.append(name)
                break
            records[record.derivation_id] = record
    # A re-derived extraction keeps its trace but is not a new graph atom.
    derived = sorted({record.result_atom for record in records.values()} - atoms)
    contents = (derived, [record.to_canonical_json() for record in records.values()])
    for path, lines in zip(outputs, contents, strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.writelines(line + "\n" for line in lines)
    return ReasoningRun(len(derived), len(records), tuple(exhausted))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hybrid_miner.reasoning.dispatch")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--atoms", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--derived-output", type=Path, required=True)
    parser.add_argument("--derivations-output", type=Path, required=True)
    parser.add_argument("--rules", type=Path, help="ReasoningRules JSON")
    parser.add_argument("--ops-budget", type=int, default=10_000)
    parser.add_argument("--operators", nargs="+", default=list(OPERATORS))
    options = parser.parse_args(argv)
    try:
        run = run_operators(
            bundle=OntologyBundle.load_json(options.bundle),
            atoms_path=options.atoms,
            provenance_path=options.provenance,
            derived_output_path=options.derived_output,
            derivations_output_path=options.derivations_output,
            rules=ReasoningRules.load_json(options.rules) if options.rules else None,
            enabled=options.operators,
            ops_budget=options.ops_budget,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Derived atoms: {run.derived_atoms}")
    print(f"Derivation records: {run.derivations}")
    if run.exhausted:
        print(
            f"warning: --ops-budget truncated {', '.join(run.exhausted)}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
