"""Measure what the lw-reasoner added to an S1 run over the same documents."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.contracts.pattern_record import PatternRecord
from hybrid_miner.emission.symbols import atom_id


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def _supports(path: Path) -> dict[str, tuple[str, int]]:
    """Map each pattern ID to its readable term and qualifying support."""

    records = map(PatternRecord.from_canonical_json, _lines(path))
    return {
        record.id: (
            record.canonical_term,
            (record.expensive_endpoint or {}).get("observed_support", 0),
        )
        for record in records
    }


def compare_runs(
    *,
    s1_records: Path,
    lw_reasoner_records: Path,
    admitted_atoms: Path,
    derivations: Path,
) -> dict[str, object]:
    """Report templates, predicates and reasoning cost.

    ``admitted_atoms`` is the extraction-only graph. ``both`` counts atoms that
    were extracted and independently derived.
    """

    before, after = _supports(s1_records), _supports(lw_reasoner_records)
    extracted = set(_lines(admitted_atoms))
    admitted_ids = {atom_id(atom) for atom in extracted}
    traces = [
        record
        for record in map(DerivationRecord.from_canonical_json, _lines(derivations))
        if admitted_ids.issuperset(record.premises)
    ]
    derived = {record.result_atom for record in traces}

    def by_predicate(atoms: set[str]) -> Counter[str]:
        return Counter(atom[1:].split(maxsplit=1)[0] for atom in atoms)

    extracted_only = by_predicate(extracted - derived)
    derived_only = by_predicate(derived - extracted)
    both = by_predicate(derived & extracted)
    cost: Counter[str] = Counter()
    for record in traces:
        cost[record.rule] += record.ops
    return {
        "templates": {
            "s1": len(before),
            "lw_reasoner": len(after),
            "only_s1": sorted(before[key][0] for key in before.keys() - after.keys()),
            "only_lw_reasoner": sorted(
                after[key][0] for key in after.keys() - before.keys()
            ),
            "support_changed": [
                {
                    "term": before[key][0],
                    "s1": before[key][1],
                    "lw_reasoner": after[key][1],
                }
                for key in sorted(before.keys() & after.keys())
                if before[key][1] != after[key][1]
            ],
        },
        "predicates": {
            head: {
                "extracted_only": extracted_only[head],
                "derived_only": derived_only[head],
                "both": both[head],
            }
            for head in sorted(derived_only.keys() | both.keys())
        },
        "reasoning_ops": dict(sorted(cost.items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hybrid_miner.compare")
    for name in ("s1-records", "lw-reasoner-records", "admitted-atoms", "derivations"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    options = parser.parse_args(argv)
    try:
        report = compare_runs(**vars(options))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0
