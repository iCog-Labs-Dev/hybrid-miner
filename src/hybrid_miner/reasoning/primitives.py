"""Independent, deterministic lw-reasoner operators.

Each operator reads admitted extraction facts and yields derivation records.
Premises are always extracted atoms, never other derivations, so one pass is
bounded and every derived assertion links straight back to source evidence.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

from hybrid_miner.contracts.derivation_record import DerivationRecord, OperatorName
from hybrid_miner.emission.symbols import (
    CONTRADICTED_PREFIX,
    atom_id,
    fact_head,
    predicate_symbol,
)
from hybrid_miner.ontology import OntologyBundle
from hybrid_miner.reasoning.rules import ReasoningRules

OPERATOR_VERSION = "v4"
_TRAILING_COUNT = re.compile(r"(?:^|[-_:])(\d+)$")


@dataclass(frozen=True, slots=True)
class Fact:
    """One extracted graph atom; ``predicate`` is canonical, ``source`` is as read."""

    atom: str
    source: str
    predicate: str
    arguments: tuple[str, ...]
    argument_types: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    polarity: str = "positive"
    modality: str = "none"
    hypothetical: bool = False


Operator = Callable[
    [Sequence[Fact], OntologyBundle, ReasoningRules], Iterator[DerivationRecord]
]


def _claims(facts: Iterable[Fact], polarity: str = "positive") -> Iterator[Fact]:
    """Facts the source states outright: no modality and not only hypothetical."""

    for fact in facts:
        if (
            fact.polarity == polarity
            and fact.modality == "none"
            and not fact.hypothetical
        ):
            yield fact


def _derive(
    rule: OperatorName,
    premises: Iterable[Fact],
    head: str,
    arguments: tuple[str, ...],
) -> DerivationRecord:
    """Record one result; its cost is the premises read plus the result written."""

    used = tuple(dict.fromkeys(premises))
    return DerivationRecord.create(
        premises=tuple(atom_id(fact.atom) for fact in used),
        rule=rule,
        operator_version=OPERATOR_VERSION,
        result_atom=f"({head} {' '.join(arguments)})",
        source_evidence_ids=tuple(e for fact in used for e in fact.evidence_ids),
        ops=len(used) + 1,
    )


def _typed_head(
    predicate: str, types: tuple[str, ...], bundle: OntologyBundle
) -> str | None:
    """Head of a well-typed result, or None when the signature rejects it."""

    for item in bundle.predicates:
        if item.name == predicate:
            if len(types) == len(item.argument_types) and all(
                kind in allowed
                for kind, allowed in zip(types, item.argument_types, strict=True)
            ):
                return predicate_symbol(predicate, item.ontology_version)
            return None
    return None


def alias_normalize(
    facts: Sequence[Fact], bundle: OntologyBundle, rules: ReasoningRules
) -> Iterator[DerivationRecord]:
    """Restate an alias with its canonical predicate, keeping sign and modality."""

    for fact in facts:
        if fact.source != fact.predicate:
            version = bundle.predicate_version(fact.predicate)
            head = fact_head(fact.predicate, version, fact.polarity, fact.modality)
            yield _derive("AliasNormalize", (fact,), head, fact.arguments)


def contradiction_check(
    facts: Sequence[Fact], bundle: OntologyBundle, rules: ReasoningRules
) -> Iterator[DerivationRecord]:
    """Mark a proposition that is both asserted and negated after normalization."""

    negatives = defaultdict(list)
    for fact in _claims(facts, "negative"):
        negatives[fact.predicate, fact.arguments].append(fact)
    positives = defaultdict(list)
    for fact in _claims(facts):
        positives[fact.predicate, fact.arguments].append(fact)
    for (predicate, arguments), asserted in positives.items():
        if denied := negatives.get((predicate, arguments)):
            version = bundle.predicate_version(predicate)
            head = predicate_symbol(CONTRADICTED_PREFIX + predicate, version)
            yield _derive("ContradictionCheck", (*asserted, *denied), head, arguments)


_Typed = tuple[str, str]  # argument symbol and its entity type

# first relation (x, y) joined with second (y, z) gives a relation over (x, z).
_COMPOSE = {
    ("before", "before"): "before",
    ("before", "contains"): "before",
    ("during", "before"): "before",
    ("during", "during"): "during",
}


def temporal_order(
    facts: Sequence[Fact], bundle: OntologyBundle, rules: ReasoningRules
) -> Iterator[DerivationRecord]:
    """Compose explicit order and containment; text order is not evidence of time."""

    names = {rules.before: "before", rules.during: "during"}
    edges: list[tuple[str, _Typed, _Typed, Fact]] = []
    for fact in _claims(facts):
        if fact.predicate in names and len(fact.arguments) == 2:
            start, end = zip(fact.arguments, fact.argument_types, strict=True)
            edges.append((names[fact.predicate], start, end, fact))
            if fact.predicate == rules.during:
                edges.append(("contains", end, start, fact))
    starting_at = defaultdict(list)
    for edge in edges:
        starting_at[edge[1]].append(edge)
    for first, left, middle, fact in edges:
        for second, _, right, other in starting_at[middle]:
            relation = _COMPOSE.get((first, second))
            if relation is None or left == right:
                continue
            predicate = rules.before if relation == "before" else rules.during
            if head := _typed_head(predicate, (left[1], right[1]), bundle):
                yield _derive("TemporalOrder", (fact, other), head, (left[0], right[0]))


def fsm_transition(
    facts: Sequence[Fact], bundle: OntologyBundle, rules: ReasoningRules
) -> Iterator[DerivationRecord]:
    """Advance a record's state only when a declared event mentions the record."""

    states = {}
    events = defaultdict(list)
    for fact in _claims(facts):
        events[fact.predicate].append(fact)
        if len(fact.arguments) == 1:
            states[fact.predicate, fact.arguments[0]] = fact
    for rule in rules.transitions:
        for event in events[rule.event]:
            for record in dict.fromkeys(event.arguments):
                state = states.get((rule.state, record))
                if state is None:
                    continue
                if head := _typed_head(rule.next_state, state.argument_types, bundle):
                    yield _derive("FSMTransition", (state, event), head, (record,))


def cardinality_decrease(
    facts: Sequence[Fact], bundle: OntologyBundle, rules: ReasoningRules
) -> Iterator[DerivationRecord]:
    """Compare the counts on both sides of an explicit step, such as edge counts."""

    counts: dict[tuple[str, str], dict[int, Fact]] = defaultdict(dict)
    steps = defaultdict(list)
    for fact in _claims(facts):
        if len(fact.arguments) == 2:
            steps[fact.predicate].append(fact)
            count = _TRAILING_COUNT.search(fact.arguments[0])
            if count:
                counts[fact.predicate, fact.arguments[1]][int(count[1])] = fact
    for rule in rules.measures:
        for step in steps[rule.step]:
            old, new = (counts.get((rule.measure, x), {}) for x in step.arguments)
            # Conflicting counts for one subject prove nothing.
            if len(old) != 1 or len(new) != 1 or min(new) >= min(old):
                continue
            if head := _typed_head(rule.result, step.argument_types, bundle):
                premises = (step, *old.values(), *new.values())
                yield _derive("CardinalityDecrease", premises, head, step.arguments)


def program_desugar(
    facts: Sequence[Fact], bundle: OntologyBundle, rules: ReasoningRules
) -> Iterator[DerivationRecord]:
    """Apply each declared rewrite once if its result is well typed and pure."""

    nodes = defaultdict(list)
    pure = {}
    for fact in _claims(facts):
        nodes[fact.predicate].append(fact)
        if fact.predicate == rules.pure:
            pure[fact.arguments] = fact
    for rule in rules.rewrites:
        for node in nodes[rule.source]:
            effects = [pure.get((node.arguments[i],)) for i in rule.pure_arguments]
            proofs = [fact for fact in effects if fact is not None]
            types = tuple(node.argument_types[i] for i in rule.arguments)
            head = _typed_head(rule.target, types, bundle)
            if head and len(proofs) == len(effects):
                arguments = tuple(node.arguments[i] for i in rule.arguments)
                yield _derive("ProgramDesugar", (node, *proofs), head, arguments)
