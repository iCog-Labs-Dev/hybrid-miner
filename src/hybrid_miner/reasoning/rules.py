"""Caller-supplied rule vocabulary for the lightweight-reasoner operators.

The ontology bundle belongs to the caller, so operators take predicate names
from here instead of assuming a catalog.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from hybrid_miner.ontology import OntologyBundle

Position = Annotated[int, Field(ge=0)]


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Transition(_Rule):
    """``state(r)`` and an ``event`` mentioning ``r`` give ``next_state(r)``."""

    state: str
    event: str
    next_state: str


class Measure(_Rule):
    """``step(x, y)`` that lowers ``measure(count, _)`` gives ``result(x, y)``."""

    measure: str
    step: str
    result: str


class Rewrite(_Rule):
    """Lower ``source`` to ``target`` over the selected argument positions.

    Every position in ``pure_arguments`` needs an explicit purity fact.
    """

    source: str
    target: str
    arguments: tuple[Position, ...] = Field(min_length=1)
    pure_arguments: tuple[Position, ...] = ()


class ReasoningRules(_Rule):
    before: str = "Before"
    during: str = "During"
    pure: str = "Pure"
    transitions: tuple[Transition, ...] = ()
    measures: tuple[Measure, ...] = ()
    rewrites: tuple[Rewrite, ...] = ()

    @classmethod
    def load_json(cls, path: str | Path) -> ReasoningRules:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def check(self, bundle: OntologyBundle) -> None:
        """Fail on a misspelled predicate or position instead of never firing."""

        arity = {item.name: len(item.argument_types) for item in bundle.predicates}
        names = {
            name
            for rule in (*self.transitions, *self.measures)
            for name in rule.model_dump().values()
        }
        names.update(n for rule in self.rewrites for n in (rule.source, rule.target))
        if any(rule.pure_arguments for rule in self.rewrites):
            names.add(self.pure)
        if unknown := names - arity.keys():
            raise ValueError(f"rules name unknown predicates: {sorted(unknown)}")
        for rule in self.rewrites:
            if max(*rule.arguments, *rule.pure_arguments, 0) >= arity[rule.source]:
                raise ValueError(f"rewrite of {rule.source!r} exceeds its arity")
