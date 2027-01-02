"""The raw graph interface and depth-expansion foundation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hybrid_miner.mining import petta_runner
from hybrid_miner.mining.canonicalize_patterns import parse_expression
from hybrid_miner.mining.petta_runner import (
    MiningRun,
    PredicateSpec,
    SupportCount,
    _expand_frontier,
    _runner_source,
    mine_support,
    write_support_jsonl,
)


def _setup_stub_roots(tmp_path: Path, facts_text: str) -> tuple[Path, Path, Path]:
    atoms = tmp_path / "atoms.metta"
    atoms.write_text(facts_text, encoding="utf-8")
    petta = tmp_path / "petta"
    (petta / "src").mkdir(parents=True)
    (petta / "src" / "main.pl").write_text("% stub\n", encoding="utf-8")
    miner = tmp_path / "miner"
    (miner / "experiments" / "pattern-miner").mkdir(parents=True)
    (miner / "experiments" / "pattern-miner" / "pattern-miner.metta").write_text(
        "; stub\n", encoding="utf-8"
    )
    return atoms, petta, miner


def _count_pattern_bindings(pattern: str, facts: list[tuple[str, ...]]) -> int:
    """Exact toy PeTTa conjunction matcher counting variable-assignment tuples."""

    expr = parse_expression(pattern)
    assert isinstance(expr, tuple)
    clauses = expr[1:] if expr[0] == "," else (expr,)

    def solve(index: int, env: dict[str, str]) -> int:
        if index == len(clauses):
            return 1
        clause = clauses[index]
        assert isinstance(clause, tuple)
        total = 0
        for fact in facts:
            if len(fact) != len(clause) or fact[0] != clause[0]:
                continue
            next_env = dict(env)
            matched = True
            for term, val in zip(clause[1:], fact[1:], strict=True):
                assert isinstance(term, str)
                if term.startswith("$"):
                    bound = next_env.get(term)
                    if bound is None:
                        next_env[term] = val
                    elif bound != val:
                        matched = False
                        break
                elif term != val:
                    matched = False
                    break
            if matched:
                total += solve(index + 1, next_env)
        return total

    return solve(0, {})


def _install_toy_petta(
    monkeypatch: pytest.MonkeyPatch,
    *,
    facts: list[tuple[str, ...]],
    seed_lines: list[str],
    depth0_lines: list[str],
    observed_scripts: list[str] | None = None,
) -> None:
    monkeypatch.setattr(petta_runner, "_revision", lambda _root: "rev-test")

    def fake_run(cmd, **_kwargs):
        script = Path(cmd[-2]).read_text(encoding="utf-8")
        if observed_scripts is not None:
            observed_scripts.append(script)
        if "pattern-miner &res" in script:
            lines = [*depth0_lines]
            if "SeedPattern" in script:
                lines.extend(seed_lines)
            return SimpleNamespace(returncode=0, stdout="\n".join(lines), stderr="")
        out: list[str] = []
        for line in script.splitlines():
            if "(CandidateSupport " not in line:
                continue
            _, rest = line.split("(match &db ", 1)
            pattern, suffix = rest.split(" 1))) (CandidateSupport ", 1)
            index = suffix.split(" ", 1)[0]
            out.append(
                f"(CandidateSupport {index} {_count_pattern_bindings(pattern, facts)})"
            )
        return SimpleNamespace(returncode=0, stdout="\n".join(out), stderr="")

    monkeypatch.setattr(petta_runner.subprocess, "run", fake_run)


def test_raw_graph_import_does_not_require_semantic_ingestion() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.modules['hybrid_miner.contracts'] = None; "
            "sys.modules['hybrid_miner.ontology'] = None; "
            "sys.modules['hybrid_miner.ingestion'] = None; "
            "from hybrid_miner.mining.__main__ import main; "
            "main(['--help'])",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "No ontology bundle" in result.stdout
    assert "--bundle" not in result.stdout
    assert "--max-depth" in result.stdout


def test_raw_runner_preserves_pinned_expansion_baseline() -> None:
    source = _runner_source(Path("miner"), Path("graph.metta"), 2)
    assert "!(import! &db graph.metta)" in source
    assert "!(pattern-miner &res &db $x 2 0 none none none True)" in source
    assert "SeedPattern" not in source
    assert "!(get-atoms &res)" in source


def test_depth_zero_regression_preserves_baseline_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms, petta, miner = _setup_stub_roots(
        tmp_path,
        "(Purchased buyer1 item1)\n(Product item1)\n"
        "(Purchased buyer2 item2)\n(Product item2)\n",
    )
    scripts: list[str] = []
    _install_toy_petta(
        monkeypatch,
        facts=[],
        seed_lines=["(SeedPattern (Product $_1) 2)"],
        depth0_lines=["(supportOf (, (Product $_2) (Purchased $_3 $_2)) 2)"],
        observed_scripts=scripts,
    )

    run_default = mine_support(atoms_path=atoms, petta_root=petta, miner_root=miner)
    run_zero = mine_support(
        atoms_path=atoms, petta_root=petta, miner_root=miner, max_depth=0
    )

    assert len(scripts) == 2
    assert all("SeedPattern" not in s for s in scripts)
    assert run_default == run_zero
    assert run_zero.max_depth == 0
    assert run_zero.records == (
        SupportCount("(, (Product $v0) (Purchased $v1 $v0))", 2),
    )

    out_path = write_support_jsonl(run_zero, tmp_path / "support.jsonl")
    row = json.loads(out_path.read_text(encoding="utf-8").strip())
    assert set(row) == {
        "graph_sha256",
        "miner_revision",
        "pattern",
        "petta_revision",
        "support",
    }
    assert row["pattern"] == "(, (Product $v0) (Purchased $v1 $v0))"
    assert row["support"] == 2


def test_depth_one_toy_dataset_with_shared_new_and_invalid_types() -> None:
    frontier = ("(, (Buyer $v0) (Purchased $v0 $v1))",)
    seeds = (
        "(Product $x)",
        "(PaidWith $x $y)",
        "(VIP $x)",
        "(BadArity $x $y $z)",
    )
    specs = (
        PredicateSpec("Buyer", (("Buyer",),)),
        PredicateSpec("Product", (("Product",),)),
        PredicateSpec("Purchased", (("Buyer",), ("Product",))),
        PredicateSpec("PaidWith", (("Buyer",), ("Card",))),
        PredicateSpec("VIP", (("Buyer",),)),
        PredicateSpec("BadArity", (("Buyer",), ("Product",))),
    )
    rejections: dict[str, int] = {}

    expanded = _expand_frontier(
        frontier,
        seeds,
        predicate_specs=specs,
        rejections=rejections,
    )

    # Shared variable $v0 with (VIP $v0): Buyer & Buyer -> valid
    assert "(, (Buyer $v0) (Purchased $v0 $v1) (VIP $v0))" in expanded
    # Shared variable $v1 with (Product $v1): Product & Product -> valid
    assert "(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))" in expanded
    # Shared $v0 + new variable via PaidWith (PaidWith sorts before Purchased)
    assert "(, (Buyer $v0) (PaidWith $v0 $v1) (Purchased $v0 $v2))" in expanded

    # Invalid predicate/type combinations rejected before evaluation:
    # (VIP $v1) fails because $v1 has type Product, VIP expects Buyer.
    assert "(, (Buyer $v0) (Purchased $v0 $v1) (VIP $v1))" not in expanded
    # (Product $v0) fails because $v0 has type Buyer, Product expects Product.
    assert "(, (Buyer $v0) (Product $v0) (Purchased $v0 $v1))" not in expanded
    # (PaidWith $v1 $v0) fails both Product/Buyer and Buyer/Card mismatches.
    assert rejections.get("type_incompatible:$v0", 0) > 0
    assert rejections.get("type_incompatible:$v1", 0) > 0
    assert rejections.get("invalid_arity:BadArity", 0) > 0


def test_depth_two_variable_reuse_new_vars_connectivity_and_duplicates() -> None:
    depth1_frontier = ("(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))",)
    seeds = (
        "(InStock $x)",
        "(ShippedTo $x $y)",
        "(Product $x)",
        "(ConstantTag vip)",
    )
    specs = (
        PredicateSpec("Buyer", (("Buyer",),)),
        PredicateSpec("Product", (("Product",),)),
        PredicateSpec("Purchased", (("Buyer",), ("Product",))),
        PredicateSpec("InStock", (("Product",),)),
        PredicateSpec("ShippedTo", (("Product",), ("City",))),
        PredicateSpec("ConstantTag", (("Tag",),)),
    )

    rejections: dict[str, int] = {}
    connected_only = _expand_frontier(
        depth1_frontier,
        seeds,
        predicate_specs=specs,
        rejections=rejections,
    )

    # Variable reuse ($v1 reused for InStock) + new variable ($v2 for ShippedTo city)
    assert connected_only == (
        "(, (Buyer $v0) (InStock $v1) (Product $v1) (Purchased $v0 $v1))",
        "(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1) (ShippedTo $v1 $v2))",
    )
    assert rejections.get("disconnected_pattern", 0) > 0
    assert rejections.get("duplicate_clause", 0) > 0

    # When allow_disconnected=True, disconnected candidates are emitted
    with_disconnected = _expand_frontier(
        depth1_frontier,
        ("(InStock $x)", "(ConstantTag vip)"),
        predicate_specs=specs,
        allow_disconnected=True,
    )
    assert (
        "(, (Buyer $v0) (InStock $v1) (Product $v2) (Purchased $v0 $v2))"
        in with_disconnected
    )
    assert (
        "(, (Buyer $v0) (ConstantTag vip) (Product $v1) (Purchased $v0 $v1))"
        in with_disconnected
    )

    # Canonical duplicate prevention across distinct frontiers / seen_patterns
    seen = set(connected_only)
    dedup_rejections: dict[str, int] = {}
    repeated = _expand_frontier(
        depth1_frontier,
        ("(InStock $x)",),
        predicate_specs=specs,
        seen_patterns=seen,
        rejections=dedup_rejections,
    )
    assert repeated == ()
    assert dedup_rejections.get("duplicate_canonical", 0) == 1

    # Duplicate clauses can be opted in only explicitly
    dup_clause_allowed = _expand_frontier(
        depth1_frontier,
        ("(Product $x)",),
        predicate_specs=specs,
        allow_duplicate_clauses=True,
    )
    assert (
        "(, (Buyer $v0) (Product $v1) (Product $v1) (Purchased $v0 $v1))"
        in dup_clause_allowed
    )


def test_invalid_expansions_enforce_unknown_and_allowed_predicates() -> None:
    frontier = ("(, (Buyer $v0) (Purchased $v0 $v1))",)
    specs = (
        PredicateSpec("Buyer", (("Buyer",),)),
        PredicateSpec("Purchased", (("Buyer",), ("Product",))),
        PredicateSpec("Product", (("Product",),)),
    )

    rejections: dict[str, int] = {}
    filtered = _expand_frontier(
        frontier,
        ("(Product $x)", "(Unlisted $x)"),
        predicate_specs=specs,
        allowed_predicates=("Buyer", "Purchased", "Product"),
        unknown_predicate_policy="reject",
        rejections=rejections,
    )
    assert filtered == ("(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))",)
    assert rejections.get("predicate_not_allowed:Unlisted", 0) > 0

    unknown_rejections: dict[str, int] = {}
    _expand_frontier(
        frontier,
        ("(Unlisted $x)",),
        predicate_specs=specs,
        unknown_predicate_policy="reject",
        rejections=unknown_rejections,
    )
    assert unknown_rejections.get("unknown_predicate:Unlisted", 0) > 0


def test_mine_support_depths_zero_to_three_on_toy_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Toy dataset with 2 coherent 5-clause entities (depths 0..3 -> 2..5 clauses)
    facts: list[tuple[str, ...]] = [
        ("Buyer", "b1"),
        ("Purchased", "b1", "i1"),
        ("Product", "i1"),
        ("InStock", "i1"),
        ("ShippedTo", "i1", "nyc"),
        ("Buyer", "b2"),
        ("Purchased", "b2", "i2"),
        ("Product", "i2"),
        ("InStock", "i2"),
        ("ShippedTo", "i2", "sfo"),
    ]
    atoms, petta, miner = _setup_stub_roots(tmp_path, "; toy facts\n")
    _install_toy_petta(
        monkeypatch,
        facts=facts,
        seed_lines=[
            "(SeedPattern (Buyer $_1) 2)",
            "(SeedPattern (Purchased $_2 $_3) 2)",
            "(SeedPattern (Product $_4) 2)",
            "(SeedPattern (InStock $_5) 2)",
            "(SeedPattern (ShippedTo $_6 $_7) 2)",
        ],
        depth0_lines=[
            "(supportOf (, (Buyer $_10) (Purchased $_10 $_11)) 2)",
            "(supportOf (, (Product $_12) (Purchased $_13 $_12)) 2)",
        ],
    )
    specs = (
        PredicateSpec("Buyer", (("Buyer",),)),
        PredicateSpec("Purchased", (("Buyer",), ("Product",))),
        PredicateSpec("Product", (("Product",),)),
        PredicateSpec("InStock", (("Product",),)),
        PredicateSpec("ShippedTo", (("Product",), ("City",))),
    )

    run0 = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=0,
        predicate_specs=specs,
    )
    run1 = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=1,
        predicate_specs=specs,
    )
    run2 = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=2,
        predicate_specs=specs,
    )
    run3 = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=3,
        predicate_specs=specs,
    )
    run3_repeat = mine_support(
        atoms_path=atoms,
        petta_root=petta,
        miner_root=miner,
        max_depth=3,
        predicate_specs=specs,
    )

    p0 = {r.pattern for r in run0.records}
    p1 = {r.pattern for r in run1.records}
    p2 = {r.pattern for r in run2.records}
    p3 = {r.pattern for r in run3.records}

    # Exact depth-0 baseline (2 clauses)
    assert p0 == {
        "(, (Buyer $v0) (Purchased $v0 $v1))",
        "(, (Product $v0) (Purchased $v1 $v0))",
    }

    # Depth 1 adds 3-clause patterns; depth 2 patterns must NOT appear yet
    assert "(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))" in p1
    assert "(, (Buyer $v0) (InStock $v1) (Purchased $v0 $v1))" in p1
    assert all(len(parse_expression(p)) - 1 <= 3 for p in p1)

    # Depth 2 adds 4-clause patterns; depth 3 (5-clause) must NOT appear yet
    assert "(, (Buyer $v0) (InStock $v1) (Product $v1) (Purchased $v0 $v1))" in p2
    assert all(len(parse_expression(p)) - 1 <= 4 for p in p2)

    # Depth 3 adds the 5-clause pattern introducing $v2 for City
    expected_d3 = (
        "(, (Buyer $v0) (InStock $v1) (Product $v1) "
        "(Purchased $v0 $v1) (ShippedTo $v1 $v2))"
    )
    assert expected_d3 in p3
    assert p0 < p1 < p2 < p3
    assert run3 == run3_repeat
    assert run3.max_depth == 3


def test_canonicalizer_conjunction_size_error_is_contextualized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frontier = ("(, (A $v0) (B $v0) (C $v0) (D $v0) (E $v0) (F $v0))",)

    def raise_size_error(_pattern: str) -> str:
        raise ValueError("unsupported conjunction size")

    monkeypatch.setattr(petta_runner, "canonicalize_pattern", raise_size_error)
    with pytest.raises(ValueError, match="cannot canonicalize 7-clause conjunction"):
        _expand_frontier(frontier, ("(G $x)",))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"max_depth": -1}, "non-negative integer"),
        ({"max_depth": True}, "non-negative integer"),
        ({"max_depth": "1"}, "non-negative integer"),
        ({"min_support": 0}, "positive integer"),
        ({"min_support": True}, "positive integer"),
        ({"timeout_seconds": 0}, "positive"),
        ({"unknown_predicate_policy": "invalid"}, "unknown_predicate_policy"),
        ({"allowed_predicates": ()}, "allowed_predicates"),
        ({"allowed_predicates": ("  ",)}, "allowed_predicates"),
        (
            {
                "predicate_specs": (
                    PredicateSpec("A", (("T",),)),
                    PredicateSpec("A", (("T",),)),
                )
            },
            "duplicate PredicateSpec",
        ),
    ],
)
def test_unsupported_configurations_produce_clear_errors(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    atoms = tmp_path / "atoms.metta"
    atoms.write_text("(A x)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        mine_support(
            atoms_path=atoms,
            petta_root=tmp_path,
            miner_root=tmp_path,
            **kwargs,  # type: ignore[arg-type]
        )


def test_legacy_mining_run_positional_constructor_compatibility() -> None:
    run = MiningRun((), "sha", "petta", "miner")
    assert run.max_depth == 0


def test_raw_cli_forwards_max_depth_and_writes_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hybrid_miner.mining import __main__ as mining_cli

    atoms, petta, miner = _setup_stub_roots(tmp_path, "(A x1)\n(A x2)\n")
    _install_toy_petta(
        monkeypatch,
        facts=[
            ("A", "x1"),
            ("B", "x1"),
            ("C", "x1"),
            ("A", "x2"),
            ("B", "x2"),
            ("C", "x2"),
        ],
        seed_lines=["(SeedPattern (C $_1) 2)"],
        depth0_lines=["(supportOf (, (A $_2) (B $_2)) 2)"],
    )
    out = tmp_path / "out.jsonl"
    code = mining_cli.main(
        [
            "--atoms",
            str(atoms),
            "--petta-root",
            str(petta),
            "--miner-root",
            str(miner),
            "--output",
            str(out),
            "--min-support",
            "2",
            "--max-depth",
            "1",
        ]
    )
    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    patterns = {row["pattern"] for row in rows}
    assert patterns == {
        "(, (A $v0) (B $v0))",
        "(, (A $v0) (B $v0) (C $v0))",
    }
