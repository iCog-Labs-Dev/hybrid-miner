# Depth Expansion Foundation

This document defines controlled pattern expansion (`max_depth`) in Hybrid Miner's mining layer (`hybrid_miner.mining`).

## 1. What Depth Means

`max_depth` counts **expansion rounds beyond the upstream depth-zero baseline**, not total clause count:

1. **Starting patterns (seeds):** Frequent single-clause patterns mined by `hyperon-miner`'s `candidate-pattern-miner` (stored in `&cndpspace` as `CandidatePattern` entries with `support >= min_support`), e.g. `(Buyer $v0)`, `(Product $v0)`, `(Purchased $v0 $v1)`.
2. **Depth `0` (unchanged baseline):** Runs upstream `pattern-miner ... 0`, which executes one conjunction expansion (`do-conjunct ... Z`) over frequent starting patterns. For atomic seeds, this yields 2-clause conjunctions such as `(, (Buyer $v0) (Purchased $v0 $v1))`.
3. **Depth `d >= 1` (cumulative 1-clause expansion):** Runs depth `0` to obtain the initial frontier $F_0$ and frequent starting seeds $S$, then executes up to `max_depth` rounds. In round $k \in \{1, \dots, \text{max\_depth}\}$:
   - Each canonical pattern in frontier $F_{k-1}$ is expanded by linking one seed clause from $S$.
   - Candidates are validated, canonicalized, deduplicated against all previously seen patterns, and evaluated in PeTTa for `support >= min_support`.
   - Supported patterns become $F_k$ and are added cumulatively to the output.
   - Starting from 2-clause depth-0 patterns, depth `1`, `2`, and `3` produce 3-, 4-, and 5-clause patterns respectively (or fewer if a starting pattern had a different shape).

## 2. Variable Reuse, Introduction, and Constraints

When attaching a seed clause `s` with variables `seed_vars` to a frontier pattern `p` with variables `frontier_vars`:

- **Variable reuse:** Each variable in `seed_vars` may bind to any existing variable in `frontier_vars` (joining the new clause onto existing entities/events).
- **New variable introduction:** Each variable in `seed_vars` may alternatively bind to a fresh variable (`$__fresh_0`, `$__fresh_1`, ...), which `canonicalize_pattern` normalizes to `$v<n>`.
- **Connectedness:** By default (`allow_disconnected=False`), at least one variable in `seed_vars` must bind to a variable in `frontier_vars`, and all clauses in the resulting pattern must form one connected component (`_clauses_are_connected`).
- **Duplicate prevention:** Duplicate clauses within a pattern are rejected by default (`allow_duplicate_clauses=False`), and canonical duplicates across different expansion orders or earlier depths are skipped via `seen_patterns`.
- **Predicate and type constraints (`PredicateSpec`):** When `predicate_specs` are supplied (automatically compiled from `OntologyBundle` in `mine_admitted_support`), candidates are checked before PeTTa evaluation for arity, `allowed_predicates`, `unknown_predicate_policy`, and per-variable slot type intersection (`type_incompatible`).
- **Stopping conditions:** Expansion stops when `k == max_depth`, when `frontier` is empty, or when no new valid candidates are generated. The miner never expands beyond `max_depth`.

## 3. Configuration

Python API:
- `mine_support(..., max_depth=1, predicate_specs=..., allowed_predicates=..., unknown_predicate_policy="allow", allow_disconnected=False, allow_duplicate_clauses=False)`
- `mine_admitted_support(..., max_depth=1)` (automatically compiles `PredicateSpec`s from `bundle` when `max_depth > 0`)

CLI:
- `python -m hybrid_miner.mining --atoms facts.metta --petta-root ../PeTTa --miner-root ./hyperon-miner --output support.jsonl --min-support 2 --max-depth 2`
- `python -m hybrid_miner.mining.admitted_support ... --max-depth 2`

## 4. Examples by Depth

On a toy purchasing domain with `Buyer(Buyer)`, `Purchased(Buyer, Product)`, `Product(Product)`, `InStock(Product)`, `ShippedTo(Product, City)`:

- **Depth `0` (2 clauses):** `(, (Buyer $v0) (Purchased $v0 $v1))`, `(, (Product $v0) (Purchased $v1 $v0))`
- **Depth `1` (3 clauses):** `(, (Buyer $v0) (Product $v1) (Purchased $v0 $v1))` (joins `Product` on `$v1`; invalid `(VIP $v1)` is pruned by type mismatch)
- **Depth `2` (4 clauses):** `(, (Buyer $v0) (InStock $v1) (Product $v1) (Purchased $v0 $v1))` (reuses `$v1`)
- **Depth `3` (5 clauses):** `(, (Buyer $v0) (InStock $v1) (Product $v1) (Purchased $v0 $v1) (ShippedTo $v1 $v2))` (reuses `$v1`, introduces `$v2` for `City`)

## 5. Known Limitations

- `petta_runner` delegates conjunction-size enforcement directly to `canonicalize_pattern` without hardcoding a clause cap. On `main` (`_MAX_COMMUTATIVE_CLAUSES = 6`), depths `0..4` (2–6 clauses) are supported and 7+ clause conjunctions raise `ValueError`; once canonicalization optimization (PR #8) is merged into `main`, `>6`-clause expansion works automatically with no additional changes to this branch.
- `write_support_jsonl` keeps the existing 5-field `support.jsonl` contract (`graph_sha256`, `miner_revision`, `pattern`, `petta_revision`, `support`) so `exact_matches.py` and `build_pattern_records.py` remain compatible without schema changes.
- Only single-clause frontier expansion is implemented here; motif gluing, bundle expansion, direct proposals, rare exploration, and resource budgets are out of scope.

## 6. Running Tests

```sh
pytest tests/unit/test_petta_runner.py tests/unit/test_admitted_support.py -v
pytest tests/unit -q
ruff check src tests
mypy src/hybrid_miner
black --check src tests
```

With pinned PeTTa and Hyperon Miner checkouts:

```sh
PETTA_ROOT=../PeTTa MINER_ROOT=./hyperon-miner pytest tests/integration/test_raw_graph_mining.py -v
```
