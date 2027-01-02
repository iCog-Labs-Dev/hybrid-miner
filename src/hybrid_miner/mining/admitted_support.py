"""Mine support from facts admitted by the PeTTa ingress gate."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hybrid_miner.contracts.derivation_record import DerivationRecord
from hybrid_miner.emission.symbols import atom_id
from hybrid_miner.ingestion.admission import AdmissionManifest, file_digest
from hybrid_miner.ingestion.petta_gate import GateResult, gate_emitted_facts
from hybrid_miner.mining.petta_runner import (
    MiningRun,
    mine_support,
    write_support_jsonl,
)
from hybrid_miner.ontology import OntologyBundle


class AdmissionRejected(ValueError):
    """No graph survived admission; no mining run was started."""


@dataclass(frozen=True, slots=True)
class AdmittedSupportRun:
    admission: GateResult
    mining: MiningRun
    support_path: Path
    combined_atoms_path: Path | None = None
    combined_admission_path: Path | None = None
    derived_atom_count: int = 0
    derivation_count: int = 0


def mine_admitted_support(
    *,
    bundle: OntologyBundle,
    documents_path: str | Path,
    emitted_atoms_path: str | Path,
    metadata_path: str | Path,
    provenance_path: str | Path,
    petta_root: str | Path,
    miner_root: str | Path,
    admitted_atoms_path: str | Path,
    quarantine_path: str | Path,
    support_path: str | Path,
    admission_path: str | Path | None = None,
    min_support: int = 2,
    swipl: str = "swipl",
    timeout_seconds: int = 120,
    semantic_mode: Literal["S1", "lw-reasoner"] = "S1",
    derived_atoms_path: str | Path | None = None,
    derivations_path: str | Path | None = None,
    combined_output_path: str | Path | None = None,
    combined_admission_path: str | Path | None = None,
) -> AdmittedSupportRun:
    """Admit base facts, then mine them with lw-reasoner derivations if requested."""

    manifest = (
        Path(admission_path)
        if admission_path is not None
        else Path(admitted_atoms_path).with_suffix(".admission.json")
    )
    paths = (
        documents_path,
        emitted_atoms_path,
        metadata_path,
        provenance_path,
        admitted_atoms_path,
        quarantine_path,
        support_path,
        manifest,
    )
    if len({Path(path).resolve() for path in paths}) != len(paths):
        raise ValueError("integrated mining input and output paths must differ")
    output = Path(support_path)
    if output.exists():
        raise FileExistsError(f"support output already exists: {output}")
    if (
        isinstance(min_support, bool)
        or not isinstance(min_support, int)
        or min_support < 1
    ):
        raise ValueError("min_support must be a positive integer")

    derived_file = derivations_file = combined_path = combined_admission = None
    if semantic_mode == "lw-reasoner":
        if derived_atoms_path is None or derivations_path is None:
            raise ValueError(
                "lw-reasoner mining requires --derived-atoms and --derivations"
            )
        admitted = Path(admitted_atoms_path)
        derived_file = Path(derived_atoms_path)
        derivations_file = Path(derivations_path)
        combined_path = Path(
            combined_output_path
            or admitted.with_name(admitted.stem + ".combined.metta")
        )
        combined_admission = Path(
            combined_admission_path
            or admitted.with_name(admitted.stem + ".combined-admission.json")
        )
        if not (derived_file.is_file() and derivations_file.is_file()):
            raise FileNotFoundError(
                "lw-reasoner derived atoms and derivations must both exist"
            )
        for created in (combined_path, combined_admission):
            if created.exists():
                raise FileExistsError(f"combined output already exists: {created}")
        lw_reasoner_paths = (
            *map(Path, paths),
            derived_file,
            derivations_file,
            combined_path,
            combined_admission,
        )
        if len({path.resolve() for path in lw_reasoner_paths}) != len(
            lw_reasoner_paths
        ):
            raise ValueError("lw-reasoner inputs and outputs must all differ")

    admission = gate_emitted_facts(
        bundle=bundle,
        documents_path=documents_path,
        admission_path=manifest,
        atoms_path=emitted_atoms_path,
        metadata_path=metadata_path,
        provenance_path=provenance_path,
        petta_root=petta_root,
        accepted_path=admitted_atoms_path,
        rejected_path=quarantine_path,
        swipl=swipl,
        timeout_seconds=timeout_seconds,
    )
    if not admission.facts:
        raise AdmissionRejected(
            f"PeTTa admitted no facts; mining did not start. "
            f"Inspect {admission.rejected_path}"
        )

    derived_count = 0
    derivation_count = 0
    mining_atoms_path = admission.atoms_path

    if derived_file and derivations_file and combined_path and combined_admission:
        supplied = set(derived_file.read_text(encoding="utf-8").splitlines())
        derivations = [
            DerivationRecord.from_canonical_json(line)
            for line in derivations_file.read_text(encoding="utf-8").splitlines()
        ]
        if supplied - {record.result_atom for record in derivations}:
            raise ValueError("derived atoms must each have a derivation record")
        admitted_atoms = set(
            admission.atoms_path.read_text(encoding="utf-8").splitlines()
        )
        admitted_ids = {atom_id(atom) for atom in admitted_atoms}
        eligible = [
            record
            for record in derivations
            if record.result_atom in supplied
            and admitted_ids.issuperset(record.premises)
        ]
        derived_atoms = {record.result_atom for record in eligible} - admitted_atoms
        derived_count, derivation_count = len(derived_atoms), len(eligible)
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        combined_path.write_text(
            "\n".join(sorted(admitted_atoms | derived_atoms)) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        AdmissionManifest.model_validate_json(
            (admission.admission_path or manifest).read_text(encoding="utf-8")
        ).model_copy(update={"graph_sha256": file_digest(combined_path)}).write(
            combined_admission
        )
        mining_atoms_path = combined_path

    mining = mine_support(
        atoms_path=mining_atoms_path,
        petta_root=petta_root,
        miner_root=miner_root,
        min_support=min_support,
        swipl=swipl,
        timeout_seconds=timeout_seconds,
    )
    return AdmittedSupportRun(
        admission,
        mining,
        write_support_jsonl(mining, output),
        combined_atoms_path=combined_path,
        combined_admission_path=combined_admission,
        derived_atom_count=derived_count,
        derivation_count=derivation_count,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_miner.mining.admitted_support"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--admission-output", type=Path)
    parser.add_argument("--emitted-atoms", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--petta-root", type=Path, required=True)
    parser.add_argument("--miner-root", type=Path, required=True)
    parser.add_argument("--admitted-output", type=Path, required=True)
    parser.add_argument("--quarantine-output", type=Path, required=True)
    parser.add_argument("--support-output", type=Path, required=True)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--swipl", default="swipl")
    parser.add_argument(
        "--semantic-mode",
        choices=["S1", "lw-reasoner"],
        default="S1",
        help="S1=extraction-only (default), lw-reasoner=merge admitted derivations",
    )
    parser.add_argument("--derived-atoms", type=Path)
    parser.add_argument("--derivations", type=Path)
    parser.add_argument("--combined-output", type=Path)
    parser.add_argument("--combined-admission", type=Path)
    options = parser.parse_args(argv)
    try:
        result = mine_admitted_support(
            bundle=OntologyBundle.load_json(options.bundle),
            documents_path=options.documents,
            admission_path=options.admission_output,
            emitted_atoms_path=options.emitted_atoms,
            metadata_path=options.metadata,
            provenance_path=options.provenance,
            petta_root=options.petta_root,
            miner_root=options.miner_root,
            admitted_atoms_path=options.admitted_output,
            quarantine_path=options.quarantine_output,
            support_path=options.support_output,
            min_support=options.min_support,
            swipl=options.swipl,
            semantic_mode=options.semantic_mode,
            derived_atoms_path=options.derived_atoms,
            derivations_path=options.derivations,
            combined_output_path=options.combined_output,
            combined_admission_path=options.combined_admission,
        )
    except AdmissionRejected as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(
        f"PeTTa admitted: {result.admission.accepted} evidence entries, "
        f"{result.admission.facts} facts -> {result.admission.atoms_path}"
    )
    print(f"Support records: {len(result.mining.records)} -> {result.support_path}")
    print(
        f"Documents: {result.admission.accepted_documents} accepted, "
        f"{result.admission.rejected_documents} quarantined"
    )
    print(f"Admission selection: {result.admission.admission_path}")
    print(f"Graph SHA-256: {result.mining.graph_sha256}")
    if result.combined_atoms_path is not None:
        print(
            f"Combined graph: {result.derived_atom_count} derived atoms, "
            f"{result.derivation_count} derivations -> "
            f"{result.combined_atoms_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
