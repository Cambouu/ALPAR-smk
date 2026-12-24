"""Extract CDS nucleotide sequences with optional genomic flanks from Prokka outputs.

Reads each strain's existing Prokka ``.faa`` (for exact CD-HIT header parity),
``.gff`` (for CDS coordinates and strand), and ``.fna`` (for contig sequences),
avoiding any modification to ``prokka_runner`` outputs and any Prokka reruns.
When ``flank_bp == 0``, reads ``.ffn`` directly filtered to ``.faa`` locus tags.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Annotated

from loguru import logger
from pydantic import BaseModel, BeforeValidator, Field, NonNegativeInt, PositiveInt

with suppress(ImportError):
    from snakemake.script import snakemake

from scripts._commons import force_new_file

_NON_ALNUM = re.compile(r"[^a-zA-Z0-9]")
_TRAILING_UNDERSCORE = re.compile(r"_+$")
_COMPLEMENT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


class CombineFfnHandler(BaseModel):
    faa_files: list[Path]
    output_fasta: Path
    output_index: Path
    log_file: Annotated[Path, BeforeValidator(force_new_file)]
    flank_bp: NonNegativeInt = Field(
        default=150,
        description="Genomic bases included on each side of every CDS.",
    )
    threads: PositiveInt = 1


def normalize_cdhit_header(sample: str, raw_header: str) -> str:
    """Match ``cdhit_protein_name_corrector`` header normalization verbatim."""
    sanitized = _TRAILING_UNDERSCORE.sub("", _NON_ALNUM.sub("_", raw_header))
    return f"{sample}_{sanitized}"


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def parse_faa_locus_headers(faa_path: Path, sample: str) -> dict[str, str]:
    """Map Prokka locus tag -> normalized CD-HIT feature ID from ``.faa``."""
    mapping: dict[str, str] = {}
    with faa_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(">"):
                continue
            raw_header = line[1:].rstrip("\r\n")
            locus_tag = raw_header.split(maxsplit=1)[0]
            mapping[locus_tag] = normalize_cdhit_header(sample, raw_header)
    return mapping


def read_fasta_dict(fasta_path: Path) -> dict[str, str]:
    """Read a FASTA file into ``{record_id: uppercase_sequence}``."""
    seqs: dict[str, str] = {}
    current_id: str | None = None
    chunks: list[str] = []
    with fasta_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    seqs[current_id] = "".join(chunks).upper()
                current_id = line[1:].split(maxsplit=1)[0]
                chunks = []
            else:
                chunks.append(line)
        if current_id is not None:
            seqs[current_id] = "".join(chunks).upper()
    return seqs


def parse_gff_cds_coords(
    gff_path: Path,
    valid_loci: set[str],
) -> list[tuple[str, str, int, int, str]]:
    """Return ``(locus_tag, contig, start_1based, end_1based, strand)`` for CDSs."""
    records: list[tuple[str, str, int, int, str]] = []
    with gff_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9 or parts[2] != "CDS":
                continue
            attrs = parts[8]
            locus_tag = None
            for field in attrs.split(";"):
                if field.startswith("ID="):
                    locus_tag = field[3:]
                    break
                if field.startswith("locus_tag=") and locus_tag is None:
                    locus_tag = field[10:]
            if locus_tag is None or locus_tag not in valid_loci:
                continue
            records.append((locus_tag, parts[0], int(parts[3]), int(parts[4]), parts[6]))
    return records


def extract_sample_cds(
    args: tuple[str, int],
) -> tuple[str, list[tuple[str, str, int, int, int]], int]:
    """Extract all CDS records for one sample.

    Returns ``(sample, [(gene_id, seq, flank_left, cds_len, flank_right), ...], missing_count)``.
    """
    faa_str, flank_bp = args
    faa_path = Path(faa_str)
    sample = faa_path.stem
    locus_to_name = parse_faa_locus_headers(faa_path, sample)

    rows: list[tuple[str, str, int, int, int]] = []
    if flank_bp == 0:
        ffn_path = faa_path.with_suffix(".ffn")
        if not ffn_path.is_file():
            raise FileNotFoundError(f"Expected Prokka .ffn next to {faa_path}: {ffn_path}")
        ffn_seqs = read_fasta_dict(ffn_path)
        missing = 0
        for locus, gene_id in locus_to_name.items():
            seq = ffn_seqs.get(locus)
            if seq is None:
                missing += 1
                continue
            rows.append((gene_id, seq, 0, len(seq), 0))
        return sample, rows, missing

    gff_path = faa_path.with_suffix(".gff")
    fna_path = faa_path.with_suffix(".fna")
    if not gff_path.is_file():
        raise FileNotFoundError(f"Expected Prokka .gff next to {faa_path}: {gff_path}")
    if not fna_path.is_file():
        raise FileNotFoundError(f"Expected Prokka .fna next to {faa_path}: {fna_path}")

    contigs = read_fasta_dict(fna_path)
    cds_list = parse_gff_cds_coords(gff_path, set(locus_to_name))
    seen_loci: set[str] = set()

    for locus, contig_id, start_1, end_1, strand in cds_list:
        contig = contigs.get(contig_id)
        if contig is None:
            raise KeyError(f"Contig {contig_id!r} from {gff_path} missing in {fna_path}")
        seen_loci.add(locus)
        start_0 = start_1 - 1
        end_0 = end_1
        cds_len = end_0 - start_0

        ext_start = max(0, start_0 - flank_bp)
        ext_end = min(len(contig), end_0 + flank_bp)
        left_genomic = start_0 - ext_start
        right_genomic = ext_end - end_0

        seq = contig[ext_start:ext_end]
        if strand == "-":
            seq = reverse_complement(seq)
            flank_left, flank_right = right_genomic, left_genomic
        else:
            flank_left, flank_right = left_genomic, right_genomic

        rows.append((locus_to_name[locus], seq, flank_left, cds_len, flank_right))

    missing = len(locus_to_name) - len(seen_loci)
    return sample, rows, missing


@logger.catch(reraise=True)
def combine_ffn_with_flanks(handler: CombineFfnHandler) -> None:
    handler.output_fasta.parent.mkdir(parents=True, exist_ok=True)
    handler.output_index.parent.mkdir(parents=True, exist_ok=True)

    sorted_faas = sorted(handler.faa_files, key=lambda p: p.stem)
    work_items = [(str(p), handler.flank_bp) for p in sorted_faas]
    workers = max(1, min(handler.threads, len(work_items), os.cpu_count() or 1))

    total_records = 0
    total_missing = 0

    with (
        handler.output_fasta.open("w", encoding="utf-8") as fasta_out,
        handler.output_index.open("w", encoding="utf-8") as index_out,
    ):
        index_out.write("gene_id\tflank_left\tcds_len\tflank_right\n")

        if workers == 1:
            results = map(extract_sample_cds, work_items)
            for sample, rows, missing in results:
                total_missing += missing
                for gene_id, seq, flank_left, cds_len, flank_right in rows:
                    fasta_out.write(f">{gene_id}\n{seq}\n")
                    index_out.write(f"{gene_id}\t{flank_left}\t{cds_len}\t{flank_right}\n")
                    total_records += 1
                if missing:
                    logger.warning(f"Sample {sample}: {missing} .faa CDS entries missing in GFF/FFN.")
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for sample, rows, missing in pool.map(extract_sample_cds, work_items, chunksize=8):
                    total_missing += missing
                    for gene_id, seq, flank_left, cds_len, flank_right in rows:
                        fasta_out.write(f">{gene_id}\n{seq}\n")
                        index_out.write(f"{gene_id}\t{flank_left}\t{cds_len}\t{flank_right}\n")
                        total_records += 1
                    if missing:
                        logger.warning(f"Sample {sample}: {missing} .faa CDS entries missing in GFF/FFN.")

    logger.info(
        f"Extracted {total_records} CDS sequences (flank_bp={handler.flank_bp}) "
        f"across {len(sorted_faas)} samples (missing={total_missing})."
    )
    if total_missing > 0:
        raise ValueError(
            f"{total_missing} .faa CDS entries could not be matched in Prokka GFF/FFN files."
        )


if __name__ == "__main__":
    handler = CombineFfnHandler(
        faa_files=[Path(p) for p in snakemake.input["faa_files"]],
        output_fasta=Path(snakemake.output["fasta"]),
        output_index=Path(snakemake.output["index"]),
        log_file=Path(snakemake.log[0]),
        flank_bp=int(snakemake.params["flank_bp"]),
        threads=int(snakemake.threads),
    )
    handler.log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(handler.log_file, backtrace=True, diagnose=True, enqueue=True)
    combine_ffn_with_flanks(handler)
