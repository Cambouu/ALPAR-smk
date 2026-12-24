"""Filter training nucleotide cluster FASTAs and assign them to balanced chunks.

Filtering criteria (all evaluated strictly on training strains):
1. Strip whitespace, uppercase sequences, and drop any sequence containing
   non-ACGT characters (gramtools' vBWT alphabet is strictly {A, C, G, T}).
2. Keep clusters with >= ``min_cluster_strains`` distinct training strains.
3. Skip monomorphic clusters (< 2 distinct clean sequences), since they contain
   zero variant sites in make_prg / gramtools.
4. Preserve the default input sequence order so the first clean sequence acts
   as make_prg / gramtools' reference sequence (HAPG = 0).
"""

from __future__ import annotations

import heapq
import re
from contextlib import suppress
from pathlib import Path
from typing import Annotated

from loguru import logger
from pydantic import BaseModel, BeforeValidator, DirectoryPath, Field, PositiveInt

with suppress(ImportError):
    from snakemake.script import snakemake

from scripts._commons import force_new_file, zip_header_and_concat_content

_PURE_ACGT = re.compile(r"^[ACGT]+$")


class ShardGramtoolsHandler(BaseModel):
    cluster_store: DirectoryPath
    cleaned_dir: Path
    manifests: list[Path]
    summary_tsv: Path
    log_file: Annotated[Path, BeforeValidator(force_new_file)]
    min_cluster_strains: PositiveInt = Field(default=2)


def assign_balanced_chunks(sizes: dict[str, int], chunk_count: int) -> list[list[str]]:
    """Assign clusters largest-first onto the currently lightest chunk."""
    chunks: list[list[str]] = [[] for _ in range(chunk_count)]
    heap = [(0, index) for index in range(chunk_count)]
    for name, size in sorted(sizes.items(), key=lambda item: (-item[1], item[0])):
        load, index = heapq.heappop(heap)
        chunks[index].append(name)
        heapq.heappush(heap, (load + size, index))
    return [sorted(names) for names in chunks]


def clean_cluster_records(
    cluster_fasta: Path,
) -> tuple[list[tuple[str, str]], int]:
    """Return ``([(header, clean_upper_seq), ...], dropped_non_acgt_count)``."""
    cleaned: list[tuple[str, str]] = []
    dropped_non_acgt = 0
    if cluster_fasta.stat().st_size == 0:
        return cleaned, dropped_non_acgt

    for header, raw_seq in zip_header_and_concat_content(cluster_fasta, sep=""):
        if not header:
            continue
        seq = raw_seq.strip().upper()
        if not seq or not _PURE_ACGT.fullmatch(seq):
            dropped_non_acgt += 1
            continue
        cleaned.append((header, seq))
    return cleaned, dropped_non_acgt


@logger.catch(reraise=True)
def shard_gramtools_clusters(handler: ShardGramtoolsHandler) -> None:
    handler.cleaned_dir.mkdir(parents=True, exist_ok=True)
    handler.summary_tsv.parent.mkdir(parents=True, exist_ok=True)

    cluster_files = sorted(handler.cluster_store.glob("*.fasta"))
    kept_sizes: dict[str, int] = {}

    total_clusters = len(cluster_files)
    empty_clusters = 0
    below_min_strains = 0
    monomorphic_clusters = 0
    total_dropped_non_acgt = 0
    total_kept_seqs = 0

    for cluster_fasta in cluster_files:
        records, dropped = clean_cluster_records(cluster_fasta)
        total_dropped_non_acgt += dropped
        if not records:
            empty_clusters += 1
            continue

        strains = {
            header.removeprefix(">").split(maxsplit=1)[0].split("_", maxsplit=1)[0]
            for header, _ in records
        }
        if len(strains) < handler.min_cluster_strains:
            below_min_strains += 1
            continue

        unique_seqs = {seq for _, seq in records}
        if len(unique_seqs) < 2:
            monomorphic_clusters += 1
            continue

        out_fasta = handler.cleaned_dir / cluster_fasta.name
        with out_fasta.open("w", encoding="utf-8") as out:
            for header, seq in records:
                out.write(f"{header}\n{seq}\n")

        # Weight by sum of sequence lengths (correlates with MAFFT + make_prg work).
        kept_sizes[cluster_fasta.name] = sum(len(seq) for _, seq in records)
        total_kept_seqs += len(records)

    if not kept_sizes:
        raise ValueError(
            f"No polymorphic ACGT clusters with >= {handler.min_cluster_strains} training strains "
            f"found in {handler.cluster_store}"
        )

    assignments = assign_balanced_chunks(kept_sizes, len(handler.manifests))
    for manifest_path, names in zip(handler.manifests, assignments):
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")

    with handler.summary_tsv.open("w", encoding="utf-8") as summary:
        summary.write("metric\tvalue\n")
        summary.write(f"total_clusters\t{total_clusters}\n")
        summary.write(f"empty_or_all_non_acgt_clusters\t{empty_clusters}\n")
        summary.write(f"below_min_cluster_strains\t{below_min_strains}\n")
        summary.write(f"monomorphic_clusters\t{monomorphic_clusters}\n")
        summary.write(f"retained_clusters\t{len(kept_sizes)}\n")
        summary.write(f"retained_sequences\t{total_kept_seqs}\n")
        summary.write(f"dropped_non_acgt_sequences\t{total_dropped_non_acgt}\n")
        for idx, names in enumerate(assignments):
            bp = sum(kept_sizes[n] for n in names)
            summary.write(f"chunk_{idx:04d}_clusters\t{len(names)}\n")
            summary.write(f"chunk_{idx:04d}_total_bp\t{bp}\n")

    logger.info(
        f"Retained {len(kept_sizes)}/{total_clusters} clusters "
        f"({total_kept_seqs} clean seqs, {total_dropped_non_acgt} non-ACGT seqs dropped; "
        f"{below_min_strains} below min_strains={handler.min_cluster_strains}, "
        f"{monomorphic_clusters} monomorphic) across {len(handler.manifests)} chunks."
    )


if __name__ == "__main__":
    handler = ShardGramtoolsHandler(
        cluster_store=Path(snakemake.input["cluster_store"]),
        cleaned_dir=Path(snakemake.output["cleaned_dir"]),
        manifests=[Path(p) for p in snakemake.output["manifests"]],
        summary_tsv=Path(snakemake.output["summary"]),
        log_file=Path(snakemake.log[0]),
        min_cluster_strains=int(snakemake.params["min_cluster_strains"]),
    )
    handler.log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(handler.log_file, backtrace=True, diagnose=True, enqueue=True)
    shard_gramtools_clusters(handler)
