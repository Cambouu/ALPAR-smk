"""Convert chunked Gramtools jVCF calls into ALPAR long-format binary HAPG features.

For every site in every chunk:
- ``HAPG == 0`` (reference branch) -> ``0``
- ``HAPG >= 1`` (any alternate branch) -> ``1``
- ``HAPG == -1`` (null / incompatible parent branch in Child_Map), ``DP <= 0``
  (absent gene), or failed ``FILTER`` (when ``require_pass`` is True) -> omitted
  from the long TSV so ``long_to_wide.sh`` leaves an empty cell and
  ``feature_cells.py`` / ``combined_ml.py`` passes ``NaN`` to XGBoost.

All site filtering (dropping constant sites and optional ``min_count`` /
``min_af`` cutoffs) is computed strictly on the DataSAIL training strains.
"""

import gzip
import json
import re
from collections import Counter, defaultdict
from contextlib import suppress
from pathlib import Path
from typing import Annotated

from loguru import logger
from pydantic import BaseModel, BeforeValidator, Field, FilePath, NonNegativeFloat, PositiveInt

with suppress(ImportError):
    from snakemake.script import snakemake

from scripts._commons import force_new_file

_CLUSTER_NUM = re.compile(r"^Cluster_(\d+)$")


class JvcfToFeaturesHandler(BaseModel):
    calls_files: list[FilePath]
    site_meta_files: list[FilePath]
    cluster_refs_files: list[FilePath]
    cds_flank_index: FilePath
    train_list: FilePath
    test_list: FilePath
    output_features: Path
    output_annotations: Path
    output_summary: Path
    log_file: Annotated[Path, BeforeValidator(force_new_file)]
    min_count: PositiveInt = Field(default=1)
    min_af: NonNegativeFloat = Field(default=0.0)
    include_flank_sites: bool = False
    require_pass: bool = True


def load_strain_set(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def load_cds_flank_index(
    path: Path, needed_genes: set[str] | None = None
) -> dict[str, tuple[int, int, int]]:
    """Map ``gene_id -> (flank_left, cds_len, flank_right)``."""
    index: dict[str, tuple[int, int, int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        header = next(handle, None)
        if header is None:
            return index
        for line in handle:
            gene_id = line.split("\t", 1)[0]
            if needed_genes is not None and gene_id not in needed_genes:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            index[gene_id] = (int(parts[1]), int(parts[2]), int(parts[3]))
    return index


def load_cluster_refs(path: Path) -> dict[str, tuple[str, int]]:
    """Map ``cluster_name -> (ref_gene_id, ref_len)``."""
    refs: dict[str, tuple[str, int]] = {}
    with path.open("r", encoding="utf-8") as handle:
        header = next(handle, None)
        if header is None:
            return refs
        for line in handle:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            refs[parts[0]] = (parts[1], int(parts[2]))
    return refs


def parse_cluster_number(seg_name: str) -> int:
    match = _CLUSTER_NUM.fullmatch(seg_name)
    if match is None:
        raise ValueError(f"Expected SEG name 'Cluster_<id>', got {seg_name!r}")
    return int(match.group(1))


def is_top_level_site_in_cds(
    pos: int, ref_allele: str, flank_left: int, cds_len: int
) -> bool:
    """Return True if a 1-based top-level site overlaps the CDS ``(flank_left, flank_left + cds_len]``."""
    cds_end = flank_left + cds_len
    if ref_allele:
        return pos <= cds_end and (pos + len(ref_allele) - 1) > flank_left
    return flank_left < pos <= cds_end


def group_files_by_chunk(
    calls_files: list[Path],
    site_meta_files: list[Path],
    cluster_refs_files: list[Path],
) -> list[tuple[str, Path, Path, list[Path]]]:
    """Group inputs by chunk ID (4-digit directory/file stem)."""
    refs_by_chunk: dict[str, Path] = {}
    for p in cluster_refs_files:
        # Expected path: .../build/<chunk>/cluster_refs.tsv or <chunk>_cluster_refs.tsv
        chunk = p.parent.name if p.name == "cluster_refs.tsv" else p.stem.split("_")[0]
        refs_by_chunk[chunk] = p

    meta_by_chunk: dict[str, Path] = {}
    for p in site_meta_files:
        # Expected path: .../genotype/<chunk>/batch_<batch>/site_meta.json
        chunk = p.parent.parent.name if p.parent.name.startswith("batch_") else p.parent.name
        if chunk not in meta_by_chunk:
            meta_by_chunk[chunk] = p

    calls_by_chunk: dict[str, list[Path]] = defaultdict(list)
    for p in calls_files:
        chunk = p.parent.parent.name if p.parent.name.startswith("batch_") else p.parent.name
        calls_by_chunk[chunk].append(p)

    chunks = sorted(refs_by_chunk)
    grouped: list[tuple[str, Path, Path, list[Path]]] = []
    for chunk in chunks:
        if chunk not in meta_by_chunk:
            raise ValueError(f"Missing site_meta.json for chunk {chunk}")
        grouped.append(
            (chunk, refs_by_chunk[chunk], meta_by_chunk[chunk], sorted(calls_by_chunk[chunk]))
        )
    return grouped


@logger.catch(reraise=True)
def jvcf_to_features(handler: JvcfToFeaturesHandler) -> None:
    train_set = load_strain_set(handler.train_list)
    test_set = load_strain_set(handler.test_list)
    all_strains_sorted = sorted(train_set | test_set)
    n_strains = len(all_strains_sorted)
    strain_to_idx = {s: i for i, s in enumerate(all_strains_sorted)}
    train_indices = [strain_to_idx[s] for s in sorted(train_set)]
    test_indices = [strain_to_idx[s] for s in sorted(test_set)]
    grouped_chunks = group_files_by_chunk(
        handler.calls_files, handler.site_meta_files, handler.cluster_refs_files
    )
    needed_genes: set[str] = set()
    for _, refs_path, _, _ in grouped_chunks:
        for ref_gene_id, _ in load_cluster_refs(refs_path).values():
            needed_genes.add(ref_gene_id)
    flank_index = load_cds_flank_index(handler.cds_flank_index, needed_genes=needed_genes)

    handler.output_features.parent.mkdir(parents=True, exist_ok=True)
    handler.output_annotations.parent.mkdir(parents=True, exist_ok=True)
    handler.output_summary.parent.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    nesting_counts = Counter()

    with (
        handler.output_features.open("w", encoding="utf-8") as feat_out,
        handler.output_annotations.open("w", encoding="utf-8") as ann_out,
    ):
        ann_out.write(
            "feature_id\tchunk\tcluster_id\tref_gene_id\tsite_idx\tpos\tin_cds\t"
            "nesting_level\tparent_site\tparent_hapg\tref_allele\t"
            "train_n0\ttrain_n1\ttrain_null\ttest_n0\ttest_n1\ttest_null\n"
        )

        for chunk, refs_path, meta_path, batch_call_paths in grouped_chunks:
            cluster_refs = load_cluster_refs(refs_path)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sites = meta.get("sites", [])
            num_sites = len(sites)
            if num_sites == 0:
                logger.info("Chunk {}: 0 sites, skipping.", chunk)
                continue

            # Pre-compute site CDS eligibility so we only buffer calls for candidate sites.
            # Top-level (L0) sites test overlap with the CDS interval directly; nested
            # sites (L1+) inherit their root L0 ancestor's CDS status because gramtools
            # measures nested POS along alternate insertions (which may exceed ref_len).
            site_by_idx = {int(s["site_idx"]): s for s in sites}
            root_in_cds_cache: dict[int, bool] = {}

            def _site_in_cds(idx: int) -> bool:
                if idx in root_in_cds_cache:
                    return root_in_cds_cache[idx]
                cur = idx
                visited: set[int] = set()
                while True:
                    visited.add(cur)
                    s_obj = site_by_idx[cur]
                    p_idx = int(s_obj["parent_site"])
                    if int(s_obj["nesting_level"]) == 0 or p_idx < 0 or p_idx not in site_by_idx or p_idx in visited:
                        r_seg = str(s_obj["seg"])
                        r_gene, _ = cluster_refs.get(r_seg, ("", 0))
                        f_left, c_len, _ = flank_index.get(r_gene, (0, 10**9, 0))
                        val = is_top_level_site_in_cds(
                            int(s_obj["pos"]),
                            str(s_obj.get("ref_allele", "")),
                            f_left,
                            c_len,
                        )
                        for v in visited:
                            root_in_cds_cache[v] = val
                        return val
                    cur = p_idx

            site_info: dict[int, tuple[int, str, int, bool, int, int, int, str]] = {}
            for site in sites:
                stats["total_raw_sites"] += 1
                s_idx = int(site["site_idx"])
                seg = str(site["seg"])
                pos = int(site["pos"])
                nest_lvl = int(site["nesting_level"])
                parent_site = int(site["parent_site"])
                parent_hapg = int(site["parent_hapg"])
                ref_allele = str(site.get("ref_allele", ""))
                cluster_id = parse_cluster_number(seg)

                ref_gene_id, _ = cluster_refs.get(seg, ("", 0))
                in_cds = _site_in_cds(s_idx)

                if not handler.include_flank_sites and not in_cds:
                    stats["skipped_flank_sites"] += 1
                    continue

                site_info[s_idx] = (
                    cluster_id,
                    ref_gene_id,
                    pos,
                    in_cds,
                    nest_lvl,
                    parent_site,
                    parent_hapg,
                    ref_allele,
                )

            if not site_info:
                logger.info("Chunk {}: 0 candidate sites after flank filter.", chunk)
                continue

            # Buffer valid binary (0/1) calls per candidate site in compact bytearrays
            # (0=ref, 1=alt, 255=null/uncalled/failed-filter -> omitted -> NaN in wide table).
            missing_template = b"\xff" * n_strains
            site_calls: dict[int, bytearray] = {
                s_idx: bytearray(missing_template) for s_idx in site_info
            }
            require_pass = handler.require_pass

            for calls_path in batch_call_paths:
                with gzip.open(calls_path, "rt", encoding="utf-8") as gz_in:
                    header = next(gz_in, None)
                    if header is None:
                        continue
                    for line in gz_in:
                        parts = line.rstrip("\r\n").split("\t")
                        if len(parts) < 5:
                            continue
                        st_idx = strain_to_idx.get(parts[0])
                        if st_idx is None:
                            continue
                        row = site_calls.get(int(parts[1]))
                        if row is None:
                            continue
                        hapg = int(parts[2])
                        if hapg < 0:
                            continue
                        if require_pass and parts[3] == "0":
                            continue
                        if int(parts[4]) <= 0:
                            continue

                        row[st_idx] = 0 if hapg == 0 else 1

            chunk_kept = 0
            for s_idx in sorted(site_info):
                (
                    cluster_id,
                    ref_gene_id,
                    pos,
                    in_cds,
                    nest_lvl,
                    parent_site,
                    parent_hapg,
                    ref_allele,
                ) = site_info[s_idx]
                row = site_calls[s_idx]

                train_n0 = 0
                train_n1 = 0
                for idx in train_indices:
                    val = row[idx]
                    if val == 0:
                        train_n0 += 1
                    elif val == 1:
                        train_n1 += 1

                train_called = train_n0 + train_n1
                train_null = len(train_indices) - train_called

                if train_n0 == 0 or train_n1 == 0:
                    stats["skipped_constant_or_uncalled"] += 1
                    continue

                if train_n0 < handler.min_count or train_n1 < handler.min_count:
                    stats["skipped_min_count"] += 1
                    continue

                if handler.min_af > 0.0:
                    minor_af = min(train_n0, train_n1) / train_called
                    if minor_af < handler.min_af:
                        stats["skipped_min_af"] += 1
                        continue

                test_n0 = 0
                test_n1 = 0
                for idx in test_indices:
                    val = row[idx]
                    if val == 0:
                        test_n0 += 1
                    elif val == 1:
                        test_n1 += 1
                test_null = len(test_indices) - (test_n0 + test_n1)

                feature_id = f"jvcf_C{cluster_id}_S{s_idx}_L{nest_lvl}"
                for idx, val in enumerate(row):
                    if val != 255:
                        feat_out.write(f"{all_strains_sorted[idx]}\t{feature_id}\t{val}\n")
                        stats["emitted_rows"] += 1

                ref_allele_trunc = ref_allele if len(ref_allele) <= 80 else ref_allele[:77] + "..."
                ann_out.write(
                    f"{feature_id}\t{chunk}\t{cluster_id}\t{ref_gene_id}\t{s_idx}\t{pos}\t"
                    f"{int(in_cds)}\t{nest_lvl}\t{parent_site}\t{parent_hapg}\t"
                    f"{ref_allele_trunc}\t{train_n0}\t{train_n1}\t{train_null}\t"
                    f"{test_n0}\t{test_n1}\t{test_null}\n"
                )
                chunk_kept += 1
                stats["retained_features"] += 1
                nesting_counts[nest_lvl] += 1
                stats["total_train_null_cells"] += train_null
                stats["total_test_null_cells"] += test_null

            logger.info(
                "Chunk {}: {} raw sites -> {} retained jVCF features.",
                chunk,
                num_sites,
                chunk_kept,
            )

    with handler.output_summary.open("w", encoding="utf-8") as sum_out:
        sum_out.write("metric\tvalue\n")
        sum_out.write(f"train_strains\t{len(train_set)}\n")
        sum_out.write(f"test_strains\t{len(test_set)}\n")
        for key in (
            "total_raw_sites",
            "skipped_flank_sites",
            "skipped_constant_or_uncalled",
            "skipped_min_count",
            "skipped_min_af",
            "retained_features",
            "emitted_rows",
            "total_train_null_cells",
            "total_test_null_cells",
        ):
            sum_out.write(f"{key}\t{stats[key]}\n")
        for lvl in sorted(nesting_counts):
            sum_out.write(f"retained_level_{lvl}\t{nesting_counts[lvl]}\n")

    logger.info(
        "Finished jVCF feature extraction: {} retained features ({} emitted long rows; levels={}).",
        stats["retained_features"],
        stats["emitted_rows"],
        dict(sorted(nesting_counts.items())),
    )


if __name__ == "__main__":
    handler = JvcfToFeaturesHandler(
        calls_files=[Path(p) for p in snakemake.input["calls"]],
        site_meta_files=[Path(p) for p in snakemake.input["site_meta"]],
        cluster_refs_files=[Path(p) for p in snakemake.input["cluster_refs"]],
        cds_flank_index=Path(snakemake.input["cds_flank_index"]),
        train_list=Path(snakemake.input["train"]),
        test_list=Path(snakemake.input["test"]),
        output_features=Path(snakemake.output["features"]),
        output_annotations=Path(snakemake.output["annotations"]),
        output_summary=Path(snakemake.output["summary"]),
        log_file=Path(snakemake.log[0]),
        min_count=int(snakemake.params["min_count"]),
        min_af=float(snakemake.params["min_af"]),
        include_flank_sites=bool(snakemake.params["include_flank_sites"]),
        require_pass=bool(snakemake.params["require_pass"]),
    )
    handler.log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(handler.log_file, backtrace=True, diagnose=True, enqueue=True)
    jvcf_to_features(handler)
