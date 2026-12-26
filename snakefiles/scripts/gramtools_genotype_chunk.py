"""Genotype a batch of assemblies against one chunked Gramtools PRG.

For each strain in the batch (drawn from DataSAIL ``train.txt U test.txt``):
1. Deterministically tiles the whole ``.fna`` assembly in worker-local ``/tmp``
   into pure-ACGT reads of ``read_length`` bp every ``read_step`` bp with Q40.
2. Runs unmodified ``gramtools genotype --ploidy haploid --seed <seed>``.
3. Parses ``genotype/genotyped.json`` (jVCF) to extract each site's ``HAPG``,
   ``FT``, and ``DP`` plus hierarchical ``Child_Map`` metadata, then deletes
   the temporary FASTQ and gramtools directory immediately.

Uses pure Python 3 stdlib so it runs cleanly inside ``alpar-smk-gramtools``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ACGT_RUN = re.compile(r"[ACGT]+")


def read_assembly_contigs(fasta_path: Path) -> list[str]:
    """Read FASTA records into uppercase contig strings."""
    contigs: list[str] = []
    chunks: list[str] = []
    with fasta_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if chunks:
                    contigs.append("".join(chunks).upper())
                    chunks = []
            else:
                chunks.append(line)
        if chunks:
            contigs.append("".join(chunks).upper())
    return contigs


def shred_assembly_to_fastq(
    assembly_fasta: Path,
    out_fastq: Path,
    read_length: int = 150,
    read_step: int = 7,
    qual_char: str = "I",
) -> int:
    """Deterministically tile pure-ACGT assembly segments into uniform-quality FASTQ reads."""
    qual = qual_char * read_length
    n_reads = 0
    contigs = read_assembly_contigs(assembly_fasta)
    with out_fastq.open("w", encoding="utf-8") as out:
        for contig_idx, contig in enumerate(contigs):
            for match in _ACGT_RUN.finditer(contig):
                seg = match.group(0)
                seg_len = len(seg)
                if seg_len < read_length:
                    continue
                seg_start = match.start()
                pos = 0
                last_pos = -1
                while pos + read_length <= seg_len:
                    n_reads += 1
                    out.write(
                        f"@c{contig_idx}_{seg_start + pos}\n"
                        f"{seg[pos:pos + read_length]}\n+\n{qual}\n"
                    )
                    last_pos = pos
                    pos += read_step
                tail_pos = seg_len - read_length
                if tail_pos > last_pos:
                    n_reads += 1
                    out.write(
                        f"@c{contig_idx}_{seg_start + tail_pos}\n"
                        f"{seg[tail_pos:seg_len]}\n+\n{qual}\n"
                    )
    return n_reads


def compute_site_hierarchy(
    num_sites: int,
    lvl1_sites: list[int],
    child_map: dict[str, dict[str, list[int]]],
) -> list[tuple[int, int, int]]:
    """Return ``[(nesting_level, parent_site, parent_hapg), ...]`` per site index.

    Top-level sites have ``nesting_level=0, parent_site=-1, parent_hapg=-1``.
    """
    hierarchy: list[tuple[int, int, int]] = [(-1, -1, -1)] * num_sites
    queue: deque[int] = deque()

    for site_idx in lvl1_sites:
        if 0 <= site_idx < num_sites and hierarchy[site_idx][0] == -1:
            hierarchy[site_idx] = (0, -1, -1)
            queue.append(site_idx)

    # Fallback in case Lvl1_Sites is absent: any site never listed as a child.
    if not queue and num_sites > 0:
        all_children = {
            int(child)
            for hap_dict in child_map.values()
            for children in hap_dict.values()
            for child in children
        }
        for site_idx in range(num_sites):
            if site_idx not in all_children:
                hierarchy[site_idx] = (0, -1, -1)
                queue.append(site_idx)

    while queue:
        parent = queue.popleft()
        parent_level = hierarchy[parent][0]
        hap_dict = child_map.get(str(parent), {})
        for hap_str, children in hap_dict.items():
            hap_idx = int(hap_str)
            for child in children:
                child_idx = int(child)
                if 0 <= child_idx < num_sites and hierarchy[child_idx][0] == -1:
                    hierarchy[child_idx] = (parent_level + 1, parent, hap_idx)
                    queue.append(child_idx)

    # Guard any disconnected site defensively as level 0.
    for site_idx in range(num_sites):
        if hierarchy[site_idx][0] == -1:
            hierarchy[site_idx] = (0, -1, -1)

    return hierarchy


def parse_single_sample_jvcf(
    jvcf_data: dict,
) -> tuple[dict, list[tuple[int, int, int, int]]]:
    """Parse one sample's ``genotyped.json`` into site metadata and call tuples.

    Each call tuple is ``(site_idx, hapg, filter_pass, dp)`` where:
    - ``hapg == -1`` represents ``null`` (``HAPG: [[]]`` / bubble not traversed)
    - ``filter_pass == 1`` iff ``FT[0]`` is empty (``[]``) or ``["PASS"]``
    - ``dp`` is integer total read depth at the site (``0`` if absent/unmapped).
    """
    sites = jvcf_data.get("Sites", [])
    child_map = jvcf_data.get("Child_Map", {})
    lvl1_sites = [int(x) for x in jvcf_data.get("Lvl1_Sites", [])]
    hierarchy = compute_site_hierarchy(len(sites), lvl1_sites, child_map)

    site_meta_rows: list[dict] = []
    calls: list[tuple[int, int, int, int]] = []

    for idx, site in enumerate(sites):
        nesting_level, parent_site, parent_hapg = hierarchy[idx]
        als = site.get("ALS", [])
        ref_allele = als[0] if als else ""
        site_meta_rows.append(
            {
                "site_idx": idx,
                "seg": str(site["SEG"]),
                "pos": int(site["POS"]),
                "ref_allele": ref_allele,
                "nesting_level": nesting_level,
                "parent_site": parent_site,
                "parent_hapg": parent_hapg,
            }
        )

        # Real gramtools v1.10.0 schema: HAPG is [[0]] / [[1]] / [[]], FT is [[]], DP is [21].
        hapg_outer = site.get("HAPG", [[]])
        hapg_list = hapg_outer[0] if hapg_outer else []
        if not hapg_list or hapg_list[0] is None:
            hapg = -1
        else:
            hapg = int(hapg_list[0])

        ft_outer = site.get("FT", [[]])
        ft_list = ft_outer[0] if ft_outer else []
        filter_pass = 1 if (not ft_list or ft_list == ["PASS"]) else 0

        dp_outer = site.get("DP", [0])
        dp_val = dp_outer[0] if dp_outer else 0
        dp = int(dp_val) if dp_val is not None else 0

        calls.append((idx, hapg, filter_pass, dp))

    meta = {
        "num_sites": len(sites),
        "lvl1_sites": lvl1_sites,
        "child_map": child_map,
        "sites": site_meta_rows,
    }
    return meta, calls


def select_batch_strains(
    train_list: Path,
    test_list: Path,
    batch_index: int,
    num_batches: int,
) -> list[str]:
    """Deterministically partition ``train U test`` across ``num_batches``."""
    strains = sorted(
        {
            line.strip()
            for path in (train_list, test_list)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    )
    return [strain for idx, strain in enumerate(strains) if idx % num_batches == batch_index]


def is_gramtools_low_cov_loop_risk(read_stats: dict) -> bool:
    """Detect upstream gramtools v1.10.0's find_minimum_non_error_cov infinite loop.

    In libgramtools LevelGenotyper::make_l_stats / find_minimum_non_error_cov,
    when 0 < mean_cov <= mean_pb_error (e.g. a tiny plasmid-only assembly with
    1 mapped read across ~33k top-level sites under Q40 error_rate=1e-4),
    PoissonLogPmf(k) <= k * log(mean_pb_error) holds for every k >= 1, entering
    an unbounded while(++min_count) loop that memoises every k in std::map until OOM.
    """
    read_depth = read_stats.get("Read_depth", {})
    quality = read_stats.get("Quality", {})
    mean_cov = float(read_depth.get("Mean", 0.0))
    err_rate = float(quality.get("Error_rate_mean", 0.0))
    if mean_cov <= 0.0 or err_rate <= 0.0:
        return False
    return mean_cov <= (5.0 * err_rate)


def _run_gramtools_genotype_watched(
    cmd: list[str],
    geno_dir: Path,
    work_path: Path,
    check_low_cov_loop: bool,
) -> tuple[int, str, str, dict | None]:
    """Run gramtools genotype, aborting early if read_stats.json signals the low-cov loop."""
    stdout_path = work_path / "gram.stdout"
    stderr_path = work_path / "gram.stderr"
    stats_path = geno_dir / "read_stats.json"
    stats_checked = False
    triggered_stats: dict | None = None

    with (
        stdout_path.open("w", encoding="utf-8") as out_fh,
        stderr_path.open("w", encoding="utf-8") as err_fh,
    ):
        proc = subprocess.Popen(
            cmd, stdout=out_fh, stderr=err_fh, start_new_session=True
        )
        try:
            while proc.poll() is None:
                if check_low_cov_loop and not stats_checked and stats_path.is_file():
                    try:
                        parsed = json.loads(stats_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        parsed = None
                    if isinstance(parsed, dict) and "Read_depth" in parsed and "Quality" in parsed:
                        stats_checked = True
                        if is_gramtools_low_cov_loop_risk(parsed):
                            triggered_stats = parsed
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            proc.wait()
                            break
                time.sleep(1.0)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()

    stdout_txt = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr_txt = stderr_path.read_text(encoding="utf-8", errors="replace")
    return proc.returncode or 0, stdout_txt, stderr_txt, triggered_stats


def genotype_one_strain(
    strain: str,
    sample_store: Path,
    gram_dir: Path,
    read_length: int,
    read_step: int,
    threads_per_sample: int,
    seed: int,
    tmp_root: Path,
    archive_jvcf_path: Path | None = None,
) -> tuple[str, dict, list[tuple[int, int, int, int]], int]:
    assembly = sample_store / strain
    if not assembly.exists():
        raise FileNotFoundError(f"Assembly not found for strain {strain}: {assembly}")

    log = logging.getLogger("gramtools_genotype_chunk")

    with tempfile.TemporaryDirectory(prefix=f"gt_{strain[:12]}_", dir=str(tmp_root)) as work:
        work_path = Path(work)
        reads_fq = work_path / f"{strain}.fq"
        geno_dir = work_path / "geno"

        n_reads = shred_assembly_to_fastq(
            assembly, reads_fq, read_length=read_length, read_step=read_step, qual_char="I"
        )
        if n_reads == 0:
            raise ValueError(f"Zero reads generated from assembly {assembly} (read_length={read_length})")

        cmd = [
            "gramtools",
            "genotype",
            "--force",
            "-i",
            str(gram_dir),
            "-o",
            str(geno_dir),
            "--reads",
            str(reads_fq),
            "--sample_id",
            strain,
            "--ploidy",
            "haploid",
            "--seed",
            str(seed),
            "--max_threads",
            str(threads_per_sample),
        ]
        rc, stdout_txt, stderr_txt, triggered_stats = _run_gramtools_genotype_watched(
            cmd, geno_dir, work_path, check_low_cov_loop=True
        )
        if triggered_stats is not None:
            mean_cov = triggered_stats.get("Read_depth", {}).get("Mean")
            err_rate = triggered_stats.get("Quality", {}).get("Error_rate_mean")
            log.warning(
                "Strain %s hit upstream gramtools low-coverage loop condition "
                "(mean_cov=%s, err_rate=%s); retrying with Phred 93 reads.",
                strain,
                mean_cov,
                err_rate,
            )
            if geno_dir.exists():
                shutil.rmtree(geno_dir)
            shred_assembly_to_fastq(
                assembly, reads_fq, read_length=read_length, read_step=read_step, qual_char="~"
            )
            rc, stdout_txt, stderr_txt, _ = _run_gramtools_genotype_watched(
                cmd, geno_dir, work_path, check_low_cov_loop=False
            )

        if rc != 0:
            raise RuntimeError(
                f"gramtools genotype failed for {strain} (exit {rc}):\n"
                f"STDOUT:\n{stdout_txt[-1500:]}\nSTDERR:\n{stderr_txt[-1500:]}"
            )

        jvcf_path = geno_dir / "genotype" / "genotyped.json"
        if not jvcf_path.is_file():
            raise FileNotFoundError(f"Expected jVCF not found: {jvcf_path}")

        raw_bytes = jvcf_path.read_bytes()
        if archive_jvcf_path is not None:
            archive_jvcf_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(archive_jvcf_path, "wb") as gz_out:
                gz_out.write(raw_bytes)

        jvcf_data = json.loads(raw_bytes.decode("utf-8"))
        meta, calls = parse_single_sample_jvcf(jvcf_data)
        return strain, meta, calls, n_reads


def run_batch(
    gram_dir: Path,
    train_list: Path,
    test_list: Path,
    sample_store: Path,
    batch_index: int,
    num_batches: int,
    output_calls: Path,
    output_site_meta: Path,
    read_length: int,
    read_step: int,
    threads: int,
    threads_per_sample: int,
    seed: int,
    log_file: Path,
    archive_dir: Path | None = None,
) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_file),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    log = logging.getLogger("gramtools_genotype_chunk")

    output_calls.parent.mkdir(parents=True, exist_ok=True)
    output_site_meta.parent.mkdir(parents=True, exist_ok=True)

    if (gram_dir / "EMPTY_CHUNK").exists():
        log.info("Empty chunk sentinel found in %s; writing empty outputs.", gram_dir)
        with gzip.open(output_calls, "wt", encoding="utf-8") as gz:
            gz.write("strain\tsite_idx\thapg\tfilter_pass\tdp\n")
        output_site_meta.write_text(
            json.dumps({"num_sites": 0, "lvl1_sites": [], "child_map": {}, "sites": []}),
            encoding="utf-8",
        )
        return

    strains = select_batch_strains(train_list, test_list, batch_index, num_batches)
    log.info(
        "Batch %d/%d: genotyping %d strains against %s (read_length=%d, read_step=%d, "
        "threads=%d, threads_per_sample=%d).",
        batch_index,
        num_batches,
        len(strains),
        gram_dir,
        read_length,
        read_step,
        threads,
        threads_per_sample,
    )

    if not strains:
        with gzip.open(output_calls, "wt", encoding="utf-8") as gz:
            gz.write("strain\tsite_idx\thapg\tfilter_pass\tdp\n")
        output_site_meta.write_text(
            json.dumps({"num_sites": 0, "lvl1_sites": [], "child_map": {}, "sites": []}),
            encoding="utf-8",
        )
        return

    tmp_root = Path(os.environ.get("TMPDIR", "/tmp"))
    tmp_root.mkdir(parents=True, exist_ok=True)

    # Copy gram_dir once to local NVMe /tmp to avoid repeated NFS reads across strains.
    with tempfile.TemporaryDirectory(prefix="gram_idx_", dir=str(tmp_root)) as local_idx_root:
        local_gram_dir = Path(local_idx_root) / "gram_dir"
        shutil.copytree(gram_dir, local_gram_dir)

        max_workers = max(1, threads // max(1, threads_per_sample))
        log.info("Running up to %d concurrent gramtools genotype workers.", max_workers)

        canonical_meta: dict | None = None
        canonical_key: list[tuple[str, int]] | None = None

        def _worker(idx_and_strain: tuple[int, str]):
            pos_idx, strain = idx_and_strain
            archive_path = (
                archive_dir / f"{strain}.genotyped.json.gz"
                if (archive_dir is not None and pos_idx == 0)
                else None
            )
            return genotype_one_strain(
                strain=strain,
                sample_store=sample_store,
                gram_dir=local_gram_dir,
                read_length=read_length,
                read_step=read_step,
                threads_per_sample=threads_per_sample,
                seed=seed,
                tmp_root=tmp_root,
                archive_jvcf_path=archive_path,
            )

        with gzip.open(output_calls, "wt", encoding="utf-8") as gz_out:
            gz_out.write("strain\tsite_idx\thapg\tfilter_pass\tdp\n")
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for completed, (strain, meta, calls, n_reads) in enumerate(
                    pool.map(_worker, enumerate(strains)), start=1
                ):
                    site_key = [(s["seg"], s["pos"]) for s in meta["sites"]]
                    if canonical_meta is None:
                        canonical_meta = meta
                        canonical_key = site_key
                    elif site_key != canonical_key:
                        raise ValueError(
                            f"Site schema mismatch for strain {strain}: "
                            f"{len(site_key)} sites vs canonical {len(canonical_key or [])}"
                        )

                    for site_idx, hapg, filter_pass, dp in calls:
                        gz_out.write(f"{strain}\t{site_idx}\t{hapg}\t{filter_pass}\t{dp}\n")

                    if completed % 50 == 0 or completed == len(strains):
                        log.info(
                            "Completed %d/%d strains (last=%s, reads=%d, sites=%d).",
                            completed,
                            len(strains),
                            strain,
                            n_reads,
                            len(calls),
                        )

        assert canonical_meta is not None
        output_site_meta.write_text(json.dumps(canonical_meta), encoding="utf-8")
        log.info(
            "Batch %d/%d complete: wrote calls for %d strains x %d sites.",
            batch_index,
            num_batches,
            len(strains),
            canonical_meta["num_sites"],
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gram-dir", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--test-list", type=Path, required=True)
    parser.add_argument("--sample-store", type=Path, required=True)
    parser.add_argument("--batch-index", type=int, required=True)
    parser.add_argument("--num-batches", type=int, required=True)
    parser.add_argument("--output-calls", type=Path, required=True)
    parser.add_argument("--output-site-meta", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--read-length", type=int, default=150)
    parser.add_argument("--read-step", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--threads-per-sample", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-file", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    ns = parse_args()
    try:
        run_batch(
            gram_dir=ns.gram_dir,
            train_list=ns.train_list,
            test_list=ns.test_list,
            sample_store=ns.sample_store,
            batch_index=ns.batch_index,
            num_batches=ns.num_batches,
            output_calls=ns.output_calls,
            output_site_meta=ns.output_site_meta,
            archive_dir=ns.archive_dir,
            read_length=ns.read_length,
            read_step=ns.read_step,
            threads=ns.threads,
            threads_per_sample=ns.threads_per_sample,
            seed=ns.seed,
            log_file=ns.log_file,
        )
    except Exception:
        logging.exception("gramtools_genotype_chunk failed")
        sys.exit(1)
