"""Build one chunked multi-gene Gramtools PRG index from MAFFT nucleotide MSAs.

Uses pure Python 3 stdlib so it runs cleanly inside the upstream-derived
``alpar-smk-gramtools`` container without extra dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_PURE_ACGT = re.compile(r"^[ACGT]+$")


def read_first_msa_record(msa_path: Path) -> tuple[str, str, int]:
    """Return ``(gene_id, ungapped_uppercase_seq, aligned_msa_len)`` of the first MSA entry."""
    header = None
    chunks: list[str] = []
    with msa_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    break
                header = line[1:].split(maxsplit=1)[0]
            elif header is not None:
                chunks.append(line)
    if header is None:
        raise ValueError(f"Empty MSA file: {msa_path}")
    aligned = "".join(chunks).upper()
    msa_len = len(aligned)
    seq = aligned.replace("-", "")
    if not seq or not _PURE_ACGT.fullmatch(seq):
        raise ValueError(
            f"First MSA sequence in {msa_path} ({header}) is empty or contains non-ACGT bases."
        )
    return header, seq, msa_len


def compute_right_pad_length(
    ref_len: int, msa_len: int, min_pad: int = 32, extra_margin: int = 16
) -> int:
    """Invariant right-tail spacer length guaranteeing SegmentTracker containment.

    In upstream gramtools v1.10.0, ``cov_Graph_Builder`` advances ``cur_pos`` along
    alternate alleles inside bubbles before resetting at ``end_allele``/``exit_site``.
    If an alternate allele with nested sites is longer than the remaining reference
    bases in a contig, ``cur_pos`` overflows into the next contig in ``prg_coords.tsv``,
    misattributing ``SEG`` and tripping ``SegmentTracker::get_ID``'s
    ``pos >= min and pos < global_max`` assertion when ``cur_pos`` resets.
    Appending an invariant right-tail spacer of length ``>= (msa_len - ref_len) + 16``
    (and at least 32 bp) ensures every path through the MSA PRG stays strictly within
    its own contig while also preventing reads from bridging adjacent clusters.
    """
    return max(min_pad, max(0, msa_len - ref_len) + extra_margin)


def make_deterministic_spacer(cluster_name: str, length: int) -> str:
    """Generate a deterministic, high-complexity ACGT spacer sequence."""
    bases: list[str] = []
    counter = 0
    while len(bases) < length:
        digest = hashlib.sha256(
            f"alpar-gramtools-pad:{cluster_name}:{counter}".encode("utf-8")
        ).digest()
        for byte in digest:
            bases.append("ACGT"[byte & 3])
            if len(bases) == length:
                break
        counter += 1
    return "".join(bases)


def _build_custom_prg_worker(args: tuple[str, str, int, int]) -> tuple[str, str]:
    """Build one binary PRG using make_prg 0.2.0's PrgBuilder + PrgEncoder."""
    msa_str, out_bin_str, max_nesting, min_match_length = args
    # Invoke system python3 where gramtools/make_prg 0.2.0 are installed.
    helper_py = (
        "import sys\n"
        "from make_prg.from_msa.prg_builder import PrgBuilder\n"
        "from make_prg.prg_encoder import PrgEncoder\n"
        "built = PrgBuilder(sys.argv[1], max_nesting=int(sys.argv[3]), min_match_length=int(sys.argv[4]))\n"
        "enc = PrgEncoder()\n"
        "with open(sys.argv[2], 'wb') as fh:\n"
        "    enc.write(enc.encode(built.prg), fh)\n"
    )
    py_exe = "/usr/bin/python3" if Path("/usr/bin/python3").exists() else sys.executable
    res = subprocess.run(
        [py_exe, "-c", helper_py, msa_str, out_bin_str, str(max_nesting), str(min_match_length)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Custom PrgBuilder failed on {msa_str}: {res.stderr[-1000:]}"
        )
    return msa_str, out_bin_str


def build_chunk(
    manifest: Path,
    alignments_dir: Path,
    gram_dir: Path,
    ref_fasta: Path,
    prgs_bed: Path,
    cluster_refs: Path,
    kmer_size: int,
    max_nesting: int,
    min_match_length: int,
    threads: int,
    log_file: Path,
) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_file),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    log = logging.getLogger("gramtools_build_chunk")

    clusters = [
        line.strip()
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    ref_fasta.parent.mkdir(parents=True, exist_ok=True)
    prgs_bed.parent.mkdir(parents=True, exist_ok=True)
    cluster_refs.parent.mkdir(parents=True, exist_ok=True)

    if not clusters:
        log.info("Empty chunk manifest %s; writing empty sentinel.", manifest)
        ref_fasta.write_text("", encoding="utf-8")
        prgs_bed.write_text("", encoding="utf-8")
        cluster_refs.write_text(
            "cluster_name\tref_gene_id\tref_len\tmsa_len\tpad_len\n",
            encoding="utf-8",
        )
        if gram_dir.exists():
            shutil.rmtree(gram_dir)
        gram_dir.mkdir(parents=True, exist_ok=True)
        (gram_dir / "EMPTY_CHUNK").write_text("empty\n", encoding="utf-8")
        return

    log.info(
        "Preparing %d clusters from %s (kmer_size=%d, max_nesting=%d, min_match_length=%d, threads=%d).",
        len(clusters),
        manifest,
        kmer_size,
        max_nesting,
        min_match_length,
        threads,
    )

    entries: list[tuple[str, str, str, int, int, Path]] = []
    for filename in clusters:
        msa_path = (alignments_dir / filename).resolve()
        if not msa_path.is_file():
            raise FileNotFoundError(f"Missing aligned cluster MSA: {msa_path}")
        cluster_name = Path(filename).stem
        ref_gene_id, ref_seq, msa_len = read_first_msa_record(msa_path)
        pad_len = compute_right_pad_length(len(ref_seq), msa_len)
        entries.append((cluster_name, ref_gene_id, ref_seq, msa_len, pad_len, msa_path))

    use_default_make_prg = max_nesting == 5 and min_match_length == 7
    temp_prg_dir_obj = None
    try:
        bed_target_paths: dict[str, Path] = {}
        if use_default_make_prg:
            for cluster_name, _, _, _, _, msa_path in entries:
                bed_target_paths[cluster_name] = msa_path
        else:
            temp_prg_dir_obj = tempfile.TemporaryDirectory(prefix="gramtools-prg-")
            tmp_dir = Path(temp_prg_dir_obj.name)
            work = [
                (str(msa_path), str(tmp_dir / f"{cluster_name}.prg"), max_nesting, min_match_length)
                for cluster_name, _, _, _, _, msa_path in entries
            ]
            log.info("Pre-building %d custom PRGs with non-default make_prg params.", len(work))
            if threads <= 1:
                for item in work:
                    _, out_bin = _build_custom_prg_worker(item)
                    bed_target_paths[Path(out_bin).stem] = Path(out_bin)
            else:
                with ProcessPoolExecutor(max_workers=min(threads, len(work))) as pool:
                    for _, out_bin in pool.map(_build_custom_prg_worker, work):
                        bed_target_paths[Path(out_bin).stem] = Path(out_bin)

        with (
            ref_fasta.open("w", encoding="utf-8") as ref_out,
            prgs_bed.open("w", encoding="utf-8") as bed_out,
            cluster_refs.open("w", encoding="utf-8") as map_out,
        ):
            map_out.write("cluster_name\tref_gene_id\tref_len\tmsa_len\tpad_len\n")
            for cluster_name, ref_gene_id, ref_seq, msa_len, pad_len, _ in entries:
                spacer = make_deterministic_spacer(cluster_name, pad_len)
                ref_out.write(f">{cluster_name}\n{ref_seq}{spacer}\n")
                bed_out.write(
                    f"{cluster_name}\t0\t{len(ref_seq)}\t{bed_target_paths[cluster_name]}\n"
                )
                map_out.write(
                    f"{cluster_name}\t{ref_gene_id}\t{len(ref_seq)}\t{msa_len}\t{pad_len}\n"
                )

        cmd = [
            "gramtools",
            "build",
            "--force",
            "-o",
            str(gram_dir),
            "--ref",
            str(ref_fasta),
            "--prgs_bed",
            str(prgs_bed),
            "--kmer_size",
            str(kmer_size),
            "--max_threads",
            str(threads),
        ]
        log.info("Running: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.stdout:
            log.info("gramtools build stdout:\n%s", result.stdout)
        if result.stderr:
            log.info("gramtools build stderr:\n%s", result.stderr)
        if result.returncode != 0:
            raise RuntimeError(
                f"gramtools build failed (exit {result.returncode}). See {log_file}\n"
                f"STDERR tail:\n{result.stderr[-2000:]}"
            )
        log.info("gramtools build finished successfully for %d clusters.", len(entries))
    finally:
        if temp_prg_dir_obj is not None:
            temp_prg_dir_obj.cleanup()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--alignments-dir", type=Path, required=True)
    parser.add_argument("--gram-dir", type=Path, required=True)
    parser.add_argument("--ref-fasta", type=Path, required=True)
    parser.add_argument("--prgs-bed", type=Path, required=True)
    parser.add_argument("--cluster-refs", type=Path, required=True)
    parser.add_argument("--kmer-size", type=int, default=10)
    parser.add_argument("--max-nesting", type=int, default=5)
    parser.add_argument("--min-match-length", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--log-file", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    ns = parse_args()
    try:
        build_chunk(
            manifest=ns.manifest,
            alignments_dir=ns.alignments_dir,
            gram_dir=ns.gram_dir,
            ref_fasta=ns.ref_fasta,
            prgs_bed=ns.prgs_bed,
            cluster_refs=ns.cluster_refs,
            kmer_size=ns.kmer_size,
            max_nesting=ns.max_nesting,
            min_match_length=ns.min_match_length,
            threads=ns.threads,
            log_file=ns.log_file,
        )
    except Exception:
        logging.exception("gramtools_build_chunk failed")
        sys.exit(1)
