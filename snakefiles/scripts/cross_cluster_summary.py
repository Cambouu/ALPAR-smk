"""Summarize species composition of joint CD-HIT protein clusters."""

from collections import Counter, defaultdict
from contextlib import suppress
import csv
import logging
from pathlib import Path
import re

with suppress(ImportError):
    from snakemake.script import snakemake

CLSTR_MEMBER_RE = re.compile(r"^\d+\t+\d+aa, >(?P<strain>[a-f0-9]+)_")


def summarize_clusters(
    clstr_file: Path,
    phenotype_files: list[Path],
    species_names: list[str],
    summary_tsv: Path,
    summary_txt: Path,
) -> dict[tuple[str, ...], int]:
    """Count species membership per CD-HIT cluster and write TSV + text summaries."""
    if len(phenotype_files) != len(species_names):
        raise ValueError("phenotype_files and species_names must have the same length.")

    strain_to_species: dict[str, str] = {}
    for species, pheno_path in zip(species_names, phenotype_files):
        with Path(pheno_path).open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle, delimiter="\t")
            next(reader, None)
            for row in reader:
                if not row:
                    continue
                checksum = row[0].strip()
                if checksum in strain_to_species and strain_to_species[checksum] != species:
                    raise ValueError(
                        f"Strain {checksum!r} appears in both {strain_to_species[checksum]} and {species}."
                    )
                strain_to_species[checksum] = species

    combo_cluster_counts: Counter[tuple[str, ...]] = Counter()
    combo_protein_counts: Counter[tuple[str, ...]] = Counter()
    total_clusters = 0
    total_proteins = 0
    unknown_proteins = 0

    summary_tsv = Path(summary_tsv)
    summary_txt = Path(summary_txt)
    summary_tsv.parent.mkdir(parents=True, exist_ok=True)
    summary_txt.parent.mkdir(parents=True, exist_ok=True)

    with (
        Path(clstr_file).open("r", encoding="utf-8") as infile,
        summary_tsv.open("w", encoding="utf-8", newline="\n") as tsv_out,
    ):
        tsv_out.write(
            "cluster_id\tn_proteins\tn_strains\tn_species\tspecies_set\t"
            + "\t".join(f"strains_{sp}" for sp in species_names)
            + "\n"
        )

        cluster_id = ""
        n_proteins = 0
        species_strains: dict[str, set[str]] = defaultdict(set)

        def flush() -> None:
            nonlocal total_clusters
            if not cluster_id:
                return
            total_clusters += 1
            present_species = tuple(sp for sp in species_names if species_strains[sp])
            combo_cluster_counts[present_species] += 1
            combo_protein_counts[present_species] += n_proteins
            total_strains = sum(len(species_strains[sp]) for sp in present_species)
            per_sp = "\t".join(str(len(species_strains[sp])) for sp in species_names)
            tsv_out.write(
                f"{cluster_id}\t{n_proteins}\t{total_strains}\t{len(present_species)}\t"
                f"{','.join(present_species)}\t{per_sp}\n"
            )

        for raw_line in infile:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                cluster_id = line[1:].replace(" ", "_")
                n_proteins = 0
                species_strains = defaultdict(set)
            else:
                n_proteins += 1
                total_proteins += 1
                match = CLSTR_MEMBER_RE.match(line)
                if not match:
                    unknown_proteins += 1
                    continue
                strain = match.group("strain")
                sp = strain_to_species.get(strain)
                if sp is None:
                    unknown_proteins += 1
                else:
                    species_strains[sp].add(strain)
        flush()

    shared_clusters = sum(c for combo, c in combo_cluster_counts.items() if len(combo) >= 2)
    shared_proteins = sum(p for combo, p in combo_protein_counts.items() if len(combo) >= 2)

    lines = [
        f"Total clusters: {total_clusters}",
        f"Total proteins: {total_proteins}",
        f"Unknown-strain proteins: {unknown_proteins}",
        f"Multi-species clusters (>=2 species): {shared_clusters} ({(100.0 * shared_clusters / total_clusters) if total_clusters else 0.0:.2f}%)",
        f"Proteins in multi-species clusters: {shared_proteins} ({(100.0 * shared_proteins / total_proteins) if total_proteins else 0.0:.2f}%)",
        "",
        "Breakdown by species combination:",
    ]
    for combo, count in sorted(combo_cluster_counts.items(), key=lambda item: (-len(item[0]), item[0])):
        label = ", ".join(combo) if combo else "(unknown)"
        prots = combo_protein_counts[combo]
        lines.append(f"  {label}: {count} clusters, {prots} proteins")

    summary_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(combo_cluster_counts)


if __name__ == "__main__":
    log_path = Path(snakemake.log[0])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_path),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    counts = summarize_clusters(
        clstr_file=Path(snakemake.input["clstr_file"]),
        phenotype_files=[Path(p) for p in snakemake.input["phenotype_files"]],
        species_names=list(snakemake.params["species_names"]),
        summary_tsv=Path(snakemake.output["summary_tsv"]),
        summary_txt=Path(snakemake.output["summary_txt"]),
    )
    logging.info("Cluster species summary written to %s and %s", snakemake.output["summary_tsv"], snakemake.output["summary_txt"])
    for combo, count in sorted(counts.items(), key=lambda item: (-len(item[0]), item[0])):
        logging.info("  %s: %d clusters", ",".join(combo) or "(unknown)", count)
