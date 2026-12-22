"""Build a pooled per-split phenotype table for one cross-organism antibiotic group."""

from contextlib import suppress
import csv
import logging
from pathlib import Path

with suppress(ImportError):
    from snakemake.script import snakemake


def pool_split_phenotypes(
    phenotype_files: list[Path],
    species_names: list[str],
    species_antibiotics: list[str],
    split_table: Path,
    antibiotic_group: str,
    split_category: str,
    output_file: Path,
) -> dict[str, dict[str, int]]:
    """Combine binary (0/1) labels for strains belonging to split_category across species."""
    if split_category not in ("train", "test"):
        raise ValueError(f"Invalid split_category {split_category!r}; expected 'train' or 'test'.")
    if not (len(phenotype_files) == len(species_names) == len(species_antibiotics)):
        raise ValueError("phenotype_files, species_names, and species_antibiotics must have the same length.")

    target_strains: list[str] = []
    with Path(split_table).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"{split_table}:{line_number}: invalid split row {raw_line!r}")
            checksum, category = parts
            if category == split_category:
                target_strains.append(checksum)

    target_set = set(target_strains)
    if not target_set:
        raise ValueError(f"No {split_category} strains found in {split_table}.")

    strain_labels: dict[str, tuple[str, int]] = {}
    counts: dict[str, dict[str, int]] = {}

    for species, drug, pheno_path in zip(species_names, species_antibiotics, phenotype_files):
        sp_counts = {"S": 0, "R": 0}
        with Path(pheno_path).open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle, delimiter="\t")
            headers = next(reader)
            if drug not in headers[1:]:
                raise ValueError(
                    f"Antibiotic {drug!r} not found in {pheno_path} columns {headers[1:]}"
                )
            drug_idx = headers.index(drug)
            for row in reader:
                if not row:
                    continue
                checksum = row[0].strip()
                if checksum not in target_set:
                    continue
                raw_label = row[drug_idx].strip() if len(row) > drug_idx else ""
                if raw_label not in ("0", "1"):
                    raise ValueError(
                        f"Strain {checksum!r} in {split_category} split of {species} "
                        f"has invalid label {raw_label!r} for {drug!r}."
                    )
                if checksum in strain_labels:
                    raise ValueError(
                        f"Duplicate strain {checksum!r} across phenotype tables "
                        f"({strain_labels[checksum][0]} and {species})."
                    )
                label = int(raw_label)
                strain_labels[checksum] = (species, label)
                sp_counts["R" if label == 1 else "S"] += 1
        counts[species] = sp_counts

    missing = sorted(target_set - set(strain_labels))
    if missing:
        raise ValueError(
            f"{len(missing)} {split_category} strains from {split_table} were not found "
            f"in any species phenotype table (examples: {missing[:5]})."
        )

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as out_handle:
        out_handle.write(f"checksum\t{antibiotic_group}\n")
        for checksum in target_strains:
            _, label = strain_labels[checksum]
            out_handle.write(f"{checksum}\t{label}\n")

    return counts


if __name__ == "__main__":
    log_path = Path(snakemake.log[0])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=str(log_path),
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    counts = pool_split_phenotypes(
        phenotype_files=[Path(p) for p in snakemake.input["phenotype_files"]],
        species_names=list(snakemake.params["species_names"]),
        species_antibiotics=list(snakemake.params["species_antibiotics"]),
        split_table=Path(snakemake.input["split_table"]),
        antibiotic_group=snakemake.wildcards["antibiotic"],
        split_category=snakemake.wildcards["split_category"],
        output_file=Path(snakemake.output[0]),
    )
    for species, sp_counts in counts.items():
        logging.info(
            "%s (%s %s): R=%d, S=%d",
            species,
            snakemake.wildcards["antibiotic"],
            snakemake.wildcards["split_category"],
            sp_counts["R"],
            sp_counts["S"],
        )
    logging.info(
        "Wrote pooled %s phenotype table to %s (total R=%d, S=%d)",
        snakemake.wildcards["split_category"],
        snakemake.output[0],
        sum(c["R"] for c in counts.values()),
        sum(c["S"] for c in counts.values()),
    )
