"""Pool per-species DataSAIL split tables for one cross-organism antibiotic group."""

from contextlib import suppress
import logging
from pathlib import Path

with suppress(ImportError):
    from snakemake.script import snakemake

VALID_CATEGORIES = frozenset({"train", "test"})


def pool_splits(
    split_files: list[Path],
    species_names: list[str],
    output_file: Path,
) -> dict[str, dict[str, int]]:
    """Concatenate per-species splits.tsv files, rejecting duplicate checksums."""
    if len(split_files) != len(species_names):
        raise ValueError(
            f"Mismatch between split_files ({len(split_files)}) and species_names ({len(species_names)})."
        )

    seen: dict[str, str] = {}
    rows: list[tuple[str, str]] = []
    counts: dict[str, dict[str, int]] = {}
    total_train = 0
    total_test = 0

    for species, split_path in zip(species_names, split_files):
        sp_counts = {"train": 0, "test": 0}
        with Path(split_path).open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 2 or parts[1] not in VALID_CATEGORIES:
                    raise ValueError(
                        f"{split_path}:{line_number}: expected '<checksum>\\t<train|test>', got {raw_line!r}"
                    )
                checksum, category = parts
                if checksum in seen:
                    raise ValueError(
                        f"Duplicate strain checksum {checksum!r} found in {species} "
                        f"(already seen in {seen[checksum]})."
                    )
                seen[checksum] = species
                rows.append((checksum, category))
                sp_counts[category] += 1
        counts[species] = sp_counts
        total_train += sp_counts["train"]
        total_test += sp_counts["test"]

    if total_train == 0 or total_test == 0:
        raise ValueError(
            f"Pooled split must contain both train and test strains (train={total_train}, test={total_test})."
        )

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as out_handle:
        for checksum, category in rows:
            out_handle.write(f"{checksum}\t{category}\n")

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
    counts = pool_splits(
        split_files=[Path(p) for p in snakemake.input["split_files"]],
        species_names=list(snakemake.params["species_names"]),
        output_file=Path(snakemake.output[0]),
    )
    for species, sp_counts in counts.items():
        logging.info("Pooled %s: train=%d, test=%d", species, sp_counts["train"], sp_counts["test"])
    logging.info(
        "Wrote pooled splits to %s (total train=%d, total test=%d)",
        snakemake.output[0],
        sum(c["train"] for c in counts.values()),
        sum(c["test"] for c in counts.values()),
    )
