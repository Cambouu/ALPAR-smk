"""Stratified random train/test split of the strains labelled for one antibiotic.

Every strain with a 0/1 label in the phenotype table is assigned to train or test
by sklearn's train_test_split, stratified by the label, with a fixed seed. This
is the "holdout" split of experiments/supervisor_params (the supervisor's way of
splitting) and the alternative to the DataSAIL cluster split.

The output has the format of datasail_runner's splits.tsv: one line per strain,
"<strain>\t<train|test>".
"""

import csv
from contextlib import suppress
from pathlib import Path

from sklearn.model_selection import train_test_split

with suppress(ImportError):
    from snakemake.script import snakemake


def load_labels(phenotype_table: Path, antibiotic: str) -> dict[str, int]:
    """Strain -> 0/1 label, in table order; strains without a label are left out."""
    with open(phenotype_table, newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        column = next(reader).index(antibiotic)
        return {
            row[0]: int(row[column].strip())
            for row in reader
            if row and row[column].strip() in ("0", "1")
        }


def stratified_split(labels: dict[str, int], test_size: float, seed: int) -> tuple[list[str], list[str]]:
    strains = list(labels)
    train, test = train_test_split(
        strains, test_size=test_size, random_state=seed,
        stratify=[labels[strain] for strain in strains],
    )
    return train, test


def write_splits(train: list[str], test: list[str], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as handle:
        for name, part in (("train", train), ("test", test)):
            for strain in part:
                handle.write(f"{strain}\t{name}\n")


def main(phenotype_table, antibiotic, test_size, seed, output, log) -> None:
    labels = load_labels(Path(phenotype_table), antibiotic)
    train, test = stratified_split(labels, float(test_size), int(seed))
    write_splits(train, test, Path(output))
    with open(log, "w") as handle:
        for name, part in (("train", train), ("test", test)):
            resistant = sum(labels[strain] for strain in part)
            handle.write(f"{name}: {len(part)} strains, {resistant} R, {len(part) - resistant} S\n")


if __name__ == "__main__":
    main(
        phenotype_table=snakemake.input.phenotype_table,
        antibiotic=snakemake.wildcards.antibiotic,
        test_size=snakemake.params.test_size,
        seed=snakemake.params.seed,
        output=snakemake.output[0],
        log=snakemake.log[0],
    )
