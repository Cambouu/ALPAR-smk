import csv
import itertools
import math
import pickle
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Annotated

import pandas as pd
import sklearn.metrics
import sklearn.model_selection
from sklearn import tree
from loguru import logger
from pydantic import BaseModel, Field, FilePath, NewPath, BeforeValidator

with suppress(ImportError):
    from snakemake.script import snakemake

from scripts._commons import force_new_file


class SnakemakeHandler(BaseModel):
    binary_table: FilePath = Field(
        description="Path to the binary table."
    )
    phenotype_file_path: FilePath = Field(
        description="Path to the phenotype file."
    )
    pyseer_output_raw: FilePath = Field(
        description="Path to the pyseer output file."
    )
    pyseer_output_sorted_cleaned: FilePath = Field(
        description="Path to the pyseer output sorted and cleaned file."
    )
    antibiotic: str = Field(
        description="Name of the antibiotic for which the decision tree will be created."
    )
    tree_result: NewPath = Field(
        description="Path to the decision tree result file."
    )
    tree_model: NewPath = Field(
        description="Path to the decision tree model file."
    )
    log_file: Annotated[NewPath, BeforeValidator(force_new_file)] = Field(
        description="Log file."
    )


def pyseer_plot_file_creator(input_file) -> pd.DataFrame:

    with open(input_file) as infile:
        lines = infile.readlines()

    rows = []
    for line in lines[1:]:
        splitted = line.split("\t")

        try:
            mut_position = int(
                splitted[0].strip().split(",")[0].strip("'"))

        except:
            mut_position = int(0)

        lrt_p_val = float(splitted[3].strip())

        log_val = -math.log(lrt_p_val) if lrt_p_val > 0 else float("inf")

        rows.append({
            "#CHR": 26,
            "SNP": splitted[0].strip(),
            "BP": mut_position,
            "minLOG10(P)": log_val,
            "log10(p)": log_val,
            "r^2": 0,
        })

    return pd.DataFrame(rows)

def output_file_writer(outfile, y_test, y_hat, cls=None, best_c=None):

    with open(outfile, "w") as ofile:

        if best_c:
            ofile.write("C: " + str(best_c))
            ofile.write("\n")

        try:
            # Accuracy metrics
            acc = sklearn.metrics.accuracy_score(y_test, y_hat)
            bal_acc = sklearn.metrics.balanced_accuracy_score(y_test, y_hat)
            mcc = sklearn.metrics.matthews_corrcoef(y_test, y_hat)
            f1 = sklearn.metrics.f1_score(y_test, y_hat, average='binary')
            precision = sklearn.metrics.precision_score(y_test, y_hat, average='binary')
            recall = sklearn.metrics.recall_score(y_test, y_hat, average='binary')
            
            ofile.write(f"Accuracy score: {acc}\n")
            ofile.write(f"Balanced Accuracy score: {bal_acc}\n")
            ofile.write(f"Matthews correlation coefficient: {mcc}\n")
            ofile.write(f"F1 score binary: {f1}\n")
            ofile.write(f"Precision score: {precision}\n")
            ofile.write(f"Recall score: {recall}\n")
            
            # Confusion Matrix
            cm = sklearn.metrics.confusion_matrix(y_test, y_hat)
            ofile.write(f"Confusion matrix:\n{cm}\n")
            
            # Additional metrics
            try:
                roc_auc = sklearn.metrics.roc_auc_score(y_test, y_hat)
                ofile.write(f"ROC AUC Score: {roc_auc}\n")
            except:
                pass

            ofile.write(f"Brier score loss: {sklearn.metrics.brier_score_loss(y_test, y_hat)}\n")
            ofile.write(f"Jaccard score: {sklearn.metrics.jaccard_score(y_test, y_hat)}\n")
            ofile.write(f"Log loss: {sklearn.metrics.log_loss(y_test, y_hat)}\n")

        except ValueError as e:
            ofile.write(f"Error calculating metrics: {e}\n")


def write_top_mutations_table(
    binary_table: Path | str,
    top_gwas_results: list[str],
    output_file: Path | str,
) -> tuple[int, int]:
    """Filter a long-format (strain, mutation, 0/1) or wide-format binary mutation table
    down to `top_gwas_results` and write a wide Strain x Mutation TSV."""
    ordered_features = list(dict.fromkeys(top_gwas_results))
    top_set = set(ordered_features)

    with open(binary_table, "r", encoding="utf-8") as infile:
        reader = csv.reader(infile, delimiter="\t")
        first_row = next((row for row in reader if row), None)
        if first_row is None:
            raise ValueError(f"Binary mutation table is empty: {binary_table}")

        is_long_format = len(first_row) == 3 and first_row[2].strip() in {"0", "1", "2"}

        with open(output_file, "w", encoding="utf-8", newline="") as outfile:
            writer = csv.writer(outfile, delimiter="\t", lineterminator="\n")
            if is_long_format:
                strains: dict[str, None] = {}
                hits: dict[str, set[str]] = {}
                for row in itertools.chain([first_row], reader):
                    if len(row) < 3:
                        continue
                    strain, mutation, val = row[0], row[1], row[2].strip()
                    strains[strain] = None
                    if mutation in top_set and val == "1":
                        hits.setdefault(strain, set()).add(mutation)

                writer.writerow(["Strain", *ordered_features])
                for strain in strains:
                    strain_muts = hits.get(strain, ())
                    writer.writerow([
                        strain,
                        *("1" if mut in strain_muts else "0" for mut in ordered_features),
                    ])
                return len(strains), len(ordered_features)

            keep = [(idx, name) for idx, name in enumerate(first_row[1:], start=1) if name in top_set]
            writer.writerow(["Strain", *(name for _, name in keep)])
            n_strains = 0
            for row in reader:
                if not row:
                    continue
                writer.writerow([row[0], *(row[idx] for idx, _ in keep)])
                n_strains += 1
            return n_strains, len(keep)


def decision_tree(
        binary_mutation_table,
        phenotype_table,
        antibiotic,
        random_seed,
        test_size,
        tree_result: FilePath,
        tree_model: FilePath,
        stratify: bool = True
):

    genotype_df = pd.read_csv(binary_mutation_table,
                              sep="\t", index_col=0, header=0)
    phenotype_df = pd.read_csv(
        phenotype_table, sep="\t", index_col=0, header=0)

    genotype_df.index = genotype_df.index.astype(str)
    phenotype_df.index = phenotype_df.index.astype(str)

    # Align rows to genotype strains and drop uninformative phenotypes
    # (empty/NaN in ALPAR-smk, or code 2 in legacy upstream tables).
    phenotype_df = phenotype_df.reindex(genotype_df.index)
    labels = phenotype_df[antibiotic]
    valid_mask = labels.notna() & ~labels.astype(str).str.strip().isin({"2", "2.0", ""})
    genotype_df = genotype_df.loc[valid_mask]
    phenotype_df = phenotype_df.loc[valid_mask]

    if genotype_df.shape[1] == 0:
        raise ValueError("No matching significant mutations found in binary table.")

    X = genotype_df.to_numpy(dtype=int)
    y = phenotype_df[antibiotic].to_numpy(dtype=float)
    if stratify:
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
            X, y, random_state=random_seed, test_size=float(test_size), stratify=y)
    else:
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
            X, y, random_state=random_seed, test_size=float(test_size))
    
    clf = tree.DecisionTreeClassifier(random_state=random_seed)
    clf = clf.fit(X_train, y_train)

    y_hat = clf.predict(X_test)

    output_file_writer(tree_result, y_test, y_hat, clf)
    with open(tree_model, 'wb') as model_file:
        pickle.dump(clf, model_file)


@logger.catch(reraise=True)
def main(handler: SnakemakeHandler):

    with open(handler.pyseer_output_raw, 'r') as raw_gwas_file:
        lines = raw_gwas_file.readlines()
        threshold_denominator = len(lines)-1

    bonferini_adjusted_threshold = 0.05 / threshold_denominator
    threshold = -(math.log(bonferini_adjusted_threshold))

    df = pyseer_plot_file_creator(handler.pyseer_output_sorted_cleaned)
    top_gwas_results = df.loc[df['minLOG10(P)'] > threshold, 'SNP'].tolist()

    # We need at least 2 features for decision trees
    if len(top_gwas_results) < 2:
        logger.warning(f"No significant SNPs found for {handler.pyseer_output_sorted_cleaned}")
        logger.info("Decision tree will not be generated for this antibiotic")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_table = Path(tmpdir) / "gwas_top_results.tsv"
        write_top_mutations_table(handler.binary_table, top_gwas_results, temp_table)
        decision_tree(
            binary_mutation_table = temp_table,
            phenotype_table = handler.phenotype_file_path,
            antibiotic = handler.antibiotic,
            random_seed = 42,
            test_size = 0.2,
            tree_result = handler.tree_result,
            tree_model = handler.tree_model
        )


if __name__ == "__main__":
    handler = SnakemakeHandler(
        binary_table=snakemake.input['binary_table'],
        phenotype_file_path=snakemake.input['phenotype_file'],
        pyseer_output_raw=snakemake.input['pyseer_output_raw'],
        pyseer_output_sorted_cleaned=snakemake.input['pyseer_output_sorted_cleaned'],
        antibiotic=snakemake.params['antibiotic'],
        tree_result=snakemake.output['tree_result'],
        tree_model=snakemake.output['tree_model'],
        log_file=snakemake.log[0]
    )
    logger.remove()
    logger.add(handler.log_file, backtrace=True, diagnose=True, enqueue=True)
    main(handler)
