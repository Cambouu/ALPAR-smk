import csv
import itertools
import math
import os
import pickle
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Literal, cast

import numpy as np
import pandas as pd
import sklearn.metrics
import xgboost as xgb
from loguru import logger
from pydantic import BaseModel, FilePath, NewPath, BeforeValidator, PositiveInt, Field, computed_field
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import matthews_corrcoef, make_scorer, accuracy_score, f1_score, roc_auc_score
from sklearn.utils import Bunch


with suppress(ImportError):
    from snakemake.script import snakemake

from scripts._commons import force_new_file
from scripts.feature_cells import cell_value, empty_is_missing

class SnakemakeHandler(BaseModel):
    # Input paths
    binary_mutation_table: FilePath
    phenotype_table: FilePath
    train: FilePath
    test: FilePath
    # Output paths
    best_params: NewPath
    model_file: NewPath
    result: NewPath
    fia: NewPath
    # Other paths
    log_file: Annotated[NewPath, BeforeValidator(force_new_file)]

    # Resource allocation
    threads: PositiveInt = 1
    mem_mb: PositiveInt = 1000

    # Parameters
    antibiotic: str
    random_seed: int = 42
    cv_split: PositiveInt = 4
    model_type: Literal["rf", "svm", "gb", "histgb", "xgb", "lr"] = "xgb"
    feature_importance_analysis: bool = False
    save_model: bool = False
    resampling_strategy: Literal["cv", "holdout"] = "cv"
    custom_scorer: Literal["MCC", "accuracy", "f1", "roc_auc"] = "MCC"
    fia_repeats: PositiveInt = 5
    n_estimators: PositiveInt = 100
    max_depth: PositiveInt = 2
    min_samples_leaf: PositiveInt = 1
    min_samples_split: PositiveInt = 2
    kernel: Literal["linear", "poly", "rbf", "sigmoid", "precomputed"] = "linear"
    optimization: bool = False
    validation: list[str] = Field(default_factory=list)
    feature_importance_analysis_strategy: Literal["gini", "permutation_importance", "absolute_feature_weights"] = "gini"
    # Features written to the FIA file; -1 writes every feature with importance > 0.
    important_feature_limit: Annotated[int, Field(ge=-1)] = -1
    param_grid_size: Literal["small", "medium", "large"] = "small"
    # Low-memory mode trains every grid point as a classifier. The GridSearchCV
    # branch refits XGBoost with xgb.train, which drops the binary objective
    # (regression) and uses n_estimators (100) rounds.
    param_grid_low_memory_mode: bool = True
    device: Literal["cpu", "gpu", "cuda"] = "cpu"
    parameter_search_strategy: Literal["grid_search", "random_search"] = "grid_search"
    parameter_search_n_iter: PositiveInt = 20
    parallel_fits: PositiveInt = 1

    @computed_field
    @property
    def mem_gb(self) -> float:
        """Expose the MB allocation in GB for the existing ML memory checks."""
        return self.mem_mb / 1000

    def read_split(self) -> tuple[list[str], list[str]]:
        """Require both ID lists so a missing split cannot turn into a random holdout."""
        with self.train.open() as f:
            train = [line.strip() for line in f if line.strip()]
        with self.test.open() as f:
            test = [line.strip() for line in f if line.strip()]

        if not train or not test:
            raise ValueError("DataSAIL train and test lists must both be non-empty.")
        return train, test


def output_file_writer(outfile, y_test, y_hat, cls=None, best_c=None):
    import sklearn.metrics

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

def parameter_sampler(param_grid_dict, n_iter=10, random_state=None):
    rng = secrets.SystemRandom()
    keys = list(param_grid_dict.keys())
    samples = []
    seen = set()
    attempts = 0
    max_attempts = max(1000, n_iter * 50)
    while len(samples) < n_iter and attempts < max_attempts:
        attempts += 1
        s = {}
        for k in keys:
            vals = param_grid_dict[k]
            if callable(vals):
                try:
                    s[k] = vals(rng)
                except TypeError:
                    s[k] = vals()
            elif isinstance(vals, (str, bytes)):
                s[k] = vals
            else:
                vals_list = list(vals)
                s[k] = rng.choice(vals_list)
        key = tuple(sorted(s.items()))
        if key not in seen:
            seen.add(key)
            samples.append(s)
    return samples

def load_valid_phenotypes(
    phenotype_table: str | Path,
    antibiotic: str,
) -> tuple[dict[str, float], int, list[str]]:
    """Load strain phenotypes for one antibiotic, skipping missing and code-2 labels."""
    with open(phenotype_table, 'r', encoding='utf-8') as file:
        reader = csv.reader(file, delimiter='\t')
        headers = next(reader)
        if antibiotic not in headers[1:]:
            raise ValueError(
                f"Antibiotic '{antibiotic}' not found in phenotype table columns: {headers[1:]}"
            )
        antibiotic_index = headers.index(antibiotic) - 1
        raw_phenotype_data = {rows[0]: rows[1:] for rows in reader if rows}

    valid_phenotypes: dict[str, float] = {}
    strains_to_be_skipped: list[str] = []
    for strain, phenotypes in raw_phenotype_data.items():
        raw_value = phenotypes[antibiotic_index] if len(phenotypes) > antibiotic_index else None
        text = "" if raw_value is None else raw_value.strip()
        if not text or text == "2":
            strains_to_be_skipped.append(strain)
            continue
        try:
            numeric = float(text)
        except ValueError:
            strains_to_be_skipped.append(strain)
            continue
        if not math.isfinite(numeric):
            strains_to_be_skipped.append(strain)
            continue
        valid_phenotypes[strain] = numeric

    return valid_phenotypes, len(raw_phenotype_data), strains_to_be_skipped


def load_aligned_genotypes(
    binary_mutation_table: str | Path,
    valid_phenotypes: dict[str, float],
    keep_missing: bool,
) -> tuple[list[str], dict[str, int], np.ndarray, np.ndarray, dict[str, int]]:
    """Stream only strains present in valid_phenotypes and return aligned X, y arrays.

    Filtering during the read keeps row indices strictly aligned with phenotypes even
    when binary_mutation_table contains strains from other species, and avoids
    allocating memory for unused rows. Empty panproteome log-odds cells remain NaN
    when keep_missing is True, including entire columns that are missing for this
    species.
    """
    total_table_strains = 0
    n_strains = 0
    with open(binary_mutation_table, 'rb') as file:
        next(file, None)
        for raw_line in file:
            if not raw_line or raw_line in (b'\n', b'\r\n'):
                continue
            total_table_strains += 1
            strain = raw_line.split(b'\t', 1)[0].decode('utf-8', errors='replace').rstrip('\r\n')
            if strain in valid_phenotypes:
                n_strains += 1

    with open(binary_mutation_table, 'r', newline='\n') as file:
        headers = next(file).rstrip('\r\n').split('\t')
        feature_names = headers[1:]
        n_features = len(feature_names)
        zero_fill = np.fromiter(
            (not (keep_missing and empty_is_missing(name)) for name in feature_names),
            dtype=bool, count=n_features,
        )
        genotype_matrix = np.zeros((n_strains, n_features), dtype=np.float32)
        genotype_data: dict[str, int] = {}
        missing_cells = 0
        all_missing = ~zero_fill.copy()
        row_index = 0
        for line in file:
            if not line or line in ('\n', '\r\n'):
                continue
            rows = line.rstrip('\n').split('\t')
            strain = rows[0].rstrip('\r')
            if strain not in valid_phenotypes:
                continue
            genotype_data[strain] = row_index
            values = np.fromiter(map(cell_value, rows[1:]), dtype=np.float32, count=n_features)
            empty = np.isnan(values)
            values[empty & zero_fill] = 0.0
            missing_mask = empty & ~zero_fill
            missing_cells += int(np.count_nonzero(missing_mask))
            all_missing &= missing_mask
            genotype_matrix[row_index] = values
            row_index += 1

    if row_index != n_strains:
        genotype_matrix = genotype_matrix[:row_index]

    phenotype_array = np.array(
        [valid_phenotypes[strain] for strain in genotype_data],
        dtype=float,
    )
    all_missing_columns = int(np.count_nonzero(all_missing)) if row_index > 0 else 0
    stats = {
        "total_table_strains": total_table_strains,
        "missing_columns": int(np.count_nonzero(~zero_fill)),
        "missing_cells": missing_cells,
        "all_missing_columns": all_missing_columns,
    }
    return feature_names, genotype_data, genotype_matrix, phenotype_array, stats


@logger.catch(reraise=True)
def main(handler: SnakemakeHandler):
    output_file = handler.best_params
    binary_mutation_table = handler.binary_mutation_table
    phenotype_table = handler.phenotype_table
    antibiotic = handler.antibiotic
    random_seed = handler.random_seed
    cv_split = handler.cv_split
    n_jobs = handler.threads
    ram = handler.mem_gb
    model_type = handler.model_type
    feature_importance_analysis = handler.feature_importance_analysis
    save_model = handler.save_model
    resampling_strategy = handler.resampling_strategy
    custom_scorer = handler.custom_scorer
    fia_repeats = handler.fia_repeats
    n_estimators = handler.n_estimators
    max_depth = handler.max_depth
    min_samples_leaf = handler.min_samples_leaf
    min_samples_split = handler.min_samples_split
    kernel = handler.kernel
    optimization = handler.optimization
    validation = handler.validation
    feature_importance_analysis_strategy = handler.feature_importance_analysis_strategy
    important_feature_limit = handler.important_feature_limit
    param_grid_size = handler.param_grid_size
    param_grid_low_memory_mode = handler.param_grid_low_memory_mode
    device = handler.device
    parameter_search_strategy = handler.parameter_search_strategy
    parameter_search_n_iter = handler.parameter_search_n_iter

    train, test = handler.read_split()
    logger.info(
        f"Loaded split definitions: train={len(train)} strains, test={len(test)} strains, validation={len(validation)} strains"
    )

    best_y_hat = None

    # Check if binary_mutation_table size in GB > ram / 100 and if it is XGB, activate low memory mode, otherwise parameter grid search will kill the process
    binary_mutation_table_size = os.path.getsize(binary_mutation_table) / (1024 ** 3)  # Size in GB
    logger.info(
        f"Input genotype table size={binary_mutation_table_size:.3f} GB; RAM budget={ram} GB; model_type={model_type}"
    )
    if binary_mutation_table_size > ram / 100 and model_type == "xgb":
        param_grid_low_memory_mode = True
        logger.warning("Activated param_grid_low_memory_mode for XGBoost due to input table size.")

    # Load and filter phenotype data first so genotype loading keeps only strains
    # with valid labels for this antibiotic and species. This guarantees 1:1 row
    # alignment even when binary_mutation_table contains rows from other species.
    valid_phenotypes, total_phenotype_strains, strains_to_be_skipped = load_valid_phenotypes(
        phenotype_table, antibiotic
    )
    logger.info(
        f"Loaded phenotype table with {total_phenotype_strains} strains; "
        f"valid labels for '{antibiotic}': {len(valid_phenotypes)}, "
        f"skipped (missing/code-2): {len(strains_to_be_skipped)}"
    )
    if strains_to_be_skipped:
        logger.debug(
            f"Example skipped strains (up to 10): {', '.join(strains_to_be_skipped[:10])}"
        )

    # Load genotype data straight into a float32 matrix. The table can have
    # millions of feature columns, and a dict of Python lists of strings and floats
    # needed an order of magnitude more memory. XGBoost and sklearn tree models
    # use float32 internally, so model results are unchanged.
    # Empty cells are 0 (SNP and GPA list present features only), except in
    # panproteome log-odds columns, where they are missing values (NaN): the
    # strain lacks the gene or matched no scored path (feature_cells.py).
    # XGBoost treats NaN as missing; other model types get 0 there as before.
    keep_missing = model_type == "xgb"
    feature_names, strain_to_index, genotype_array, phenotype_array, load_stats = load_aligned_genotypes(
        binary_mutation_table, valid_phenotypes, keep_missing=keep_missing
    )
    logger.info(
        f"Loaded genotype table: {len(strain_to_index)}/{load_stats['total_table_strains']} strains retained "
        f"after phenotype intersection, {len(feature_names)} features; "
        f"{load_stats['missing_columns']} columns keep empty cells as missing "
        f"({load_stats['missing_cells']} cells, {load_stats['all_missing_columns']} all-missing columns)"
    )
    logger.info(
        f"Prepared arrays: genotype_array shape={genotype_array.shape}, phenotype_array shape={phenotype_array.shape}"
    )

    if validation:
        logger.info("Using explicit train/test/validation strain lists.")
        X_train = []
        y_train = []
        X_test = []
        y_test = []
        X_validation = []
        y_validation = []

        train_strains_to_be_used = []
        test_strains_to_be_used = []
        validation_strains_to_be_used = []

        for train_strain in train:
            if train_strain in strain_to_index:
                train_strains_to_be_used.append(train_strain)
                idx = strain_to_index[train_strain]
                X_train.append(genotype_array[idx])  # Append the list of genotypes using the index
                y_train.append(phenotype_array[idx])  # Append the phenotype value using the index

        for test_strain in test:
            if test_strain in strain_to_index:
                test_strains_to_be_used.append(test_strain)
                idx = strain_to_index[test_strain]
                X_test.append(genotype_array[idx])  # Append the list of genotypes using the index
                y_test.append(phenotype_array[idx])  # Append the phenotype value using the index
        
        for validation_strain in validation:
            if validation_strain in strain_to_index:
                validation_strains_to_be_used.append(validation_strain)
                idx = strain_to_index[validation_strain]
                X_validation.append(genotype_array[idx])  # Append the list of genotypes using the index
                y_validation.append(phenotype_array[idx])  # Append the phenotype value using the index

        # Convert lists to numpy arrays
        X_train = np.array(X_train, dtype=np.float32)
        y_train = np.array(y_train, dtype=float)
        X_test = np.array(X_test, dtype=np.float32)
        y_test = np.array(y_test, dtype=float)
        X_validation = np.array(X_validation, dtype=np.float32)
        y_validation = np.array(y_validation, dtype=float)
        logger.info(
            "Explicit split complete: "
            f"train={X_train.shape}, test={X_test.shape}, validation={X_validation.shape}"
        )
        logger.info(
            "Mapped strain counts: "
            f"train={len(train_strains_to_be_used)}/{len(train)}, "
            f"test={len(test_strains_to_be_used)}/{len(test)}, "
            f"validation={len(validation_strains_to_be_used)}/{len(validation)}"
        )

    else:
        logger.info("Using explicit train/test strain lists.")
        X_train = []
        y_train = []
        X_test = []
        y_test = []

        train_strains_to_be_used = []
        test_strains_to_be_used = []

        for train_strain in train:
            if train_strain in strain_to_index:
                train_strains_to_be_used.append(train_strain)
                idx = strain_to_index[train_strain]
                X_train.append(genotype_array[idx])  # Append the list of genotypes using the index
                y_train.append(phenotype_array[idx])  # Append the phenotype value using the index

        for test_strain in test:
            if test_strain in strain_to_index:
                test_strains_to_be_used.append(test_strain)
                idx = strain_to_index[test_strain]
                X_test.append(genotype_array[idx])  # Append the list of genotypes using the index
                y_test.append(phenotype_array[idx])  # Append the phenotype value using the index

        # Convert lists to numpy arrays
        X_train = np.array(X_train, dtype=np.float32)
        y_train = np.array(y_train, dtype=float)
        X_test = np.array(X_test, dtype=np.float32)
        y_test = np.array(y_test, dtype=float)
        logger.info(f"Explicit split complete: train={X_train.shape}, test={X_test.shape}")
        logger.info(
            f"Mapped strain counts: train={len(train_strains_to_be_used)}/{len(train)}, test={len(test_strains_to_be_used)}/{len(test)}"
        )

    if X_train.shape[0] == 0 or X_test.shape[0] == 0:
        raise ValueError(
            f"Empty split after aligning genotype and phenotype tables: "
            f"train={X_train.shape[0]}, test={X_test.shape[0]}."
        )

    
    mcc_scorer = make_scorer(matthews_corrcoef)
    accuracy_scorer = make_scorer(accuracy_score)
    f1_scorer = make_scorer(f1_score)
    roc_auc_scorer = make_scorer(roc_auc_score)

    if custom_scorer == "MCC":
        selected_scorer = mcc_scorer
        scoring_function = matthews_corrcoef
    elif custom_scorer == "accuracy":
        selected_scorer = accuracy_scorer
        scoring_function = accuracy_score
    elif custom_scorer == "f1":
        selected_scorer = f1_scorer
        scoring_function = f1_score
    elif custom_scorer == "roc_auc":
        selected_scorer = roc_auc_scorer
        scoring_function = roc_auc_score

    logger.info(
        "Model run configuration: "
        f"model_type={model_type}, parameter_search_strategy={parameter_search_strategy}, "
        f"resampling_strategy={resampling_strategy}, custom_scorer={custom_scorer}, "
        f"param_grid_size={param_grid_size}, low_memory_mode={param_grid_low_memory_mode}"
    )

    if model_type == "rf":
        logger.info("Starting RandomForest pipeline")

        if param_grid_size == "small":
            param_grid = {
                'max_depth': [3, 6, 9],                             
                'min_samples_leaf': [1],  
                'min_samples_split': [2],              
                'n_estimators': [500, 1000],
                "max_features": [0.5]     
            }
        elif param_grid_size == "medium":
            param_grid = {
                'max_depth': [3, 5, 7, 9],
                'min_samples_leaf': [1, 5, 10],
                'min_samples_split': [2, 4, 6],
                'n_estimators': [50, 100, 200],
                "max_features": [0.5, 0.7]     
            }
        else:
            param_grid = {
                'max_depth': [3, 5, 7, 9, 11, 13, 15, 17],
                'min_samples_leaf': [1, 3, 5, 7, 9, 11],
                'min_samples_split': [2, 4, 6, 8, 10],
                'n_estimators': [10, 50, 100, 200, 500],
                "max_features": [0.3, 0.5, 0.7]     
            }
        
        if parameter_search_strategy == "random_search":
            logger.info(f"RF random_search enabled with n_iter={parameter_search_n_iter}")
            best_result = -1
            sampled_params = parameter_sampler(param_grid, n_iter=parameter_search_n_iter)
            logger.info(f"RF sampled {len(sampled_params)} unique parameter combinations")
            for parameter_sample in sampled_params:
                rf_cls = RandomForestClassifier(class_weight={0: sum(y_train), 1: len( y_train) - sum(y_train)}, n_estimators=parameter_sample['n_estimators'], max_depth=parameter_sample['max_depth'], min_samples_leaf=parameter_sample['min_samples_leaf'], min_samples_split=parameter_sample['min_samples_split'], max_features=parameter_sample['max_features']
                )
                rf_cls.fit(X_train, y_train)
                y_hat = rf_cls.predict(X_test)
                current_score = scoring_function(y_test, y_hat)

                if current_score > best_result:
                    best_result = current_score
                    bst = rf_cls
                    logger.info(f"RF new best {custom_scorer}={best_result}")
                    with open(output_file, "w") as param_file:
                        param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_result}\n")
                        param_file.write(f"Parameters: max_depth={parameter_sample['max_depth']}, min_samples_leaf={parameter_sample['min_samples_leaf']}, min_samples_split={parameter_sample['min_samples_split']}, n_estimators={parameter_sample['n_estimators']}, max_features={parameter_sample['max_features']}\n")
                        best_y_hat = y_hat
        else:
            if param_grid_low_memory_mode:
                logger.info("RF low-memory exhaustive search enabled")
                best_result = -1
                sorted_importances = {}
                for temp_max_depth in param_grid['max_depth']:
                    for temp_min_samples_leaf in param_grid['min_samples_leaf']:
                        for temp_min_samples_split in param_grid['min_samples_split']:
                            for temp_n_estimators in param_grid['n_estimators']:
                                for temp_max_features in param_grid['max_features']:
                                    # Initialize the Random Forest classifier with each parameter
                                    rf_cls = RandomForestClassifier(class_weight={0: sum(y_train), 1: len( y_train) - sum(y_train)}, n_estimators=temp_n_estimators, max_depth=temp_max_depth, min_samples_leaf=temp_min_samples_leaf, min_samples_split=temp_min_samples_split, max_features=temp_max_features
                                    )
                                    logger.info(f"Training model with parameters: max_depth={temp_max_depth}, min_samples_leaf={temp_min_samples_leaf}, min_samples_split={temp_min_samples_split}, n_estimators={temp_n_estimators}, max_features={temp_max_features}")
                                    rf_cls.fit(X_train, y_train)
                                    y_hat = rf_cls.predict(X_test)
                                    current_score = scoring_function(y_test, y_hat)

                                    if current_score > best_result:
                                        best_result = current_score
                                        bst = rf_cls
                                        logger.info(f"RF new best {custom_scorer}={best_result}")
                                        with open(output_file, "w") as param_file:
                                            param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_result}\n")
                                            param_file.write(f"Parameters: max_depth={temp_max_depth}, min_samples_leaf={temp_min_samples_leaf}, min_samples_split={temp_min_samples_split}, n_estimators={temp_n_estimators}, max_features={temp_max_features}\n")
                                            best_y_hat = y_hat
            else:
                logger.info("RF GridSearchCV/default branch enabled")
                rf_cls = RandomForestClassifier(class_weight={0: sum(y_train), 1: len(
                    y_train) - sum(y_train)}, n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf, min_samples_split=min_samples_split)
                
                if resampling_strategy == "cv":
                    if custom_scorer == "MCC":
                        scorer = "matthews_corrcoef"

                    grid_search = GridSearchCV(
                        rf_cls, param_grid, cv=cv_split, scoring=scorer)
                    grid_search.fit(X_train, y_train)
                    logger.info(f"RF GridSearchCV best params: {grid_search.best_params_}")

                    y_hat = grid_search.predict(X_test)

                else:

                    rf_cls.fit(X_train, y_train)
                    y_hat = rf_cls.predict(X_test)

    elif model_type == "xgb":
        logger.info("Starting XGBoost pipeline")


        if param_grid_size == "small":
            param_grid = {
                'max_depth': [3, 6, 9],           
                'min_child_weight': [1, 5],      
                'subsample': [0.8],               
                'colsample_bytree': [0.8],         
                'eta': [0.01, 0.05, 0.1],         
                'n_estimators': [500, 1000]       
            }
        elif param_grid_size == "medium":
            param_grid = {
                'max_depth': [3, 5, 7, 9],
                'min_child_weight': [1, 3, 5],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0],
                'eta': [0.01, 0.1, 0.2],
                'n_estimators': [50, 100, 200]
            }
        else:
            param_grid = {
                'max_depth': [3, 5, 7, 9, 11, 13, 15, 17],
                'min_child_weight': [1, 3, 5, 7, 9],
                'subsample': [0.4, 0.6, 0.8, 1.0],
                'colsample_bytree': [0.4, 0.6, 0.8, 1.0],
                'eta': [0.01, 0.05, 0.1, 0.2],
                'n_estimators': [10, 50, 100, 200, 500]
            }

        best_result = -1

        if parameter_search_strategy == "random_search":
            logger.info(f"XGB random_search enabled with n_iter={parameter_search_n_iter}")
            sampled_params = parameter_sampler(param_grid, n_iter=parameter_search_n_iter)
            logger.info(f"XGB sampled {len(sampled_params)} unique parameter combinations")
            for parameter_sample in sampled_params:
                # Initialize the XGBoost classifier with each parameter
                xgb_model = xgb.XGBClassifier(
                    objective='binary:logistic',
                    eval_metric='logloss',
                    seed=random_seed,
                    device=device,
                    n_jobs=n_jobs,
                    max_depth=parameter_sample['max_depth'],
                    min_child_weight=parameter_sample['min_child_weight'],
                    subsample=parameter_sample['subsample'],
                    colsample_bytree=parameter_sample['colsample_bytree'],
                    learning_rate=parameter_sample['eta'],
                    n_estimators=parameter_sample['n_estimators']
                )
                xgb_model.fit(X_train, y_train)
                y_hat = xgb_model.predict(X_test)
                current_score = selected_scorer(y_test, y_hat)

                if current_score > best_result:
                    best_result = current_score
                    bst = xgb_model
                    logger.info(f"XGB new best {custom_scorer}={best_result}")
                    with open(output_file, "w") as param_file:
                        param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_result}\n")
                        param_file.write(f"Parameters: max_depth={parameter_sample['max_depth']}, min_child_weight={parameter_sample['min_child_weight']}, subsample={parameter_sample['subsample']}, colsample_bytree={parameter_sample['colsample_bytree']}, eta={parameter_sample['eta']}, n_estimators={parameter_sample['n_estimators']}\n")
                    best_y_hat = y_hat

        else:
            if param_grid_low_memory_mode:
                logger.info("XGB low-memory exhaustive search enabled")
                # Same order as nested loops over the grid; ties keep the earliest combination.
                combinations = list(itertools.product(
                    param_grid['max_depth'], param_grid['min_child_weight'], param_grid['subsample'],
                    param_grid['colsample_bytree'], param_grid['eta'], param_grid['n_estimators'],
                ))
                total_number_of_parameter_combinations = len(combinations)
                logger.info(f"XGBoost: Total number of parameter combinations to be evaluated: {total_number_of_parameter_combinations}")
                # A single fit keeps only a few of the job's cores busy, so several
                # fits run at once on threads that share X_train. XGBoost releases
                # the GIL while training.
                parallel_fits = max(1, min(handler.parallel_fits, n_jobs, total_number_of_parameter_combinations))
                fit_threads = max(1, n_jobs // parallel_fits)
                logger.info(f"XGBoost: {parallel_fits} parallel fits with {fit_threads} threads each")

                def fit_combination(combination):
                    temp_max_depth, temp_min_child_weight, temp_subsample, temp_colsample_bytree, temp_eta, temp_n_estimators = combination
                    xgb_model = xgb.XGBClassifier(
                        objective='binary:logistic',
                        eval_metric='logloss',
                        seed=random_seed,
                        device=device,
                        n_jobs=fit_threads,
                        max_depth=temp_max_depth,
                        min_child_weight=temp_min_child_weight,
                        subsample=temp_subsample,
                        colsample_bytree=temp_colsample_bytree,
                        learning_rate=temp_eta,
                        n_estimators=temp_n_estimators
                    )
                    xgb_model.fit(X_train, y_train)
                    return xgb_model, xgb_model.predict(X_test)

                with ThreadPoolExecutor(parallel_fits) as pool:
                    # map yields results in grid order, so selection matches the sequential loop.
                    results = pool.map(fit_combination, combinations)
                    for current_number_of_processed_combinations, (combination, (xgb_model, y_hat)) in enumerate(zip(combinations, results)):
                        temp_max_depth, temp_min_child_weight, temp_subsample, temp_colsample_bytree, temp_eta, temp_n_estimators = combination
                        logger.debug(f"Trained model {current_number_of_processed_combinations + 1} / {total_number_of_parameter_combinations}")
                        current_score = scoring_function(y_test, y_hat)

                        if current_score > best_result:
                            best_result = current_score
                            bst = xgb_model
                            logger.info(f"XGB new best {custom_scorer}={best_result}")
                            with open(output_file, "w") as param_file:
                                param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_result}\n")
                                param_file.write(f"Parameters: max_depth={temp_max_depth}, min_child_weight={temp_min_child_weight}, subsample={temp_subsample}, colsample_bytree={temp_colsample_bytree}, eta={temp_eta}, n_estimators={temp_n_estimators}\n")
                            best_y_hat = y_hat

            else:
                logger.info("XGB GridSearchCV + final training branch enabled")
                # Initialize the XGBoost classifier
                xgb_model = xgb.XGBClassifier(
                    objective='binary:logistic',
                    eval_metric='logloss',
                    seed=random_seed,
                    device=device,
                    n_jobs=n_jobs
                )

                if resampling_strategy == "cv":
                    grid_search = GridSearchCV(
                        estimator=xgb_model,
                        param_grid=param_grid,
                        scoring=selected_scorer, 
                        cv=cv_split, 
                        verbose=1,
                        n_jobs=n_jobs
                    )
                else:
                    grid_search = GridSearchCV(
                        estimator=xgb_model,
                        param_grid=param_grid,
                        scoring=selected_scorer,
                        cv=cv_split,
                        verbose=1,
                        n_jobs=n_jobs
                    )

                grid_search.fit(X_train, y_train)

                # Get the best parameters and update the params dictionary
                best_params = grid_search.best_params_
                logger.info(f"XGB GridSearchCV best params: {best_params}")

                # Train the final model with the best parameters
                # Built only here: two DMatrix copies of a 1M-feature table cost
                # tens of GB, and the other XGB branches never use them.
                dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
                dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_names)
                bst = xgb.train(best_params, dtrain, num_boost_round=n_estimators)

                # Predict on the test set
                y_hat = bst.predict(dtest)
                y_hat = np.round(y_hat)
                best_custom_score = scoring_function(y_test, y_hat)
                logger.info(f"XGB final rounded test {custom_scorer}: {best_custom_score}")
                with open(output_file, "w") as param_file:
                    param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_custom_score}\n")
                    param_file.write(f"Parameters: {best_params}\n")


    elif model_type == "svm":
        logger.info("Starting SVM pipeline")
        best_model_mcc = -1.0
        bm_c = 0

        max_c_range = 2

        if optimization:
            max_c_range = 11
        logger.info(f"SVM C search range: 1 to {max_c_range - 1}; kernel={kernel}")

        for c_val in np.arange(1, max_c_range, 1):
            svm_cls = SVC(class_weight={0: sum(y_train), 1: len(
                y_train) - sum(y_train)}, kernel=kernel, C=c_val)
            svm_cls.fit(X_train, y_train)

            y_hat = svm_cls.predict(X_test)

            cur_mcc_val = sklearn.metrics.matthews_corrcoef(y_test, y_hat)
            if cur_mcc_val > best_model_mcc:
                best_model_mcc = cur_mcc_val
                best_model = svm_cls
                bm_c = c_val
                logger.info(f"SVM new best MCC={best_model_mcc} at C={bm_c}")

        y_hat = best_model.predict(X_test)

    elif model_type == "gb":
        logger.info("Starting GradientBoosting pipeline")
        gb_cls = GradientBoostingClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf, min_samples_split=min_samples_split)

        param_grid = {
            'n_estimators': [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100],
            'max_depth': [2, 5, 7, 9]
        }

        if resampling_strategy == "cv":
            if custom_scorer == "MCC":
                scorer = "matthews_corrcoef"

            grid_search = GridSearchCV(
                gb_cls, param_grid, cv=cv_split, scoring=scorer)
            grid_search.fit(X_train, y_train)
            logger.info(f"GB GridSearchCV best params: {grid_search.best_params_}")

            y_hat = grid_search.predict(X_test)

        else:
            if len(validation) > 0:
                logger.info("GB holdout branch using validation set for early stopping")
                gb_cls.fit(X_train, y_train, eval_set=[(X_validation, y_validation)], early_stopping_rounds=10)
            else:
                logger.info("GB holdout branch without validation set")
                gb_cls.fit(X_train, y_train)

            y_hat = gb_cls.predict(X_test)

    elif model_type == "histgb":
        logger.info("Starting HistGradientBoosting pipeline")
        histgb_cls = HistGradientBoostingClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, class_weight={0: sum(y_train), 1: len(y_train) - sum(y_train)})

        param_grid = {
            'max_leaf_nodes': [31, 41, 51, 61, 71, 81, 91, 101],
            'max_features': [1.0, 0.5, 0.1, 1.5, 2.0],
            'max_iter' : [100, 200, 300, 400, 500]
        }

        if resampling_strategy == "cv":
            if custom_scorer == "MCC":
                scorer = "matthews_corrcoef"

            grid_search = GridSearchCV(
                histgb_cls, param_grid, cv=cv_split, scoring=scorer)
            grid_search.fit(X_train, y_train)
            logger.info(f"HISTGB GridSearchCV best params: {grid_search.best_params_}")

            y_hat = grid_search.predict(X_test)

        else:
            logger.info("HISTGB holdout branch")
            histgb_cls.fit(X_train, y_train)
            y_hat = histgb_cls.predict(X_test)

    elif model_type == "lr":
        logger.info("Starting LogisticRegression pipeline")
        # Changed to Regularized Logistic Regression
        if param_grid_size == "small":
            param_grid = {
                'C': [0.01, 0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2']
            }
            cv_param_grid = [
                {'penalty': ['l1', 'l2'], 'C': [0.01, 0.1, 1.0, 10.0], 'l1_ratio': [None]}
            ]
        elif param_grid_size == "medium":
            param_grid = {
                'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                'penalty': ['l1', 'l2']
            }
            cv_param_grid = [
                {'penalty': ['l1', 'l2'], 'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], 'l1_ratio': [None]}
            ]
        else:
            param_grid = {
                'C': np.logspace(-4, 4, 10).tolist(),
                'penalty': ['l1', 'l2', 'elasticnet']
            }
            cv_param_grid = [
                {'penalty': ['l1', 'l2'], 'C': np.logspace(-4, 4, 10).tolist(), 'l1_ratio': [None]},
                {'penalty': ['elasticnet'], 'C': np.logspace(-4, 4, 10).tolist(), 'l1_ratio': [0.5]}
            ]

        solver_to_use = 'saga' if any(p in param_grid['penalty'] for p in ['l1', 'elasticnet']) else 'lbfgs'
        logger.info(f"LR solver selected: {solver_to_use}")
        best_result = -1

        if parameter_search_strategy == "random_search":
            logger.info(f"LR random_search enabled with n_iter={parameter_search_n_iter}")
            sampled_params = parameter_sampler(param_grid, n_iter=parameter_search_n_iter)
            logger.info(f"LR sampled {len(sampled_params)} unique parameter combinations")
            for parameter_sample in sampled_params:
                l1_ratio = 0.5 if parameter_sample['penalty'] == 'elasticnet' else None
                lr_cls = LogisticRegression(
                    penalty=parameter_sample['penalty'],
                    C=parameter_sample['C'],
                    solver=solver_to_use,
                    l1_ratio=l1_ratio,
                    class_weight='balanced',
                    random_state=random_seed,
                    max_iter=2000,
                    n_jobs=n_jobs
                )
                lr_cls.fit(X_train, y_train)
                y_hat = lr_cls.predict(X_test)
                current_score = scoring_function(y_test, y_hat)

                if current_score > best_result:
                    best_result = current_score
                    best_lr_model = lr_cls
                    logger.info(f"LR new best {custom_scorer}={best_result}")
                    with open(output_file, "w") as param_file:
                        param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_result}\n")
                        param_file.write(f"Parameters: penalty={parameter_sample['penalty']}, C={parameter_sample['C']}\n")
                    best_y_hat = y_hat
            lr_cls = best_lr_model

        else:
            if param_grid_low_memory_mode:
                logger.info("LR low-memory exhaustive search enabled")
                for temp_penalty in param_grid['penalty']:
                    for temp_C in param_grid['C']:
                        l1_ratio = 0.5 if temp_penalty == 'elasticnet' else None
                        logger.info(f"Training LR model with parameters: penalty={temp_penalty}, C={temp_C}")
                        lr_cls = LogisticRegression(
                            penalty=temp_penalty,
                            C=temp_C,
                            solver=solver_to_use,
                            l1_ratio=l1_ratio,
                            class_weight='balanced',
                            random_state=random_seed,
                            max_iter=2000,
                            n_jobs=n_jobs
                        )
                        lr_cls.fit(X_train, y_train)
                        y_hat = lr_cls.predict(X_test)
                        current_score = scoring_function(y_test, y_hat)

                        if current_score > best_result:
                            best_result = current_score
                            best_lr_model = lr_cls
                            logger.info(f"LR new best {custom_scorer}={best_result}")
                            with open(output_file, "w") as param_file:
                                param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_result}\n")
                                param_file.write(f"Parameters: penalty={temp_penalty}, C={temp_C}\n")
                            best_y_hat = y_hat
                lr_cls = best_lr_model
            else:
                logger.info("LR GridSearchCV branch enabled")
                base_lr = LogisticRegression(solver=solver_to_use, class_weight='balanced', random_state=random_seed, max_iter=2000)
                
                if 'elasticnet' in param_grid['penalty']:
                    param_grid['l1_ratio'] = [0.5]

                grid_search = GridSearchCV(
                    estimator=base_lr,
                    param_grid=cv_param_grid,
                    scoring=selected_scorer,
                    cv=cv_split if resampling_strategy == "cv" else 3, # Fallback to 3-fold if holdout uses grid search
                    verbose=1,
                    n_jobs=n_jobs
                )
                grid_search.fit(X_train, y_train)
                logger.info(f"LR GridSearchCV best params: {grid_search.best_params_}")
                
                lr_cls = grid_search.best_estimator_
                y_hat = lr_cls.predict(X_test)
                best_custom_score = scoring_function(y_test, y_hat)
                logger.info(f"LR final test {custom_scorer}: {best_custom_score}")
                
                with open(output_file, "w") as param_file:
                    param_file.write(f"Best {custom_scorer} result for {antibiotic}: {best_custom_score}\n")
                    param_file.write(f"Parameters: {grid_search.best_params_}\n")
    
    if best_y_hat is not None:
        logger.info("Writing evaluation metrics using best_y_hat from search loop")
        output_file_writer(handler.result, y_test, best_y_hat)
    else:
        logger.info("Writing evaluation metrics using latest y_hat")
        output_file_writer(handler.result, y_test, y_hat)

    if save_model:
        logger.info(f"Saving model artifact for model_type={model_type} to {handler.model_file}")
        if model_type == "rf":
            pickle.dump(rf_cls, open(handler.model_file, 'wb'))
        elif model_type == "svm":
            pickle.dump(best_model, open(handler.model_file, 'wb'))
        elif model_type == "gb":
            pickle.dump(gb_cls, open(handler.model_file, 'wb'))
        elif model_type == "histgb":
            pickle.dump(histgb_cls, open(handler.model_file, 'wb'))
        elif model_type == "xgb":
            pickle.dump(bst, open(handler.model_file, 'wb'))
        elif model_type == "lr":
            pickle.dump(lr_cls, open(handler.model_file, 'wb'))

    if feature_importance_analysis:

        logger.info("Performing feature importance analysis...")
        logger.info(f"Feature importance strategy={feature_importance_analysis_strategy}")

        if feature_importance_analysis_strategy == "gini":

            if model_type == "rf":
                importances = rf_cls.feature_importances_

            # SVM need special treatment
            elif model_type == "svm":

                logger.warning("SVM cannot be used with 'gini' feature importance analysis strategy. Running permutation importance. Please choose 'permutation_importance' next time.")
                r = cast(
                    Bunch,
                    permutation_importance(best_model, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
                )

                with open(handler.fia, "w") as ofile:
                    for i in r.importances_mean.argsort()[::-1]:
                        if r.importances_mean[i] - 2 * r.importances_std[i] > 0:
                            ofile.write(
                                f"{feature_names[i]:<8};{r.importances_mean[i]:.3f};+/-{r.importances_std[i]:.3f}\n")

            elif model_type == "gb":
                importances = gb_cls.feature_importances_

            elif model_type == "histgb":
                logger.warning("HISTGB cannot be used with 'gini' feature importance analysis strategy. Running permutation importance. Please choose 'permutation_importance' next time.")
                r = cast(
                    Bunch,
                    permutation_importance(
                        histgb_cls, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
                )

                with open(handler.fia, "w") as ofile:
                    for i in r.importances_mean.argsort()[::-1]:
                        if r.importances_mean[i] - 2 * r.importances_std[i] > 0:
                            ofile.write(
                                f"{feature_names[i]:<8};{r.importances_mean[i]:.3f};+/-{r.importances_std[i]:.3f}\n")

            elif model_type == "lr":
                logger.warning("LR cannot be used with 'gini' feature importance analysis strategy. Using absolute feature weights instead.")
                importances = np.abs(lr_cls.coef_[0])
                with open(handler.fia, "w") as ofile:
                    sorted_indices = np.argsort(importances)[::-1]
                    for i in sorted_indices:
                        if importances[i] > 0:
                            ofile.write(f"{feature_names[i]:<8};{importances[i]:.3f}\n")
            
            elif model_type == "xgb":
                if param_grid_low_memory_mode:
                    importances = bst.feature_importances_
                else:
                    importance_scores = bst.get_score(importance_type='weight')
                    logger.debug(f"Raw XGB scores: {importance_scores}")
                    importances = np.array([importance_scores.get(feature, 0) for feature in feature_names])

            if model_type != "svm" and model_type != "histgb" and model_type != "lr":
                gini_importances = pd.Series(importances, index=feature_names)
                importances_dict = gini_importances.to_dict()
                sorted_importances = sorted(importances_dict.items(), key=lambda x: x[1], reverse=True)
                logger.info(
                    f"Computed gini/weight importances for {len(sorted_importances)} features"
                )

                with open(handler.fia, "w") as file:
                    if important_feature_limit == -1:
                        for key, value in sorted_importances:
                            if value > 0:
                                file.write(f"{key}\t{value}\n")
                    else:
                        if len(sorted_importances) < important_feature_limit:
                            important_feature_limit = len(sorted_importances)
                            logger.warning(f"Number of important features is less than the specified limit. Limit is set to {important_feature_limit}.")
                        for key, value in sorted_importances[:important_feature_limit]:
                            file.write(f"{key}\t{value}\n")

        elif feature_importance_analysis_strategy == "permutation_importance":
            logger.info(
                f"Running permutation importance with n_repeats={fia_repeats}, n_jobs={n_jobs}"
            )
            if model_type == "rf":
                r = permutation_importance(
                    rf_cls, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
            elif model_type == "svm":
                r = permutation_importance(
                    best_model, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
            elif model_type == "gb":
                r = permutation_importance(
                    gb_cls, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
            elif model_type == "histgb":
                r = permutation_importance(
                    histgb_cls, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
            elif model_type == "xgb":
                r = permutation_importance(
                    bst, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
            elif model_type == "lr":
                r = permutation_importance(
                    lr_cls, X_test, y_test, n_repeats=fia_repeats, random_state=random_seed, n_jobs=n_jobs)
            
            r = cast(Bunch, r)
            with open(handler.fia, "w") as ofile:
                for i in r.importances_mean.argsort()[::-1]:
                    if r.importances_mean[i] - 2 * r.importances_std[i] > 0:
                        ofile.write(
                            f"{feature_names[i]:<8};{r.importances_mean[i]:.3f};+/-{r.importances_std[i]:.3f}\n")
        else:
            logger.error("Invalid feature importance analysis strategy.")
            logger.error("Please choose either 'gini' or 'permutation_importance'.")
        
        if not handler.fia.exists():
            logger.warning("FIA failed to be created. Creating an empty file to avoid Snakemake errors.")
            handler.fia.touch()
        logger.info(f"Feature importance output written to {handler.fia}")

if __name__ == "__main__":
    handler = SnakemakeHandler(
        # File paths
        binary_mutation_table=snakemake.input['binary_mutation_table'],
        phenotype_table=snakemake.input['phenotype_table'],
        train=snakemake.input['train'],
        test=snakemake.input['test'],
        best_params=snakemake.output['best_params'],
        model_file=snakemake.output['model_file'],
        result=snakemake.output['result'],
        fia=snakemake.output['fia'],
        log_file=snakemake.log[0],
        # Resource allocation
        threads=snakemake.threads,
        mem_mb=snakemake.resources['mem_mb'],
        # Wildcards
        antibiotic=snakemake.wildcards['antibiotic'],
        random_seed=snakemake.wildcards['random_seed'],
        model_type=snakemake.wildcards['model_type'],
        resampling_strategy=snakemake.wildcards['resampling_strategy'],
        feature_importance_analysis_strategy=snakemake.wildcards['feature_importance_analysis_strategy'],
        # Parameters
        feature_importance_analysis=snakemake.params['feature_importance_analysis'],
        save_model=snakemake.params['save_model'],
        parallel_fits=snakemake.params.get('parallel_fits', 1),
        param_grid_low_memory_mode=snakemake.params.get('param_grid_low_memory_mode', True),
        important_feature_limit=snakemake.params.get('important_feature_limit', -1),
    )
    logger.remove()
    logger.add(handler.log_file, backtrace=True, diagnose=True, enqueue=True)
    main(handler)
