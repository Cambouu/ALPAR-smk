from pathlib import Path

ML_OUT_DIR = OUT_DIR / "ml"
ML_LOGS_DIR = ML_OUT_DIR / "logs"

# Pivot table of the first feature set in ml_feature_sets (on the first split
# method, if the set has split-fitted families), for the PRPS helpers.
PRIMARY_PIVOT_TABLE = model_table(PRIMARY_FEATURE_SET, SPLIT_METHODS[0])


rule prps_ml_preprocessor:
    input:
        binary_mutation_table = PRIMARY_PIVOT_TABLE,
        prps_score_file = rules.prps_runner.output[0],
    output: ML_OUT_DIR / "prps_filtered_table.tsv",
    benchmark: BENCHMARKS_DIR / "prps_ml_preprocessor.tsv",
    log: ML_LOGS_DIR / "prps_ml_preprocessor.log",
    params:
        prps_percentage = 30
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "prps_ml_preprocessor.py"

rule copy_and_zip_file:
    localrule: True
    input: PRIMARY_PIVOT_TABLE #TODO:prps_ml_preprocessor
    output: ML_OUT_DIR / "model_binary_mutation_table.tar.gz"
    benchmark: BENCHMARKS_DIR / "copy_and_zip_file.tsv"
    log: ML_LOGS_DIR / "copy_and_zip_file.log"
    threads: 1
    shell:
        """
        gzip -c {input} > {output} 2> {log}
        """

rule combined_ml:
    group: "combined_ml_batch"
    input:
        # snp_gpa reads one table for every split; sets with panproteome
        # features read the table fitted on this split's training strains.
        binary_mutation_table = lambda wildcards: expand(model_table(wildcards.feature_set, "datasail"), antibiotic=wildcards.antibiotic)[0],
        phenotype_table = rules.phenotype_dataframe_creator.output[0],
        # combined_ml.py validates train/test as single paths, not lists.
        train = lambda wildcards: expand(rules.split_train_test.output, split_method="datasail", split_category=["train"], antibiotic=wildcards.antibiotic)[0],
        test = lambda wildcards: expand(rules.split_train_test.output, split_method="datasail", split_category=["test"], antibiotic=wildcards.antibiotic)[0],
    output:
        best_params = ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / "seed_{random_seed}_testsize_{test_size}_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}_best_params.txt",
        model_file  = ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / "seed_{random_seed}_testsize_{test_size}_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}_model.sav",
        result      = ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / "seed_{random_seed}_testsize_{test_size}_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}_Result.txt",
        fia         = ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / "seed_{random_seed}_testsize_{test_size}_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}.txt",
    benchmark: BENCHMARKS_DIR / "combined_ml_{feature_set}_{antibiotic}_seed_{random_seed}_testsize_{test_size}_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}.tsv"
    log: ML_LOGS_DIR / "{feature_set}" / "{antibiotic}" / "seed_{random_seed}_testsize_{test_size}_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}.log"
    params:
        feature_importance_analysis = True,
        save_model = True,
        # Grid points trained at once; results are identical to one fit at a time.
        parallel_fits = lookup(dpath="ml_parallel_fits", within=config, default=1),
        # Train each grid point as a full classifier (see config.yaml).
        param_grid_low_memory_mode = lookup(dpath="ml_param_grid_low_memory_mode", within=config, default=True),
        important_feature_limit = lookup(dpath="ml_important_feature_limit", within=config, default=-1),
    conda: ENVS_DIR.format("ml")
    container: CONTAINERS.format("ml:1.0.0")
    threads: lambda wildcards: workflow.cores // len(ANTIBIOTICS)
    resources:
        # mem_mb is each antibiotic's share of the ML budget in the controller's
        # global pool, which limits concurrent jobs. Parallel fits each hold
        # their own XGBoost matrices, so HTCondor reserves the whole budget.
        mem_mb = int(config.get("ml_mem_mb", 4000)) // len(ANTIBIOTICS),
        htcondor_request_mem_mb = int(config.get("ml_mem_mb", 4000)),
    script:
        SCRIPTS_DIR / "combined_ml.py"

# The same models on the stratified split, in ml/stratified/<set>/<antibiotic>/.
STRATIFIED_ML_OUT_DIR = ML_OUT_DIR / "stratified"
ML_RUN_NAME = "seed_{random_seed}_testsize_{test_size}_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}"

use rule combined_ml as combined_ml_stratified with:
    group: "combined_ml_stratified_batch"
    input:
        binary_mutation_table = lambda wildcards: expand(model_table(wildcards.feature_set, "stratified"), antibiotic=wildcards.antibiotic)[0],
        phenotype_table = rules.phenotype_dataframe_creator.output[0],
        train = lambda wildcards: expand(rules.split_train_test.output, split_method="stratified", split_category=["train"], antibiotic=wildcards.antibiotic)[0],
        test = lambda wildcards: expand(rules.split_train_test.output, split_method="stratified", split_category=["test"], antibiotic=wildcards.antibiotic)[0],
    output:
        best_params = STRATIFIED_ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / f"{ML_RUN_NAME}_best_params.txt",
        model_file  = STRATIFIED_ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / f"{ML_RUN_NAME}_model.sav",
        result      = STRATIFIED_ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / f"{ML_RUN_NAME}_Result.txt",
        fia         = STRATIFIED_ML_OUT_DIR / "{feature_set}" / "{antibiotic}" / f"{ML_RUN_NAME}.txt",
    benchmark: BENCHMARKS_DIR / f"combined_ml_stratified_{{feature_set}}_{{antibiotic}}_{ML_RUN_NAME}.tsv"
    log: ML_LOGS_DIR / "stratified" / "{feature_set}" / "{antibiotic}" / f"{ML_RUN_NAME}.log"

ML_RULE_OUTPUTS = {
    "datasail": lambda: rules.combined_ml.output,
    "stratified": lambda: rules.combined_ml_stratified.output,
}

rule ml:
    localrule: True
    input:
        [
            expand(
                ML_RULE_OUTPUTS[method](),
                antibiotic=ANTIBIOTICS,
                feature_set=ML_FEATURE_SETS,
                random_seed=[42],
                test_size=[0.2],
                resampling_strategy=["cv"],
                model_type=["xgb"],
                feature_importance_analysis_strategy=["gini"] # perm_importance
            )
            for method in SPLIT_METHODS
        ]
    output: touch(OUT_DIR / "flags" / "ml_runner.done")
