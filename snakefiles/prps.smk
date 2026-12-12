from pathlib import Path

PRPS_OUT_DIR = OUT_DIR / "prps"
PRPS_LOGS_DIR = PRPS_OUT_DIR / "logs"

# Pivot table of the first feature set in ml_feature_sets, on the first split
# method if the set has split-fitted families ({antibiotic} stays a wildcard).
PRPS_FEATURE_MATRIX = model_table(PRIMARY_FEATURE_SET, SPLIT_METHODS[0])

rule prps_runner:
    group: "prps_runner_batch"
    input:
        phylogeny_tree = rules.mashtree_runner.output[0],
        # PRPS scores the table of the first set in ml_feature_sets.
        feature_matrix = PRPS_FEATURE_MATRIX,
    output: PRPS_OUT_DIR / "prps_scores_{antibiotic}.tsv",
    benchmark: BENCHMARKS_DIR / "prps_runner_{antibiotic}.tsv",
    log: PRPS_LOGS_DIR / "prps_runner_{antibiotic}.log",
    conda: ENVS_DIR.format("prps"),
    container: CONTAINERS.format("prps:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "prps.py"

rule prps:
    localrule: True
    input: lambda wc: expand(rules.prps_runner.output, sample = get_sample_names(wc), antibiotic = ANTIBIOTICS)
    output: touch(OUT_DIR / "flags" / "prps.done")
