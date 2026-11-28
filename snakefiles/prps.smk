from pathlib import Path

PRPS_OUT_DIR = OUT_DIR / "prps"
PRPS_LOGS_DIR = PRPS_OUT_DIR / "logs"

# Pivot table of the first feature set in ml_feature_sets ({antibiotic} stays a wildcard).
PRPS_FEATURE_MATRIX = expand(
    rules.pivot_merged_features_miller.output[0],
    feature_set=PRIMARY_FEATURE_SET, allow_missing=True,
)[0]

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
