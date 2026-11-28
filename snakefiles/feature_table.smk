from pathlib import Path

FEATURE_TABLE_OUT_DIR = OUT_DIR / "feature_table"
FEATURE_TABLES_LOGS_DIR = FEATURE_TABLE_OUT_DIR / "logs"


# Long-format tables of each feature family, merged per named feature set
# (config feature_sets). Families outside the set are never scheduled.
FEATURE_FAMILY_TABLES = {
    "snp": lambda: [rules.binary_mutation_table.output[0]],
    "gpa": lambda: [rules.binary_gpa.output[0]],
    "panproteome": lambda: [
        rules.merge_bubble_features.output[0],
        rules.merge_bubble_features_test.output[0],
    ],
}

for _set, _families in FEATURE_SETS.items():
    for _family in _families:
        if _family not in FEATURE_FAMILY_TABLES:
            raise WorkflowError(
                f"feature_sets.{_set}: unknown family {_family!r} "
                f"(known: {', '.join(FEATURE_FAMILY_TABLES)})."
            )


def feature_set_tables(wildcards) -> list[str]:
    tables = []
    for family in FEATURE_SETS[wildcards.feature_set]:
        for table in FEATURE_FAMILY_TABLES[family]():
            tables.extend(expand(table, antibiotic=wildcards.antibiotic))
    return tables


rule merge_features:
    localrule: True
    input: feature_set_tables,
    output: FEATURE_TABLE_OUT_DIR / "{feature_set}" / "merged_table_{antibiotic}.tsv",
    threads: 1,
    shell:
        r"""
        cat {input} > {output}
        """

rule pivot_merged_features_miller:
    group: "pivot_merged_features_miller_batch"
    input: rules.merge_features.output,
    output: FEATURE_TABLE_OUT_DIR / "{feature_set}" / "merged_table_pivot_{antibiotic}.tsv",
    log: FEATURE_TABLES_LOGS_DIR / "pivot_merged_features_miller_{feature_set}_{antibiotic}.log",
    benchmark: BENCHMARKS_DIR / "pivot_merged_features_miller_{feature_set}_{antibiotic}.tsv",
    conda: ENVS_DIR.format("miller"),
    container: CONTAINERS.format("miller:1.0.0")
    threads: workflow.cores,
    params:
        # The rule keeps its historical name. Miller's in-memory reshape cannot
        # hold the multi-GB merged table, so the script streams instead.
        sort_memory = lambda wc, resources: f"{max(resources.mem_mb // 2, 500)}M",
        # Sort spills about the input size; keep it on shared storage beside the output.
        sort_tmp = subpath(output[0], parent=True),
    shell:
        r"""
        # Rows are samples (field 1), columns are features (field 2), empty fill.
        bash {LONG_TO_WIDE:q} {input:q} {output:q} {params.sort_tmp:q} {threads} {params.sort_memory} \
            1 2 hash '' 2> {log:q}
        """

rule feature_table:
    localrule: True
    input:
        expand(rules.pivot_merged_features_miller.output, antibiotic = ANTIBIOTICS, feature_set = ML_FEATURE_SETS)
    output: touch(OUT_DIR / "flags" / "feature_table.done")
