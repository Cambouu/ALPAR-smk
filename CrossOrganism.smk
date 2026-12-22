"""Cross-organism GPA + panproteome workflow.

Pools Prokka proteins across multiple species for joint CD-HIT clustering,
builds shared training-only PanPA graphs and pooled log-odds ratios per shared
antibiotic group (preserving each species' existing DataSAIL split), and trains
one XGBoost model per (species, antibiotic) on the shared feature table.
"""

import re
from pathlib import Path

from snakemake.exceptions import WorkflowError


# -----------------------
# Config
# -----------------------

WORKFLOW_DIR = Path(workflow.basedir)
configfile: WORKFLOW_DIR / "snakefiles" / "config" / "cross_organism.yaml"

OUTPUT_ROOT = Path(config.get("output_root") or ".")
OUT_DIR = Path(config.get("cross_output_dir") or (OUTPUT_ROOT / "cross_organism"))

SNAKEFILES_DIR = WORKFLOW_DIR / "snakefiles"
SCRIPTS_DIR = SNAKEFILES_DIR / "scripts"
LOGS_DIR = OUT_DIR / "logs"
BENCHMARKS_DIR = OUT_DIR / "benchmarks"
LONG_TO_WIDE = SCRIPTS_DIR / "long_to_wide.sh"

if config_env := config.get("env_dir", None):
    ENVS_DIR = str(Path(config_env) / "alpar-smk-{0}")
else:
    ENVS_DIR = str(SNAKEFILES_DIR / "envs" / "alpar-smk-{0}.yaml")

CONTAINERS = config.get("container_format", "docker://docker.io/cambouu/alpar-smk-{0}")
container: CONTAINERS.format("python313:1.0.0")


# -----------------------
# Cross-organism topology
# -----------------------

CROSS_SPECIES = tuple(config.get("cross_species") or ())
if len(CROSS_SPECIES) < 2:
    raise WorkflowError("cross_species must list at least two species.")

CROSS_ANTIBIOTIC_GROUPS = {
    str(group): {str(sp): str(drug) for sp, drug in mapping.items()}
    for group, mapping in (config.get("cross_antibiotic_groups") or {}).items()
}
if not CROSS_ANTIBIOTIC_GROUPS:
    raise WorkflowError("cross_antibiotic_groups must define at least one shared antibiotic group.")

MODEL_TARGET_TO_GROUP: dict[tuple[str, str], str] = {}
for _group, _mapping in CROSS_ANTIBIOTIC_GROUPS.items():
    if not _mapping:
        raise WorkflowError(f"cross_antibiotic_groups.{_group} must map at least one species.")
    for _sp, _drug in _mapping.items():
        if _sp not in CROSS_SPECIES:
            raise WorkflowError(
                f"cross_antibiotic_groups.{_group} references {_sp!r}, which is not in cross_species."
            )
        if (_sp, _drug) in MODEL_TARGET_TO_GROUP:
            raise WorkflowError(
                f"({_sp!r}, {_drug!r}) appears in multiple cross_antibiotic_groups "
                f"({MODEL_TARGET_TO_GROUP[(_sp, _drug)]!r} and {_group!r})."
            )
        MODEL_TARGET_TO_GROUP[(_sp, _drug)] = _group

# ANTIBIOTICS feeds snakefiles/pangenome.smk with the shared antibiotic groups.
ANTIBIOTICS = tuple(CROSS_ANTIBIOTIC_GROUPS.keys())
MODEL_TARGETS = tuple(MODEL_TARGET_TO_GROUP.keys())

SPECIES_PATTERN = "(?:" + "|".join(re.escape(sp) for sp in CROSS_SPECIES) + ")"
GROUP_PATTERN = "(?:" + "|".join(re.escape(group) for group in ANTIBIOTICS) + ")"
SPECIES_DRUG_PATTERN = "(?:" + "|".join(re.escape(drug) for drug in sorted({d for _, d in MODEL_TARGETS})) + ")"

wildcard_constraints:
    antibiotic=GROUP_PATTERN,
    split_category="(?:train|test)",
    species=SPECIES_PATTERN,


# -----------------------
# Upstream per-species paths (reused, read-only)
# -----------------------

def species_combined_proteins(species: str) -> Path:
    return OUTPUT_ROOT / species / "gene_presence_absence" / "cd-hit" / "combined_proteins.faa"


def species_phenotype_table(species: str) -> Path:
    return OUTPUT_ROOT / species / "data_preprocessing" / "phenotype_table.tsv"


def species_split_table(species: str, drug: str) -> Path:
    return OUTPUT_ROOT / species / "datasail" / drug / "splits.tsv"


def species_split_list(species: str, drug: str, split_category: str) -> Path:
    return OUTPUT_ROOT / species / "datasail" / drug / f"{split_category}.txt"


# -----------------------
# Joint CD-HIT GPA
# -----------------------

GENE_PRESENCE_ABSENCE_OUT_DIR = OUT_DIR / "gene_presence_absence"
GENE_PRESENCE_ABSENCE_LOGS_DIR = GENE_PRESENCE_ABSENCE_OUT_DIR / "logs"

rule combine_faa_files:
    localrule: True
    input: [species_combined_proteins(sp) for sp in CROSS_SPECIES]
    output: GENE_PRESENCE_ABSENCE_OUT_DIR / "cd-hit" / "combined_proteins.faa"
    shell:
        r"""
        cat {input:q} > {output:q}
        """


rule cdhit_runner:
    input: rules.combine_faa_files.output
    output:
        faa = GENE_PRESENCE_ABSENCE_OUT_DIR / "cd-hit" / "cdhit_output.faa",
        clstr = GENE_PRESENCE_ABSENCE_OUT_DIR / "cd-hit" / "cdhit_output.faa.clstr",
    log: GENE_PRESENCE_ABSENCE_LOGS_DIR / "cdhit_runner.log"
    benchmark: BENCHMARKS_DIR / "cdhit.tsv"
    params:
        seq_identity_threshold = float(config.get("cdhit_seq_identity", 0.7)),
        length_difference_cutoff = 0.0,
        aln_cov_longer_seq = 0.0,
        aln_cov_control_longer_seq = 99_999_999,
        aln_cov_shorter_seq = 0.0,
        aln_cov_control_shorter_seq = 99_999_999,
        unlimited_memory = 0,
    threads: workflow.cores
    conda: ENVS_DIR.format("cd-hit")
    container: CONTAINERS.format("cd-hit:1.0.0")
    shell:
        r"""
        cd-hit \
            -i {input:q} \
            -o {output.faa:q} \
            -T {threads} \
            -M {params.unlimited_memory} \
            -c {params.seq_identity_threshold} \
            -s {params.length_difference_cutoff} \
            -aL {params.aln_cov_longer_seq} \
            -AL {params.aln_cov_control_longer_seq} \
            -aS {params.aln_cov_shorter_seq} \
            -AS {params.aln_cov_control_shorter_seq} \
            -d 0 \
            > {log:q} 2>&1
        """


rule binary_gpa_cdhit:
    input: rules.cdhit_runner.output.clstr
    output: GENE_PRESENCE_ABSENCE_OUT_DIR / "binary_gpa_cdhit.tsv"
    benchmark: BENCHMARKS_DIR / "binary_gpa_cdhit.tsv"
    log: GENE_PRESENCE_ABSENCE_LOGS_DIR / "binary_gpa_cdhit.log"
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "binary_gpa_cdhit.py"


rule binary_gpa:
    localrule: True
    input: rules.binary_gpa_cdhit.output
    output: GENE_PRESENCE_ABSENCE_OUT_DIR / "binary_gpa.tsv"
    log: GENE_PRESENCE_ABSENCE_LOGS_DIR / "binary_gpa.log"
    shell:
        r"""
        ln -srv {input:q} {output:q} >> {log:q} 2>&1
        """


rule cross_cluster_summary:
    input:
        clstr_file = rules.cdhit_runner.output.clstr,
        phenotype_files = [species_phenotype_table(sp) for sp in CROSS_SPECIES],
    output:
        summary_tsv = GENE_PRESENCE_ABSENCE_OUT_DIR / "cluster_species_summary.tsv",
        summary_txt = GENE_PRESENCE_ABSENCE_OUT_DIR / "cluster_species_summary.txt",
    log: GENE_PRESENCE_ABSENCE_LOGS_DIR / "cross_cluster_summary.log"
    benchmark: BENCHMARKS_DIR / "cross_cluster_summary.tsv"
    params:
        species_names = list(CROSS_SPECIES),
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "cross_cluster_summary.py"


# -----------------------
# Pooled DataSAIL splits & training phenotypes per shared antibiotic group
# -----------------------

DATASAIL_OUT_DIR = OUT_DIR / "datasail"
DATASAIL_LOGS_DIR = DATASAIL_OUT_DIR / "logs"

rule datasail_runner:
    localrule: True
    input:
        split_files = lambda wc: [
            species_split_table(sp, drug)
            for sp, drug in CROSS_ANTIBIOTIC_GROUPS[wc.antibiotic].items()
        ],
    output: ensure(DATASAIL_OUT_DIR / "{antibiotic}" / "splits.tsv", non_empty=True)
    log: DATASAIL_LOGS_DIR / "cross_pool_splits_{antibiotic}.log"
    params:
        species_names = lambda wc: list(CROSS_ANTIBIOTIC_GROUPS[wc.antibiotic].keys()),
    script:
        SCRIPTS_DIR / "cross_pool_splits.py"


rule split_phenotype_dataframe:
    localrule: True
    input:
        phenotype_files = lambda wc: [
            species_phenotype_table(sp)
            for sp in CROSS_ANTIBIOTIC_GROUPS[wc.antibiotic].keys()
        ],
        split_table = rules.datasail_runner.output[0],
    output: DATASAIL_OUT_DIR / "{antibiotic}" / "{split_category}_phenotype_dataframe.tsv"
    log: DATASAIL_LOGS_DIR / "cross_pool_phenotypes_{antibiotic}_{split_category}.log"
    params:
        species_names = lambda wc: list(CROSS_ANTIBIOTIC_GROUPS[wc.antibiotic].keys()),
        species_antibiotics = lambda wc: list(CROSS_ANTIBIOTIC_GROUPS[wc.antibiotic].values()),
    script:
        SCRIPTS_DIR / "cross_pool_phenotypes.py"


# -----------------------
# Shared training-only PanPA panproteome (reuses snakefiles/pangenome.smk verbatim)
# -----------------------

include: SNAKEFILES_DIR / "pangenome.smk"


# -----------------------
# Shared feature table (GPA + panproteome, no SNP)
# -----------------------

FEATURE_TABLE_OUT_DIR = OUT_DIR / "feature_table"
FEATURE_TABLES_LOGS_DIR = FEATURE_TABLE_OUT_DIR / "logs"

rule merge_split_features:
    localrule: True
    input:
        gpa = rules.binary_gpa.output[0],
        panproteome_train = rules.merge_bubble_features.output[0],
        panproteome_test = rules.merge_bubble_features_test.output[0],
    output: FEATURE_TABLE_OUT_DIR / "gpa_panproteome" / "datasail" / "merged_table_{antibiotic}.tsv"
    threads: 1
    shell:
        r"""
        cat {input.gpa:q} {input.panproteome_train:q} {input.panproteome_test:q} > {output:q}
        """


rule pivot_split_features_miller:
    group: "pivot_split_features_miller_batch"
    input: rules.merge_split_features.output[0]
    output: FEATURE_TABLE_OUT_DIR / "gpa_panproteome" / "datasail" / "merged_table_pivot_{antibiotic}.tsv"
    log: FEATURE_TABLES_LOGS_DIR / "pivot_split_features_miller_gpa_panproteome_datasail_{antibiotic}.log"
    benchmark: BENCHMARKS_DIR / "pivot_split_features_miller_gpa_panproteome_datasail_{antibiotic}.tsv"
    conda: ENVS_DIR.format("miller")
    container: CONTAINERS.format("miller:1.0.0")
    threads: workflow.cores
    params:
        sort_memory = lambda wc, resources: f"{max(resources.mem_mb // 2, 500)}M",
        sort_tmp = subpath(output[0], parent=True),
    shell:
        r"""
        bash {LONG_TO_WIDE:q} {input:q} {output:q} {params.sort_tmp:q} {threads} {params.sort_memory} \
            1 2 hash '' 2> {log:q}
        """


# -----------------------
# Per-species ML on the shared GPA + panproteome table
# -----------------------

ML_OUT_DIR = OUT_DIR / "ml"
ML_LOGS_DIR = ML_OUT_DIR / "logs"
ML_RUN_DIR = Path("datasail") / "gpa_panproteome" / "{species}" / "{antibiotic}"
ML_RUN_NAME = "seed_{random_seed}_testsize_0.2_resampling_{resampling_strategy}_{model_type}_FIA_{feature_importance_analysis_strategy}"


def shared_table_for_model(wildcards) -> Path:
    key = (wildcards.species, wildcards.antibiotic)
    if key not in MODEL_TARGET_TO_GROUP:
        raise WorkflowError(f"No cross-organism antibiotic group configured for {key}.")
    group = MODEL_TARGET_TO_GROUP[key]
    return FEATURE_TABLE_OUT_DIR / "gpa_panproteome" / "datasail" / f"merged_table_pivot_{group}.tsv"


rule combined_ml:
    group: "combined_ml_batch"
    wildcard_constraints:
        antibiotic = SPECIES_DRUG_PATTERN,
    input:
        binary_mutation_table = shared_table_for_model,
        phenotype_table = lambda wc: species_phenotype_table(wc.species),
        train = lambda wc: species_split_list(wc.species, wc.antibiotic, "train"),
        test = lambda wc: species_split_list(wc.species, wc.antibiotic, "test"),
    output:
        best_params = ML_OUT_DIR / ML_RUN_DIR / f"{ML_RUN_NAME}_best_params.txt",
        model_file = ML_OUT_DIR / ML_RUN_DIR / f"{ML_RUN_NAME}_model.sav",
        result = ML_OUT_DIR / ML_RUN_DIR / f"{ML_RUN_NAME}_Result.txt",
        fia = ML_OUT_DIR / ML_RUN_DIR / f"{ML_RUN_NAME}.txt",
    benchmark: BENCHMARKS_DIR / f"combined_ml_cross_datasail_gpa_panproteome_{{species}}_{{antibiotic}}_{ML_RUN_NAME}.tsv"
    log: ML_LOGS_DIR / ML_RUN_DIR / f"{ML_RUN_NAME}.log"
    params:
        feature_importance_analysis = True,
        save_model = True,
        parallel_fits = lookup(dpath="ml_parallel_fits", within=config, default=2),
        param_grid_low_memory_mode = lookup(dpath="ml_param_grid_low_memory_mode", within=config, default=True),
        important_feature_limit = lookup(dpath="ml_important_feature_limit", within=config, default=-1),
    conda: ENVS_DIR.format("ml")
    container: CONTAINERS.format("ml:1.0.0")
    threads: max(1, workflow.cores // 2)
    resources:
        mem_mb = int(config.get("ml_mem_mb", 256000)),
        htcondor_request_mem_mb = int(config.get("ml_mem_mb", 256000)),
    script:
        SCRIPTS_DIR / "combined_ml.py"


rule cross_cdhit:
    localrule: True
    input:
        rules.binary_gpa.output,
        rules.cross_cluster_summary.output,
    output: touch(OUT_DIR / "flags" / "cross_cdhit.done")


rule cross_ml:
    localrule: True
    input:
        rules.cross_cluster_summary.output,
        [
            expand(
                rules.combined_ml.output,
                species=[sp],
                antibiotic=[drug],
                random_seed=[42],
                resampling_strategy=["cv"],
                model_type=["xgb"],
                feature_importance_analysis_strategy=["gini"],
            )
            for sp, drug in MODEL_TARGETS
        ],
    output: touch(OUT_DIR / "flags" / "cross_ml.done")
    default_target: True


onsuccess:
    shell(
        r"""
        mkdir -p {LOGS_DIR}/.snakemake
        cp {log} {LOGS_DIR}/.snakemake
        """
    )

onerror:
    shell(
        r"""
        mkdir -p {LOGS_DIR}/.snakemake
        cp {log} {LOGS_DIR}/.snakemake
        """
    )
