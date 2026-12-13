from pathlib import Path

DATASAIL_OUT_DIR = OUT_DIR / "datasail"
DATASAIL_LOGS_DIR = DATASAIL_OUT_DIR / "logs"


rule mash_sketch:
    input:
        sample_store = rules.rename_files.output.store,
        samples = lambda wildcards: expand(
            Path(rules.rename_files.output.store) / "{sample}",
            sample = get_sample_names(wildcards)
        ),
    output: DATASAIL_OUT_DIR / "mash_sketch.msh",
    log: DATASAIL_LOGS_DIR / "mash_sketch.log",
    benchmark: BENCHMARKS_DIR / "mash_sketch.tsv",
    conda: ENVS_DIR.format("datasail"),
    container: CONTAINERS.format("datasail:1.0.0")
    threads: 8,
    shell:
        r"""
        mash \
            sketch \
            -p {threads} \
            -o {output} \
            {input.samples} \
            >> {log} 2>&1
        """

rule mash_dist:
    input: rules.mash_sketch.output,
    output: DATASAIL_OUT_DIR / "distance_matrix.tsv",
    log: DATASAIL_LOGS_DIR / "mash_dist.log",
    benchmark: BENCHMARKS_DIR / "mash_dist.tsv",
    conda: ENVS_DIR.format("datasail"),
    container: CONTAINERS.format("datasail:1.0.0")
    threads: 8,
    shell:
        r"""
        mash \
            dist \
            -t \
            -p {threads} \
            {input} \
            {input} \
            > {output} \
            2>> {log}
        """

rule datasail_pre_processor:
    input: rules.mash_dist.output,
    output: DATASAIL_OUT_DIR / "distance_matrix_preprocessed.tsv",
    log: DATASAIL_LOGS_DIR / "datasail_preprocessor.log",
    benchmark: BENCHMARKS_DIR / "datasail_preprocessor.tsv",
    conda: ENVS_DIR.format("miller"),
    container: CONTAINERS.format("miller:1.0.0")
    threads: 1,
    shell:
        r"""
        mlr --tsv \
            rename -r '^.*/([^/]+)$,\1' \
            then put '${{#query}} = sub(${{#query}}, "^.*/", "")' \
            {input} > {output} 2> {log}
        """

rule datasail_runner:
    group: "datasail_runner_batch"
    input:
        distance_matrix = rules.datasail_pre_processor.output[0],
        phenotype_dataframe = rules.phenotype_dataframe_creator.output[0],
    output: ensure(DATASAIL_OUT_DIR / "{antibiotic}" / "splits.tsv", non_empty=True),
    log: DATASAIL_LOGS_DIR / "datasail_runner_{antibiotic}.log",
    benchmark: BENCHMARKS_DIR / "datasail_runner_{antibiotic}.tsv",
    conda: ENVS_DIR.format("datasail"),
    container: CONTAINERS.format("datasail:1.0.0")
    params:
        techniques = "C1e",
        splits = [0.8, 0.2],
        names = ["train", "test"],
        e_type = "P",
        max_sec = 600,
        verbose = "D",
        delta = config.get("datasail_delta", 0.1),
        epsilon = config.get("datasail_epsilon", 0.2),
        runs = 1,
        solver = "SCIP",
        linkage = "average",
        e_clusters = 50,
        mock = lookup(dpath="mock", within=config, default=False),
    threads: 1,
    script:
        SCRIPTS_DIR / "datasail_runner.py"

# Stratified random split (config split_method: stratified): every strain with a
# 0/1 label, stratified by the label, as the supervisor's holdout split.
# A cluster job: the controller image has no scikit-learn.
rule stratified_split_runner:
    group: "stratified_split_runner_batch"
    input:
        phenotype_table = rules.phenotype_dataframe_creator.output[0],
    output: ensure(OUT_DIR / "stratified" / "{antibiotic}" / "splits.tsv", non_empty=True),
    log: OUT_DIR / "stratified" / "logs" / "stratified_split_runner_{antibiotic}.log",
    benchmark: BENCHMARKS_DIR / "stratified_split_runner_{antibiotic}.tsv",
    conda: ENVS_DIR.format("ml"),
    container: CONTAINERS.format("ml:1.0.0")
    params:
        test_size = config.get("split_test_size", 0.2),
        seed = config.get("split_seed", 42),
    threads: 1,
    script:
        SCRIPTS_DIR / "stratified_split.py"


# Both methods write "<strain>	<train|test>"; their train/test lists go to
# OUT_DIR/<method>/<antibiotic>/ (datasail keeps its original paths).
SPLIT_TABLES = {
    "datasail": lambda: rules.datasail_runner.output[0],
    "stratified": lambda: rules.stratified_split_runner.output[0],
}

rule split_train_test:
    localrule: True
    input: lambda wc: expand(SPLIT_TABLES[wc.split_method](), antibiotic=wc.antibiotic),
    output: OUT_DIR / "{split_method}" / "{antibiotic}" / "{split_category}.txt",
    log: OUT_DIR / "{split_method}" / "logs" / "split_train_test_{antibiotic}_{split_category}.log",
    benchmark: BENCHMARKS_DIR / "split_train_test_{split_method}_{antibiotic}_{split_category}.tsv",
    threads: 1,
    shell:
        r"""
        grep -P '\t{wildcards.split_category}$' {input} | cut -f1 > {output} 2>> {log}
        """

# Phenotypes of one split's training or test strains (the panproteome features
# use the training labels). The strain list comes from the split's SPLIT_TABLES
# entry through split_train_test; DataSAIL keeps its original paths.
rule split_phenotype_dataframe:
    group: "split_phenotype_dataframe_batch"
    input:
        phenotype_dataframe = rules.phenotype_dataframe_creator.output,
        split_category = rules.split_train_test.output[0],
    output: OUT_DIR / "{split_method}" / "{antibiotic}" / "{split_category}_phenotype_dataframe.tsv",
    log: OUT_DIR / "{split_method}" / "logs" / "split_phenotype_dataframe_{antibiotic}_{split_category}.log",
    benchmark: BENCHMARKS_DIR / "split_phenotype_dataframe_{split_method}_{antibiotic}_{split_category}.tsv",
    conda: ENVS_DIR.format("miller"),
    container: CONTAINERS.format("miller:1.0.0")
    threads: 1,
    shell:
        r"""
	mlr --tsv \
        	join \
	        --implicit-tsv-header \
	        -j checksum \
	        -l 1 \
	        -r checksum \
	        -f {input.split_category} \
	        {input.phenotype_dataframe} \
        	> {output} 2> {log}        
	"""

# Stage target of the train/test split: the split tables of the chosen
# split_method (a stratified run does not run DataSAIL).
rule datasail:
    localrule: True
    input: expand(SPLIT_TABLES[SPLIT_METHOD](), antibiotic=ANTIBIOTICS)
    output: touch(OUT_DIR / "flags" / "datasail.done")
