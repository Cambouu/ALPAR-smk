from pathlib import Path

PANGENOME_OUT_DIR = OUT_DIR / "pangenome"
PANGENOME_LOGS_DIR = PANGENOME_OUT_DIR / "logs"

# CD-HIT clusters the proteins of all strains (no labels). Everything after
# that is fitted on one split: per split method and antibiotic, the graphs are
# built from the training strains' proteins only, the log-odds features use the
# training labels, and the test proteins are aligned to the training graph of
# the cluster CD-HIT put them in. A cluster without training proteins gets no graph.
SPLIT_PANGENOME_DIR = PANGENOME_OUT_DIR / "{split_method}" / "{antibiotic}"
SPLIT_PANGENOME_LOGS_DIR = PANGENOME_LOGS_DIR / "{split_method}" / "{antibiotic}"
SPLIT_BENCHMARK = "{split_method}_{antibiotic}"

# The clusters of each split method and antibiotic are processed in a fixed
# number of shards rather than one job per cluster. Tens of thousands of
# per-cluster jobs made Snakemake's checkpoint re-evaluation and group
# validation take hours and many GiB in the controller. A static shard count
# keeps the DAG known up front and needs no checkpoint.
#
# Each shard is one multithreaded job that processes its clusters in parallel
# (for_each_cluster.sh), giving a few large HTCondor jobs. Snakemake job groups
# are not used here: grouping 256 small shards took 22 minutes to plan and then
# deadlocked ("Out of jobs ready to be started", snakemake issue #823).
PANGENOME_SHARD_COUNT = int(config.get("pangenome_shards", 2))
PANGENOME_SHARDS = tuple(f"{index:04d}" for index in range(PANGENOME_SHARD_COUNT))
# Script paths are referenced as globals in shell commands, not params: each
# run exports the workflow to a new directory, and a path in params would make
# every finished job look changed ("params changed") after a relaunch.
FOR_EACH_CLUSTER = SCRIPTS_DIR / "for_each_cluster.sh"
BUBBLE_FEATURES_SCRIPT = SCRIPTS_DIR / "bubble_features.py"
GAF_LOR_FEATURES_SCRIPT = SCRIPTS_DIR / "gaf_lor_features.py"

wildcard_constraints:
    shard = r"\d{4}"

# ------------------------
# Split Clusters
# ------------------------

rule split_cluster_fasta:
    input:
        cdhit_clstr = rules.cdhit_runner.output.clstr,
        combined_proteins = rules.combine_faa_files.output[0],
    output: directory(PANGENOME_OUT_DIR / "cluster_sequences"),
    log: PANGENOME_LOGS_DIR / "split_cluster_fasta.log",
    benchmark: BENCHMARKS_DIR / "split_cluster_fasta.tsv",
    params:
        file_ext = ".fasta"
    conda: ENVS_DIR.format("python313"),
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1,
    script:
        SCRIPTS_DIR / "split_cluster_fasta.py"


# One FASTA per CD-HIT cluster with the proteins of one split's training or
# test strains (empty if the cluster has none).
rule cluster_fasta_splits:
    group: "cluster_fasta_splits_batch"
    input:
        cluster_store = rules.split_cluster_fasta.output[0],
        # A single path: the script validates it as one file.
        split_table = lambda wc: expand(SPLIT_TABLES[wc.split_method](), antibiotic=wc.antibiotic)[0],
    output: directory(SPLIT_PANGENOME_DIR / "cluster_sequences" / "{split_category}"),
    log: SPLIT_PANGENOME_LOGS_DIR / "cluster_fasta_splits_{split_category}.log",
    benchmark: BENCHMARKS_DIR / f"cluster_fasta_splits_{SPLIT_BENCHMARK}_{{split_category}}.tsv",
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "cluster_fasta_splits.py"


TRAIN_CLUSTER_SEQUENCES = expand(rules.cluster_fasta_splits.output[0], split_category="train", allow_missing=True)[0]
TEST_CLUSTER_SEQUENCES = expand(rules.cluster_fasta_splits.output[0], split_category="test", allow_missing=True)[0]


# Shards list the clusters with at least one training protein.
rule shard_clusters:
    localrule: True
    input: TRAIN_CLUSTER_SEQUENCES,
    output: expand(SPLIT_PANGENOME_DIR / "cluster_shards" / "{shard}.txt", shard=PANGENOME_SHARDS, allow_missing=True),
    script:
        SCRIPTS_DIR / "shard_clusters.py"

# Per-cluster files retain the FASTA filename (e.g. Cluster_0.fasta).
# PanPA appends .gfa to that filename; retaining it also preserves feature IDs.
# In each for_each_cluster.sh snippet, $1 is the cluster and $2 a tool log path.
SHARD_MANIFEST = SPLIT_PANGENOME_DIR / "cluster_shards" / "{shard}.txt"


# -----------------------
# Multiple Sequence Alignment: MAFFT (training proteins)
# -----------------------

rule align_clusters:
    input:
        manifest = SHARD_MANIFEST,
        cluster_store = TRAIN_CLUSTER_SEQUENCES,
    output: directory(SPLIT_PANGENOME_DIR / "cluster_alignments" / "{shard}")
    log: SPLIT_PANGENOME_LOGS_DIR / "align_clusters" / "{shard}.log"
    benchmark: BENCHMARKS_DIR / f"align_clusters_{SPLIT_BENCHMARK}_{{shard}}.tsv"
    conda: ENVS_DIR.format("mafft")
    container: CONTAINERS.format("mafft:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        mkdir -p {output:q}
        export STORE={input.cluster_store:q} OUT={output:q}
        bash {FOR_EACH_CLUSTER:q} {input.manifest:q} {threads} {log:q} '
            if [ "$(grep -c "^>" "$STORE/$1")" -eq 1 ]; then
                echo "Single sequence; skipping alignment."
                cp "$STORE/$1" "$OUT/$1"
            else
                mafft --auto --thread 1 "$STORE/$1" > "$OUT/$1"
            fi'
        """


# -----------------------
# Panproteome Graph: PanPA (training proteins)
# -----------------------

rule panpa_alignment_list:
    localrule: True
    input: expand(rules.align_clusters.output, shard=PANGENOME_SHARDS, allow_missing=True)
    output: SPLIT_PANGENOME_DIR / "panpa" / "alignments.txt"
    script:
        SCRIPTS_DIR / "write_input_paths.py"


# The index of the training graphs; no feature rule reads it (test proteins
# reach their graph through their CD-HIT cluster).
rule panpa_build_index:
    group: "panpa_build_index_batch"
    input:
        alignment_list = rules.panpa_alignment_list.output,
        alignments = expand(rules.align_clusters.output, shard=PANGENOME_SHARDS, allow_missing=True),
    output: SPLIT_PANGENOME_DIR / "panpa" / "index.pickle"
    log: SPLIT_PANGENOME_LOGS_DIR / "panpa_build_index.log"
    benchmark: BENCHMARKS_DIR / f"panpa_build_index_{SPLIT_BENCHMARK}.tsv"
    params:
        kmer_size = 10,
        window_size = 15,
        seed_limit = 0,
    conda: ENVS_DIR.format("panpa-vcf")
    container: CONTAINERS.format("panpa-vcf:1.0.0")
    threads: 1
    shell:
        r"""
        PanPA \
            --log_file {log:q} \
            build_index \
            --fasta_list {input.alignment_list:q} \
            --out_index {output:q} \
            --seeding_alg wk_min \
            --kmer_size {params.kmer_size} \
            --window {params.window_size} \
            --seed_limit {params.seed_limit}
        """


rule panpa_build_gfa:
    input:
        manifest = SHARD_MANIFEST,
        alignments = rules.align_clusters.output[0],
    output: directory(SPLIT_PANGENOME_DIR / "panpa" / "gfa" / "{shard}")
    log: SPLIT_PANGENOME_LOGS_DIR / "panpa_build_gfa" / "{shard}.log"
    benchmark: BENCHMARKS_DIR / f"panpa_build_gfa_{SPLIT_BENCHMARK}_{{shard}}.tsv"
    conda: ENVS_DIR.format("panpa-vcf")
    container: CONTAINERS.format("panpa-vcf:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        mkdir -p {output:q}
        export ALIGNMENTS={input.alignments:q} OUT={output:q}
        bash {FOR_EACH_CLUSTER:q} {input.manifest:q} {threads} {log:q} '
            PanPA --log_file "$2" build_gfa --fasta_files "$ALIGNMENTS/$1" --out_dir "$OUT" --cores 1'
        """


# -----------------------
# Bubble Annotation
# -----------------------

rule bubblegun_runner:
    input:
        manifest = SHARD_MANIFEST,
        gfa_dir = rules.panpa_build_gfa.output[0],
    output: directory(SPLIT_PANGENOME_DIR / "bubblegun" / "{shard}")
    log: SPLIT_PANGENOME_LOGS_DIR / "bubblegun_runner" / "{shard}.log"
    benchmark: BENCHMARKS_DIR / f"bubblegun_runner_{SPLIT_BENCHMARK}_{{shard}}.tsv"
    conda: ENVS_DIR.format("bubblegun")
    container: CONTAINERS.format("bubblegun:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        mkdir -p {output:q}
        export GFA={input.gfa_dir:q} OUT={output:q}
        bash {FOR_EACH_CLUSTER:q} {input.manifest:q} {threads} {log:q} '
            BubbleGun --log_file "$2" --in_graph "$GFA/$1.gfa" bchains --bubble_json "$OUT/$1.json"
            if [ ! -f "$OUT/$1.json" ]; then
                echo "No bubbles found."
                echo "{{}}" > "$OUT/$1.json"
            fi'
        """


# -----------------------
# Bubble Features: Train
# -----------------------

rule bubble_features:
    input:
        manifest = SHARD_MANIFEST,
        gfa_dir = rules.panpa_build_gfa.output[0],
        bubblegun_dir = rules.bubblegun_runner.output[0],
        phenotype_table = expand(rules.split_phenotype_dataframe.output[0], split_category="train", allow_missing=True)[0],
    output:
        output_dir = directory(SPLIT_PANGENOME_DIR / "bubble_features" / "train" / "{shard}"),
        lor_lookup_dir = directory(SPLIT_PANGENOME_DIR / "lor_lookup" / "{shard}"),
    log: SPLIT_PANGENOME_LOGS_DIR / "bubble_features" / "{shard}.log"
    benchmark: BENCHMARKS_DIR / f"bubble_features_{SPLIT_BENCHMARK}_{{shard}}.tsv"
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        mkdir -p {output.output_dir:q} {output.lor_lookup_dir:q}
        export SCRIPT={BUBBLE_FEATURES_SCRIPT:q} GFA={input.gfa_dir:q} BUBBLES={input.bubblegun_dir:q} \
            PHENOTYPES={input.phenotype_table:q} ANTIBIOTIC={wildcards.antibiotic:q} \
            OUT={output.output_dir:q} LOOKUP={output.lor_lookup_dir:q}
        # main() re-raises, so an exception fails the cluster; the file checks are a backstop.
        bash {FOR_EACH_CLUSTER:q} {input.manifest:q} {threads} {log:q} '
            python "$SCRIPT" \
                --gfa-file "$GFA/$1.gfa" --bubble-gun "$BUBBLES/$1.json" \
                --phenotype-table "$PHENOTYPES" --antibiotic "$ANTIBIOTIC" --log-file "$2" \
                --output-file "$OUT/$1.tsv" --lor-lookup-file "$LOOKUP/$1.tsv"
            test -f "$OUT/$1.tsv" && test -f "$LOOKUP/$1.tsv"'
        """


rule merge_bubble_features:
    localrule: True
    input: expand(rules.bubble_features.output.output_dir, shard=PANGENOME_SHARDS, allow_missing=True)
    output: SPLIT_PANGENOME_DIR / "bubble_features_train.tsv"
    shell:
        "find {input:q} -maxdepth 1 -type f -name '*.tsv' -print0 | sort -z | xargs -0 -r cat > {output:q}"


# -----------------------
# Bubble Features: Test
# -----------------------

rule panpa_align:
    input:
        manifest = SHARD_MANIFEST,
        gfa_dir = rules.panpa_build_gfa.output[0],
        lor_lookup_dir = rules.bubble_features.output.lor_lookup_dir,
        test_sequence_folder = TEST_CLUSTER_SEQUENCES,
    output: directory(SPLIT_PANGENOME_DIR / "panpa" / "alignments" / "{shard}")
    log: SPLIT_PANGENOME_LOGS_DIR / "panpa_align" / "{shard}.log"
    benchmark: BENCHMARKS_DIR / f"panpa_align_{SPLIT_BENCHMARK}_{{shard}}.tsv"
    conda: ENVS_DIR.format("panpa-vcf")
    container: CONTAINERS.format("panpa-vcf:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        mkdir -p {output:q}
        export GFA={input.gfa_dir:q} LOOKUP={input.lor_lookup_dir:q} QUERIES={input.test_sequence_folder:q} OUT={output:q}
        bash {FOR_EACH_CLUSTER:q} {input.manifest:q} {threads} {log:q} '
            query="$QUERIES/$1" lookup="$LOOKUP/$1.tsv" gaf="$OUT/$1.gaf"
            for required in "$query" "$lookup"; do
                if [ ! -f "$required" ]; then
                    echo "Missing input: $required"
                    exit 1
                fi
            done
            if [ ! -s "$query" ]; then
                echo "No test sequences; creating an empty GAF."
                : > "$gaf"
                exit 0
            fi
            # Without features in the training graph no alignment can yield one.
            if [ ! -s "$lookup" ]; then
                echo "No features in the training graph; creating an empty GAF."
                : > "$gaf"
                exit 0
            fi
            PanPA --log_file "$2" align_single \
                --gfa_files "$GFA/$1.gfa" --seqs "$query" --cores 1 --out_gaf "$gaf"
            # PanPA can finish successfully without emitting any alignments.
            if [ ! -f "$gaf" ]; then
                : > "$gaf"
            fi'
        """


rule gaf_lor_features:
    input:
        manifest = SHARD_MANIFEST,
        gaf_dir = rules.panpa_align.output[0],
        lor_lookup_dir = rules.bubble_features.output.lor_lookup_dir,
    output:
        output_dir = directory(SPLIT_PANGENOME_DIR / "bubble_features" / "test" / "{shard}"),
    log: SPLIT_PANGENOME_LOGS_DIR / "gaf_lor_features" / "{shard}.log"
    benchmark: BENCHMARKS_DIR / f"gaf_lor_features_{SPLIT_BENCHMARK}_{{shard}}.tsv"
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        mkdir -p {output.output_dir:q}
        export SCRIPT={GAF_LOR_FEATURES_SCRIPT:q} GAF={input.gaf_dir:q} LOOKUP={input.lor_lookup_dir:q} \
            OUT={output.output_dir:q}
        bash {FOR_EACH_CLUSTER:q} {input.manifest:q} {threads} {log:q} '
            python "$SCRIPT" --gaf-file "$GAF/$1.gaf" --lor-lookup-file "$LOOKUP/$1.tsv" \
                --output-file "$OUT/$1.tsv" --log-file "$2"'
        """


rule merge_bubble_features_test:
    localrule: True
    input: expand(rules.gaf_lor_features.output.output_dir, shard=PANGENOME_SHARDS, allow_missing=True)
    output: SPLIT_PANGENOME_DIR / "bubble_features_test.tsv"
    shell:
        "find {input:q} -maxdepth 1 -type f -name '*.tsv' -print0 | sort -z | xargs -0 -r cat > {output:q}"


# -----------------------
# Snakefile Target
# -----------------------

rule pangenome:
    localrule: True
    input:
        bubble_features_train = expand(rules.merge_bubble_features.output, split_method=[SPLIT_METHOD], antibiotic=ANTIBIOTICS),
        panpa_index = expand(rules.panpa_build_index.output, split_method=[SPLIT_METHOD], antibiotic=ANTIBIOTICS),
        bubble_features_test = expand(rules.merge_bubble_features_test.output, split_method=[SPLIT_METHOD], antibiotic=ANTIBIOTICS),
    output: touch(OUT_DIR / "flags" / "pangenome.done")
