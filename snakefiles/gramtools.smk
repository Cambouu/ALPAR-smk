from pathlib import Path

GRAMTOOLS_OUT_DIR = OUT_DIR / "gramtools"
GRAMTOOLS_LOGS_DIR = GRAMTOOLS_OUT_DIR / "logs"

# Train-only multi-gene Gramtools PRGs per antibiotic on DataSAIL splits.
SPLIT_GRAMTOOLS_DIR = GRAMTOOLS_OUT_DIR / "datasail" / "{antibiotic}"
SPLIT_GRAMTOOLS_LOGS_DIR = GRAMTOOLS_LOGS_DIR / "datasail" / "{antibiotic}"
GRAMTOOLS_BENCHMARK = "datasail_{antibiotic}"

GRAMTOOLS_CHUNK_COUNT = int(config.get("gramtools_chunks", 16))
GRAMTOOLS_CHUNKS = tuple(f"{index:04d}" for index in range(GRAMTOOLS_CHUNK_COUNT))

GRAMTOOLS_SAMPLE_BATCH_COUNT = int(config.get("gramtools_sample_batches", 2))
GRAMTOOLS_SAMPLE_BATCHES = tuple(f"{index:02d}" for index in range(GRAMTOOLS_SAMPLE_BATCH_COUNT))

# Script paths referenced as globals in shell commands (not params) so workflow
# exports to new run directories never trigger spurious reruns.
GRAMTOOLS_BUILD_SCRIPT = SCRIPTS_DIR / "gramtools_build_chunk.py"
GRAMTOOLS_GENOTYPE_SCRIPT = SCRIPTS_DIR / "gramtools_genotype_chunk.py"

GRAMTOOLS_CHUNK_MANIFEST = SPLIT_GRAMTOOLS_DIR / "chunks" / "{chunk}.txt"

wildcard_constraints:
    chunk = r"\d{4}",
    sample_batch = r"\d{2}",


# -----------------------
# Flanked Nucleotide CDS Extraction (reuses existing Prokka outputs)
# -----------------------

rule combine_ffn_with_flanks:
    input:
        # Depend on Prokka's declared .faa outputs so prokka_runner's output
        # signature stays unchanged (zero Prokka reruns on existing out2/).
        faa_files = lambda wc: expand(
            rules.prokka_runner.output.faa,
            sample = get_sample_names(wc),
        ),
    output:
        fasta = GRAMTOOLS_OUT_DIR / "combined_genes.ffn",
        index = GRAMTOOLS_OUT_DIR / "cds_flank_index.tsv",
    log: GRAMTOOLS_LOGS_DIR / "combine_ffn_with_flanks.log"
    benchmark: BENCHMARKS_DIR / "combine_ffn_with_flanks.tsv"
    params:
        flank_bp = int(config.get("gramtools_cds_flank_bp", 150)),
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 4
    script:
        SCRIPTS_DIR / "combine_ffn_with_flanks.py"


# -----------------------
# Map Existing CD-HIT Protein Clusters to Nucleotide CDSs
# -----------------------

use rule split_cluster_fasta as split_cluster_fasta_gramtools with:
    input:
        cdhit_clstr = rules.cdhit_runner.output.clstr,
        combined_proteins = rules.combine_ffn_with_flanks.output.fasta,
    output: directory(GRAMTOOLS_OUT_DIR / "cluster_sequences"),
    log: GRAMTOOLS_LOGS_DIR / "split_cluster_fasta_gramtools.log",
    benchmark: BENCHMARKS_DIR / "split_cluster_fasta_gramtools.tsv",


# Train-only nucleotide cluster FASTAs per antibiotic (test strains are
# genotyped directly from shredded whole assemblies, not Prokka/CD-HIT).
rule cluster_fasta_splits_gramtools:
    group: "cluster_fasta_splits_gramtools_batch"
    input:
        cluster_store = rules.split_cluster_fasta_gramtools.output[0],
        split_table = rules.datasail_runner.output[0],
    output: directory(SPLIT_GRAMTOOLS_DIR / "cluster_sequences" / "{split_category}"),
    log: SPLIT_GRAMTOOLS_LOGS_DIR / "cluster_fasta_splits_{split_category}.log",
    benchmark: BENCHMARKS_DIR / f"cluster_fasta_splits_gramtools_{GRAMTOOLS_BENCHMARK}_{{split_category}}.tsv",
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "cluster_fasta_splits.py"


TRAIN_GRAMTOOLS_SEQUENCES = expand(
    rules.cluster_fasta_splits_gramtools.output[0],
    split_category="train",
    allow_missing=True,
)[0]


rule shard_gramtools_clusters:
    group: "shard_gramtools_clusters_batch"
    input:
        cluster_store = TRAIN_GRAMTOOLS_SEQUENCES,
    output:
        cleaned_dir = directory(SPLIT_GRAMTOOLS_DIR / "cluster_sequences_clean"),
        manifests = expand(GRAMTOOLS_CHUNK_MANIFEST, chunk=GRAMTOOLS_CHUNKS, allow_missing=True),
        summary = SPLIT_GRAMTOOLS_DIR / "filtered_clusters_summary.tsv",
    log: SPLIT_GRAMTOOLS_LOGS_DIR / "shard_gramtools_clusters.log",
    benchmark: BENCHMARKS_DIR / f"shard_gramtools_clusters_{GRAMTOOLS_BENCHMARK}.tsv",
    params:
        min_cluster_strains = int(config.get("gramtools_min_cluster_strains", 2)),
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "shard_gramtools_clusters.py"


# -----------------------
# Nucleotide MAFFT Alignments (training strains only)
# -----------------------

rule align_gramtools_clusters:
    input:
        manifest = GRAMTOOLS_CHUNK_MANIFEST,
        cluster_store = rules.shard_gramtools_clusters.output.cleaned_dir,
    output: directory(SPLIT_GRAMTOOLS_DIR / "cluster_alignments" / "{chunk}")
    log: SPLIT_GRAMTOOLS_LOGS_DIR / "align_gramtools_clusters" / "{chunk}.log"
    benchmark: BENCHMARKS_DIR / f"align_gramtools_clusters_{GRAMTOOLS_BENCHMARK}_{{chunk}}.tsv"
    conda: ENVS_DIR.format("mafft")
    container: CONTAINERS.format("mafft:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        mkdir -p {output:q}
        export STORE={input.cluster_store:q} OUT={output:q}
        bash {FOR_EACH_CLUSTER:q} {input.manifest:q} {threads} {log:q} '
            mafft --nuc --auto --preservecase --thread 1 "$STORE/$1" > "$OUT/$1"'
        """


# -----------------------
# Chunked Multi-Gene Gramtools PRG Build & Genotyping
# -----------------------

rule gramtools_build_chunk:
    input:
        manifest = GRAMTOOLS_CHUNK_MANIFEST,
        alignments = rules.align_gramtools_clusters.output[0],
    output:
        gram_dir = directory(SPLIT_GRAMTOOLS_DIR / "build" / "{chunk}" / "gram_dir"),
        ref_fasta = SPLIT_GRAMTOOLS_DIR / "build" / "{chunk}" / "ref.fa",
        prgs_bed = SPLIT_GRAMTOOLS_DIR / "build" / "{chunk}" / "prgs.bed",
        cluster_refs = SPLIT_GRAMTOOLS_DIR / "build" / "{chunk}" / "cluster_refs.tsv",
    log: SPLIT_GRAMTOOLS_LOGS_DIR / "gramtools_build_chunk" / "{chunk}.log"
    benchmark: BENCHMARKS_DIR / f"gramtools_build_chunk_{GRAMTOOLS_BENCHMARK}_{{chunk}}.tsv"
    params:
        kmer_size = int(config.get("gramtools_kmer_size", 10)),
        max_nesting = int(config.get("gramtools_max_nesting", 5)),
        min_match_length = int(config.get("gramtools_min_match_length", 7)),
    conda: ENVS_DIR.format("gramtools")
    container: CONTAINERS.format("gramtools:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        python3 {GRAMTOOLS_BUILD_SCRIPT:q} \
            --manifest {input.manifest:q} \
            --alignments-dir {input.alignments:q} \
            --gram-dir {output.gram_dir:q} \
            --ref-fasta {output.ref_fasta:q} \
            --prgs-bed {output.prgs_bed:q} \
            --cluster-refs {output.cluster_refs:q} \
            --kmer-size {params.kmer_size} \
            --max-nesting {params.max_nesting} \
            --min-match-length {params.min_match_length} \
            --threads {threads} \
            --log-file {log:q}
        """


rule gramtools_genotype_chunk:
    input:
        gram_dir = rules.gramtools_build_chunk.output.gram_dir,
        sample_store = rules.rename_files.output.store,
        train = lambda wc: expand(rules.split_train_test.output, split_category=["train"], antibiotic=wc.antibiotic)[0],
        test = lambda wc: expand(rules.split_train_test.output, split_category=["test"], antibiotic=wc.antibiotic)[0],
    output:
        calls = SPLIT_GRAMTOOLS_DIR / "genotype" / "{chunk}" / "batch_{sample_batch}" / "calls.tsv.gz",
        site_meta = SPLIT_GRAMTOOLS_DIR / "genotype" / "{chunk}" / "batch_{sample_batch}" / "site_meta.json",
    log: SPLIT_GRAMTOOLS_LOGS_DIR / "gramtools_genotype_chunk" / "{chunk}_batch_{sample_batch}.log"
    benchmark: BENCHMARKS_DIR / f"gramtools_genotype_chunk_{GRAMTOOLS_BENCHMARK}_{{chunk}}_batch_{{sample_batch}}.tsv"
    params:
        batch_index = lambda wc: int(wc.sample_batch),
        num_batches = GRAMTOOLS_SAMPLE_BATCH_COUNT,
        read_length = int(config.get("gramtools_read_length", 150)),
        read_step = int(config.get("gramtools_read_step", 7)),
        threads_per_sample = int(config.get("gramtools_genotype_threads_per_sample", 2)),
        seed = 42,
        archive_dir = subpath(output.calls, parent=True),
    conda: ENVS_DIR.format("gramtools")
    container: CONTAINERS.format("gramtools:1.0.0")
    threads: workflow.cores
    shell:
        r"""
        python3 {GRAMTOOLS_GENOTYPE_SCRIPT:q} \
            --gram-dir {input.gram_dir:q} \
            --train-list {input.train:q} \
            --test-list {input.test:q} \
            --sample-store {input.sample_store:q} \
            --batch-index {params.batch_index} \
            --num-batches {params.num_batches} \
            --output-calls {output.calls:q} \
            --output-site-meta {output.site_meta:q} \
            --archive-dir {params.archive_dir:q}/sample_jvcfs \
            --read-length {params.read_length} \
            --read-step {params.read_step} \
            --threads {threads} \
            --threads-per-sample {params.threads_per_sample} \
            --seed {params.seed} \
            --log-file {log:q}
        """


# -----------------------
# Hierarchical jVCF -> Binary HAPG Long Feature Table
# -----------------------

rule jvcf_to_features:
    group: "jvcf_to_features_batch"
    input:
        calls = expand(
            rules.gramtools_genotype_chunk.output.calls,
            chunk=GRAMTOOLS_CHUNKS,
            sample_batch=GRAMTOOLS_SAMPLE_BATCHES,
            allow_missing=True,
        ),
        site_meta = expand(
            rules.gramtools_genotype_chunk.output.site_meta,
            chunk=GRAMTOOLS_CHUNKS,
            sample_batch=[GRAMTOOLS_SAMPLE_BATCHES[0]],
            allow_missing=True,
        ),
        cluster_refs = expand(
            rules.gramtools_build_chunk.output.cluster_refs,
            chunk=GRAMTOOLS_CHUNKS,
            allow_missing=True,
        ),
        cds_flank_index = rules.combine_ffn_with_flanks.output.index,
        train = lambda wc: expand(rules.split_train_test.output, split_category=["train"], antibiotic=wc.antibiotic)[0],
        test = lambda wc: expand(rules.split_train_test.output, split_category=["test"], antibiotic=wc.antibiotic)[0],
    output:
        features = SPLIT_GRAMTOOLS_DIR / "jvcf_features.tsv",
        annotations = SPLIT_GRAMTOOLS_DIR / "jvcf_site_annotations.tsv",
        summary = SPLIT_GRAMTOOLS_DIR / "jvcf_summary.tsv",
    log: SPLIT_GRAMTOOLS_LOGS_DIR / "jvcf_to_features.log"
    benchmark: BENCHMARKS_DIR / f"jvcf_to_features_{GRAMTOOLS_BENCHMARK}.tsv"
    params:
        min_count = int(config.get("jvcf_min_count", 1)),
        min_af = float(config.get("jvcf_min_af", 0.0)),
        include_flank_sites = bool(config.get("jvcf_include_flank_sites", False)),
        require_pass = bool(config.get("jvcf_require_pass", True)),
    conda: ENVS_DIR.format("python313")
    container: CONTAINERS.format("python313:1.0.0")
    threads: 1
    script:
        SCRIPTS_DIR / "jvcf_to_features.py"


rule gramtools:
    localrule: True
    input:
        expand(rules.jvcf_to_features.output.features, antibiotic=ANTIBIOTICS),
    output: touch(OUT_DIR / "flags" / "gramtools.done")
