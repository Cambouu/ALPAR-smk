import re
from pathlib import Path

from snakemake.exceptions import WorkflowError


# -----------------------
# Config
# -----------------------

WORKFLOW_DIR = Path(workflow.basedir)
configfile: WORKFLOW_DIR / "snakefiles" / "config" / "config.yaml"


# -----------------------
# Directories and Files
# -----------------------

# One organism per run. Its files follow one layout under data_dir:
#   <data_dir>/<species>/genomes/<antibiotic>/{Resistant,Susceptible}/*.fna
#   <data_dir>/<species>/db/<species>.gbff           (Snippy reference, Prokka --proteins)
#   <data_dir>/<species>/reference/<species>.fasta   (Prokka genus database)
# and its outputs go to <output_root>/<species>. Select it on the command line:
#   --config species=Acinetobacter_baumannii
# input_dir, output_dir, gbff_file and fasta_file override single paths.
SPECIES = str(config.get("species") or "")
DATA_DIR = Path(config.get("data_dir") or ".")
SPECIES_DIR = DATA_DIR / SPECIES


def species_path(key: str, default: Path) -> Path:
    value = config.get(key)
    return Path(value) if value else default


IN_DIR = species_path("input_dir", SPECIES_DIR / "genomes")
OUT_DIR = species_path("output_dir", Path(config.get("output_root") or ".") / SPECIES)
GBFF_FILE = species_path("gbff_file", SPECIES_DIR / "db" / f"{SPECIES}.gbff")
FASTA_FILE = species_path("fasta_file", SPECIES_DIR / "reference" / f"{SPECIES}.fasta")

# The reference files are rule inputs, so Snakemake reports them if missing.
if not IN_DIR.is_dir():
    raise WorkflowError(
        f"{IN_DIR} does not exist. Check species={SPECIES!r} and data_dir={str(DATA_DIR)!r} "
        "(layout: <data_dir>/<species>/{genomes,db/<species>.gbff,reference/<species>.fasta})."
    )

SNAKEFILES_DIR = WORKFLOW_DIR / "snakefiles"
SCRIPTS_DIR = SNAKEFILES_DIR / "scripts"
LOGS_DIR = OUT_DIR / "logs"
BENCHMARKS_DIR = OUT_DIR / "benchmarks"

# Helper scripts used from shell commands. They are globals rather than params:
# each run exports the workflow to a new directory, so a path in params would
# make finished jobs rerun ("params changed") after every relaunch.
LONG_TO_WIDE = SCRIPTS_DIR / "long_to_wide.sh"

if config_env := config.get("env_dir", None):
    # Use local environments from the specified path
    ENVS_DIR = str(Path(config_env) / "alpar-smk-{0}")
else:
    # Download environments from files at snakefiles/envs
    ENVS_DIR = str(SNAKEFILES_DIR / "envs" / "alpar-smk-{0}.yaml")

# These images were built independently from the corresponding Conda YAMLs.
# Select just one method: --sdm conda or --sdm apptainer.
# The template supplies the registry/image prefix; each rule supplies its own tag.
CONTAINERS = config.get("container_format", "docker://docker.io/cambouu/alpar-smk-{0}")

# Shell-only and completion rules inherit the general-purpose image.
container: CONTAINERS.format("python313:1.0.0")

# -----------------------
# Global Variables
# -----------------------

MAX_PYTHON_THREADS = min(workflow.cores, 32)

# Prokka genus database name; defaults to the first part of the species name.
GENUS = config.get("genus") or SPECIES.split("_")[0]
if not GENUS:
    raise WorkflowError("Set species (or genus) in the config.")
RESISTANCE_STATUS_MAPPING = {
    'Resistant': 1,
    'Susceptible': 0,
}
ANTIBIOTICS = tuple(antibiotic.name for antibiotic in IN_DIR.iterdir())

# Named feature sets: which families are merged into one model table.
FEATURE_SETS = {name: list(families) for name, families in config.get("feature_sets", {}).items()}
# A list in the config file, or "snp_gpa,gpa_panproteome" on the command line.
_ml_sets = config.get("ml_feature_sets") or ["snp_gpa"]
ML_FEATURE_SETS = _ml_sets.split(",") if isinstance(_ml_sets, str) else list(_ml_sets)
for _name in ML_FEATURE_SETS:
    if _name not in FEATURE_SETS:
        raise WorkflowError(f"ml_feature_sets: {_name!r} is not defined in feature_sets.")
# PRPS reads the table of the first set.
PRIMARY_FEATURE_SET = ML_FEATURE_SETS[0]

# Train/test split of the models: datasail (cluster split) and/or stratified
# (random, stratified by label). A list in the config, a comma list on the CLI.
SPLIT_METHOD_NAMES = ("datasail", "stratified")
_splits = config.get("split_methods") or ["datasail"]
SPLIT_METHODS = _splits.split(",") if isinstance(_splits, str) else list(_splits)
for _method in SPLIT_METHODS:
    if _method not in SPLIT_METHOD_NAMES:
        raise WorkflowError(f"split_methods: {_method!r} is not one of {', '.join(SPLIT_METHOD_NAMES)}.")
# The panproteome log-odds features are fitted on the DataSAIL training strains,
# so with another split they would see the labels of test strains.
if any(method != "datasail" for method in SPLIT_METHODS):
    for _name in ML_FEATURE_SETS:
        if "panproteome" in FEATURE_SETS[_name]:
            raise WorkflowError(
                f"ml_feature_sets: {_name!r} uses panproteome features, which are fitted on the "
                "DataSAIL split; train it with split_methods=datasail only."
            )

wildcard_constraints:
    antibiotic="(?:" + "|".join(re.escape(name) for name in ANTIBIOTICS) + ")",
    feature_set="(?:" + "|".join(re.escape(name) for name in FEATURE_SETS) + ")",
    split_method="(?:" + "|".join(SPLIT_METHOD_NAMES) + ")",
    split_category="(?:train|test)",

# -----------------------
# Auxiliary snakefiles
# -----------------------

# Preprocessing
include: SNAKEFILES_DIR / "data_preprocessing.smk"
include: SNAKEFILES_DIR / "genome_annotation.smk"
include: SNAKEFILES_DIR / "phylogeny.smk"
include: SNAKEFILES_DIR / "datasail.smk"

# Feature extraction
include: SNAKEFILES_DIR / "snp.smk"
include: SNAKEFILES_DIR / "gene_presence_absence.smk"
include: SNAKEFILES_DIR / "pangenome.smk"
include: SNAKEFILES_DIR / "feature_table.smk"

# Analysis
include: SNAKEFILES_DIR / "prps.smk"
include: SNAKEFILES_DIR / "gwas.smk"
include: SNAKEFILES_DIR / "ml.smk"


rule automatix:
    input:
        # Preprocessing
        rules.data_preprocessing.output,
        rules.genome_annotation.output,
        rules.phylogeny.output,
        rules.datasail.output,
        # Feature extraction
        rules.snp.output,
        rules.gene_presence_absence.output,
        rules.pangenome.output,
        rules.feature_table.output,
        # Analysis
        rules.prps.output,
        rules.gwas.output,
        rules.ml.output,
    output: touch(OUT_DIR / "flags" / "automatix.done")
    default_target: True

# -----------------------
# Save logs in temp directory
# -----------------------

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
