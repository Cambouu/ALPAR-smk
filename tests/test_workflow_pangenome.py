"""Exercise sharded, per-split pangenome execution and recovery with fake bio tools."""

from contextlib import contextmanager
from pathlib import Path
import os
import shutil
import subprocess
import importlib.util
import re
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml

REPO = Path(__file__).resolve().parents[1]
SHARD_RULES = (
    "align_clusters", "panpa_build_gfa", "bubblegun_runner",
    "bubble_features", "panpa_align", "gaf_lor_features",
)
REAL_SCRIPTS = ("write_input_paths.py", "shard_clusters.py", "for_each_cluster.sh")
# Three strains a, b, c; each protein header starts with its strain ("a_gene").
CLUSTERS = {
    "Cluster_0.fasta": ("a",),
    "Cluster_1.fasta": ("a", "b", "c"),
    "Cluster_2.fasta": ("c",),
    "Cluster_3.fasta": ("a", "c"),
}
# The same split for both antibiotics; the two methods differ.
SPLITS = {
    "datasail": {"train": {"a", "b"}, "test": {"c"}},
    "stratified": {"train": {"b", "c"}, "test": {"a"}},
}
DRUGS = ("drug_a", "drug_b")


class PangenomeWorkflowTest(unittest.TestCase):
    @contextmanager
    def fixture(self):
        with TemporaryDirectory(prefix="alpar-pangenome-") as temp:
            root = Path(temp)
            scripts = root / "scripts"
            scripts.mkdir()
            for name in REAL_SCRIPTS:
                shutil.copy2(REPO / "snakefiles/scripts" / name, scripts / name)
            # Scientific computations are stand-ins with the real per-cluster
            # command-line interfaces that the shard rules call.
            (scripts / "split_cluster_fasta.py").write_text('''
from pathlib import Path
out = Path(snakemake.output[0])
out.mkdir(parents=True)
for name, strains in CLUSTERS.items():
    (out / name).write_text("".join(f">{strain}_gene\\nMKT\\n" for strain in strains))
'''.replace("CLUSTERS", repr(CLUSTERS)))
            # Keeps the proteins of the split table's strains in the wildcard's category.
            (scripts / "cluster_fasta_splits.py").write_text('''
from pathlib import Path
out = Path(snakemake.output[0])
out.mkdir(parents=True)
rows = (line.split("\\t") for line in Path(snakemake.input.split_table).read_text().splitlines())
keep = {strain for strain, category in rows if category == snakemake.wildcards.split_category}
for path in Path(snakemake.input.cluster_store).glob("*.fasta"):
    lines = path.read_text().splitlines()
    records = [lines[index:index + 2] for index in range(0, len(lines), 2)]
    (out / path.name).write_text("".join(
        f"{header}\\n{sequence}\\n" for header, sequence in records
        if header[1:].split("_", 1)[0] in keep
    ))
''')
            # One feature per graph with at least two paths; every path must
            # belong to a strain of the training phenotype table.
            (scripts / "bubble_features.py").write_text('''
import argparse
from pathlib import Path
parser = argparse.ArgumentParser()
for flag in ("gfa-file", "bubble-gun", "phenotype-table", "log-file", "antibiotic", "output-file", "lor-lookup-file"):
    parser.add_argument("--" + flag, required=True)
args = parser.parse_args()
assert Path(args.bubble_gun).read_text().strip() == "{}"
assert not Path(args.log_file).exists() and Path(args.log_file).parent.is_dir()
graph = Path(args.gfa_file).read_text().splitlines()
strains = [line.split("\\t")[1].split("_", 1)[0] for line in graph if line.startswith("P")]
labelled = {line.split("\\t")[0] for line in Path(args.phenotype_table).read_text().splitlines()[1:]}
assert strains and set(strains) <= labelled, (strains, labelled)
cluster = Path(args.output_file).stem
features = len(strains) >= 2
rows = "".join(f"{strain}\\t{cluster}_chain_1\\t1.0\\n" for strain in strains)
Path(args.output_file).write_text(rows if features else "")
Path(args.lor_lookup_file).write_text(f">1>2\\t{cluster}_chain_1\\t1.0\\n" if features else "")
''')
            (scripts / "gaf_lor_features.py").write_text('''
import argparse
from pathlib import Path
parser = argparse.ArgumentParser()
for flag in ("gaf-file", "lor-lookup-file", "output-file", "log-file"):
    parser.add_argument("--" + flag, required=True)
args = parser.parse_args()
assert Path(args.lor_lookup_file).is_file()
cluster = Path(args.output_file).stem
strains = [line.split("\\t")[0].split("_", 1)[0] for line in Path(args.gaf_file).read_text().splitlines()]
Path(args.output_file).write_text("".join(f"{strain}\\t{cluster}_chain_1\\t1.0\\n" for strain in strains))
''')
            bindir = root / "bin"
            bindir.mkdir()
            tool = bindir / "tool"
            tool.write_text(f"#!{sys.executable}\n" + '''
from pathlib import Path
import os
import sys
args = sys.argv[1:]
def value(flag):
    return args[args.index(flag) + 1]
def headers(path):
    return [line[1:].split()[0] for line in Path(path).read_text().splitlines() if line.startswith(">")]
name = Path(sys.argv[0]).name
if os.environ.get("FAIL_TOOL") == name:
    sys.exit(17)
if name == "mafft":
    print(Path(args[-1]).read_text(), end="")
elif name == "PanPA":
    if "build_gfa" in args:
        msa = Path(value("--fasta_files"))
        paths = "".join(f"P\\t{header}\\t1+\\t*\\n" for header in headers(msa))
        Path(value("--out_dir"), msa.name + ".gfa").write_text("H\\tVN:Z:1.0\\n" + paths)
    elif "build_index" in args:
        inventory = Path(value("--fasta_list")).read_text()
        assert all(Path(path).is_file() for path in inventory.splitlines())
        Path(value("--out_index")).write_text(inventory)
    elif "align_single" in args:
        graph = Path(value("--gfa_files")).read_text().splitlines()
        # A graph without features must be skipped before alignment.
        assert sum(line.startswith("P") for line in graph) >= 2, value("--gfa_files")
        queries = headers(value("--seqs"))
        assert queries
        Path(value("--out_gaf")).write_text("".join(f"{query}\\t3\\t0\\t3\\t+\\t>1>2\\n" for query in queries))
# BubbleGun deliberately emits no file, exercising the no-bubble fallback.
''')
            tool.chmod(0o755)
            for name in ("mafft", "PanPA", "BubbleGun"):
                (bindir / name).symlink_to(tool)
            for name in ("clusters.clstr", "proteins.faa"):
                (root / name).touch()
            for method, categories in SPLITS.items():
                (root / f"{method}_splits.tsv").write_text("".join(
                    f"{strain}\t{category}\n"
                    for category, strains in categories.items() for strain in sorted(strains)
                ))
            (root / "Snakefile").write_text(f'''
from pathlib import Path
OUT_DIR = Path("out")
BENCHMARKS_DIR = OUT_DIR / "benchmarks"
SCRIPTS_DIR = Path({str(scripts)!r})
ENVS_DIR = {str(REPO / "snakefiles/envs/alpar-smk-{0}.yaml")!r}
CONTAINERS = "docker://docker.io/cambouu/alpar-smk-{{0}}"
ANTIBIOTICS = {DRUGS!r}
# pangenome.smk's own target builds this split; the tests also request the other.
SPLIT_METHOD = "datasail"
# More shards than clusters, so one shard is empty.
config.setdefault("pangenome_shards", 4)
wildcard_constraints:
    antibiotic = "drug_a|drug_b",
    split_method = "datasail|stratified",
    split_category = "train|test",
rule cdhit_runner:
    output: clstr="clusters.clstr"
rule combine_faa_files:
    output: "proteins.faa"
rule datasail_runner:
    output: "datasail_splits.tsv"
rule stratified_split_runner:
    output: "stratified_splits.tsv"
SPLIT_TABLES = {{
    "datasail": lambda: rules.datasail_runner.output[0],
    "stratified": lambda: rules.stratified_split_runner.output[0],
}}
rule split_phenotype_dataframe:
    localrule: True
    input: lambda wc: SPLIT_TABLES[wc.split_method]()
    output: "phenotypes/{{split_method}}/{{antibiotic}}/{{split_category}}_phenotype_dataframe.tsv"
    run:
        rows = [line.split("\\t") for line in Path(input[0]).read_text().splitlines()]
        Path(output[0]).write_text(f"checksum\\t{{wildcards.antibiotic}}\\n" + "".join(
            f"{{strain}}\\t1\\n" for strain, category in rows if category == wildcards.split_category
        ))
include: {str(REPO / "snakefiles/pangenome.smk")!r}
''')
            yield root

    def run_workflow(self, root, *args, fail_tool=None, triggers=("mtime",)):
        env = os.environ.copy()
        env["PATH"] = str(root / "bin") + os.pathsep + str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        if fail_tool:
            env["FAIL_TOOL"] = fail_tool
        return subprocess.run(
            [sys.executable, "-m", "snakemake", "--cores", "4", "--rerun-triggers", *triggers, *args],
            cwd=root, env=env, capture_output=True, text=True, timeout=300,
        )

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def targets(self):
        # The pangenome target builds one split (SPLIT_METHOD); the files of
        # both splits are requested directly.
        return ["pangenome", *[
            path
            for method in SPLITS for drug in DRUGS
            for path in (
                f"out/pangenome/{method}/{drug}/bubble_features_train.tsv",
                f"out/pangenome/{method}/{drug}/bubble_features_test.tsv",
                f"out/pangenome/{method}/{drug}/panpa/index.pickle",
            )
        ]]

    def manifests(self, root, method, drug):
        paths = sorted((root / "out/pangenome" / method / drug / "cluster_shards").glob("*.txt"))
        self.assertEqual([path.stem for path in paths], ["0000", "0001", "0002", "0003"])
        return {path.stem: path.read_text().split() for path in paths}

    def shard_of(self, root, method, drug, cluster):
        return next(shard for shard, names in self.manifests(root, method, drug).items() if cluster in names)

    def test_sharded_execution_and_single_shard_recovery(self):
        with self.fixture() as root:
            dry_run = self.run_workflow(
                root, "--dry-run", "--jobs", "2",
                "--profile", str(REPO / "snakefiles/profiles/htcondor-containers"),
                "--", *self.targets(),
            )
            self.assert_success(dry_run)
            dry_log = dry_run.stdout + dry_run.stderr
            # The profile loads the real config: one multithreaded job per
            # shard, rule, split method and antibiotic, and no Snakemake job
            # groups for the shard rules.
            config = yaml.safe_load((REPO / "snakefiles/config/config.yaml").read_text())
            for rule in SHARD_RULES:
                self.assertNotIn(f"Group job {rule} ", dry_log)
                self.assertEqual(
                    len(re.findall(rf"^rule {rule}:$", dry_log, re.M)),
                    config["pangenome_shards"] * len(SPLITS) * len(DRUGS), rule,
                )
            # Shard jobs take every core (--cores 4 here, 32 from the profile).
            self.assertIn("threads: 4", dry_log)
            self.assertNotIn("checkpoint", dry_log.lower())
            self.assert_success(self.run_workflow(root, "--", *self.targets()))
            self.assertTrue((root / "out/flags/pangenome.done").is_file())
            for method, categories in SPLITS.items():
                train, test = categories["train"], categories["test"]
                with_train = sorted(name for name, strains in CLUSTERS.items() if train & set(strains))
                for drug in DRUGS:
                    with self.subTest(method=method, drug=drug):
                        base = root / "out/pangenome" / method / drug
                        # Only clusters with a training protein are sharded.
                        manifests = self.manifests(root, method, drug)
                        self.assertEqual(sorted(name for names in manifests.values() for name in names), with_train)
                        self.assertIn([], manifests.values())
                        # Alignments, graphs and the index hold training proteins only.
                        alignments = list((base / "cluster_alignments").glob("*/*.fasta"))
                        self.assertEqual(sorted(path.name for path in alignments), with_train)
                        for path in alignments:
                            strains = {
                                line[1:].split("_", 1)[0]
                                for line in path.read_text().splitlines() if line.startswith(">")
                            }
                            self.assertTrue(strains and strains <= train, (path, strains))
                        graphs = sorted(path.name for path in (base / "panpa/gfa").glob("*/*.gfa"))
                        self.assertEqual(graphs, [name + ".gfa" for name in with_train])
                        index = (base / "panpa/index.pickle").read_text().splitlines()
                        self.assertEqual([Path(path).name for path in index], with_train)
                        self.assertTrue(all(Path(path).is_absolute() for path in index))
                        # Cluster_1 holds every strain, so its training graph is
                        # the only one with features; the test strain is aligned to it.
                        train_rows = (base / "bubble_features_train.tsv").read_text().splitlines()
                        test_rows = (base / "bubble_features_test.tsv").read_text().splitlines()
                        self.assertEqual({row.split("\t")[0] for row in train_rows}, train)
                        self.assertEqual({row.split("\t")[0] for row in test_rows}, test)
                        self.assertEqual(
                            {row.split("\t")[1] for row in train_rows + test_rows},
                            {"Cluster_1.fasta_chain_1"},
                        )
                        # Cluster_3 has a test protein but no feature, so it is not aligned.
                        shard3 = self.shard_of(root, method, drug, "Cluster_3.fasta")
                        self.assertFalse((base / f"panpa/alignments/{shard3}/Cluster_3.fasta.gaf").read_bytes())
            base = root / "out/pangenome/datasail/drug_a"
            shard0 = self.shard_of(root, "datasail", "drug_a", "Cluster_0.fasta")
            shard1 = self.shard_of(root, "datasail", "drug_a", "Cluster_1.fasta")
            self.assertNotEqual(shard0, shard1)
            # Cluster_0 has no test protein.
            self.assertFalse((base / f"panpa/alignments/{shard0}/Cluster_0.fasta.gaf").read_bytes())
            self.assertEqual((base / f"bubblegun/{shard0}/Cluster_0.fasta.json").read_text().strip(), "{}")
            retained = base / f"bubble_features/train/{shard1}/Cluster_1.fasta.tsv"
            retained_mtime = retained.stat().st_mtime_ns
            merged = base / "bubble_features_train.tsv"
            original = merged.read_bytes()
            shutil.rmtree(base / f"bubble_features/train/{shard0}")
            self.assert_success(self.run_workflow(root, "--", *self.targets()))
            self.assertEqual(retained.stat().st_mtime_ns, retained_mtime)
            self.assertEqual(merged.read_bytes(), original)
            # A failing graph tool must fail its shard, not yield an empty GAF.
            shard_gafs = base / f"panpa/alignments/{shard1}"
            shutil.rmtree(shard_gafs)
            failed = self.run_workflow(root, "--", str(shard_gafs.relative_to(root)), fail_tool="PanPA")
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(shard_gafs.exists())

    def test_relaunch_from_new_export_reruns_nothing(self):
        # Each controller run exports the workflow to a new directory. With the
        # profile's rerun triggers, finished jobs must stay finished.
        profile = yaml.safe_load(
            (REPO / "snakefiles/profiles/htcondor-containers/profile.v9+.yaml").read_text()
        )
        triggers = profile["rerun-triggers"]
        self.assertNotIn("code", triggers)
        with self.fixture() as root:
            self.assert_success(self.run_workflow(root, "--", *self.targets(), triggers=triggers))
            moved = root / "scripts_next_run"
            shutil.copytree(root / "scripts", moved)
            snakefile = root / "Snakefile"
            source = snakefile.read_text()
            self.assertEqual(source.count(repr(str(root / "scripts"))), 1)
            snakefile.write_text(source.replace(repr(str(root / "scripts")), repr(str(moved))))
            dry_run = self.run_workflow(root, "--dry-run", "--", *self.targets(), triggers=triggers)
            self.assert_success(dry_run)
            self.assertIn("Nothing to be done", dry_run.stdout + dry_run.stderr)

    def test_shards_balance_cluster_sizes_deterministically(self):
        spec = importlib.util.spec_from_file_location(
            "shard_clusters", REPO / "snakefiles/scripts/shard_clusters.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sizes = {"big.fasta": 100, "mid.fasta": 60, "small_a.fasta": 40, "small_b.fasta": 40, "tiny.fasta": 1}
        shards = module.assign_shards(sizes, 3)
        self.assertEqual(shards, module.assign_shards(dict(reversed(sizes.items())), 3))
        self.assertEqual(sorted(name for shard in shards for name in shard), sorted(sizes))
        self.assertEqual(sorted(sum(sizes[name] for name in shard) for shard in shards), [61, 80, 100])
        self.assertEqual(module.assign_shards({"only.fasta": 5}, 2), [["only.fasta"], []])

if __name__ == "__main__":
    unittest.main()
