"""The organism is chosen with config `species`; feature sets choose the merged families."""
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from snakemake.api import SnakemakeApi
from snakemake.iocontainers import Wildcards
from snakemake.settings.types import ConfigSettings, ResourceSettings

REPO = Path(__file__).resolve().parents[1]
SPECIES = "Acinetobacter_baumannii"


class WorkflowSpeciesTest(unittest.TestCase):
    @contextmanager
    def workflow(self, root: Path, **config):
        with SnakemakeApi() as api:
            workflow_api = api.workflow(
                ResourceSettings(cores=2),
                config_settings=ConfigSettings(config={"env_dir": None, **config}),
                snakefile=REPO / "Snakefile",
                workdir=root,
            )
            yield workflow_api._workflow

    @staticmethod
    def species_layout(root: Path) -> Path:
        data = root / "data"
        for antibiotic in ("ampicillin_sulbactam", "ciprofloxacin"):
            (data / SPECIES / "genomes" / antibiotic / "Resistant").mkdir(parents=True)
        (data / SPECIES / "db").mkdir()
        (data / SPECIES / "reference").mkdir()
        (data / SPECIES / "db" / f"{SPECIES}.gbff").touch()
        (data / SPECIES / "reference" / f"{SPECIES}.fasta").touch()
        return data

    def test_paths_genus_and_antibiotics_follow_species(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            with self.workflow(root, species=SPECIES, data_dir=str(data),
                               output_root=str(root / "out2")) as workflow:
                g = workflow.globals
                self.assertEqual(g["IN_DIR"], data / SPECIES / "genomes")
                self.assertEqual(g["OUT_DIR"], root / "out2" / SPECIES)
                self.assertEqual(g["GBFF_FILE"], data / SPECIES / "db" / f"{SPECIES}.gbff")
                self.assertEqual(g["FASTA_FILE"], data / SPECIES / "reference" / f"{SPECIES}.fasta")
                self.assertEqual(g["GENUS"], "Acinetobacter")
                self.assertEqual(sorted(g["ANTIBIOTICS"]), ["ampicillin_sulbactam", "ciprofloxacin"])

    def test_missing_species_folder_is_reported(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            with self.assertRaises(Exception) as caught:
                with self.workflow(root, species="Nope_nope", data_dir=str(root)):
                    pass
            self.assertIn("Nope_nope", str(caught.exception))

    def test_feature_sets_select_family_tables(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            with self.workflow(root, species=SPECIES, data_dir=str(data),
                               output_root=str(root / "out2")) as workflow:
                tables = workflow.globals["feature_set_tables"]
                pangenome = root / "out2" / SPECIES / "pangenome"

                def families(name, **split):
                    wildcards = Wildcards(fromdict={"feature_set": name, "antibiotic": "ciprofloxacin", **split})
                    return [Path(path) for path in tables(wildcards)]

                snp_gpa = families("snp_gpa")
                self.assertEqual(len(snp_gpa), 2)
                self.assertFalse(any("bubble" in path.name for path in snp_gpa))
                for method in ("datasail", "stratified"):
                    with_panproteome = families("snp_gpa_panproteome", split_method=method)
                    self.assertEqual(with_panproteome[:2], snp_gpa)
                    self.assertEqual(with_panproteome[2:], [
                        pangenome / method / "ciprofloxacin" / "bubble_features_train.tsv",
                        pangenome / method / "ciprofloxacin" / "bubble_features_test.tsv",
                    ])
                self.assertEqual(workflow.globals["ML_FEATURE_SETS"], ["snp_gpa"])

    def test_unknown_ml_feature_set_is_rejected(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            with self.assertRaises(Exception) as caught:
                with self.workflow(root, species=SPECIES, data_dir=str(data),
                                   ml_feature_sets="snp_gpa,nope"):
                    pass
            self.assertIn("nope", str(caught.exception))

    def test_ml_target_follows_split_method(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            out = root / "out2" / SPECIES / "ml"
            for method in ("datasail", "stratified"):
                with self.subTest(method=method), self.workflow(
                    root, species=SPECIES, data_dir=str(data),
                    output_root=str(root / "out2"), split_method=method,
                ) as workflow:
                    rules = {rule.name: rule for rule in workflow.rules}
                    results = [Path(path) for path in rules["ml"].input if str(path).endswith("_Result.txt")]
                    self.assertEqual(len(results), 2)
                    self.assertEqual({path.parent.parent for path in results}, {out / method / "snp_gpa"})
                    # The split stage builds only the chosen split's tables.
                    tables = {Path(path).relative_to(root / "out2" / SPECIES).parts[0]
                              for path in rules["datasail"].input}
                    self.assertEqual(tables, {method})

    def test_split_method_is_one_choice(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            for config, message in (
                ({"split_method": "datasail,stratified"}, "pick one"),
                ({"split_method": "random"}, "pick one"),
                ({"split_methods": "datasail"}, "split_method"),
            ):
                with self.subTest(config=config):
                    with self.assertRaises(Exception) as caught:
                        with self.workflow(root, species=SPECIES, data_dir=str(data), **config):
                            pass
                    self.assertIn(message, str(caught.exception))

    def test_panproteome_sets_get_one_table_per_split(self):
        # Panproteome features are fitted on the split's training strains, so
        # such a set has a table per split method; snp_gpa keeps one table.
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            tables = root / "out2" / SPECIES / "feature_table"
            pivot = "merged_table_pivot_{antibiotic}.tsv"
            for method in ("datasail", "stratified"):
                with self.subTest(method=method), self.workflow(
                    root, species=SPECIES, data_dir=str(data),
                    output_root=str(root / "out2"), split_method=method,
                    ml_feature_sets="snp_gpa,snp_gpa_panproteome",
                ) as workflow:
                    model_table = workflow.globals["model_table"]
                    self.assertEqual(Path(model_table("snp_gpa", method)), tables / "snp_gpa" / pivot)
                    self.assertEqual(
                        Path(model_table("snp_gpa_panproteome", method)),
                        tables / "snp_gpa_panproteome" / method / pivot,
                    )
                    rules = {rule.name: rule for rule in workflow.rules}
                    self.assertEqual(len(rules["feature_table"].input), 2 + 2)
                    results = [Path(path) for path in rules["ml"].input if str(path).endswith("_Result.txt")]
                    out = root / "out2" / SPECIES / "ml"
                    self.assertEqual({path.parent.parent for path in results}, {
                        out / method / "snp_gpa", out / method / "snp_gpa_panproteome",
                    })
                    # The models read the split's table and train/test lists.
                    ml_inputs = rules["combined_ml"].input
                    wildcards = Wildcards(fromdict={
                        "split_method": method, "feature_set": "snp_gpa_panproteome",
                        "antibiotic": "ciprofloxacin",
                    })
                    self.assertEqual(
                        Path(ml_inputs.binary_mutation_table(wildcards)),
                        tables / "snp_gpa_panproteome" / method / "merged_table_pivot_ciprofloxacin.tsv",
                    )
                    for category in ("train", "test"):
                        self.assertEqual(
                            Path(getattr(ml_inputs, category)(wildcards)),
                            root / "out2" / SPECIES / method / "ciprofloxacin" / f"{category}.txt",
                        )
                    graphs = {Path(path).relative_to(root / "out2" / SPECIES / "pangenome").parts[:2]
                              for path in rules["pangenome"].input}
                    self.assertEqual(graphs, {
                        (method, antibiotic) for antibiotic in ("ampicillin_sulbactam", "ciprofloxacin")
                    })


class StratifiedSplitScriptTest(unittest.TestCase):
    def setUp(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn is only in the ml container")
        import sys
        sys.path.insert(0, str(REPO / "snakefiles" / "scripts"))
        import stratified_split
        self.module = stratified_split

    def test_split_is_stratified_reproducible_and_labelled_only(self):
        with TemporaryDirectory(prefix="alpar-split-tests-") as temp:
            table = Path(temp) / "phenotype.tsv"
            rows = ["checksum\tdrug\tother"]
            rows += [f"r{i}\t1\t" for i in range(40)]
            rows += [f"s{i}\t0\t1" for i in range(60)]
            rows += [f"n{i}\t\t1" for i in range(5)]
            table.write_text("\n".join(rows) + "\n")
            labels = self.module.load_labels(table, "drug")
            self.assertEqual(len(labels), 100)
            train, test = self.module.stratified_split(labels, 0.2, 42)
            self.assertEqual((len(train), len(test)), (80, 20))
            self.assertEqual(sum(labels[s] for s in test), 8)
            self.assertEqual(self.module.stratified_split(labels, 0.2, 42), (train, test))
            output = Path(temp) / "splits.tsv"
            self.module.write_splits(train, test, output)
            lines = output.read_text().splitlines()
            self.assertEqual(sum(line.endswith("\ttest") for line in lines), 20)


if __name__ == "__main__":
    unittest.main()
