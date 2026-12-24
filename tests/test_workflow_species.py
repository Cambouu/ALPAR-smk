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

                def families(name):
                    wildcards = Wildcards(fromdict={"feature_set": name, "antibiotic": "ciprofloxacin"})
                    return [Path(path) for path in tables(wildcards)]

                snp_gpa = families("snp_gpa")
                self.assertEqual(len(snp_gpa), 2)
                self.assertFalse(any("bubble" in path.name for path in snp_gpa))
                with_panproteome = families("snp_gpa_panproteome")
                self.assertEqual(with_panproteome[:2], snp_gpa)
                self.assertEqual(with_panproteome[2:], [
                    pangenome / "datasail" / "ciprofloxacin" / "bubble_features_train.tsv",
                    pangenome / "datasail" / "ciprofloxacin" / "bubble_features_test.tsv",
                ])
                gpa_only = families("gpa")
                self.assertEqual(gpa_only, [snp_gpa[1]])
                gpa_jvcf = families("gpa_jvcf")
                self.assertEqual(gpa_jvcf, [
                    snp_gpa[1],
                    root / "out2" / SPECIES / "gramtools" / "datasail" / "ciprofloxacin" / "jvcf_features.tsv",
                ])
                self.assertEqual(
                    Path(workflow.globals["model_table"]("gpa_jvcf")),
                    root / "out2" / SPECIES / "feature_table" / "gpa_jvcf" / "datasail" / "merged_table_pivot_{antibiotic}.tsv",
                )
                self.assertEqual(
                    Path(workflow.globals["model_table"]("gpa")),
                    root / "out2" / SPECIES / "feature_table" / "gpa" / "merged_table_pivot_{antibiotic}.tsv",
                )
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

    def test_only_datasail_produces_splits(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            out = root / "out2" / SPECIES
            for config in ({}, {"split_method": "datasail"}):
                with self.subTest(config=config), self.workflow(
                    root, species=SPECIES, data_dir=str(data), output_root=str(root / "out2"), **config,
                ) as workflow:
                    rules = {rule.name: rule for rule in workflow.rules}
                    self.assertNotIn("stratified_split_runner", rules)
                    self.assertEqual({Path(path) for path in rules["datasail"].input}, {
                        out / "datasail" / drug / "splits.tsv" for drug in ("ampicillin_sulbactam", "ciprofloxacin")
                    })
                    split_table = out / "datasail" / "{antibiotic}" / "splits.tsv"
                    self.assertEqual(Path(rules["split_train_test"].input[0]), split_table)
                    self.assertEqual(Path(rules["cluster_fasta_splits"].input.split_table), split_table)

    def test_removed_split_options_are_rejected(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            for key, value in (
                ("split_method", "stratified"),
                ("split_method", "datasail,stratified"),
                ("split_method", "random"),
                ("split_methods", ["datasail", "stratified"]),
                ("split_seed", 42),
                ("split_test_size", 0.2),
            ):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(Exception) as caught:
                        with self.workflow(root, species=SPECIES, data_dir=str(data), **{key: value}):
                            pass
                    self.assertIn(key, str(caught.exception))
                    self.assertIn("DataSAIL", str(caught.exception))

    def test_datasail_model_inputs_and_result_paths(self):
        with TemporaryDirectory(prefix="alpar-species-tests-") as temp:
            root = Path(temp)
            data = self.species_layout(root)
            out = root / "out2" / SPECIES
            tables = out / "feature_table"
            pivot = "merged_table_pivot_{antibiotic}.tsv"
            with self.workflow(
                root, species=SPECIES, data_dir=str(data), output_root=str(root / "out2"),
                ml_feature_sets="snp_gpa,snp_gpa_panproteome",
            ) as workflow:
                model_table = workflow.globals["model_table"]
                self.assertEqual(Path(model_table("snp_gpa")), tables / "snp_gpa" / pivot)
                self.assertEqual(
                    Path(model_table("snp_gpa_panproteome")),
                    tables / "snp_gpa_panproteome" / "datasail" / pivot,
                )
                rules = {rule.name: rule for rule in workflow.rules}
                self.assertEqual(len(rules["feature_table"].input), 4)
                results = {Path(path) for path in rules["ml"].input if str(path).endswith("_Result.txt")}
                self.assertEqual(results, {
                    out / "ml" / "datasail" / family / drug / "seed_42_testsize_0.2_resampling_cv_xgb_FIA_gini_Result.txt"
                    for family in ("snp_gpa", "snp_gpa_panproteome")
                    for drug in ("ampicillin_sulbactam", "ciprofloxacin")
                })
                ml_inputs = rules["combined_ml"].input
                wildcards = Wildcards(fromdict={
                    "feature_set": "snp_gpa_panproteome", "antibiotic": "ciprofloxacin",
                })
                self.assertEqual(
                    Path(ml_inputs.binary_mutation_table(wildcards)),
                    tables / "snp_gpa_panproteome" / "datasail" / "merged_table_pivot_ciprofloxacin.tsv",
                )
                for category in ("train", "test"):
                    self.assertEqual(
                        Path(getattr(ml_inputs, category)(wildcards)),
                        out / "datasail" / "ciprofloxacin" / f"{category}.txt",
                    )
                graphs = {Path(path).relative_to(out / "pangenome").parts[:2]
                          for path in rules["pangenome"].input}
                self.assertEqual(graphs, {
                    ("datasail", drug) for drug in ("ampicillin_sulbactam", "ciprofloxacin")
                })


if __name__ == "__main__":
    unittest.main()
