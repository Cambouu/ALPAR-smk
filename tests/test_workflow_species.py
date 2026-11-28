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

                def families(name):
                    wildcards = Wildcards(fromdict={"feature_set": name, "antibiotic": "ciprofloxacin"})
                    return [Path(path).name for path in tables(wildcards)]

                snp_gpa = families("snp_gpa")
                self.assertEqual(len(snp_gpa), 2)
                self.assertFalse(any("bubble" in name for name in snp_gpa))
                with_panproteome = families("snp_gpa_panproteome")
                self.assertIn("bubble_features_ciprofloxacin.tsv", with_panproteome)
                self.assertIn("bubble_features_test_ciprofloxacin.tsv", with_panproteome)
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


if __name__ == "__main__":
    unittest.main()
