"""Tests for the cross-organism workflow (CrossOrganism.smk) and pooling helpers."""

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml
from snakemake.api import SnakemakeApi
from snakemake.iocontainers import Wildcards
from snakemake.settings.types import ConfigSettings, ResourceSettings

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "snakefiles"))
from scripts.cross_cluster_summary import summarize_clusters  # noqa: E402
from scripts.cross_pool_phenotypes import pool_split_phenotypes  # noqa: E402
from scripts.cross_pool_splits import pool_splits  # noqa: E402


class CrossOrganismHelpersTest(unittest.TestCase):
    def test_pool_splits_concatenates_and_rejects_duplicates(self):
        with TemporaryDirectory(prefix="alpar-cross-splits-") as temp:
            root = Path(temp)
            sp1 = root / "ec.tsv"
            sp2 = root / "ab.tsv"
            out = root / "pooled.tsv"
            sp1.write_text("aa1\ttrain\naa2\ttest\n", encoding="utf-8")
            sp2.write_text("bb1\ttrain\nbb2\ttest\n", encoding="utf-8")

            counts = pool_splits([sp1, sp2], ["Escherichia_coli", "Acinetobacter_baumannii"], out)
            self.assertEqual(
                counts,
                {
                    "Escherichia_coli": {"train": 1, "test": 1},
                    "Acinetobacter_baumannii": {"train": 1, "test": 1},
                },
            )
            self.assertEqual(
                out.read_text(encoding="utf-8").splitlines(),
                ["aa1\ttrain", "aa2\ttest", "bb1\ttrain", "bb2\ttest"],
            )

            # Duplicate checksum across species must fail.
            sp2_dup = root / "ab_dup.tsv"
            sp2_dup.write_text("aa1\ttrain\nbb2\ttest\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate strain checksum"):
                pool_splits([sp1, sp2_dup], ["Escherichia_coli", "Acinetobacter_baumannii"], out)

    def test_pool_split_phenotypes_pairs_drugs_and_keeps_only_split_category(self):
        with TemporaryDirectory(prefix="alpar-cross-pheno-") as temp:
            root = Path(temp)
            ec_pheno = root / "ec_pheno.tsv"
            ab_pheno = root / "ab_pheno.tsv"
            splits = root / "splits.tsv"
            out = root / "train_pheno.tsv"

            ec_pheno.write_text(
                "checksum\tampicillin\tciprofloxacin\n"
                "aa1\t1\t0\n"
                "aa2\t0\t1\n"
                "aa3\t\t1\n",
                encoding="utf-8",
            )
            ab_pheno.write_text(
                "checksum\tampicillin_sulbactam\tciprofloxacin\n"
                "bb1\t0\t1\n"
                "bb2\t1\t1\n",
                encoding="utf-8",
            )
            splits.write_text(
                "aa1\ttrain\naa2\ttest\nbb1\ttrain\nbb2\ttest\n",
                encoding="utf-8",
            )

            counts = pool_split_phenotypes(
                phenotype_files=[ec_pheno, ab_pheno],
                species_names=["Escherichia_coli", "Acinetobacter_baumannii"],
                species_antibiotics=["ampicillin", "ampicillin_sulbactam"],
                split_table=splits,
                antibiotic_group="ampicillin_paired",
                split_category="train",
                output_file=out,
            )
            self.assertEqual(
                counts,
                {
                    "Escherichia_coli": {"S": 0, "R": 1},
                    "Acinetobacter_baumannii": {"S": 1, "R": 0},
                },
            )
            self.assertEqual(
                out.read_text(encoding="utf-8").splitlines(),
                ["checksum\tampicillin_paired", "aa1\t1", "bb1\t0"],
            )

            # A training strain with an empty label must fail loudly.
            bad_splits = root / "bad_splits.tsv"
            bad_splits.write_text("aa3\ttrain\naa2\ttest\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid label"):
                pool_split_phenotypes(
                    phenotype_files=[ec_pheno, ab_pheno],
                    species_names=["Escherichia_coli", "Acinetobacter_baumannii"],
                    species_antibiotics=["ampicillin", "ampicillin_sulbactam"],
                    split_table=bad_splits,
                    antibiotic_group="ampicillin_paired",
                    split_category="train",
                    output_file=out,
                )

    def test_summarize_clusters_counts_species_combinations(self):
        with TemporaryDirectory(prefix="alpar-cross-summary-") as temp:
            root = Path(temp)
            ec = root / "ec.tsv"
            ab = root / "ab.tsv"
            kp = root / "kp.tsv"
            ec.write_text("checksum\tdrug\naa01\t1\n", encoding="utf-8")
            ab.write_text("checksum\tdrug\nbb01\t0\n", encoding="utf-8")
            kp.write_text("checksum\tdrug\ncc01\t1\n", encoding="utf-8")
            clstr = root / "cdhit.clstr"
            clstr.write_text(
                ">Cluster 0\n"
                "0\t100aa, >aa01_p1... *\n"
                "1\t100aa, >cc01_p2... at 90.00%\n"
                ">Cluster 1\n"
                "0\t100aa, >bb01_p1... *\n"
                ">Cluster 2\n"
                "0\t100aa, >aa01_p3... *\n"
                "1\t100aa, >bb01_p2... at 75.00%\n"
                "2\t100aa, >cc01_p3... at 80.00%\n",
                encoding="utf-8",
            )
            tsv_out = root / "summary.tsv"
            txt_out = root / "summary.txt"
            counts = summarize_clusters(
                clstr,
                [ec, ab, kp],
                ["Escherichia_coli", "Acinetobacter_baumannii", "Klebsiella_pneumoniae"],
                tsv_out,
                txt_out,
            )
            self.assertEqual(
                counts,
                {
                    ("Escherichia_coli", "Klebsiella_pneumoniae"): 1,
                    ("Acinetobacter_baumannii",): 1,
                    ("Escherichia_coli", "Acinetobacter_baumannii", "Klebsiella_pneumoniae"): 1,
                },
            )
            self.assertIn("Multi-species clusters (>=2 species): 2 (66.67%)", txt_out.read_text(encoding="utf-8"))


class CrossOrganismWorkflowTest(unittest.TestCase):
    @contextmanager
    def workflow(self, root: Path, **overrides):
        config = {
            "output_root": str(root / "out2"),
            "cross_output_dir": str(root / "out2" / "cross_organism"),
            "env_dir": None,
            **overrides,
        }
        with SnakemakeApi() as api:
            workflow_api = api.workflow(
                ResourceSettings(cores=32),
                config_settings=ConfigSettings(config=config),
                snakefile=REPO / "CrossOrganism.smk",
                workdir=root,
            )
            yield workflow_api._workflow

    def test_cross_organism_targets_inputs_and_profile_images(self):
        profile = yaml.safe_load(
            (REPO / "snakefiles" / "profiles" / "htcondor-containers-cross" / "profile.v9+.yaml").read_text(
                encoding="utf-8"
            )
        )
        with TemporaryDirectory(prefix="alpar-cross-wf-") as temp:
            root = Path(temp)
            with self.workflow(root) as workflow:
                rules = {rule.name: rule for rule in workflow.rules}
                out = root / "out2" / "cross_organism"

                # 6 models across 3 species and 3 shared antibiotic groups.
                results = {
                    Path(path) for path in rules["cross_ml"].input if str(path).endswith("_Result.txt")
                }
                expected_pairs = {
                    ("Escherichia_coli", "ciprofloxacin"),
                    ("Acinetobacter_baumannii", "ciprofloxacin"),
                    ("Escherichia_coli", "cefepime"),
                    ("Klebsiella_pneumoniae", "cefepime"),
                    ("Escherichia_coli", "ampicillin"),
                    ("Acinetobacter_baumannii", "ampicillin_sulbactam"),
                }
                self.assertEqual(
                    results,
                    {
                        out / "ml" / "datasail" / "gpa_panproteome" / sp / drug
                        / "seed_42_testsize_0.2_resampling_cv_xgb_FIA_gini_Result.txt"
                        for sp, drug in expected_pairs
                    },
                )

                # Verify paired beta-lactams point to ampicillin_paired shared table,
                # while keeping each species' own phenotype table and DataSAIL split.
                ml_in = rules["combined_ml"].input
                ab_wc = Wildcards(fromdict={"species": "Acinetobacter_baumannii", "antibiotic": "ampicillin_sulbactam"})
                ec_wc = Wildcards(fromdict={"species": "Escherichia_coli", "antibiotic": "ampicillin"})
                self.assertEqual(
                    Path(ml_in.binary_mutation_table(ab_wc)),
                    out / "feature_table" / "gpa_panproteome" / "datasail" / "merged_table_pivot_ampicillin_paired.tsv",
                )
                self.assertEqual(
                    Path(ml_in.binary_mutation_table(ec_wc)),
                    out / "feature_table" / "gpa_panproteome" / "datasail" / "merged_table_pivot_ampicillin_paired.tsv",
                )
                self.assertEqual(
                    Path(ml_in.train(ab_wc)),
                    root / "out2" / "Acinetobacter_baumannii" / "datasail" / "ampicillin_sulbactam" / "train.txt",
                )
                self.assertEqual(
                    Path(ml_in.phenotype_table(ab_wc)),
                    root / "out2" / "Acinetobacter_baumannii" / "data_preprocessing" / "phenotype_table.tsv",
                )

                # Every rule's container image must match the cross-organism profile.
                for rule in workflow.rules:
                    image = profile["set-resources"].get(rule.name, {}).get(
                        "container_image", profile["default-resources"]["container_image"]
                    )
                    self.assertEqual(image, rule.container_img.removeprefix("docker://"), rule.name)

                # Scaled memory resources for 3-species pooling.
                self.assertEqual(profile["set-resources"]["cdhit_runner"]["mem_mb"], 32000)
                self.assertEqual(profile["set-resources"]["split_cluster_fasta"]["mem_mb"], 128000)
                self.assertEqual(profile["set-resources"]["pivot_split_features_miller"]["mem_mb"], 32000)


if __name__ == "__main__":
    unittest.main()
