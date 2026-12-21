"""Tests for GWAS decision tree input filtering, NaN phenotype handling, and profile fixes."""

import ast
import csv
import itertools
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "snakefiles" / "scripts" / "decision_tree_input_creator.py"


def load_write_top_mutations_table():
    """Load the pure-Python table builder without requiring pandas/sklearn/loguru."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    func = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "write_top_mutations_table"
    )
    namespace = {"csv": csv, "itertools": itertools, "Path": Path}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(SCRIPT), "exec"), namespace)
    return namespace["write_top_mutations_table"]


class DecisionTreeInputCreatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.write_top_mutations_table = staticmethod(load_write_top_mutations_table())

    def test_long_format_binary_mutation_table_pivots_top_snps(self):
        with TemporaryDirectory(prefix="alpar-dt-long-") as temp:
            root = Path(temp)
            src = root / "binary_mutation_table.tsv"
            dst = root / "top.tsv"
            src.write_text(
                "s1\t100,A:G,snp\t1\n"
                "s1\t200,C:T,snp\t1\n"
                "s2\t300,G:A,snp\t1\n"
                "s3\t200,C:T,snp\t1\n",
                encoding="utf-8",
            )
            n_strains, n_features = self.write_top_mutations_table(
                src, ["200,C:T,snp", "100,A:G,snp", "200,C:T,snp"], dst
            )
            self.assertEqual((n_strains, n_features), (3, 2))
            rows = list(csv.reader(dst.open(encoding="utf-8"), delimiter="\t"))
            self.assertEqual(rows, [
                ["Strain", "200,C:T,snp", "100,A:G,snp"],
                ["s1", "1", "1"],
                ["s2", "0", "0"],
                ["s3", "1", "0"],
            ])

    def test_wide_format_binary_mutation_table_filters_columns(self):
        with TemporaryDirectory(prefix="alpar-dt-wide-") as temp:
            root = Path(temp)
            src = root / "wide.tsv"
            dst = root / "top.tsv"
            src.write_text(
                "Strain\t100,A:G,snp\t200,C:T,snp\t300,G:A,snp\n"
                "s1\t1\t1\t0\n"
                "s2\t0\t0\t1\n",
                encoding="utf-8",
            )
            n_strains, n_features = self.write_top_mutations_table(
                src, ["300,G:A,snp", "100,A:G,snp"], dst
            )
            self.assertEqual((n_strains, n_features), (2, 2))
            rows = list(csv.reader(dst.open(encoding="utf-8"), delimiter="\t"))
            self.assertEqual(rows, [
                ["Strain", "100,A:G,snp", "300,G:A,snp"],
                ["s1", "1", "0"],
                ["s2", "0", "1"],
            ])

    def test_decision_tree_skips_missing_and_code2_phenotypes(self):
        try:
            sys.path.insert(0, str(REPO / "snakefiles"))
            from scripts import decision_tree_input_creator as dt
        except ImportError as exc:
            self.skipTest(f"optional ML/GWAS dependency unavailable: {exc}")

        with TemporaryDirectory(prefix="alpar-dt-fit-") as temp:
            root = Path(temp)
            geno = root / "top.tsv"
            pheno = root / "pheno.tsv"
            result_txt = root / "result.txt"
            model_pkl = root / "model.pkl"

            geno_lines = ["Strain\tm1\tm2"]
            pheno_lines = ["checksum\tdrug_a\tdrug_b"]
            for i in range(10):
                geno_lines.append(f"r{i}\t1\t0")
                pheno_lines.append(f"r{i}\t1\t0")
                geno_lines.append(f"s{i}\t0\t1")
                pheno_lines.append(f"s{i}\t0\t1")
            # Missing (empty/NaN) and legacy code-2 rows must be dropped.
            geno_lines.extend(["na1\t1\t1", "code2\t0\t0"])
            pheno_lines.extend(["na1\t\t1", "code2\t2\t0"])

            geno.write_text("\n".join(geno_lines) + "\n", encoding="utf-8")
            pheno.write_text("\n".join(pheno_lines) + "\n", encoding="utf-8")

            dt.decision_tree(geno, pheno, "drug_a", 42, 0.2, result_txt, model_pkl)
            self.assertTrue(result_txt.is_file())
            self.assertTrue(model_pkl.is_file())
            self.assertIn("Accuracy score: 1.0", result_txt.read_text(encoding="utf-8"))

    def test_prps_profile_memory_is_64gb_and_mafft_forces_amino(self):
        profile = yaml.safe_load(
            (REPO / "snakefiles" / "profiles" / "htcondor-containers" / "profile.v9+.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(profile["set-resources"]["prps_runner"]["mem_mb"], 64000)
        self.assertEqual(profile["set-resources"]["prps_runner"]["htcondor_request_mem_mb"], 61035)
        pangenome = (REPO / "snakefiles" / "pangenome.smk").read_text(encoding="utf-8")
        self.assertIn("mafft --amino --auto", pangenome)


if __name__ == "__main__":
    unittest.main()
