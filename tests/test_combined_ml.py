"""Tests for phenotype/genotype alignment and all-NaN column handling in combined_ml.py."""

import ast
import csv
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "snakefiles" / "scripts" / "combined_ml.py"
sys.path.insert(0, str(REPO / "snakefiles"))
from scripts.feature_cells import cell_value, empty_is_missing  # noqa: E402


def load_helpers():
    """Load load_valid_phenotypes and load_aligned_genotypes without ML imports."""
    import numpy as np

    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    funcs = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"load_valid_phenotypes", "load_aligned_genotypes"}
    ]
    namespace = {
        "csv": csv,
        "math": math,
        "np": np,
        "Path": Path,
        "cell_value": cell_value,
        "empty_is_missing": empty_is_missing,
    }
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(SCRIPT), "exec"), namespace)
    return namespace["load_valid_phenotypes"], namespace["load_aligned_genotypes"]


class CombinedMlAlignmentTest(unittest.TestCase):
    def test_load_valid_phenotypes_skips_empty_and_code2(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        func = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_valid_phenotypes"
        )
        namespace = {"csv": csv, "math": math, "Path": Path}
        exec(compile(ast.Module(body=[func], type_ignores=[]), str(SCRIPT), "exec"), namespace)
        load_valid_phenotypes = namespace["load_valid_phenotypes"]

        with TemporaryDirectory(prefix="alpar-pheno-") as temp:
            pheno = Path(temp) / "phenotype_table.tsv"
            pheno.write_text(
                "checksum\tampicillin\tciprofloxacin\n"
                "s_r\t1\t0\n"
                "s_s\t0\t1\n"
                "s_empty\t\t1\n"
                "s_code2\t2\t0\n"
                "s_nan\tnan\t1\n",
                encoding="utf-8",
            )
            valid, total, skipped = load_valid_phenotypes(pheno, "ampicillin")
            self.assertEqual(total, 5)
            self.assertEqual(valid, {"s_r": 1.0, "s_s": 0.0})
            self.assertEqual(sorted(skipped), ["s_code2", "s_empty", "s_nan"])

            with self.assertRaises(ValueError):
                load_valid_phenotypes(pheno, "missing_drug")

    def test_multispecies_table_aligns_single_species_and_keeps_all_nan_columns(self):
        try:
            import numpy as np
        except ImportError as exc:
            self.skipTest(f"numpy unavailable: {exc}")

        load_valid_phenotypes, load_aligned_genotypes = load_helpers()
        with TemporaryDirectory(prefix="alpar-align-") as temp:
            root = Path(temp)
            pheno = root / "species_a_phenotypes.tsv"
            pheno.write_text(
                "checksum\tciprofloxacin\n"
                "a1\t1\n"
                "a2\t0\n"
                "a_unlabelled\t\n",
                encoding="utf-8",
            )
            # Shared wide table contains species B strains interleaved with species A,
            # plus an entire panproteome column built only on species B (all empty for A).
            geno = root / "shared_wide.tsv"
            geno.write_text(
                "hash\tgpa_shared\tgpa_b_only\tCluster_0.fasta_bubble_1\tCluster_9.fasta_chain_0\n"
                "b1\t1\t1\t0.5\t-1.2\n"
                "a1\t1\t\t0.8\t\n"
                "b2\t0\t1\t-0.3\t0.7\n"
                "a_unlabelled\t1\t\t0.2\t\n"
                "a2\t\t\t\t\n",
                encoding="utf-8",
            )

            valid, _, _ = load_valid_phenotypes(pheno, "ciprofloxacin")
            features, strain_to_idx, X, y, stats = load_aligned_genotypes(
                geno, valid, keep_missing=True
            )
            self.assertEqual(
                features,
                ["gpa_shared", "gpa_b_only", "Cluster_0.fasta_bubble_1", "Cluster_9.fasta_chain_0"],
            )
            self.assertEqual(strain_to_idx, {"a1": 0, "a2": 1})
            self.assertEqual(X.shape, (2, 4))
            self.assertEqual(y.tolist(), [1.0, 0.0])
            # Row a1: gpa_shared=1, gpa_b_only=0, bubble=0.8, b-only chain=NaN
            self.assertEqual(X[0, 0], 1.0)
            self.assertEqual(X[0, 1], 0.0)
            self.assertAlmostEqual(float(X[0, 2]), 0.8, places=5)
            self.assertTrue(np.isnan(X[0, 3]))
            # Row a2: gpa_shared=0, gpa_b_only=0, bubble=NaN, b-only chain=NaN
            self.assertEqual(X[1, 0], 0.0)
            self.assertEqual(X[1, 1], 0.0)
            self.assertTrue(np.isnan(X[1, 2]))
            self.assertTrue(np.isnan(X[1, 3]))
            # Stats confirm the b-only panproteome column is tracked as all-missing.
            self.assertEqual(stats["total_table_strains"], 5)
            self.assertEqual(stats["missing_columns"], 2)
            self.assertEqual(stats["missing_cells"], 3)
            self.assertEqual(stats["all_missing_columns"], 1)

    def test_xgb_handles_multispecies_table_and_all_nan_column_end_to_end(self):
        try:
            from scripts import combined_ml
        except ImportError as exc:
            self.skipTest(f"optional ML dependency unavailable: {exc}")

        with TemporaryDirectory(prefix="alpar-xgb-allnan-") as temp:
            root = Path(temp)
            geno = root / "shared.tsv"
            pheno = root / "pheno.tsv"
            train_txt = root / "train.txt"
            test_txt = root / "test.txt"

            geno_lines = [
                "hash\tgpa_signal\tgpa_other_species\tCluster_1.fasta_bubble_0\tCluster_2.fasta_chain_0"
            ]
            pheno_lines = ["checksum\tciprofloxacin"]
            train_ids = []
            test_ids = []

            # Interleave other-species strains before, between, and after species A strains.
            geno_lines.append("other_0\t1\t1\t0.5\t1.5")
            for i in range(12):
                sid_r = f"a_r_{i}"
                sid_s = f"a_s_{i}"
                geno_lines.append(f"{sid_r}\t1\t\t1.2\t")
                geno_lines.append(f"other_mid_{i}\t0\t1\t-0.2\t-0.9")
                geno_lines.append(f"{sid_s}\t\t\t-1.2\t")
                pheno_lines.append(f"{sid_r}\t1")
                pheno_lines.append(f"{sid_s}\t0")
                if i < 9:
                    train_ids.extend([sid_r, sid_s])
                else:
                    test_ids.extend([sid_r, sid_s])
            geno_lines.append("a_missing_pheno\t1\t\t0.1\t")
            pheno_lines.append("a_missing_pheno\t")

            geno.write_text("\n".join(geno_lines) + "\n", encoding="utf-8")
            pheno.write_text("\n".join(pheno_lines) + "\n", encoding="utf-8")
            train_txt.write_text("\n".join(train_ids) + "\n", encoding="utf-8")
            test_txt.write_text("\n".join(test_ids) + "\n", encoding="utf-8")

            handler = combined_ml.SnakemakeHandler(
                binary_mutation_table=geno,
                phenotype_table=pheno,
                train=train_txt,
                test=test_txt,
                best_params=root / "best_params.txt",
                model_file=root / "model.sav",
                result=root / "Result.txt",
                fia=root / "fia.txt",
                log_file=root / "ml.log",
                threads=2,
                mem_mb=2000,
                antibiotic="ciprofloxacin",
                model_type="xgb",
                feature_importance_analysis=True,
                save_model=True,
                param_grid_low_memory_mode=True,
                parallel_fits=1,
            )
            combined_ml.main(handler)
            result_text = handler.result.read_text(encoding="utf-8")
            self.assertIn("Matthews correlation coefficient: 1.0", result_text)
            self.assertTrue(handler.model_file.is_file())
            self.assertTrue(handler.fia.is_file())
            # The all-NaN column built only on the other species must get zero importance
            # (never appear in >0 FIA output).
            fia_text = handler.fia.read_text(encoding="utf-8")
            self.assertNotIn("Cluster_2.fasta_chain_0", fia_text)


if __name__ == "__main__":
    unittest.main()
