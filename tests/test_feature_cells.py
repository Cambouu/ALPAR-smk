"""Empty cells of the model table: 0 for SNP and GPA, missing for panproteome log-odds."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "snakefiles"))
from scripts.feature_cells import cell_value, empty_is_missing  # noqa: E402


class FeatureCellsTest(unittest.TestCase):
    def test_only_panproteome_and_jvcf_columns_keep_empty_cells_missing(self):
        # Feature names written by bubble_features.py and jvcf_to_features.py.
        for name in (
            "Cluster_0.fasta_chain_0",
            "Cluster_34147.fasta_bubble_12",
            "jvcf_C0_S0_L0",
            "jvcf_C42_S7_L1",
        ):
            self.assertTrue(empty_is_missing(name), name)
        for name in (
            "2339166_G:A",  # SNP
            "676637238abec74c8061925ed17638bd3d6f79b7_EHGLCAJA_00557_heavy_chain_1",  # GPA
            "Cluster_1.fasta_bubble_",
            "Cluster_1.fasta_bubble_3_extra",
            "jvcf_C42_S7_L1_extra",
            "jvcf_C42_S7_",
        ):
            self.assertFalse(empty_is_missing(name), name)

    def test_cell_values(self):
        self.assertTrue(math.isnan(cell_value("")))
        # CRLF tables leave '\r' in cells; float() ignores it around a number.
        self.assertTrue(math.isnan(cell_value("\r")))
        self.assertEqual(cell_value("1\r"), 1.0)
        self.assertEqual(cell_value("-0.693"), -0.693)
        self.assertEqual(cell_value("0"), 0.0)


if __name__ == "__main__":
    unittest.main()
