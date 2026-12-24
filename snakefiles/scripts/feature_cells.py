"""Values of empty cells in the pivoted model table.

Every feature family writes long rows (strain, feature, value), and the pivot
leaves a cell empty where a strain has no row. SNP and GPA write only the
features a strain has (value 1), so their empty cells mean 0. A panproteome
log-odds feature (``Cluster_<n>.fasta_bubble_<id>`` or ``..._chain_<id>``) is
empty when the strain lacks the gene or its protein matched no scored path; a
gramtools jVCF feature (``jvcf_C<cluster>_S<site>_L<nest>``) is empty when the
site was not traversed (incompatible parent haplogroup or absent gene). The
model gets those cells as missing (NaN), distinct from 0.
"""
import math
import re

MISSING_AS_NAN = re.compile(
    r"(?:Cluster_\d+\.fasta_(?:bubble|chain)_\d+|jvcf_C\d+_S\d+_L\d+)"
)


def empty_is_missing(feature_name: str) -> bool:
    """True if an empty cell of this column is a missing value, not 0."""
    return MISSING_AS_NAN.fullmatch(feature_name) is not None


def cell_value(cell: str) -> float:
    """A cell as a float; empty or non-numeric cells give NaN."""
    if not cell:
        return math.nan
    try:
        return float(cell)
    except ValueError:
        return math.nan

