"""Unit tests for the Gramtools jVCF nucleotide extraction, sharding, genotyping parser, and HAPG feature builder."""

from __future__ import annotations

import gzip
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "snakefiles"))

from scripts.gramtools_build_chunk import (  # noqa: E402
    compute_right_pad_length,
    make_deterministic_spacer,
    read_first_msa_record,
)
from scripts.gramtools_genotype_chunk import (  # noqa: E402
    compute_site_hierarchy,
    is_gramtools_low_cov_loop_risk,
    parse_single_sample_jvcf,
    select_batch_strains,
    shred_assembly_to_fastq,
)


def _load_optional_script_module(module_name: str):
    """Import scripts that depend on pydantic/loguru when installed in the test Python."""
    try:
        return __import__(f"scripts.{module_name}", fromlist=["*"])
    except ImportError:
        return None


class GramtoolsStdlibHelpersTest(unittest.TestCase):
    def test_shred_assembly_splits_on_ambiguous_bases_and_covers_ends(self):
        with TemporaryDirectory(prefix="alpar-shred-") as tmp:
            root = Path(tmp)
            asm = root / "sample.fna"
            # 20bp ACGT + NNN + 12bp ACGT (too short for read_len=15) + 18bp ACGT
            asm.write_text(
                ">ctg1\n" + "ACGTACGTACGTACGTACGT" + "NNN" + "ACGTACGTACGT" + "N" + "TTTTCCCCAAAAGGGGCC\n",
                encoding="utf-8",
            )
            fq = root / "reads.fq"
            n_reads = shred_assembly_to_fastq(asm, fq, read_length=15, read_step=4)
            lines = fq.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), n_reads * 4)
            seqs = lines[1::4]
            quals = lines[3::4]
            self.assertTrue(all(len(s) == 15 and set(s) <= set("ACGT") for s in seqs))
            self.assertTrue(all(q == "I" * 15 for q in quals))
            # First segment (len 20, read_len 15, step 4): starts at 0, 4, and tail 5.
            # Last segment (len 18, read_len 15, step 4): starts at 0, and tail 3.
            self.assertEqual(n_reads, 5)
            self.assertEqual(seqs[0], "ACGTACGTACGTACG")
            self.assertEqual(seqs[2], "CGTACGTACGTACGT")
            self.assertEqual(seqs[-1], "TCCCCAAAAGGGGCC")

    def test_read_first_msa_record_strips_gaps_and_uppercases(self):
        with TemporaryDirectory(prefix="alpar-msa-") as tmp:
            msa = Path(tmp) / "Cluster_1.fasta"
            msa.write_text(
                ">s1_gene1\nacgt---TGCA\n>s2_gene1\nacgtttttgca\n",
                encoding="utf-8",
            )
            gene_id, seq, msa_len = read_first_msa_record(msa)
            self.assertEqual(gene_id, "s1_gene1")
            self.assertEqual(seq, "ACGTTGCA")
            self.assertEqual(msa_len, 11)
            self.assertEqual(compute_right_pad_length(len(seq), msa_len), 32)
            self.assertEqual(compute_right_pad_length(100, 250), 166)
            spacer = make_deterministic_spacer("Cluster_1", 40)
            self.assertEqual(len(spacer), 40)
            self.assertTrue(set(spacer) <= set("ACGT"))
            self.assertEqual(spacer, make_deterministic_spacer("Cluster_1", 40))
            self.assertNotEqual(spacer, make_deterministic_spacer("Cluster_2", 40))

    def test_compute_site_hierarchy_and_parse_single_sample_jvcf(self):
        # Mirrors exact gramtools v1.10.0 genotyped.json schema verified in Docker.
        jvcf = {
            "Child_Map": {"0": {"1": [1]}, "1": {"1": [2]}},
            "Lvl1_Sites": [0, 3],
            "Sites": [
                {
                    "SEG": "Cluster_10",
                    "POS": 241,
                    "ALS": ["ATATA", "ACGCA"],
                    "HAPG": [[1]],
                    "FT": [[]],
                    "DP": [30],
                },
                {
                    "SEG": "Cluster_10",
                    "POS": 250,
                    "ALS": ["G", "T"],
                    "HAPG": [[1]],
                    "FT": [[]],
                    "DP": [21],
                },
                {
                    "SEG": "Cluster_10",
                    "POS": 252,
                    "ALS": ["C", "A"],
                    "HAPG": [[]],
                    "FT": [[]],
                    "DP": [0],
                },
                {
                    "SEG": "Cluster_20",
                    "POS": 180,
                    "ALS": ["T", "C"],
                    "HAPG": [[2]],
                    "FT": [["LOW_CONF"]],
                    "DP": [5],
                },
            ],
        }
        hierarchy = compute_site_hierarchy(4, jvcf["Lvl1_Sites"], jvcf["Child_Map"])
        self.assertEqual(hierarchy, [(0, -1, -1), (1, 0, 1), (2, 1, 1), (0, -1, -1)])

        meta, calls = parse_single_sample_jvcf(jvcf)
        self.assertEqual(meta["num_sites"], 4)
        self.assertEqual(meta["sites"][1]["nesting_level"], 1)
        self.assertEqual(meta["sites"][1]["parent_site"], 0)
        self.assertEqual(meta["sites"][2]["nesting_level"], 2)
        self.assertEqual(
            calls,
            [
                (0, 1, 1, 30),
                (1, 1, 1, 21),
                (2, -1, 1, 0),
                (3, 2, 0, 5),
            ],
        )

    def test_select_batch_strains_is_disjoint_and_exhaustive(self):
        with TemporaryDirectory(prefix="alpar-batches-") as tmp:
            root = Path(tmp)
            train = root / "train.txt"
            test = root / "test.txt"
            train.write_text("s3\ns1\ns5\n", encoding="utf-8")
            test.write_text("s2\ns4\n", encoding="utf-8")
            b0 = select_batch_strains(train, test, 0, 2)
            b1 = select_batch_strains(train, test, 1, 2)
            self.assertEqual(set(b0) & set(b1), set())
            self.assertEqual(sorted(b0 + b1), ["s1", "s2", "s3", "s4", "s5"])

    def test_low_cov_loop_risk_detector(self):
        # Zero coverage -> safe (gramtools exits early without looping).
        self.assertFalse(
            is_gramtools_low_cov_loop_risk(
                {"Read_depth": {"Mean": 0.0}, "Quality": {"Error_rate_mean": 1e-4}}
            )
        )
        # Normal ~20x coverage -> safe.
        self.assertFalse(
            is_gramtools_low_cov_loop_risk(
                {"Read_depth": {"Mean": 18.5}, "Quality": {"Error_rate_mean": 1e-4}}
            )
        )
        # Tiny plasmid with 1 mapped read across ~33k sites under Q40 -> loop risk!
        self.assertTrue(
            is_gramtools_low_cov_loop_risk(
                {"Read_depth": {"Mean": 3.0e-5}, "Quality": {"Error_rate_mean": 1e-4}}
            )
        )
        # Same tiny plasmid retried with Phred 93 (err_rate=5e-10) -> safe!
        self.assertFalse(
            is_gramtools_low_cov_loop_risk(
                {"Read_depth": {"Mean": 3.0e-5}, "Quality": {"Error_rate_mean": 5.01e-10}}
            )
        )


class GramtoolsPipelineScriptsTest(unittest.TestCase):
    def test_combine_ffn_with_flanks_handles_both_strands_and_edge_clamping(self):
        mod = _load_optional_script_module("combine_ffn_with_flanks")
        if mod is None:
            self.skipTest("pydantic/loguru not installed in this Python")

        with TemporaryDirectory(prefix="alpar-flanks-") as tmp:
            root = Path(tmp)
            sample = "abc123"
            sdir = root / sample
            sdir.mkdir()
            # Contig length 30:
            # + strand gene at 1-based [4..9] -> 0-based [3:9] = "ATGCCC"
            #   left flank (flank_bp=5) clamped to 3 bases: "AAA"
            #   right flank = 5 bases: "TTTTT"
            # - strand gene at 1-based [21..26] -> 0-based [20:26] = "GGGCAT" (RC = "ATGCCC")
            #   genomic left flank = 5 bases [15:20] = "CCCCC" -> after RC becomes right flank "GGGGG"
            #   genomic right flank clamped to 4 bases [26:30] = "AAAA" -> after RC becomes left flank "TTTT"
            contig = "AAA" + "ATGCCC" + "TTTTT" + "G" + "CCCCC" + "GGGCAT" + "AAAA"
            self.assertEqual(len(contig), 30)
            (sdir / f"{sample}.fna").write_text(f">ctg1\n{contig}\n", encoding="utf-8")
            (sdir / f"{sample}.faa").write_text(
                ">LOC_00001 gene one (test)\nMP\n>LOC_00002 gene two\nMP\n",
                encoding="utf-8",
            )
            (sdir / f"{sample}.gff").write_text(
                "##gff-version 3\n"
                "ctg1\tProdigal\tCDS\t4\t9\t.\t+\t0\tID=LOC_00001;product=gene one\n"
                "ctg1\tProdigal\trRNA\t10\t15\t.\t+\t0\tID=LOC_00099;product=16S rRNA\n"
                "ctg1\tProdigal\tCDS\t21\t26\t.\t-\t0\tID=LOC_00002;product=gene two\n"
                "##FASTA\n",
                encoding="utf-8",
            )

            out_fa = root / "combined.ffn"
            out_idx = root / "index.tsv"
            handler = mod.CombineFfnHandler(
                faa_files=[sdir / f"{sample}.faa"],
                output_fasta=out_fa,
                output_index=out_idx,
                log_file=root / "combine.log",
                flank_bp=5,
                threads=1,
            )
            mod.combine_ffn_with_flanks(handler)

            seqs = mod.read_fasta_dict(out_fa)
            self.assertEqual(
                seqs,
                {
                    "abc123_LOC_00001_gene_one__test": "AAAATGCCCTTTTT",
                    "abc123_LOC_00002_gene_two": "TTTTATGCCCGGGGG",
                },
            )
            idx_lines = out_idx.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                idx_lines,
                [
                    "gene_id\tflank_left\tcds_len\tflank_right",
                    "abc123_LOC_00001_gene_one__test\t3\t6\t5",
                    "abc123_LOC_00002_gene_two\t4\t6\t5",
                ],
            )

    def test_shard_gramtools_clusters_filters_and_preserves_first_seq(self):
        mod = _load_optional_script_module("shard_gramtools_clusters")
        if mod is None:
            self.skipTest("pydantic/loguru not installed in this Python")

        with TemporaryDirectory(prefix="alpar-shard-") as tmp:
            root = Path(tmp)
            store = root / "train"
            store.mkdir()
            # Cluster_0: valid polymorphic (>=2 strains, >=2 unique ACGT seqs) + 1 non-ACGT dropped
            (store / "Cluster_0.fasta").write_text(
                ">s1_g0\nACGTACGT\n>s2_g0\nACGTTCGT\n>s3_g0\nACGTNCGT\n",
                encoding="utf-8",
            )
            # Cluster_1: singleton strain -> dropped
            (store / "Cluster_1.fasta").write_text(
                ">s1_g1a\nACGTACGT\n>s1_g1b\nACGTTCGT\n",
                encoding="utf-8",
            )
            # Cluster_2: monomorphic across 2 strains -> dropped
            (store / "Cluster_2.fasta").write_text(
                ">s1_g2\nAAAAAAAA\n>s2_g2\nAAAAAAAA\n",
                encoding="utf-8",
            )
            # Cluster_3: valid polymorphic
            (store / "Cluster_3.fasta").write_text(
                ">s2_g3\nCCCCCCCC\n>s1_g3\nCCCCCCCA\n",
                encoding="utf-8",
            )

            cleaned = root / "clean"
            manifests = [root / "chunks" / "0000.txt", root / "chunks" / "0001.txt"]
            summary = root / "summary.tsv"
            handler = mod.ShardGramtoolsHandler(
                cluster_store=store,
                cleaned_dir=cleaned,
                manifests=manifests,
                summary_tsv=summary,
                log_file=root / "shard.log",
                min_cluster_strains=2,
            )
            mod.shard_gramtools_clusters(handler)

            kept_names = sorted(p.name for p in cleaned.glob("*.fasta"))
            self.assertEqual(kept_names, ["Cluster_0.fasta", "Cluster_3.fasta"])
            # First sequence order preserved, non-ACGT dropped
            self.assertEqual(
                (cleaned / "Cluster_0.fasta").read_text(encoding="utf-8"),
                ">s1_g0\nACGTACGT\n>s2_g0\nACGTTCGT\n",
            )
            self.assertEqual(
                (cleaned / "Cluster_3.fasta").read_text(encoding="utf-8"),
                ">s2_g3\nCCCCCCCC\n>s1_g3\nCCCCCCCA\n",
            )
            listed = sorted(
                line.strip()
                for m in manifests
                for line in m.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            self.assertEqual(listed, ["Cluster_0.fasta", "Cluster_3.fasta"])

    def test_jvcf_to_features_hierarchical_hapg_and_null_masking(self):
        mod = _load_optional_script_module("jvcf_to_features")
        if mod is None:
            self.skipTest("pydantic/loguru not installed in this Python")

        with TemporaryDirectory(prefix="alpar-jvcf-") as tmp:
            root = Path(tmp)
            # Chunk 0000 with:
            #   Site 0 (Cluster_10, pos 20, L0, in CDS): outer bubble 3 branches (0=ATATA, 1=C(T,G)C, 2=GGG)
            #   Site 1 (Cluster_10, pos 75 > flank_left+cds_len, L1, nested under Site 0 hapg 1):
            #     inner SNP inside long CDS alt insertion -> inherits in_cds=True from Site 0!
            #   Site 2 (Cluster_10, pos 5,  L0, in left flank): skipped when include_flank_sites=False
            #   Site 3 (Cluster_20, pos 15, L0, in CDS): constant on train (all 0), alt only on test -> dropped!
            #   Site 4 (Cluster_10, pos 22, L1, nested under flank Site 2):
            #     spills into CDS coordinate range along flank insertion -> inherits in_cds=False -> dropped!
            build_dir = root / "build" / "0000"
            build_dir.mkdir(parents=True)
            refs_tsv = build_dir / "cluster_refs.tsv"
            refs_tsv.write_text(
                "cluster_name\tref_gene_id\tref_len\n"
                "Cluster_10\ts1_g10\t60\n"
                "Cluster_20\ts1_g20\t40\n",
                encoding="utf-8",
            )

            flank_idx = root / "cds_flank_index.tsv"
            flank_idx.write_text(
                "gene_id\tflank_left\tcds_len\tflank_right\n"
                "s1_g10\t10\t40\t10\n"
                "s1_g20\t10\t20\t10\n",
                encoding="utf-8",
            )

            geno_b0 = root / "genotype" / "0000" / "batch_00"
            geno_b0.mkdir(parents=True)
            meta_json = geno_b0 / "site_meta.json"
            meta_json.write_text(
                json.dumps(
                    {
                        "num_sites": 5,
                        "lvl1_sites": [0, 2, 3],
                        "child_map": {"0": {"1": [1]}, "2": {"1": [4]}},
                        "sites": [
                            {"site_idx": 0, "seg": "Cluster_10", "pos": 20, "ref_allele": "ATATA", "nesting_level": 0, "parent_site": -1, "parent_hapg": -1},
                            {"site_idx": 1, "seg": "Cluster_10", "pos": 75, "ref_allele": "G", "nesting_level": 1, "parent_site": 0, "parent_hapg": 1},
                            {"site_idx": 2, "seg": "Cluster_10", "pos": 5, "ref_allele": "A", "nesting_level": 0, "parent_site": -1, "parent_hapg": -1},
                            {"site_idx": 3, "seg": "Cluster_20", "pos": 15, "ref_allele": "C", "nesting_level": 0, "parent_site": -1, "parent_hapg": -1},
                            {"site_idx": 4, "seg": "Cluster_10", "pos": 22, "ref_allele": "T", "nesting_level": 1, "parent_site": 2, "parent_hapg": 1},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Train: s1 (branch 0), s2 (branch 1, inner 0), s3 (branch 1, inner 1), s4 (branch 2, inner null)
            # Test:  s5 (branch 1, inner 1; gene 20 alt), s6 (gene 10 absent -> dp=0 -> null!)
            calls_gz = geno_b0 / "calls.tsv.gz"
            with gzip.open(calls_gz, "wt", encoding="utf-8") as gz:
                gz.write("strain\tsite_idx\thapg\tfilter_pass\tdp\n")
                rows = [
                    ("s1", 0, 0, 1, 20), ("s1", 1, -1, 1, 0), ("s1", 2, 0, 1, 20), ("s1", 3, 0, 1, 20), ("s1", 4, -1, 1, 0),
                    ("s2", 0, 1, 1, 20), ("s2", 1, 0, 1, 20), ("s2", 2, 1, 1, 20), ("s2", 3, 0, 1, 20), ("s2", 4, 0, 1, 20),
                    ("s3", 0, 1, 1, 20), ("s3", 1, 1, 1, 20), ("s3", 2, 1, 1, 20), ("s3", 3, 0, 1, 20), ("s3", 4, 1, 1, 20),
                    ("s4", 0, 2, 1, 20), ("s4", 1, -1, 1, 0), ("s4", 2, 0, 1, 20), ("s4", 3, 0, 1, 20), ("s4", 4, -1, 1, 0),
                    ("s5", 0, 1, 1, 20), ("s5", 1, 1, 1, 20), ("s5", 2, 1, 1, 20), ("s5", 3, 1, 1, 20), ("s5", 4, 1, 1, 20),
                    ("s6", 0, 0, 1, 0),  ("s6", 1, -1, 1, 0), ("s6", 2, 0, 1, 0),  ("s6", 3, -1, 1, 0), ("s6", 4, -1, 1, 0),
                ]
                for r in rows:
                    gz.write("\t".join(map(str, r)) + "\n")

            train = root / "train.txt"
            test = root / "test.txt"
            train.write_text("s1\ns2\ns3\ns4\n", encoding="utf-8")
            test.write_text("s5\ns6\n", encoding="utf-8")

            out_feat = root / "jvcf_features.tsv"
            out_ann = root / "jvcf_ann.tsv"
            out_sum = root / "jvcf_summary.tsv"
            handler = mod.JvcfToFeaturesHandler(
                calls_files=[calls_gz],
                site_meta_files=[meta_json],
                cluster_refs_files=[refs_tsv],
                cds_flank_index=flank_idx,
                train_list=train,
                test_list=test,
                output_features=out_feat,
                output_annotations=out_ann,
                output_summary=out_sum,
                log_file=root / "jvcf.log",
                min_count=1,
                min_af=0.0,
                include_flank_sites=False,
                require_pass=True,
            )
            mod.jvcf_to_features(handler)

            emitted = {
                (parts[0], parts[1]): parts[2]
                for line in out_feat.read_text(encoding="utf-8").splitlines()
                for parts in [line.split("\t")]
            }
            # Site 2 (flank) and Site 3 (train-constant) must NOT be emitted.
            features = {feat for _, feat in emitted}
            self.assertEqual(features, {"jvcf_C10_S0_L0", "jvcf_C10_S1_L1"})

            # Site 0: s1=0, s2=1, s3=1, s4=1 (3rd branch collapsed to 1!), s5=1, s6 omitted (dp=0 -> NaN!)
            self.assertEqual(emitted[("s1", "jvcf_C10_S0_L0")], "0")
            self.assertEqual(emitted[("s2", "jvcf_C10_S0_L0")], "1")
            self.assertEqual(emitted[("s3", "jvcf_C10_S0_L0")], "1")
            self.assertEqual(emitted[("s4", "jvcf_C10_S0_L0")], "1")
            self.assertEqual(emitted[("s5", "jvcf_C10_S0_L0")], "1")
            self.assertNotIn(("s6", "jvcf_C10_S0_L0"), emitted)

            # Site 1 (nested L1): s1 omitted (null), s2=0, s3=1, s4 omitted (null), s5=1, s6 omitted
            self.assertNotIn(("s1", "jvcf_C10_S1_L1"), emitted)
            self.assertEqual(emitted[("s2", "jvcf_C10_S1_L1")], "0")
            self.assertEqual(emitted[("s3", "jvcf_C10_S1_L1")], "1")
            self.assertNotIn(("s4", "jvcf_C10_S1_L1"), emitted)
            self.assertEqual(emitted[("s5", "jvcf_C10_S1_L1")], "1")
            self.assertNotIn(("s6", "jvcf_C10_S1_L1"), emitted)


if __name__ == "__main__":
    unittest.main()
