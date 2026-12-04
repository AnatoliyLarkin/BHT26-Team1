"""Compatibility and numerical smoke tests for the single-cell method selector."""

import unittest

import anndata as ad
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy import sparse

from dynasty import score_sc
from dynasty.scoring import score_sc as original_score_sc


def example():
    genes = pd.Index(["TFA", "TFB", *[f"GENE{i}" for i in range(12)]])
    cells = pd.Index([f"cell-{i:02}" for i in range(28)])
    rng = np.random.default_rng(411)
    counts = rng.poisson(2.5, (len(cells), len(genes))).astype(np.int32)
    counts[:-2, 0] += 1
    counts[:-2, 1] += 1
    counts[-2] = 0
    counts[-2, 0] = 4
    counts[-2, -1] = 2
    counts[-1] = 0
    network = pd.DataFrame(
        [
            (tf, f"GENE{i}", -1.0 if i % 3 == 0 else 1.0)
            for tf, targets in (("TFA", range(6)), ("TFB", range(4, 10)))
            for i in targets
        ],
        columns=["source", "target", "weight"],
    )
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.log1p(counts.astype(np.float32))),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=genes),
    )
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.layers["scaled"] = adata.X.multiply(1.7)
    edges = np.ones(adata.n_obs - 1, dtype=np.float32)
    adata.obsp["connectivities"] = sparse.diags(
        [edges, edges], [-1, 1], format="csr"
    )
    return adata, network


class AlternativeMethodTests(unittest.TestCase):
    def test_default_and_explicit_ridge_keep_original_results(self):
        adata, network = example()
        for layer in (None, "scaled"):
            expected = original_score_sc(adata, network, layer=layer)
            for method in (None, "rIdGe"):
                with self.subTest(layer=layer, method=method):
                    options = {} if method is None else {"methods": method}
                    estimates, pvalues = score_sc(
                        adata, network, layer=layer, key_added="ridge_check", **options
                    )
                    assert_frame_equal(estimates, expected[0], check_exact=True)
                    assert_frame_equal(pvalues, expected[1], check_exact=True)
                    assert_frame_equal(adata.obsm["ridge_check_est"], expected[0])
                    assert_frame_equal(adata.obsm["ridge_check_pval"], expected[1])

    def test_alternatives_preserve_cell_order_and_mark_missing_evidence(self):
        adata, network = example()
        fit = np.arange(adata.n_obs) < 20
        for method in ("gEnErAlTf", "aUtOtF"):
            with self.subTest(method=method):
                estimates, pvalues = score_sc(
                    adata,
                    network,
                    methods=method,
                    tfs=["TFA"],
                    reference_mask=fit,
                    key_added="alternative",
                )
                self.assertTrue(estimates.index.equals(adata.obs_names))
                self.assertEqual(list(estimates.columns), ["TFA"])
                self.assertTrue(estimates.iloc[0].notna().all())
                self.assertTrue(estimates.iloc[-1].isna().all())
                self.assertTrue(pvalues.isna().all().all())
                self.assertTrue(pvalues.index.equals(estimates.index))
                self.assertTrue(pvalues.columns.equals(estimates.columns))
                assert_frame_equal(adata.obsm["alternative_est"], estimates)
                assert_frame_equal(adata.obsm["alternative_pval"], pvalues)
                if method.casefold() == "generaltf":
                    self.assertTrue(estimates.iloc[-2].isna().all())

    def test_multiple_methods_use_canonical_names_and_distinct_keys(self):
        adata, network = example()
        selected = score_sc(
            adata, network, methods=["ridge", "GeneralTF", "AutoTF"],
            key_added="dynasty_check",
        )
        self.assertEqual(list(selected), ["Ridge", "GeneralTF", "AutoTF"])
        for name, (estimates, pvalues) in selected.items():
            with self.subTest(method=name):
                assert_frame_equal(adata.obsm[f"dynasty_check_{name}_est"], estimates)
                assert_frame_equal(adata.obsm[f"dynasty_check_{name}_pval"], pvalues)
                single_estimates, single_pvalues = score_sc(adata, network, methods=name)
                assert_frame_equal(estimates, single_estimates)
                assert_frame_equal(pvalues, single_pvalues)

    def test_general_network_override_and_integer_x_counts(self):
        adata, network = example()
        alternate_network = network.assign(
            weight=np.where(network["weight"] > 0, -1.0, 1.0)
        )
        original, _ = score_sc(adata, network, methods="GeneralTF")
        expected, _ = score_sc(adata, alternate_network, methods="GeneralTF")
        self.assertFalse(expected.equals(original))
        # A caller may provide raw UMI counts directly in X, without a layer.
        integer_adata = adata.copy()
        integer_adata.X = integer_adata.layers["counts"].copy()
        del integer_adata.layers["counts"]
        estimates, _ = score_sc(
            integer_adata, network, methods="GeneralTF", general_net=alternate_network
        )
        assert_frame_equal(estimates, expected)

    def test_invalid_or_duplicate_methods_are_rejected(self):
        adata, network = example()
        for methods in ([], "missing", ["Ridge", "RIDGE"], ["AutoTF", "missing"]):
            with self.subTest(methods=methods):
                with self.assertRaises(ValueError):
                    score_sc(adata, network, methods=methods)

    def test_constant_library_keeps_finite_tied_scores(self):
        adata, network = example()
        counts = sparse.csr_matrix(np.full(adata.shape, 3, dtype=np.int32))
        adata.layers["counts"] = counts
        adata.X = counts.astype(np.float32).log1p()
        outputs = score_sc(adata, network, methods=["GeneralTF", "AutoTF"])
        for method, (estimates, pvalues) in outputs.items():
            with self.subTest(method=method):
                values = estimates.to_numpy()
                self.assertEqual(values.shape, (adata.n_obs, 2))
                self.assertTrue(np.isfinite(values).all())
                np.testing.assert_allclose(
                    values, np.broadcast_to(values[0], values.shape), atol=1e-8
                )
                self.assertTrue(pvalues.isna().all().all())


if __name__ == "__main__":
    unittest.main()
