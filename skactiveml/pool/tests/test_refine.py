import os
import unittest
from copy import deepcopy
from unittest import mock

import numpy as np
from joblib import cpu_count
from sklearn.datasets import load_breast_cancer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from skactiveml.classifier import ParzenWindowClassifier, SklearnClassifier
from skactiveml.pool import (
    CoreSet,
    DropQuery,
    EpistemicUncertaintySampling,
    GreedySamplingTarget,
    RandomSampling,
    Refine,
    SubSamplingWrapper,
    UHerding,
    UncertaintySampling,
)
from skactiveml.tests.template_query_strategy import (
    TemplateSingleAnnotatorPoolQueryStrategy,
)
from skactiveml.utils import MISSING_LABEL, unlabeled_indices


class DummyNonQueryStrategy:
    def query(self, **kwargs):
        pass


class ThreadCheckSampling(RandomSampling):
    """Random sampling that fails unless `OMP_NUM_THREADS` is `n_threads`."""

    def __init__(
        self, n_threads=None, missing_label=MISSING_LABEL, random_state=None
    ):
        super().__init__(
            missing_label=missing_label, random_state=random_state
        )
        self.n_threads = n_threads

    def query(
        self, X, y, candidates=None, batch_size=1, return_utilities=False
    ):
        n_threads = os.environ.get("OMP_NUM_THREADS")
        if n_threads != self.n_threads:
            raise AssertionError(
                f"`OMP_NUM_THREADS` is {n_threads}, not {self.n_threads}."
            )
        return super().query(
            X,
            y,
            candidates=candidates,
            batch_size=batch_size,
            return_utilities=return_utilities,
        )


class EmbeddingClassifier(SklearnClassifier):
    """Classifier whose embeddings differ from `X` and that counts its fits."""

    n_fits = 0

    def fit(self, X, y, sample_weight=None):
        type(self).n_fits += 1
        return super().fit(X, y, sample_weight=sample_weight)

    def predict(self, X, return_embeddings=False):
        y_pred = super().predict(X)
        return (y_pred, X[:, :3] ** 2) if return_embeddings else y_pred

    def predict_proba(self, X, return_embeddings=False):
        probas = super().predict_proba(X)
        return (probas, X[:, :3] ** 2) if return_embeddings else probas


class TestRefine(TemplateSingleAnnotatorPoolQueryStrategy, unittest.TestCase):
    def setUp(self):
        X, y = load_breast_cancer(return_X_y=True)
        X = StandardScaler().fit_transform(X)[:60]
        y = y[:60].astype(float)
        y[10:] = MISSING_LABEL
        self.X, self.y = X, y
        self.clf = ParzenWindowClassifier(
            classes=[0, 1], missing_label=MISSING_LABEL, random_state=0
        )
        query_default_params_clf = {
            "X": X,
            "y": y,
            "clf": self.clf,
            "fit_clf": True,
        }
        init_default_params = {
            "query_strategies": [
                RandomSampling(random_state=0),
                UncertaintySampling(random_state=0),
            ],
            "final_strategy": UncertaintySampling(random_state=0),
            "n_rounds": 2,
            "n_batches": 2,
            "subsample_ratio": 0.5,
            "random_state": 0,
            "missing_label": MISSING_LABEL,
        }
        init_default_params_multilabel = {
            "query_strategies": [
                RandomSampling(random_state=0, target_type="multi-label"),
                CoreSet(random_state=0, target_type="multi-label"),
                UncertaintySampling(random_state=0),
            ],
            "final_strategy": UncertaintySampling(random_state=0),
        }
        y_multilabel = np.full((20, 2), MISSING_LABEL, dtype=float)
        y_multilabel[:2] = [[0.0, 1.0], [1.0, 0.0]]
        query_default_params_clf_multilabel = {
            "X": X[:20],
            "y": y_multilabel,
            "clf": SklearnClassifier(
                MultiOutputClassifier(GaussianNB()),
                classes=[[0, 1], [0, 1]],
                missing_label=MISSING_LABEL,
                random_state=0,
            ),
        }
        super().setUp(
            qs_class=Refine,
            init_default_params=init_default_params,
            init_default_params_multilabel=init_default_params_multilabel,
            query_default_params_clf=query_default_params_clf,
            query_default_params_clf_multilabel=(
                query_default_params_clf_multilabel
            ),
        )

    def test_init_param_query_strategies(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (None, None),
            ([], TypeError),
            (RandomSampling(), TypeError),
            ([DummyNonQueryStrategy()], TypeError),
            ([RandomSampling(missing_label=-1)], None),
            ([RandomSampling(), CoreSet()], None),
        ]
        self._test_param("init", "query_strategies", test_cases)

    def test_init_param_final_strategy(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (None, None),
            (DummyNonQueryStrategy(), TypeError),
            (UncertaintySampling(missing_label=-1), None),
            (RandomSampling(), None),
        ]
        self._test_param("init", "final_strategy", test_cases)

    def test_init_param_clf_embedding_flag_name(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (1, TypeError),
            (None, None),
            (False, TypeError),
            (True, TypeError),
            ("return_embeddings", None),
            ({"return_embeddings": True}, None),
            ({"test": True}, TypeError),
        ]
        clf = EmbeddingClassifier(
            GaussianNB(), classes=[0, 1], missing_label=MISSING_LABEL
        )
        self._test_param(
            "init",
            "clf_embedding_flag_name",
            test_cases,
            replace_init_params={
                "query_strategies": None,
                "final_strategy": None,
            },
            replace_query_params={"clf": clf},
        )

    def test_init_param_n_rounds(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [(-1, ValueError), (1.0, TypeError), (0, None)]
        self._test_param("init", "n_rounds", test_cases)

    def test_init_param_n_batches(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [(0, ValueError), (1.0, TypeError), (1, None)]
        self._test_param("init", "n_batches", test_cases)

    def test_init_param_subsample_ratio(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (0.0, ValueError),
            (1.1, ValueError),
            (1, TypeError),
            ("0.5", TypeError),
            (1.0, None),
        ]
        self._test_param("init", "subsample_ratio", test_cases)

    def test_init_param_max_subsample_size(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [(0, ValueError), (1.0, TypeError), (5, None)]
        self._test_param("init", "max_subsample_size", test_cases)

    def test_init_param_filter_batch_size(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [(0, ValueError), (1.0, TypeError), (3, None)]
        self._test_param("init", "filter_batch_size", test_cases)

    def test_init_param_n_jobs(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (0, ValueError),
            (1.0, TypeError),
            ("multi", TypeError),
            (-1, None),
            (2, None),
        ]
        self._test_param("init", "n_jobs", test_cases)

    def test_init_param_parallel_dict(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (0, TypeError),
            ("multi", TypeError),
            ({"backend": "threading"}, None),
        ]
        self._test_param("init", "parallel_dict", test_cases)

        # `n_jobs` in `parallel_dict` is replaced by `n_jobs`.
        qs = Refine(**self.init_default_params, parallel_dict={"n_jobs": 2})
        with self.assertWarns(UserWarning):
            qs.query(**self.query_default_params_clf)

    def test_query_param_clf(self, test_cases=None):
        test_cases = [] if test_cases is None else test_cases
        test_cases += [
            (
                ParzenWindowClassifier(classes=[0, 1], missing_label=-1),
                ValueError,
            ),
            (ParzenWindowClassifier(classes=[0, 1]), None),
        ]
        super().test_query_param_clf(test_cases=test_cases)

        # Without a classifier, only estimator-free strategies can be used.
        init_params = deepcopy(self.init_default_params)
        init_params["query_strategies"] = [RandomSampling(), CoreSet()]
        init_params["final_strategy"] = CoreSet()
        qs = Refine(**init_params)
        query_indices = qs.query(X=self.X, y=self.y, clf=None, batch_size=2)
        self.assertEqual(query_indices.shape, (2,))

    def test_target_capabilities(self):
        self.assertEqual(
            Refine()._target_capabilities,
            UncertaintySampling()._target_capabilities
            & UHerding()._target_capabilities,
        )
        qs = Refine(**self.init_default_params)
        self.assertEqual(
            qs._target_capabilities,
            RandomSampling()._target_capabilities
            & UncertaintySampling()._target_capabilities,
        )
        # Regression is dropped since `UncertaintySampling` does not support
        # it, although `GreedySamplingTarget` does.
        qs = Refine(
            query_strategies=[GreedySamplingTarget()],
            final_strategy=UncertaintySampling(),
        )
        self.assertNotIn(
            ("regression", "single-output", "single-annotator"),
            qs._target_capabilities,
        )

    def test_query(self):
        query_params = deepcopy(self.query_default_params_clf)
        unlbld = unlabeled_indices(self.y)
        batch_size = 3

        # Without filtering, REFINE reduces to its final strategy.
        init_params = deepcopy(self.init_default_params)
        init_params["n_rounds"] = 0
        qs = Refine(**init_params)
        query_indices, utilities = qs.query(
            **query_params, batch_size=batch_size, return_utilities=True
        )
        _, expected_utilities = UncertaintySampling().query(
            **query_params, batch_size=batch_size, return_utilities=True
        )
        # Ties are broken randomly, so compare the utilities before the
        # first selection.
        np.testing.assert_allclose(utilities[0], expected_utilities[0])
        for b, idx in enumerate(query_indices):
            self.assertEqual(utilities[b, idx], np.nanmax(utilities[b]))
        self.assertEqual(qs.pool_sizes_, [len(unlbld)])
        np.testing.assert_array_equal(qs.refined_candidates_, unlbld)

        # Filtering shrinks the candidates monotonically, keeps at least
        # `batch_size` of them, and selects from the refined candidates.
        qs = Refine(**self.init_default_params)
        query_indices, utilities = qs.query(
            **query_params, batch_size=batch_size, return_utilities=True
        )
        self.assertEqual(len(qs.pool_sizes_), 3)
        self.assertEqual(qs.pool_sizes_[0], len(unlbld))
        self.assertTrue(np.all(np.diff(qs.pool_sizes_) <= 0))
        self.assertGreaterEqual(qs.pool_sizes_[-1], batch_size)
        refined = qs.refined_candidates_
        self.assertEqual(len(refined), qs.pool_sizes_[-1])
        self.assertTrue(np.isin(refined, unlbld).all())
        self.assertTrue(np.isin(query_indices, refined).all())
        filtered_out = np.setdiff1d(unlbld, refined)
        self.assertTrue(np.isneginf(utilities[:, filtered_out]).all())
        self.assertTrue(np.isfinite(utilities[0, refined]).all())
        self.assertTrue(np.isnan(utilities[:, np.isfinite(self.y)]).all())

        # Each round can keep at most `n_strategies * n_batches *
        # filter_batch_size` candidates.
        init_params = deepcopy(self.init_default_params)
        init_params["filter_batch_size"] = 4
        init_params["n_rounds"] = 1
        qs = Refine(**init_params)
        qs.query(**query_params, batch_size=1)
        self.assertLessEqual(qs.pool_sizes_[1], 2 * 2 * 4)

        # `max_subsample_size` caps the subsamples, so each batch of a
        # single random strategy comes from `max_subsample_size` candidates.
        init_params = deepcopy(self.init_default_params)
        init_params["query_strategies"] = [RandomSampling()]
        init_params["max_subsample_size"] = 2
        init_params["n_batches"] = 1
        init_params["n_rounds"] = 1
        init_params["filter_batch_size"] = 5
        qs = Refine(**init_params)
        qs.query(**query_params, batch_size=1)
        self.assertEqual(qs.pool_sizes_, [len(unlbld), 2])

        # A round leaving fewer than `batch_size` candidates stops the
        # filtering and keeps the candidates of the previous round.
        init_params = deepcopy(self.init_default_params)
        init_params["query_strategies"] = [RandomSampling()]
        init_params["n_batches"] = 1
        init_params["filter_batch_size"] = 1
        qs = Refine(**init_params)
        query_indices = qs.query(**query_params, batch_size=batch_size)
        self.assertEqual(qs.pool_sizes_, [len(unlbld)])
        self.assertEqual(len(np.unique(query_indices)), batch_size)

        # Each call of a strategy has its own seed, so the batches of a
        # strategy differ even if every subsample is the whole pool.
        init_params = deepcopy(self.init_default_params)
        init_params["query_strategies"] = [RandomSampling(random_state=0)]
        init_params["subsample_ratio"] = 1.0
        init_params["n_batches"] = 5
        init_params["n_rounds"] = 1
        qs = Refine(**init_params)
        qs.query(**query_params, batch_size=batch_size)
        self.assertGreater(qs.pool_sizes_[1], batch_size)

        # The calls of a round are independent, so running them in parallel
        # leaves the query unchanged.
        init_params = deepcopy(self.init_default_params)
        init_params["query_strategies"].append(CoreSet())
        expected = Refine(**init_params).query(
            **query_params, batch_size=batch_size, return_utilities=True
        )
        for parallel_dict in [None, {"backend": "threading"}]:
            qs = Refine(**init_params, n_jobs=2, parallel_dict=parallel_dict)
            query_indices, utilities = qs.query(
                **query_params, batch_size=batch_size, return_utilities=True
            )
            np.testing.assert_array_equal(query_indices, expected[0])
            np.testing.assert_array_equal(utilities, expected[1])

        # The classifier is fitted once with the sample weights.
        query_params["sample_weight"] = np.ones(len(self.y))
        qs = Refine(**self.init_default_params)
        query_indices = qs.query(**query_params, batch_size=batch_size)
        self.assertEqual(query_indices.shape, (batch_size,))

    def test_query_default_strategies(self):
        # `Refine()` works for single-output and multi-label targets and
        # equals REFINE with the documented strategies.
        for query_params, target_type in [
            (self.query_default_params_clf, "auto"),
            (self.query_default_params_clf_multilabel, "multi-label"),
        ]:
            with self.subTest(target_type=target_type):
                query_strategies = [
                    RandomSampling(target_type=target_type),
                    UncertaintySampling(method="margin_sampling"),
                    DropQuery(),
                    UHerding(),
                ]
                final_strategy = UHerding(
                    coverage_set="unlabeled", max_coverage_samples=20000
                )
                expected = Refine(
                    query_strategies=query_strategies,
                    final_strategy=final_strategy,
                    n_rounds=1,
                    n_batches=21,
                    subsample_ratio=0.4,
                    max_subsample_size=2000,
                    random_state=0,
                ).query(**query_params, batch_size=2, return_utilities=True)
                qs = Refine(random_state=0)
                query_indices, utilities = qs.query(
                    **query_params, batch_size=2, return_utilities=True
                )
                np.testing.assert_array_equal(query_indices, expected[0])
                np.testing.assert_array_equal(utilities, expected[1])
                self.assertEqual(len(qs.pool_sizes_), 2)
                # The passed parameters stay unchanged.
                self.assertIsNone(qs.query_strategies)
                self.assertIsNone(qs.final_strategy)

    def test_query_clf_embedding_flag_name(self):
        def parse(out):
            return out[0], None, out[1]

        for query_params, target_type, estimator, classes in [
            (self.query_default_params_clf, "auto", GaussianNB(), [0, 1]),
            (
                self.query_default_params_clf_multilabel,
                "multi-label",
                MultiOutputClassifier(GaussianNB()),
                [[0, 1], [0, 1]],
            ),
        ]:
            with self.subTest(target_type=target_type):
                clf = EmbeddingClassifier(
                    estimator, classes=classes, missing_label=MISSING_LABEL
                )
                query_params = {
                    **query_params,
                    "clf": clf,
                    "batch_size": 2,
                    "return_utilities": True,
                }

                # The flag equals passing the default strategies configured
                # for the embeddings.
                flag = {"return_embeddings": True}
                uherding_params = {
                    "predict_proba_dict": flag,
                    "predict_proba_parser": parse,
                    "temperatures": 1.0,
                }
                expected = Refine(
                    query_strategies=[
                        RandomSampling(target_type=target_type),
                        UncertaintySampling(method="margin_sampling"),
                        DropQuery(clf_embedding_flag_name=flag),
                        UHerding(**uherding_params),
                    ],
                    final_strategy=UHerding(
                        coverage_set="unlabeled",
                        max_coverage_samples=20000,
                        **uherding_params,
                    ),
                    random_state=0,
                ).query(**query_params)
                for name, n_jobs in [
                    ("return_embeddings", 1),
                    (flag, 1),
                    (flag, 2),
                ]:
                    EmbeddingClassifier.n_fits = 0
                    actual = Refine(
                        clf_embedding_flag_name=name,
                        n_jobs=n_jobs,
                        random_state=0,
                    ).query(**query_params)
                    np.testing.assert_array_equal(actual[0], expected[0])
                    np.testing.assert_array_equal(actual[1], expected[1])
                    # `UHerding` does not refit the classifier.
                    self.assertEqual(EmbeddingClassifier.n_fits, 1)

                # The embeddings are used instead of `X`.
                without = Refine(random_state=0).query(**query_params)
                self.assertFalse(
                    np.array_equal(without[1], expected[1], equal_nan=True)
                )

    def test_query_n_jobs_threads(self):
        # Without a chosen backend, the CPUs are split among the loky
        # processes, even if `OMP_NUM_THREADS` is set. With a chosen backend,
        # joblib passes `OMP_NUM_THREADS` on to every process.
        split = str(max(cpu_count() // 2, 1))
        env = "2" if split == "1" else "1"
        cases = [
            (2, None, split),
            (2, {"backend": "loky"}, env),
            (2, {"backend": None}, env),
            (2, {"backend": "threading"}, env),
            (1, None, env),
        ]
        init_params = deepcopy(self.init_default_params)
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": env}):
            for n_jobs, parallel_dict, n_threads in cases:
                with self.subTest(n_jobs=n_jobs, parallel_dict=parallel_dict):
                    init_params["query_strategies"] = [
                        ThreadCheckSampling(n_threads=n_threads)
                    ]
                    qs = Refine(
                        **init_params,
                        n_jobs=n_jobs,
                        parallel_dict=parallel_dict,
                    )
                    qs.query(**self.query_default_params_clf)

    def test_query_multilabel(self):
        query_params = deepcopy(self.query_default_params_clf_multilabel)
        qs = Refine(**self._multilabel_init_params())
        query_indices, utilities = qs.query(
            **query_params, batch_size=2, return_utilities=True
        )
        unlbld = unlabeled_indices(
            query_params["y"], target_type="multi-label"
        )
        self.assertEqual(query_indices.shape, (2,))
        self.assertTrue(np.isin(query_indices, qs.refined_candidates_).all())
        self.assertTrue(np.isin(qs.refined_candidates_, unlbld).all())
        self.assertEqual(utilities.shape, (2, len(query_params["X"])))

        # Running the calls of a round in parallel leaves the query unchanged.
        qs = Refine(**self._multilabel_init_params(), n_jobs=2)
        query_indices_parallel, utilities_parallel = qs.query(
            **query_params, batch_size=2, return_utilities=True
        )
        np.testing.assert_array_equal(query_indices_parallel, query_indices)
        np.testing.assert_array_equal(utilities_parallel, utilities)

    def test_query_unsupported_target(self):
        # A strategy that does not support multi-label targets is rejected,
        # even if it is never called, as with `n_rounds=0`.
        query_params = deepcopy(self.query_default_params_clf_multilabel)
        for n_rounds in [0, 1]:
            qs = Refine(
                query_strategies=[EpistemicUncertaintySampling()],
                final_strategy=UncertaintySampling(),
                n_rounds=n_rounds,
                random_state=0,
            )
            with self.assertRaisesRegex(ValueError, "multi-label"):
                qs.query(**query_params, batch_size=2)

    def test_query_nested_missing_label(self):
        # REFINE sets its missing label also for a wrapped strategy, so the
        # wrapper does not reject a mismatch with its own missing label.
        qs = Refine(
            query_strategies=[
                SubSamplingWrapper(
                    UncertaintySampling(missing_label=-1),
                    missing_label=-1,
                )
            ],
            final_strategy=SubSamplingWrapper(
                RandomSampling(missing_label=-1), missing_label=-1
            ),
            n_rounds=1,
            n_batches=2,
            random_state=0,
        )
        query_indices = qs.query(**self.query_default_params_clf)
        self.assertEqual(len(query_indices), 1)
