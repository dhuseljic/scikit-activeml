"""REFINE: progressive filtering with an ensemble of query strategies."""

import warnings

import numpy as np
from joblib import (
    Parallel,
    cpu_count,
    delayed,
    effective_n_jobs,
    parallel_config,
)
from sklearn import clone

from ..base import SingleAnnotatorPoolQueryStrategy, SkactivemlClassifier
from ..utils import (
    MISSING_LABEL,
    call_func,
    check_equal_missing_label,
    check_scalar,
    check_type,
)
from ._drop_query import DropQuery
from ._random_sampling import RandomSampling
from ._uherding import UHerding
from ._uncertainty_sampling import UncertaintySampling


class Refine(SingleAnnotatorPoolQueryStrategy):
    """REFINE

    This class implements REFINE [1]_, an ensemble strategy with two stages.
    First, progressive filtering refines the candidates over `n_rounds`
    rounds. In each round, each strategy in `query_strategies` selects
    `n_batches` batches, each from a random subsample of the current
    candidates with a size of `subsample_ratio` times their number. The
    union of all selected samples forms the candidates of the next round.
    Second, `final_strategy` selects the batch from the refined candidates.
    The strategy calls of a round are independent and run in parallel with
    `n_jobs`.

    The default parameters come from experiments with this implementation and
    differ from [1]_. The final :class:`~skactiveml.pool.UHerding` covers the
    unlabeled samples instead of only the refined candidates, which are
    biased towards uncertain samples. With this coverage, one filtering round
    is as accurate as five. For the final stage and the filtering schedule of
    [1]_, set `final_strategy=UHerding()`, `n_rounds=5`, `n_batches=10`, and
    `max_subsample_size=None`, and pass the ensemble as `query_strategies`.

    Each strategy call uses its own clone of the strategy with REFINE's
    `missing_label`, which is also set for nested strategies, and a new seed
    drawn from REFINE's `random_state`, so the batches of a strategy are
    independent across batches and rounds. REFINE supports the target
    combinations that all its strategies support. Each row of a
    two-dimensional `y` is one sample, so it must be either fully labeled or
    fully unlabeled.

    Parameters
    ----------
    query_strategies : list of \
            skactiveml.base.SingleAnnotatorPoolQueryStrategy or None, \
            default=None
        The strategies used for progressive filtering. If `None`,
        :class:`~skactiveml.pool.RandomSampling`,
        :class:`~skactiveml.pool.UncertaintySampling` with
        `method='margin_sampling'`, :class:`~skactiveml.pool.DropQuery`, and
        :class:`~skactiveml.pool.UHerding` are used. They require a
        classifier.
    final_strategy : skactiveml.base.SingleAnnotatorPoolQueryStrategy or \
            None, default=None
        The strategy selecting the batch from the refined candidates. If
        `None`, `UHerding(coverage_set='unlabeled',
        max_coverage_samples=20000)` is used, whose kernel matrix has up to
        20,000 rows and one column per refined candidate.
    clf_embedding_flag_name : dict or str or None, default=None
        Flag, which the default strategies pass to the `predict` and
        `predict_proba` methods for getting the (learned) sample
        representations. It has no effect on strategies passed as
        `query_strategies` or `final_strategy`.

        - If `clf_embedding_flag_name is None`, the input samples `X` are
          used.
        - If `isinstance(clf_embedding_flag_name, str)`, we call::

            clf.predict_proba(X, **{clf_embedding_flag_name: True})

          and expect `(probas, embeddings)` as output, and accordingly
          `(y_pred, embeddings)` for `predict`.
        - If `isinstance(clf_embedding_flag_name, dict)`, we call::

            clf.predict_proba(X, **clf_embedding_flag_name)

          and expect the same outputs. Typical usage with `SkorchClassifier`
          is `clf_embedding_flag_name={"extra_outputs": "emb"}`.

        If it is set, the default :class:`~skactiveml.pool.UHerding` uses a
        temperature of 1, because calibrating the temperature would refit
        `clf` in each of its calls. Each strategy call still computes its
        predictions and embeddings anew. If `clf` is a large neural network,
        it is faster to compute the embeddings once and to pass them as `X`
        together with a classifier trained on them, e.g., the last layer of
        the network.
    n_rounds : int, default=1
        The number of filtering rounds. If `n_rounds=0`, `final_strategy`
        selects from all candidates.
    n_batches : int, default=21
        The number of batches each strategy selects per round. The query time
        grows with `n_batches` times the number of strategies, so fewer
        batches are sufficient for a larger ensemble.
    subsample_ratio : float, default=0.4
        The fraction of the current candidates that each strategy sees when
        selecting one batch. It must be in `(0, 1]`.
    max_subsample_size : int or None, default=2000
        If an integer, the maximum size of each subsample. This limits the
        cost of the strategies on large pools. It should be several times
        larger than the size of the filtering batches. If `None`, the size is
        not limited.
    filter_batch_size : int or None, default=None
        The size of the batches selected during filtering. If `None`, the
        `batch_size` of the query is used.
    n_jobs : int, default=1
        The number of strategy calls of a filtering round that run in
        parallel. If `n_jobs=-1`, all CPU cores are used. This is the
        simplest way to speed up the query on large pools, although fewer
        processes with several threads each can be faster on many cores.
        Each call queries its own copy of the strategy, so the results do not
        depend on `n_jobs`. Unless `parallel_dict` sets `backend`, the calls
        run in joblib's loky processes, each of which uses the number of CPUs
        divided by the number of processes as threads, even if a variable
        such as `OMP_NUM_THREADS` is set. For further details refer to
        `n_jobs` in `joblib.Parallel`.
    parallel_dict : dict or None, default=None
        Further arguments passed to `joblib.Parallel`. Note that `n_jobs`
        should not be set in `parallel_dict`. If it sets `backend`, the
        threads of each process are left to joblib, which passes a variable
        such as `OMP_NUM_THREADS` on to every process. Set `backend=None` to
        use the backend chosen with `joblib.parallel_config`.
    missing_label : scalar or string or np.nan or None, default=np.nan
        Value to represent a missing label.
    random_state : None or int or np.random.RandomState, default=None
        The random state to use.

    References
    ----------
    .. [1] D. Huseljic, M. Herde, L. Rauch, P. Hahn, and B. Sick. Cleaning
       the Pool: Progressive Filtering of Unlabeled Pools in Deep Active
       Learning. In IEEE/CVF Conf. Comput. Vis. Pattern Recognit., 2026.
    """

    def __init__(
        self,
        query_strategies=None,
        final_strategy=None,
        clf_embedding_flag_name=None,
        n_rounds=1,
        n_batches=21,
        subsample_ratio=0.4,
        max_subsample_size=2000,
        filter_batch_size=None,
        n_jobs=1,
        parallel_dict=None,
        missing_label=MISSING_LABEL,
        random_state=None,
    ):
        super().__init__(
            missing_label=missing_label, random_state=random_state
        )
        self.query_strategies = query_strategies
        self.final_strategy = final_strategy
        self.clf_embedding_flag_name = clf_embedding_flag_name
        self.n_rounds = n_rounds
        self.n_batches = n_batches
        self.subsample_ratio = subsample_ratio
        self.max_subsample_size = max_subsample_size
        self.filter_batch_size = filter_batch_size
        self.n_jobs = n_jobs
        self.parallel_dict = parallel_dict

    @property
    def _target_capabilities(self):
        query_strategies, final_strategy = self._resolve_strategies()
        strategies = [*query_strategies, final_strategy]
        capabilities = None
        for strategy in strategies:
            strategy_capabilities = getattr(
                strategy, "_target_capabilities", frozenset()
            )
            capabilities = (
                strategy_capabilities
                if capabilities is None
                else capabilities & strategy_capabilities
            )
        return frozenset(capabilities)

    def query(
        self,
        X,
        y,
        clf=None,
        fit_clf=True,
        sample_weight=None,
        candidates=None,
        batch_size=1,
        return_utilities=False,
    ):
        """Determines for which candidate samples labels are to be queried.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data set, usually complete, i.e., including the labeled
            and unlabeled samples.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Labels of the training data set (possibly including unlabeled ones
            indicated by `self.missing_label`).
        clf : skactiveml.base.SkactivemlClassifier or None, default=None
            Classifier passed to the strategies whose `query` accepts it.
        fit_clf : bool, default=True
            Defines whether `clf` is fitted on `X` and `y`. REFINE fits it
            once and passes the fitted classifier to all strategies.
        sample_weight : array-like of shape (n_samples,) or None, \
                default=None
            Weights of the training samples in `X`, passed to `clf` and the
            strategies whose `query` accepts them.
        candidates : None or array-like of shape (n_candidates,), \
                dtype=int, default=None
            - If `candidates` is `None`, the unlabeled samples from `(X,y)` are
              considered as `candidates`.
            - If `candidates` is of shape `(n_candidates,)` and of type
              `int`, `candidates` is considered as the indices of the
              samples in `(X,y)`.
        batch_size : int, default=1
            The number of samples to be selected in one AL cycle.
        return_utilities : bool, default=False
            If `True`, also return the utilities of `final_strategy`.

        Returns
        -------
        query_indices : numpy.ndarray of shape (batch_size,)
            The query indices indicate for which candidate sample a label is
            to be queried. They refer to the samples in `X`.
        utilities : numpy.ndarray of shape (batch_size, n_samples)
            The utilities of `final_strategy` for the refined candidates.
            Candidates that were filtered out get the utility `-np.inf`, and
            non-candidates, including the labeled samples, get `np.nan`.
        """
        check_type(
            self.clf_embedding_flag_name,
            "clf_embedding_flag_name",
            dict,
            str,
            type(None),
        )
        # A two-dimensional `y` is read as multi-label.
        mask_type = "multi-label" if np.ndim(y) == 2 else "single-output"
        query_strategies, final_strategy = self._resolve_strategies(mask_type)
        self._check_strategies(query_strategies, final_strategy)

        # Validate the inputs.
        X, y, candidates, batch_size, return_utilities = self._validate_data(
            X,
            y,
            candidates,
            batch_size,
            return_utilities,
            reset=True,
            target_type=mask_type,
        )
        # Passing `target_type` skips the capability check of
        # `_validate_data`, so REFINE checks it here. Otherwise, a strategy
        # that does not support `y` would not fail if it is never called,
        # e.g., the filtering strategies with `n_rounds=0`.
        self._check_mask_type(mask_type)

        # Indices of the candidates in `X`; the strategies query by index.
        _, mapping = self._transform_candidates(
            candidates, X, y, enforce_mapping=True, target_type=mask_type
        )

        # Check the parameters; filtering batches default to `batch_size`.
        check_scalar(self.n_rounds, "n_rounds", int, min_val=0)
        check_scalar(self.n_batches, "n_batches", int, min_val=1)
        check_scalar(
            self.subsample_ratio,
            "subsample_ratio",
            float,
            min_val=0.0,
            max_val=1.0,
            min_inclusive=False,
        )
        if self.max_subsample_size is not None:
            check_scalar(
                self.max_subsample_size, "max_subsample_size", int, min_val=1
            )
        filter_batch_size = batch_size
        if self.filter_batch_size is not None:
            check_scalar(
                self.filter_batch_size, "filter_batch_size", int, min_val=1
            )
            filter_batch_size = self.filter_batch_size
        parallel_dict, config_dict = self._check_parallel_dict()
        check_type(fit_clf, "fit_clf", bool)
        random_state = self.random_state_

        # Fit the classifier once and pass the fitted one to all strategies.
        if clf is not None:
            check_type(clf, "clf", SkactivemlClassifier)
            check_equal_missing_label(clf.missing_label, self.missing_label_)
            if fit_clf:
                clf = clone(clf)
                if sample_weight is None:
                    clf.fit(X, y)
                else:
                    clf.fit(X, y, sample_weight=sample_weight)

        # Arguments for all strategies; `call_func` drops unknown ones.
        query_kwargs = {"clf": clf, "fit_clf": False}
        if sample_weight is not None:
            query_kwargs["sample_weight"] = sample_weight

        # Clones seeded from `random_state_` keep queries reproducible and
        # keep cached state of the passed strategies out of later queries.
        # The filtering strategies are cloned for each call in `_filter`.
        final_strategy = self._clone_strategy(final_strategy, random_state)

        # Progressive filtering: each round keeps only the selected samples.
        # The workers are reused across rounds.
        pool = np.asarray(mapping)
        self.pool_sizes_ = [len(pool)]
        with (
            parallel_config(**config_dict),
            Parallel(**parallel_dict) as parallel,
        ):
            for _ in range(self.n_rounds):
                new_pool = self._filter(
                    query_strategies,
                    X,
                    y,
                    pool,
                    filter_batch_size,
                    query_kwargs,
                    random_state,
                    parallel,
                )
                # The final strategy needs at least `batch_size` candidates.
                if len(new_pool) < batch_size:
                    break
                pool = new_pool
                self.pool_sizes_.append(len(pool))
        self.refined_candidates_ = pool

        # The final strategy selects the batch from the refined candidates.
        qs_output = call_func(
            final_strategy.query,
            X=X,
            y=y,
            candidates=pool,
            batch_size=batch_size,
            return_utilities=return_utilities,
            **query_kwargs,
        )
        if not return_utilities:
            return qs_output
        # Candidates that were filtered out get the lowest utility.
        query_indices, utilities = qs_output
        filtered_out = np.setdiff1d(mapping, pool)
        utilities[:, filtered_out] = -np.inf
        return query_indices, utilities

    def _resolve_strategies(self, target_type="auto"):
        """Return `query_strategies` and `final_strategy` or their defaults.

        The defaults get their missing label and seed in `_clone_strategy`.
        """
        # `UHerding` has its own parameters for requesting embeddings.
        uherding_params = {}
        if self.clf_embedding_flag_name is not None:
            predict_proba_dict = self.clf_embedding_flag_name
            if isinstance(predict_proba_dict, str):
                predict_proba_dict = {predict_proba_dict: True}
            uherding_params = {
                "predict_proba_dict": predict_proba_dict,
                "predict_proba_parser": _parse_probas_and_embeddings,
                "temperatures": 1.0,
            }
        query_strategies = self.query_strategies
        if query_strategies is None:
            query_strategies = [
                RandomSampling(target_type=target_type),
                UncertaintySampling(method="margin_sampling"),
                DropQuery(
                    clf_embedding_flag_name=self.clf_embedding_flag_name
                ),
                UHerding(**uherding_params),
            ]
        final_strategy = self.final_strategy
        if final_strategy is None:
            final_strategy = UHerding(
                coverage_set="unlabeled",
                max_coverage_samples=20000,
                **uherding_params,
            )
        return query_strategies, final_strategy

    def _clone_strategy(self, strategy, random_state):
        """Clone `strategy` with REFINE's missing label and a new seed.

        The missing label is also set for all nested estimators, such as the
        strategy wrapped by a :class:`~skactiveml.pool.SubSamplingWrapper`.
        """
        strategy = clone(strategy)
        missing_labels = {
            key: self.missing_label
            for key in strategy.get_params(deep=True)
            if key == "missing_label" or key.endswith("__missing_label")
        }
        return strategy.set_params(
            **missing_labels,
            random_state=random_state.randint(2**31 - 1),
        )

    def _check_mask_type(self, mask_type):
        """Check that all strategies support the type of `y`'s masks."""
        if not any(
            capability[1] == mask_type and capability[2] == "single-annotator"
            for capability in self._target_capabilities
        ):
            supported = ", ".join(
                repr(c) for c in sorted(self._target_capabilities)
            )
            raise ValueError(
                f"Not all strategies of `Refine` support {mask_type} "
                f"targets `y`. The capabilities supported by all strategies "
                f"are: {supported or 'none'}."
            )

    def _filter(
        self,
        query_strategies,
        X,
        y,
        pool,
        batch_size,
        query_kwargs,
        random_state,
        parallel,
    ):
        """Run one round of progressive filtering on `pool`."""
        selected = self._select_batches(
            query_strategies,
            X,
            y,
            pool,
            batch_size,
            query_kwargs,
            random_state,
            parallel,
        )
        # The union of all selected samples is the pool of the next round.
        return np.unique(np.concatenate(selected))

    def _select_batches(
        self,
        query_strategies,
        X,
        y,
        pool,
        batch_size,
        query_kwargs,
        random_state,
        parallel,
    ):
        """Select `n_batches` batches per strategy from subsamples of `pool`.

        Returns the indices selected in each batch as a list of arrays,
        strategy by strategy.
        """
        # Subsample size: a share of the pool, at least one batch, capped.
        size = max(batch_size, int(self.subsample_ratio * len(pool)))
        if self.max_subsample_size is not None:
            size = min(size, self.max_subsample_size)
        size = min(size, len(pool))

        # Each call gets its own random subsample and its own clone with a
        # new seed. With a shared seed, every call of a strategy would start
        # from the same random state, as `y` does not change during a query.
        # Drawing all of them before any call keeps the results independent
        # of `n_jobs`, and separate clones keep concurrent calls from
        # sharing fitted attributes.
        tasks = []
        for strategy in query_strategies:
            for _ in range(self.n_batches):
                subsample = random_state.choice(pool, size=size, replace=False)
                tasks.append(
                    (self._clone_strategy(strategy, random_state), subsample)
                )

        # The calls are independent, so they can run in parallel.
        selected = parallel(
            delayed(call_func)(
                strategy.query,
                X=X,
                y=y,
                candidates=subsample,
                batch_size=min(batch_size, size),
                **query_kwargs,
            )
            for strategy, subsample in tasks
        )
        return [np.asarray(s) for s in selected]

    def _check_parallel_dict(self):
        """Check `n_jobs` and `parallel_dict`.

        Returns
        -------
        parallel_dict : dict
            The arguments of `joblib.Parallel`, including `n_jobs`.
        config_dict : dict
            The arguments of `joblib.parallel_config`.
        """
        check_scalar(self.n_jobs, "n_jobs", int)
        if self.n_jobs == 0:
            raise ValueError("`n_jobs` must not be 0.")
        if self.parallel_dict is None:
            parallel_dict = {}
        elif isinstance(self.parallel_dict, dict):
            parallel_dict = self.parallel_dict.copy()
            if "n_jobs" in parallel_dict:
                warnings.warn(
                    f"`n_jobs` ({parallel_dict['n_jobs']}) is specified in "
                    f"`parallel_dict`. This will be replaced with "
                    f"`n_jobs={self.n_jobs}`."
                )
        else:
            raise TypeError(
                f"`parallel_dict` is of type `{type(self.parallel_dict)}` "
                f"but must be a dictionary or None."
            )
        parallel_dict["n_jobs"] = self.n_jobs

        # Without a chosen backend, the CPUs are split evenly among the loky
        # processes. Setting the threads explicitly keeps joblib from passing
        # a set `OMP_NUM_THREADS` on to every process, which would run
        # `n_jobs` times that many threads.
        if self.n_jobs == 1 or "backend" in parallel_dict:
            return parallel_dict, {}
        n_threads = max(cpu_count() // effective_n_jobs(self.n_jobs), 1)
        config_dict = {"backend": "loky", "inner_max_num_threads": n_threads}
        return parallel_dict, config_dict

    def _check_strategies(self, query_strategies, final_strategy):
        """Check the types of all strategies."""
        # `query_strategies` must be a non-empty list or tuple.
        if not isinstance(query_strategies, (list, tuple)) or not len(
            query_strategies
        ):
            raise TypeError(
                "`query_strategies` must be `None` or a non-empty list of "
                "`SingleAnnotatorPoolQueryStrategy` objects."
            )
        # All strategies must be `SingleAnnotatorPoolQueryStrategy` objects.
        for name, strategy in [
            *[("query_strategies", s) for s in query_strategies],
            ("final_strategy", final_strategy),
        ]:
            if not isinstance(strategy, SingleAnnotatorPoolQueryStrategy):
                raise TypeError(
                    f"`{name}` contains an object of type `{type(strategy)}`"
                    f" but must contain `SingleAnnotatorPoolQueryStrategy` "
                    f"objects."
                )


def _parse_probas_and_embeddings(out):
    """Return `(probas, logits, embeddings)` for `UHerding` without logits.

    `UHerding` reads a second output as logits. This is a module-level
    function, so that the strategies can be sent to other processes.
    """
    probas, embeddings = out
    return probas, None, embeddings
