
import numpy as np
import pandas as pd


class NDCGEvaluator:

    def __init__(self, target, search_id, item_id, k=10):

        self.target = np.asarray(
            target, dtype=np.float64
        )

        self.k = k

        if not np.isin(self.target, [0, 1, 3]).all():
            raise ValueError("Invalid target")

        self.groups, _ = pd.factorize(
            search_id,
            sort=False
        )

        self.items, _ = pd.factorize(
            item_id,
            sort=True
        )

        self.n_groups = int(self.groups.max()) + 1

        self.discounts = 1.0 / np.log2(
            np.arange(2, k + 2)
        )

        prefix = np.concatenate([
            [0.0],
            np.cumsum(self.discounts)
        ])

        n_contacts = np.bincount(
            self.groups,
            weights=(self.target == 3),
            minlength=self.n_groups
        ).astype(int)

        n_views = np.bincount(
            self.groups,
            weights=(self.target == 1),
            minlength=self.n_groups
        ).astype(int)

        n_contacts_top = np.minimum(
            n_contacts, k
        )

        n_positive_top = np.minimum(
            n_contacts + n_views, k
        )

        self.idcg = (
            2 * prefix[n_contacts_top]
            + prefix[n_positive_top]
        )

        self.valid = self.idcg > 0


    def score(self, scores, return_per_group=False):

        scores = np.asarray(
            scores, dtype=np.float64
        )

        if len(scores) != len(self.target):
            raise ValueError("Invalid scores length")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite scores")

        order = np.lexsort((
            self.items,
            -scores,
            self.groups
        ))

        sorted_groups = self.groups[order]
        sorted_target = self.target[order]

        positions = np.arange(len(order))

        starts = np.empty(
            len(order), dtype=bool
        )

        starts[0] = True

        starts[1:] = (
            sorted_groups[1:]
            != sorted_groups[:-1]
        )

        group_start = np.maximum.accumulate(
            np.where(starts, positions, 0)
        )

        ranks = positions - group_start

        top = ranks < self.k

        dcg = np.bincount(
            sorted_groups[top],
            weights=(
                sorted_target[top]
                * self.discounts[ranks[top]]
            ),
            minlength=self.n_groups
        )

        ndcg = (
            dcg[self.valid]
            / self.idcg[self.valid]
        )

        if return_per_group:
            return ndcg

        if len(ndcg) == 0:
            return float("nan")

        return float(ndcg.mean())


def ndcg_at_10(target, scores, search_id, item_id):

    evaluator = NDCGEvaluator(
        target=target,
        search_id=search_id,
        item_id=item_id,
        k=10
    )

    return evaluator.score(scores)
