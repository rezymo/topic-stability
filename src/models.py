"""Two methods for grouping documents without forum labels."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.preprocessing import normalize


def assign(train, test, method, k, seed):
    """Project unseen documents using a representation fitted on training posts.

    Args:
        train: Training TF-IDF matrix.
        test: Held-out TF-IDF matrix.
        method: NMF or LSA.
        k: Number of groups.
        seed: Initialisation seed.

    Returns:
        Test assignments, training term scores and test support mask.
    """
    if method == "NMF":
        factor = NMF(
            n_components=k, init="random", random_state=seed, max_iter=600, tol=0.001
        )
        factor.fit(train)
        weights = factor.transform(test)
        return weights.argmax(axis=1), factor.components_, weights.sum(axis=1) > 0
    svd = TruncatedSVD(
        n_components=min(50, train.shape[1] - 1, train.shape[0] - 1), random_state=seed
    )
    embedded = normalize(svd.fit_transform(train))
    clusters = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(embedded)
    projected = normalize(svd.transform(test))
    terms = clusters.cluster_centers_ @ svd.components_
    return clusters.predict(projected), terms, np.linalg.norm(projected, axis=1) > 0
