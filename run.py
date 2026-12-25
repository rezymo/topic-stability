"""Compare cluster stability and external agreement on technical discussions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_mutual_info_score
from threadpoolctl import threadpool_limits
from src.common import clean, audit, report, save
from src.dataset import load
from src.models import assign
from src.stability import agreement


def run(development, holdout):
    """Fit unsupervised models and audit consistency on later held-out posts.

    Args:
        development: Official training posts.
        holdout: Official test posts.
    """
    fit = clean(development)
    test = clean(holdout, fit.text)
    audit({"Train": (len(development), fit), "Test": (len(holdout), test)})
    vectorizer = TfidfVectorizer(
        stop_words="english",
        min_df=3,
        max_df=0.7,
        max_features=12000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-z][a-z]+\b",
    )
    train = vectorizer.fit_transform(fit.text)
    unseen = vectorizer.transform(test.text)
    terms = vectorizer.get_feature_names_out()
    supported = train.getnnz(axis=1) > 0
    train = train[supported]
    rows = []
    keywords = []
    diagnostics = []
    for method in ["NMF", "LSA"]:
        for k in [5, 8, 12]:
            runs = []
            external = []
            for seed in [7, 21, 42]:
                predicted, weights, valid = assign(train, unseen, method, k, seed)
                valid &= unseen.getnnz(axis=1) > 0
                runs.append((predicted, valid))
                ami = adjusted_mutual_info_score(
                    test.label.to_numpy()[valid], predicted[valid]
                )
                external.append(ami)
                diagnostics.append(
                    [
                        method,
                        k,
                        seed,
                        valid.sum(),
                        np.unique(predicted[valid]).size,
                        ami,
                    ]
                )
                if seed == 7:
                    for topic, values in enumerate(weights):
                        keywords.append(
                            [
                                method,
                                k,
                                topic,
                                int(((predicted == topic) & valid).sum()),
                                " ".join(terms[values.argsort()[-8:][::-1]]),
                            ]
                        )
            rows.append(
                [
                    method,
                    k,
                    agreement(runs),
                    np.mean(external),
                    np.mean([mask.mean() for labels, mask in runs]),
                ]
            )
    table = pd.DataFrame(rows, columns=["Method", "Groups", "ARI", "AMI", "Coverage"])
    table.to_csv("reports/comparison.csv", index=False)
    pd.DataFrame(
        diagnostics,
        columns=["Method", "Groups", "Seed", "Assigned", "Active groups", "AMI"],
    ).to_csv("reports/runs.csv", index=False)
    descriptions = pd.DataFrame(
        keywords, columns=["Method", "Groups", "Topic", "Posts", "Terms"]
    )
    descriptions.to_csv("reports/topics.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, key, title in zip(
        axes,
        ["ARI", "AMI"],
        ["Agreement across initialisations", "Agreement with forum labels"],
    ):
        for method, color in [("NMF", "#126963"), ("LSA", "#bc572c")]:
            part = table[table.Method == method]
            ax.plot(part.Groups, part[key], "o-", label=method, color=color)
        ax.set(
            title=title,
            xlabel="Requested groups (count)",
            ylabel=f"Mean {key} (unitless)",
            xticks=[5, 8, 12],
        )
        ax.legend()
    save("stability")
    chosen = descriptions.query("Groups == 5")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (method, part) in zip(axes, chosen.groupby("Method")):
        names = [
            f"{i+1}  " + " / ".join(words.split()[:3])
            for i, words in enumerate(part.Terms)
        ]
        ax.barh(names, part.Posts, color="#16676b")
        ax.set(
            title=f"{method} · five groups, seed 7",
            xlabel="Assigned test posts (count)",
            ylabel="Group and leading terms",
        )
    save("topics")
    best = table.loc[table.ARI.idxmax()]
    aligned = table.loc[table.AMI.idxmax()]
    report(
        f"""## What changed when the seed changed?

The highest mean agreement across seeds was **{best.ARI:.3f}** for {best.Method} with {int(best.Groups)} groups. The strongest agreement with the original forums was **{aligned.AMI:.3f}** for {aligned.Method} with {int(aligned.Groups)} groups. These are descriptive comparisons on the same test posts. Neither score measures usefulness to a support team.

![Seed agreement and forum alignment by method](reports/stability.png)

### Read the groups

The labels below come from training terms. Bar lengths count unseen posts. The five-group example was fixed in advance because the corpus has five forums. The two panels use independent group numbers.

![Leading terms and number of assigned posts](reports/topics.png)

### Coverage and exclusions

The vocabulary covered {supported.sum():,} of {len(fit):,} cleaned training posts. Across configurations, mean test assignment coverage ranged from {table.Coverage.min():.1%} to {table.Coverage.max():.1%} of {len(test):,} cleaned posts. Check support before comparing scores.

![Training length distribution](reports/lengths.png)

[Cleaning audit](reports/audit.csv) · [Forum counts](reports/class_counts.csv) · [All runs](reports/runs.csv) · [Comparison](reports/comparison.csv) · [Group terms](reports/topics.csv)"""
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        run(load("train"), load("test"))
