# Do the same topics come back?

A team reading technical discussions might use topic groups to organise a review queue. If a different random seed rearranges most of the posts, naming and maintaining those queues becomes difficult.

[Experiment](docs/design.md) · [Corpus](docs/data.md) · [Run locally](docs/run.md)

I compare non-negative matrix factorisation (NMF) with latent semantic analysis (LSA) followed by k-means. The models see the text alone. Original forum names provide a separate check after fitting.

This is a study of topic stability. It does not measure bursts of activity over time or estimate demand for a real service.
<!-- run -->

## What changed when the seed changed?

The highest mean agreement across seeds was **0.658** for LSA with 8 groups. The strongest agreement with the original forums was **0.252** for LSA with 8 groups. These are descriptive comparisons on the same test posts. Neither score measures usefulness to a support team.

![Seed agreement and forum alignment by method](reports/stability.png)

### Read the groups

The labels below come from training terms. Bar lengths count unseen posts. The five-group example was fixed in advance because the corpus has five forums. The two panels use independent group numbers.

![Leading terms and number of assigned posts](reports/topics.png)

### Coverage and exclusions

The vocabulary covered 2,834 of 2,845 cleaned training posts. Across configurations, mean test assignment coverage ranged from 99.8% to 99.8% of 1,896 cleaned posts. Check support before comparing scores.

![Training length distribution](reports/lengths.png)

[Cleaning audit](reports/audit.csv) · [Forum counts](reports/class_counts.csv) · [All runs](reports/runs.csv) · [Comparison](reports/comparison.csv) · [Group terms](reports/topics.csv)
