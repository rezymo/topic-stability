# Does a stable partition match the forum structure?

Fit word TF-IDF on cleaned training posts only. Strip headers, quotations and footers, then remove normalised duplicates across splits. Ignore posts without a usable representation. Both methods use the same vocabulary and official test split.

* NMF assigns each post to its largest topic weight. Keywords come from the corresponding component.
* LSA projects posts into at most 50 dimensions. K-means groups unit-normalised vectors. The leading words come from centroids projected back into term space.

Run five, eight and twelve groups at seeds 7, 21 and 42. The adjusted Rand index (ARI) compares assignments across each pair of seeds on jointly assigned posts, independent of group numbering. Adjusted mutual information (AMI) compares assignments with original forums. Both correct for chance. Larger values indicate closer agreement. The two indices answer different questions.

The three pairwise comparisons share runs. Treat their mean as a diagnostic. Forum names overlap in subject matter. A stable group may still be too broad to route a request. The next test would ask independent reviewers to label ambiguous groups.
