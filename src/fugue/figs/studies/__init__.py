"""Studies: questions asked of one particular thing, not general reporting.

The rest of ``figs`` answers "how do these executors compare on these runs",
which is a question any set of results can be asked. A study is narrower — the
ablation walks the six rungs of one executor's declared feature ladder and
draws them as a branch topology, which means nothing for an executor that has
no features.

They register themselves in :mod:`figs.comparisons` like anything else, and
carry ``default=False`` there, so they run only when named: a fresh set of
results should not sprout figures about a study nobody ran.
"""
