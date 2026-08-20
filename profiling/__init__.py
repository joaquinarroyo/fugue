"""Measuring what a workload costs, and predicting what that buys you.

Two halves of one story. :mod:`profiling.profile_resources` runs a (model,
dataset) pair alone on the GPU and records its VRAM and host RAM into
``registry/ram_profiles.json`` — ``fugue profile``. :mod:`profiling.sim_layouts`
reads those numbers back through the same estimator the executors use and
prints how many jobs would run at once, so a re-profile can be judged before
it is committed — ``fugue simulate``.

Both used to live in the ``registry`` package, which now holds only the data
they read and write.
"""
