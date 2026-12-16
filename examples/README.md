# examples

`plugin.py` is a complete fugue plugin in one file: a model (`lab_mlp`), a
synthetic dataset (`lab_blobs`), a workload type (`learning_curve`) and a
strategy (`threads`: N threads of one process, with a `--features ts` switch),
all registered from outside the package through `fugue.api`.
`experiments.json` defines `X01`, an experiment that uses all four.

These files are not in the `fugue-bench` package: clone the repository and run
the commands below from its root.

```bash
export FUGUE_PLUGINS=examples/plugin.py
export FUGUE_EXPERIMENTS_DIR=examples     # where X01 is defined
fugue list                                # X01 is there, beside the demos
fugue validate                            # its model, dataset and type resolve
fugue run --exp X01 --exec threads seq --no-save-results
```

The dataset is synthetic, so it runs anywhere — no download, no GPU. It proves
the wiring, not a benchmark result. `tests/test_example_plugin.py` runs exactly
this in CI, which is what keeps the example in step with the API.
