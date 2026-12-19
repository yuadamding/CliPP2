# Example

From the repository root, fit the [two-region tumor](tumor/):

```sh
clipp2 fit --input-dir examples/tumor/ --output-dir results/example --diagnostics-json
```

The six mutations give K=4, counts 1/2/1/2 and SSE 0.03405. One missing
region2 observation (`1:300`) contributes zero ALT at median depth and has
no multiplicity call.
For one region, use `--input-dir examples/tumor/region1/`. The three
[output tables](../README.md#output) are written to `results/example/`.
