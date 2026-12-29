# Protein smoke fixture

`simion-2048.fa` contains 97 taxa and 2,048 columns from the 401,632-site
[Simion et al. (2017) protein supermatrix](https://github.com/psimion/SuppData_Metazoa_2017/tree/17779a46ee2907982b6d595de0a8adbb0cc606aa).
The same aligned characters, in a different taxon order, are available in
`allconcsimion.phy` from [Szánthó et al. (2023), Dryad](https://doi.org/10.5061/dryad.g79cnp5rh)
under [CC0](https://datadryad.org/terms). Please cite the
[original study](https://doi.org/10.1016/j.cub.2017.02.031) when reusing the data.

For each record in `supermatrix_97sp_401632pos_1719genes.fasta`, keep columns
`floor(i * 401632 / 2048)` for zero-based `i = 0 … 2047` in the original order.
Write one identifier line and one unwrapped sequence line per record, with LF endings.

`guide.treefile` is the project's IQ-TREE 3.1.4 CPU guide inferred from this
subset. All 97 leaf names match. The published CAT tree uses different labels
for 22 taxa. To infer a guide with the same settings, run in this directory

```sh
iqtree3 -s simion-2048.fa -st AA -m LG+G4 -fast -T 4 -seed 4090 --prefix new-guide
```

These inputs test execution. The guide is not a reference ML result.

```text
74f1fb2c9c1d72bdcf819dbeb271a3ab09e35f925b8042bbfb8a706c868755d5  simion-2048.fa
e7bb23b12ff75fb28efceea00b88f80b2888aeed1a43aeb3260f832acb5e22fb  guide.treefile
```
