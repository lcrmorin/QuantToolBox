# Course grouping documentation update

The package documentation now links to the grouped HSF lessons and the revised
technical pre-course at notebook commit `96f3a4091db3a2bb3c031123b62179e4abd0e58d`.

- Seven pre-course topics use 14 implementation/use-case notebooks.
- The main course has 54 notebooks, grouping related topics under Markdown part headings.
- All 68 notebooks passed in fresh kernels: 1,125 code cells, 456 figures, no stderr.
- All 21 notebook runner/navigation/structure tests passed.
- [Notebook audit](https://github.com/lcrmorin/HSF-Notebooks/blob/96f3a4091db3a2bb3c031123b62179e4abd0e58d/reports/course-flow-2026-12-21/summary.md)
  records preservation of source calculations, anchors, 166 data files and recovery copies.
- All 25 current package-to-course links resolve against the local notebook checkout.
- Eight [interoperability blocks](interoperability.json) passed again.
- Strict documentation build: see [build log](documentation.txt).

Package numerical code is unchanged from `94424d5`, source SHA-256
`1ecc4ea43f3975ffaa5d6ec1e0727be0fabf11fc9e59e2eaad9d88e4521725ef`.
The earlier [package audit](../technical-precourse-2026-12-21/summary.md) retains
1,427 tests on both dependency profiles and 96 worked examples. Those local
numerical runs were not repeated solely for documentation changes; GitHub CI
runs the supported matrix and examples for the published documentation commit.
No PyPI release was created.
