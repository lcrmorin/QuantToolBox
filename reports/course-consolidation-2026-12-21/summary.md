# HSF course consolidation — 2026-12-21

Documentation now describes **74 lessons in 81 notebooks**: seven pre-course topics
with separate implementation and use-case notebooks, and 67 main-course applications
with one notebook each. DICE stays in Chapter 8; carbon budgets remain applied lessons.
The [course audit](https://github.com/lcrmorin/HSF-Notebooks/blob/100428e4a842f294a47cb0e1c6d99450990770b6/reports/course-consolidation-2026-12-21/summary.md) pins
notebook revision `100428e4a842f294a47cb0e1c6d99450990770b6` and records 81 passing notebooks, 1,104
executed cells, 460 figures, zero notebook stderr outputs and 19 tests.

## Checks for this change

- Strict documentation build: [log](documentation.txt).
- Eight interoperability blocks: [execution report](interoperability.json).
- Package numerical source remains unchanged from `94424d5`, with SHA-256
  `1ecc4ea43f3975ffaa5d6ec1e0727be0fabf11fc9e59e2eaad9d88e4521725ef`.
- The preceding [full package validation](https://github.com/lcrmorin/QuantToolBox/blob/58f17469d8cedd9875b9423e3cf2e97f05abfeb2/reports/technical-precourse-2026-12-21/summary.md)
  records 1,427 passing tests on both local dependency profiles and 96 worked
  examples. Those local tests were not repeated solely for this documentation
  change; the push workflow runs the Python matrix, minimum profile, examples,
  interoperability and installed-distribution checks again.

No package API or numerical behavior was changed, and no PyPI release was created.
The [course migration catalogue](https://github.com/lcrmorin/HSF-Notebooks/blob/100428e4a842f294a47cb0e1c6d99450990770b6/COURSE_MIGRATION.md) locates the retired
implementation material. All original applied code and section anchors and all
166 data files are preserved. Recovery files and earlier evidence remain in place.
