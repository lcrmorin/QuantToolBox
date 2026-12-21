# Unified course documentation

Student documentation now points to seven combined technical lessons and the main
course. Package source code and APIs are unchanged. The notebook revision is
`c631ae3b88fbbc92b313d10003b36adcc4d286dd`.

- [Course execution record](https://github.com/lcrmorin/HSF-Notebooks/blob/c631ae3b88fbbc92b313d10003b36adcc4d286dd/reports/course-reading-2026-12-21/summary.md):
  61 current notebooks executed in fresh kernels, 1,027 code cells, 455 figures,
  no notebook errors or stderr in the final results; 21 runner/navigation tests.
- Seven pre-course pairs were merged and generic validation appendices removed.
  Student guides omit update history and audit commentary. Recovery evidence remains.
- [Interoperability recipes](interoperability.json): eight blocks executed.
- [Strict documentation build](documentation.txt).

Package numerical code remains unchanged from `94424d5`. Earlier package test
and example counts remain in the [numerical audit](../technical-precourse-2026-12-21/summary.md).
Local full numerical suites were not repeated solely for documentation changes;
GitHub CI runs the supported profiles, examples and artifacts for the pushed commit.
No PyPI release was made.
