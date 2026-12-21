# Documentation wording review — 2026-12-21

Reviewed the public guides, API descriptions and all 88 standalone examples.
The changes replace translation boilerplate and awkward phrasing with descriptions
of the calculation, assumptions and results. Source attribution remains in the
README and source catalogue.

The example catalogue names source and destination files for all 88 scripts
(87 draw on MATLAB examples; the reusable-QP example is new). The source catalogue
also maps all 138 original example entries and ten notebook-derived helper modules.
These mappings distinguish combined examples, test coverage and deferred work.

Validation:

- [Executable-code comparison](language-cleanup-2026-12-21.json): all 165 changed
  Python files have identical executable syntax trees after removing docstrings.
- Guided-example Python blocks are unchanged.
- Strict MkDocs build passed; rendered catalogue tables have consistent columns.
- Ruff, formatting and whitespace checks passed.
- Source and destination paths in the added catalogue entries were checked locally.

The earlier numerical audits remain unchanged. This editorial pass did not rerun
numerical experiments or regenerate figures. Original files and detailed provenance
notes are retained in the workspace recovery archive.
