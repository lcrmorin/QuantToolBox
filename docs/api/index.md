# API Reference

This reference describes the package's functions, parameters, and return values.
See the [source catalogue](../migration_map.md) for source-file mappings.

The **Python alternatives** notes explain when another library may suit a task.
The [library comparison](../library_alternatives.md) gives further detail.

## Solver configuration

Configuration dataclasses are public settings objects used by the numerical APIs.
They describe tolerances, iteration limits and estimator options. Private helpers
and module-level defaults are implementation details.

::: quanttoolbox.config
