# Exchange-calendar support — 2026-12-20

All generation and rebalancing helpers now accept mutually exclusive keyword-only
`calendar="NYSE"` or `sessions=DatetimeIndex` options. Named calendars lazily use
`pandas_market_calendars`; explicit sessions require no optional dependency.
The package `calendars` extra supplies the provider. Default all-day/weekday
and nearest-on-or-before behavior is retained for existing valid daily inputs.

## Correctness and compatibility

- Exchange holidays are removed before snapping to available observations.
  A calendar never manufactures a missing observation or moves a target forward.
- Returned masks follow original input order, including duplicates; selected
  dates are sorted and unique. Previously unsorted inputs produced sorted masks.
- Eight-digit integer bounds are parsed as YYYYMMDD, correcting the old 1970
  nanosecond interpretation. Empty intervals return empty results.
- Inputs are midnight daily session labels. Timezones preserve the displayed
  date rather than converting UTC session labels into prior-day local instants.
  DST boundaries work with both tested pandas timezone implementations.
- Early closes remain valid sessions. Intraday execution hours are outside scope.
  Explicit session lists define the complete permitted set for the interval.
  Invalid frequencies/weekdays, missing/intraday labels, mixed timezones and
  ambiguous calendar arguments fail explicitly.

## Evidence

- [Python 3.12](calendars-py312.log): **48 passed** (11 previous, 37 new cases).
- [Python 3.10](calendars-py310.log): **48 passed**, including actual provider tests.
- [Default compatibility comparison](calendars-compatibility.json): **84**
  comparisons against the preserved original module passed for ordinary dated
  inputs. The JSON separately records the old integer-date and mask-order defects.
- Ruff and mypy passed for the changed source/test scope.
- Named exchange tests used `pandas-market-calendars==5.7.2`; tests without that
  optional provider skip only named-provider integration cases. Explicit-session
  and missing-dependency behavior are always tested.
- Final module SHA256: `010dd1e947387f906a2f1fbdc06f1c94a2ce8c0a4d4e4307f4d766a955759734`.

The compatibility JSON was captured before the final pytz/DST bound-equality
correction; both complete focused suites above cover the final source. No package
release or historical notebook output was changed by this subtask.

## Contract and reference

See [the API guide](../../docs/api/dates.md) for executable examples and the
provider's [valid-day documentation](https://pandas-market-calendars.readthedocs.io/en/latest/usage.html#exchange-open-valid-business-days).
Provider rules can change; pin its version or preserve the explicit sessions
with research evidence. The declared optional API minimum is provider 4.4;
this pass exercised provider 5.7.2, not every intermediate provider release.
