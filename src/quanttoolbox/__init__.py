"""QuantToolBox: econometrics, portfolio optimization, and risk analytics.

See the README for installation and the documentation for worked examples.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("quanttoolbox")
except PackageNotFoundError:
    # Source checkouts may not have installed package metadata.
    __version__ = "0.0.0+unknown"
