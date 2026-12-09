"""filing-drift: multi-year SEC EDGAR disclosure drift auditing.

The package is deliberately standalone: every module imports only from the
standard library, the declared third-party dependencies, or other
``filing_drift`` modules.  It never imports from the surrounding competition
repository.
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "filing-drift contributors"
__license__ = "MIT"

__all__ = ["__version__"]
