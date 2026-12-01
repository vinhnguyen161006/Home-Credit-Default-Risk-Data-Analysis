"""Quote values and identifiers for SQL text that DuckDB cannot take as parameters.

COPY targets, read_parquet paths and column names inside DESCRIBE or CREATE VIEW must be
spliced into the statement. Every splice goes through these two functions so the escaping
rule is defined once.
"""

from __future__ import annotations


def quote_literal(value: str) -> str:
    """Return a single-quoted SQL string literal with embedded apostrophes doubled."""
    return "'" + value.replace("'", "''") + "'"


def quote_identifier(name: str) -> str:
    """Return a double-quoted DuckDB identifier with embedded double quotes doubled."""
    return '"' + name.replace('"', '""') + '"'
