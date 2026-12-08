"""
PostgreSQL Context Generator for RAG (Retrieval-Augmented Generation)
Optimized for speed by skipping heavy statistical aggregations on complex types.
"""

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import psycopg
from psycopg.rows import dict_row

logger = logging.getLogger(__name__)

SIMPLE_CATEGORIES = {"N", "D", "B"}
BINARY_TYPES = {"bytea"}
# Types that are too expensive to count distinct values for in large tables
SKIP_STATS_TYPES = {"vector", "jsonb", "json", "bytea", "xml"}


@dataclass
class ContextSettings:
    """All tunable options in one place."""

    sample_rows: int = 3
    sample_chars: int = 50
    header_chars: int = 60
    column_sample_chars: Dict[str, int] = field(default_factory=dict)
    exclude_sample_columns: Set[str] = field(default_factory=set)
    max_stats_tables: Optional[int] = 5
    statement_timeout_ms: int = 30000  # Back to 30s, as queries will be lighter
    include_foreign_keys: bool = True
    include_indexes: bool = True
    include_stats: bool = True
    include_samples: bool = True
    include_jsonb_metadata: bool = True
    common_columns_limit: int = 20
    prefer_complete_rows: bool = True
    ensure_sample_diversity: bool = True
    diversity_columns: Optional[List[str]] = None
    max_diversity_attempts: int = 10

    def __post_init__(self):
        if self.sample_rows < 0:
            raise ValueError("sample_rows must be >= 0")
        if self.sample_chars < 1 or self.header_chars < 1:
            raise ValueError("sample_chars and header_chars must be >= 1")
        if any(v < 1 for v in self.column_sample_chars.values()):
            raise ValueError("column_sample_chars values must be >= 1")
        if self.statement_timeout_ms < 0:
            raise ValueError("statement_timeout_ms must be >= 0 (0 = no limit)")
        logger.info("Settings: %s", self)


class PostgresContextGenerator:
    """Generate comprehensive RAG context from a PostgreSQL database for LLM queries."""

    def __init__(
        self,
        connection_string: str,
        tables_filter: Optional[List[str]] = None,
        settings: Optional[ContextSettings] = None,
    ):
        self.connection_string = connection_string
        self.tables_filter = tables_filter
        self.settings = settings or ContextSettings()
        self.conn = None

    def connect(self):
        """Open a read-only connection with statement timeout."""
        try:
            conn_params = psycopg.conninfo.conninfo_to_dict(self.connection_string)
            if self.settings.statement_timeout_ms > 0:
                options = (
                    f"-c statement_timeout={int(self.settings.statement_timeout_ms)}"
                )
                conn_params["options"] = options

            self.conn = psycopg.connect(
                **conn_params,
                row_factory=dict_row,
            )
            self.conn.execute("SET TRANSACTION READ ONLY")
            logger.info("Connected to PostgreSQL (read-only) using psycopg3")
        except Exception as e:
            raise ConnectionError(f"Failed to connect to database: {e}")

    def disconnect(self):
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
            logger.info("Database connection closed")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()

    @staticmethod
    def _table(schema: str, table: str) -> str:
        from psycopg import sql

        return (
            sql.SQL("{}.{}")
            .format(sql.Identifier(schema), sql.Identifier(table))
            .as_string(None)
        )

    def _execute_query(self, query: str, params: tuple = None):
        """Execute a query and return results using psycopg3."""
        try:
            with self.conn.cursor() as cursor:
                if params:
                    cursor.execute(query, params)
                else:
                    cursor.execute(query)
                return cursor.fetchall()
        except Exception as e:
            logger.warning("Query execution failed: %s", e)
            # Rollback to clear aborted transaction state
            try:
                self.conn.rollback()
            except Exception:
                pass
            raise

    def get_all_tables(self, schema: str = "public") -> List[str]:
        query = """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s AND table_type = 'BASE TABLE'
            ORDER BY table_name
        """
        rows = self._execute_query(query, (schema,))
        return [row["table_name"] for row in rows]

    def get_filtered_tables(self, schema: str = "public") -> List[str]:
        all_tables = self.get_all_tables(schema)
        if not self.tables_filter:
            return all_tables
        filtered = [t for t in self.tables_filter if t in all_tables]
        missing = [t for t in self.tables_filter if t not in all_tables]
        if missing:
            logger.warning("Tables not found: %s", ", ".join(missing))
        if filtered:
            logger.info("Using filtered tables: %s", ", ".join(filtered))
            return filtered
        logger.warning("No valid tables in filter, using all tables")
        return all_tables

    def get_all_schemas(self) -> List[str]:
        query = """
            SELECT schema_name
            FROM information_schema.schemata
            WHERE schema_name NOT IN ('pg_catalog', 'information_schema')
              AND schema_name NOT LIKE 'pg_toast%%'
              AND schema_name NOT LIKE 'pg_temp%%'
            ORDER BY schema_name
        """
        rows = self._execute_query(query)
        return [row["schema_name"] for row in rows]

    def get_table_columns(self, table_name: str, schema: str = "public") -> List[Dict]:
        """Columns with exact Postgres type text (format_type), PK flag, and type category."""
        query = """
            SELECT a.attnum AS cid,
                   a.attname AS name,
                   format_type(a.atttypid, a.atttypmod) AS type,
                   t.typname AS base_type,
                   t.typcategory AS category,
                   a.attnotnull AS notnull,
                   pg_get_expr(d.adbin, d.adrelid) AS default_value,
                   COALESCE(a.attnum = ANY(pk.indkey), false) AS pk
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_type t ON t.oid = a.atttypid
            LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
            LEFT JOIN pg_index pk ON pk.indrelid = a.attrelid AND pk.indisprimary
            WHERE n.nspname = %s AND c.relname = %s
              AND a.attnum > 0 AND NOT a.attisdropped
            ORDER BY a.attnum
        """
        rows = self._execute_query(query, (schema, table_name))
        return [dict(row) for row in rows]

    def get_table_schema(
        self,
        table_name: str,
        schema: str = "public",
        columns: Optional[List[Dict]] = None,
    ) -> Optional[str]:
        """Build a CREATE TABLE statement from the column metadata."""
        columns = (
            columns
            if columns is not None
            else self.get_table_columns(table_name, schema)
        )
        if not columns:
            return None
        from psycopg import sql

        lines = []
        for col in columns:
            nullable = "NOT NULL" if col["notnull"] else "NULL"
            default = f" DEFAULT {col['default_value']}" if col["default_value"] else ""
            col_name = sql.Identifier(col["name"]).as_string(None)
            lines.append(f"    {col_name} {col['type']} {nullable}{default}")

        pk_cols = [
            sql.Identifier(c["name"]).as_string(None) for c in columns if c["pk"]
        ]
        if pk_cols:
            lines.append(f"    PRIMARY KEY ({', '.join(pk_cols)})")

        schema_ident = sql.Identifier(schema).as_string(None)
        table_ident = sql.Identifier(table_name).as_string(None)
        return (
            f"CREATE TABLE {schema_ident}.{table_ident} (\n"
            + ",\n".join(lines)
            + "\n);"
        )

    def get_row_count(self, table_name: str, schema: str = "public") -> Optional[int]:
        """Exact row count, or None if it could not be counted."""
        from psycopg import sql

        query = (
            sql.SQL("SELECT COUNT(*) AS cnt FROM {}.{}")
            .format(sql.Identifier(schema), sql.Identifier(table_name))
            .as_string(self.conn)
        )
        try:
            rows = self._execute_query(query)
            return rows[0]["cnt"] if rows else None
        except Exception as e:
            logger.warning("Row count failed for %s.%s: %s", schema, table_name, e)
            return None

    def get_foreign_keys(self, table_name: str, schema: str = "public") -> List[Dict]:
        """Foreign keys read from pg_constraint."""
        query = """
            SELECT a.attname  AS source_column,
                   nf.nspname AS target_schema,
                   cf.relname AS target_table,
                   af.attname AS target_column
            FROM pg_constraint con
            JOIN pg_class c      ON c.oid = con.conrelid
            JOIN pg_namespace n  ON n.oid = c.relnamespace
            JOIN pg_class cf     ON cf.oid = con.confrelid
            JOIN pg_namespace nf ON nf.oid = cf.relnamespace
            JOIN LATERAL unnest(con.conkey, con.confkey) WITH ORDINALITY AS k(src, tgt, ord) ON true
            JOIN pg_attribute a  ON a.attrelid = con.conrelid  AND a.attnum = k.src
            JOIN pg_attribute af ON af.attrelid = con.confrelid AND af.attnum = k.tgt
            WHERE con.contype = 'f' AND n.nspname = %s AND c.relname = %s
            ORDER BY con.conname, k.ord
        """
        rows = self._execute_query(query, (schema, table_name))
        return [dict(row) for row in rows]

    def get_indexes(self, table_name: str, schema: str = "public") -> List[Dict]:
        """Indexes with their full definition."""
        query = """
            SELECT i.relname AS index_name,
                   ix.indisunique AS is_unique,
                   ix.indisprimary AS is_primary,
                   pg_get_indexdef(ix.indexrelid) AS definition
            FROM pg_index ix
            JOIN pg_class t     ON t.oid = ix.indrelid
            JOIN pg_class i     ON i.oid = ix.indexrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            WHERE n.nspname = %s AND t.relname = %s
            ORDER BY i.relname
        """
        rows = self._execute_query(query, (schema, table_name))
        return [dict(row) for row in rows]

    def _get_non_null_columns(self, columns: List[Dict]) -> List[str]:
        return [col["name"] for col in columns if col["notnull"]]

    def _calculate_completeness_score(
        self, row: Dict, columns: List[Dict], exclude_cols: Set[str]
    ) -> float:
        visible_columns = [
            col["name"] for col in columns if col["name"] not in exclude_cols
        ]
        if not visible_columns:
            return 0.0
        non_null_count = sum(1 for col in visible_columns if row.get(col) is not None)
        return non_null_count / len(visible_columns)

    def _calculate_diversity_score(
        self, new_row: Dict, existing_rows: List[Dict], diversity_cols: List[str]
    ) -> float:
        if not existing_rows or not diversity_cols:
            return 1.0
        min_distance = float("inf")
        for existing_row in existing_rows:
            distance = 0
            differences = 0
            for col in diversity_cols:
                val1 = existing_row.get(col)
                val2 = new_row.get(col)
                if val1 is not None and val2 is not None:
                    if str(val1) != str(val2):
                        differences += 1
                elif val1 is None and val2 is not None:
                    differences += 1
                elif val1 is not None and val2 is None:
                    differences += 1
            if diversity_cols:
                distance = differences / len(diversity_cols)
            min_distance = min(min_distance, distance)
        return min_distance

    def get_sample_data(
        self,
        table_name: str,
        schema: str = "public",
        limit: Optional[int] = None,
        columns: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        limit = limit if limit is not None else self.settings.sample_rows
        columns = (
            columns
            if columns is not None
            else self.get_table_columns(table_name, schema)
        )
        if not columns:
            return []

        diversity_cols = self.settings.diversity_columns or []
        if not diversity_cols:
            pk_cols = [col["name"] for col in columns if col["pk"]]
            other_cols = [col["name"] for col in columns if not col["pk"]][:3]
            diversity_cols = pk_cols + other_cols

        hidden_cols = {
            col["name"] for col in columns if self._is_hidden(table_name, col["name"])
        }

        if self.settings.prefer_complete_rows and self.settings.ensure_sample_diversity:
            samples = self._get_complete_diverse_samples(
                table_name, schema, columns, limit, diversity_cols, hidden_cols
            )
            if samples:
                return samples

        return self._get_simple_samples(table_name, schema, columns, limit)

    def _get_complete_diverse_samples(
        self,
        table_name: str,
        schema: str,
        columns: List[Dict],
        limit: int,
        diversity_cols: List[str],
        hidden_cols: Set[str],
    ) -> List[Dict]:
        complete_samples = self._try_get_complete_rows(
            table_name, schema, columns, limit, hidden_cols
        )
        if len(complete_samples) >= limit:
            return self._ensure_diversity(complete_samples, diversity_cols, limit)

        if complete_samples:
            remaining_needed = limit - len(complete_samples)
            additional_samples = self._get_diverse_incomplete_rows(
                table_name,
                schema,
                columns,
                remaining_needed,
                diversity_cols,
                hidden_cols,
                complete_samples,
            )
            combined = complete_samples + additional_samples
            return combined[:limit]

        return self._get_diverse_rows_fallback(
            table_name, schema, columns, limit, diversity_cols
        )

    def _try_get_complete_rows(
        self,
        table_name: str,
        schema: str,
        columns: List[Dict],
        limit: int,
        hidden_cols: Set[str],
    ) -> List[Dict]:
        from psycopg import sql

        visible_columns = [col for col in columns if col["name"] not in hidden_cols]
        if not visible_columns:
            return []

        not_null_conditions = []
        for col in visible_columns:
            if col["base_type"] not in BINARY_TYPES:
                not_null_conditions.append(
                    sql.SQL("{} IS NOT NULL").format(sql.Identifier(col["name"]))
                )

        if not not_null_conditions:
            return []

        select_parts = []
        for col in columns:
            ident = sql.Identifier(col["name"])
            if self._is_hidden(table_name, col["name"]):
                select_parts.append(sql.SQL("'<hidden>' AS {}").format(ident))
            elif col["base_type"] in BINARY_TYPES:
                select_parts.append(
                    sql.SQL("'<binary ' || octet_length({}) || ' bytes>' AS {}").format(
                        ident, ident
                    )
                )
            else:
                n = self._chars_for(table_name, col["name"]) + 1
                select_parts.append(
                    sql.SQL("LEFT({}::text, {}) AS {}").format(
                        ident, sql.Literal(n), ident
                    )
                )

        where_clause = sql.SQL(" AND ").join(not_null_conditions)
        query = (
            sql.SQL("SELECT {} FROM {}.{} WHERE {} LIMIT {}")
            .format(
                sql.SQL(", ").join(select_parts),
                sql.Identifier(schema),
                sql.Identifier(table_name),
                where_clause,
                sql.Literal(int(limit * 3)),
            )
            .as_string(self.conn)
        )
        try:
            rows = self._execute_query(query)
            logger.info(
                "Found %d complete rows from %s.%s", len(rows), schema, table_name
            )
            return [dict(r) for r in rows[:limit]]
        except Exception as e:
            logger.debug(
                "Complete row query failed for %s.%s: %s", schema, table_name, e
            )
            return []

    def _ensure_diversity(
        self, samples: List[Dict], diversity_cols: List[str], limit: int
    ) -> List[Dict]:
        if len(samples) <= limit:
            return samples
        selected = [samples[0]]
        remaining = samples[1:]
        while len(selected) < limit and remaining:
            best_row = None
            best_score = -1
            for row in remaining:
                score = self._calculate_diversity_score(row, selected, diversity_cols)
                if score > best_score:
                    best_score = score
                    best_row = row
            if best_row:
                selected.append(best_row)
                remaining.remove(best_row)
        return selected

    def _get_diverse_incomplete_rows(
        self,
        table_name: str,
        schema: str,
        columns: List[Dict],
        limit: int,
        diversity_cols: List[str],
        hidden_cols: Set[str],
        existing_samples: List[Dict],
    ) -> List[Dict]:
        from psycopg import sql

        if limit <= 0:
            return []

        select_parts = []
        for col in columns:
            ident = sql.Identifier(col["name"])
            if self._is_hidden(table_name, col["name"]):
                select_parts.append(sql.SQL("'<hidden>' AS {}").format(ident))
            elif col["base_type"] in BINARY_TYPES:
                select_parts.append(
                    sql.SQL("'<binary ' || octet_length({}) || ' bytes>' AS {}").format(
                        ident, ident
                    )
                )
            else:
                n = self._chars_for(table_name, col["name"]) + 1
                select_parts.append(
                    sql.SQL("LEFT({}::text, {}) AS {}").format(
                        ident, sql.Literal(n), ident
                    )
                )

        pool_size = min(limit * self.settings.max_diversity_attempts, 100)
        query = (
            sql.SQL("SELECT {} FROM {}.{} LIMIT {}")
            .format(
                sql.SQL(", ").join(select_parts),
                sql.Identifier(schema),
                sql.Identifier(table_name),
                sql.Literal(pool_size),
            )
            .as_string(self.conn)
        )
        try:
            pool = self._execute_query(query)
            pool = [dict(r) for r in pool]
        except Exception as e:
            logger.warning(
                "Failed to get row pool for %s.%s: %s", schema, table_name, e
            )
            return []

        selected = []
        for row in pool:
            if len(selected) >= limit:
                break
            completeness = self._calculate_completeness_score(row, columns, hidden_cols)
            diversity = self._calculate_diversity_score(
                row, existing_samples + selected, diversity_cols
            )
            combined_score = (completeness * 0.6) + (diversity * 0.4)
            if combined_score > 0.3:
                selected.append(row)
        return selected[:limit]

    def _get_diverse_rows_fallback(
        self,
        table_name: str,
        schema: str,
        columns: List[Dict],
        limit: int,
        diversity_cols: List[str],
    ) -> List[Dict]:
        from psycopg import sql

        select_parts = []
        for col in columns:
            ident = sql.Identifier(col["name"])
            if self._is_hidden(table_name, col["name"]):
                select_parts.append(sql.SQL("'<hidden>' AS {}").format(ident))
            elif col["base_type"] in BINARY_TYPES:
                select_parts.append(
                    sql.SQL("'<binary ' || octet_length({}) || ' bytes>' AS {}").format(
                        ident, ident
                    )
                )
            else:
                n = self._chars_for(table_name, col["name"]) + 1
                select_parts.append(
                    sql.SQL("LEFT({}::text, {}) AS {}").format(
                        ident, sql.Literal(n), ident
                    )
                )

        pool_size = min(limit * self.settings.max_diversity_attempts, 100)
        query = (
            sql.SQL("SELECT {} FROM {}.{} LIMIT {}")
            .format(
                sql.SQL(", ").join(select_parts),
                sql.Identifier(schema),
                sql.Identifier(table_name),
                sql.Literal(pool_size),
            )
            .as_string(self.conn)
        )
        try:
            pool = self._execute_query(query)
            pool = [dict(r) for r in pool]
        except Exception as e:
            logger.warning(
                "Failed to get fallback rows for %s.%s: %s", schema, table_name, e
            )
            return self._get_simple_samples(table_name, schema, columns, limit)

        if not pool:
            return []
        selected = [pool[0]]
        for row in pool[1:]:
            if len(selected) >= limit:
                break
            diversity = self._calculate_diversity_score(row, selected, diversity_cols)
            if diversity > 0.2:
                selected.append(row)
        return selected[:limit]

    def _get_simple_samples(
        self, table_name: str, schema: str, columns: List[Dict], limit: int
    ) -> List[Dict]:
        from psycopg import sql

        select_parts = []
        for col in columns:
            ident = sql.Identifier(col["name"])
            if self._is_hidden(table_name, col["name"]):
                select_parts.append(sql.SQL("'<hidden>' AS {}").format(ident))
            elif col["base_type"] in BINARY_TYPES:
                select_parts.append(
                    sql.SQL("'<binary ' || octet_length({}) || ' bytes>' AS {}").format(
                        ident, ident
                    )
                )
            else:
                n = self._chars_for(table_name, col["name"]) + 1
                select_parts.append(
                    sql.SQL("LEFT({}::text, {}) AS {}").format(
                        ident, sql.Literal(n), ident
                    )
                )

        query = (
            sql.SQL("SELECT {} FROM {}.{} LIMIT {}")
            .format(
                sql.SQL(", ").join(select_parts),
                sql.Identifier(schema),
                sql.Identifier(table_name),
                sql.Literal(int(limit)),
            )
            .as_string(self.conn)
        )
        try:
            rows = self._execute_query(query)
            rows = [dict(r) for r in rows]
        except Exception as e:
            logger.warning("Sampling failed for %s.%s: %s", schema, table_name, e)
            return []
        logger.info("Sampled %d rows from %s.%s", len(rows), schema, table_name)
        return rows

    def _is_hidden(self, table: str, column: str) -> bool:
        hidden = self.settings.exclude_sample_columns
        return f"{table}.{column}" in hidden or column in hidden

    def _chars_for(self, table: str, column: str) -> int:
        overrides = self.settings.column_sample_chars
        return overrides.get(
            f"{table}.{column}", overrides.get(column, self.settings.sample_chars)
        )

    @staticmethod
    def _format_cell(value, max_chars: int) -> str:
        if value is None:
            return "NULL"
        raw = str(value)
        was_cut = len(raw) > max_chars
        text = re.sub(r"\s+", " ", raw[:max_chars]).strip().replace("|", "\\|")
        return text + "…" if was_cut else text

    @staticmethod
    def _distinct_expr(col: Dict) -> str:
        from psycopg import sql

        ident = sql.Identifier(col["name"])
        if col["base_type"] in BINARY_TYPES:
            return sql.SQL("md5({})").format(ident).as_string(None)
        if col["category"] in SIMPLE_CATEGORIES:
            return sql.Identifier(col["name"]).as_string(None)
        return sql.SQL("md5({}::text)").format(ident).as_string(None)

    def _stats_query(
        self, table_name: str, schema: str, cols: List[Dict]
    ) -> Dict[str, Dict]:
        """
        One table scan computing stats for all given columns.
        OPTIMIZATION: Skips heavy types like vector/jsonb to avoid timeouts.
        """
        from psycopg import sql

        # Filter out columns that are too expensive to count distinct values for
        light_cols = [c for c in cols if c["base_type"] not in SKIP_STATS_TYPES]

        if not light_cols:
            return {}

        parts = [sql.SQL("COUNT(*) AS total")]
        for i, col in enumerate(light_cols):
            distinct_expr = self._distinct_expr(col)
            parts.append(
                sql.SQL("COUNT(DISTINCT {}) AS {}").format(
                    sql.SQL(distinct_expr), sql.Identifier(f"d{i}")
                )
            )
            parts.append(
                sql.SQL("COUNT(*) FILTER (WHERE {} IS NULL) AS {}").format(
                    sql.Identifier(col["name"]), sql.Identifier(f"n{i}")
                )
            )

        query = (
            sql.SQL("SELECT {} FROM {}.{}")
            .format(
                sql.SQL(", ").join(parts),
                sql.Identifier(schema),
                sql.Identifier(table_name),
            )
            .as_string(self.conn)
        )
        rows = self._execute_query(query)
        row = rows[0] if rows else {}
        total = row.get("total", 0)

        result = {}
        for i, col in enumerate(light_cols):
            result[col["name"]] = {
                "type": col["type"],
                "total_count": total,
                "distinct_count": row.get(f"d{i}", 0),
                "null_count": row.get(f"n{i}", 0),
                "null_percentage": round(row.get(f"n{i}", 0) / total * 100, 2)
                if total
                else 0,
            }
        return result

    def get_column_statistics(
        self,
        table_name: str,
        schema: str = "public",
        columns: Optional[List[Dict]] = None,
    ) -> Dict[str, Dict]:
        """
        Distinct/null stats per column.
        Optimized to skip heavy types (vector, jsonb) to prevent timeouts.
        """
        columns = (
            columns
            if columns is not None
            else self.get_table_columns(table_name, schema)
        )
        if not columns:
            return {}

        try:
            return self._stats_query(table_name, schema, columns)
        except Exception as e:
            logger.warning(
                "Table-wide stats failed for %s.%s (%s); retrying per column",
                schema,
                table_name,
                e,
            )

        stats: Dict[str, Dict] = {}
        for col in columns:
            # Skip heavy types even in fallback
            if col["base_type"] in SKIP_STATS_TYPES:
                continue
            try:
                stats.update(self._stats_query(table_name, schema, [col]))
            except Exception as e:
                logger.warning(
                    "Stats skipped for %s.%s.%s: %s", schema, table_name, col["name"], e
                )
        return stats

    def get_jsonb_sample_structure(
        self, table_name: str, column_name: str, schema: str = "public"
    ) -> Optional[Any]:
        from psycopg import sql

        query = (
            sql.SQL("SELECT {} FROM {}.{} WHERE {} IS NOT NULL LIMIT 1")
            .format(
                sql.Identifier(column_name),
                sql.Identifier(schema),
                sql.Identifier(table_name),
                sql.Identifier(column_name),
            )
            .as_string(self.conn)
        )
        try:
            rows = self._execute_query(query)
            if rows and rows[0][column_name] is not None:
                return rows[0][column_name]
        except Exception as e:
            logger.warning(
                "Failed to sample JSON structure for %s.%s: %s",
                table_name,
                column_name,
                e,
            )
        return None

    def get_jsonb_key_stats(
        self, table_name: str, column_name: str, schema: str = "public"
    ) -> Dict[str, int]:
        from psycopg import sql

        query = (
            sql.SQL("""
            SELECT key, COUNT(*) AS freq
            FROM {}.{}, jsonb_object_keys({}) AS key
            WHERE {} IS NOT NULL AND jsonb_typeof({}) = 'object'
            GROUP BY key
            ORDER BY freq DESC
            LIMIT 20
        """)
            .format(
                sql.Identifier(schema),
                sql.Identifier(table_name),
                sql.Identifier(column_name),
                sql.Identifier(column_name),
                sql.Identifier(column_name),
            )
            .as_string(self.conn)
        )
        try:
            rows = self._execute_query(query)
            return {row["key"]: row["freq"] for row in rows}
        except Exception as e:
            logger.warning(
                "Failed to analyze JSON keys for %s.%s: %s",
                table_name,
                column_name,
                e,
            )
            return {}

    def _infer_json_type(self, value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "numeric"
        if isinstance(value, str):
            return "text"
        if isinstance(value, list):
            return "array"
        if isinstance(value, dict):
            return "object"
        return "unknown"

    def get_jsonb_key_types(
        self, table_name: str, column_name: str, schema: str = "public"
    ) -> Dict[str, str]:
        from psycopg import sql

        query = (
            sql.SQL("""
            SELECT key, jsonb_typeof(value) as type
            FROM {}.{}, jsonb_each({})
            WHERE {} IS NOT NULL AND jsonb_typeof({}) = 'object'
            LIMIT 5000
        """)
            .format(
                sql.Identifier(schema),
                sql.Identifier(table_name),
                sql.Identifier(column_name),
                sql.Identifier(column_name),
                sql.Identifier(column_name),
            )
            .as_string(self.conn)
        )
        try:
            rows = self._execute_query(query)
            key_types: Dict[str, Set[str]] = {}
            for row in rows:
                key = row["key"]
                pg_type = row["type"]
                if key not in key_types:
                    key_types[key] = set()
                key_types[key].add(pg_type)

            resolved_types: Dict[str, str] = {}
            type_map = {
                "string": "text",
                "number": "numeric",
                "boolean": "boolean",
                "array": "array",
                "object": "object",
            }
            for key, types in key_types.items():
                clean_types = types - {"null"}
                if not clean_types:
                    resolved_types[key] = "null"
                elif len(clean_types) == 1:
                    pg_t = clean_types.pop()
                    resolved_types[key] = type_map.get(pg_t, "unknown")
                else:
                    if "string" in clean_types:
                        resolved_types[key] = "text"
                    elif "number" in clean_types:
                        resolved_types[key] = "numeric"
                    else:
                        resolved_types[key] = "mixed"
            return resolved_types
        except Exception as e:
            logger.warning(
                "Failed to analyze JSON key types for %s.%s: %s",
                table_name,
                column_name,
                e,
            )
            return {}

    def _format_json_value(self, value: Any, max_chars: int = 50) -> Any:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return round(value, 4)
        if isinstance(value, str):
            if len(value) > max_chars:
                return value[:max_chars] + "..."
            return value
        if isinstance(value, list):
            if not value:
                return []
            items = [self._format_json_value(v, max_chars) for v in value[:3]]
            if len(value) > 3:
                items.append("...")
            return items
        if isinstance(value, dict):
            if not value:
                return {}
            result = {}
            keys = list(value.keys())[:5]
            for k in keys:
                result[k] = self._format_json_value(value[k], max_chars)
            if len(value) > 5:
                result["..."] = "..."
            return result
        return str(value)

    def get_jsonb_metadata(self, table_name: str, schema: str = "public") -> List[str]:
        columns = self.get_table_columns(table_name, schema)
        jsonb_cols = [c for c in columns if c["base_type"] == "jsonb"]
        if not jsonb_cols:
            return []

        lines: List[str] = [f"\n### JSONB Columns in {schema}.{table_name}"]
        for col in jsonb_cols:
            col_name = col["name"]
            struct = self.get_jsonb_sample_structure(table_name, col_name, schema)
            key_types = self.get_jsonb_key_types(table_name, col_name, schema)
            lines.append(f"\n**`{col_name}`**:")
            if struct is not None:
                if isinstance(struct, dict):
                    lines.append("- Type: Object")
                    if key_types:
                        sorted_keys = sorted(key_types.items())
                        type_strings = [f"{k} ({v})" for k, v in sorted_keys]
                        lines.append(f"- Keys & Types: {', '.join(type_strings)}")
                    formatted_sample = {}
                    for k, v in struct.items():
                        formatted_sample[k] = self._format_json_value(v, max_chars=80)
                    try:
                        sample_str = json.dumps(
                            formatted_sample, indent=2, ensure_ascii=False
                        )
                        lines.append(f"- Sample Structure:\n```json\n{sample_str}\n```")
                    except (TypeError, ValueError):
                        lines.append(f"- Sample: {str(struct)[:200]}")
                elif isinstance(struct, list):
                    lines.append("- Type: Array")
                    if struct:
                        elem_type = self._infer_json_type(struct[0])
                        lines.append(f"- Element type: {elem_type}")
                        preview = [self._format_json_value(e, 60) for e in struct[:3]]
                        lines.append(f"- Sample elements: {preview}")
                    else:
                        lines.append("- Empty array in sample")
                else:
                    lines.append(f"- Type: {self._infer_json_type(struct)}")
                    lines.append(f"- Sample: {str(struct)[:200]}")
            else:
                lines.append("- No non-null samples found")
        return lines

    def generate_rag_context(self, schema: str = "public") -> str:
        logger.info("Generating context for schema '%s'", schema)
        self.connect()
        try:
            return self._build_context(schema)
        finally:
            self.disconnect()

    def _build_context(self, schema: str) -> str:
        cfg = self.settings
        out: List[str] = [
            "=" * 80,
            "POSTGRESQL DATABASE SCHEMA & METADATA CONTEXT",
            f"Generated: {datetime.now().isoformat()}",
            "=" * 80,
            "",
        ]

        schemas = self.get_all_schemas()
        tables = self.get_filtered_tables(schema)
        cols_by_table = {t: self.get_table_columns(t, schema) for t in tables}

        out += [
            "## DATABASE OVERVIEW",
            f"Available Schemas: {', '.join(schemas)}",
            f"Target Schema: {schema}",
            f"Total Tables: {len(tables)}",
            f"Tables: {', '.join(tables)}",
        ]
        if self.tables_filter:
            out.append(f"Filter Applied: {', '.join(self.tables_filter)}")

        out += ["", "## TABLE SCHEMAS", "-" * 80]

        for table in tables:
            columns = cols_by_table[table]
            count = self.get_row_count(table, schema)
            out.append(
                f"\n### Table: {schema}.{table} ({'?' if count is None else count} rows)"
            )
            schema_sql = self.get_table_schema(table, schema, columns)
            if schema_sql:
                out.append(f"```sql\n{schema_sql}\n```")

            out.append("\n**Columns:**")
            for col in columns:
                pk = " [PK]" if col["pk"] else ""
                nullable = "" if col["notnull"] else " (nullable)"
                out.append(f"- `{col['name']}`: {col['type']}{pk}{nullable}")

            fks = (
                self.get_foreign_keys(table, schema) if cfg.include_foreign_keys else []
            )
            if fks:
                out.append("\n**Foreign Keys:**")
                for fk in fks:
                    out.append(
                        f"- `{fk['source_column']}` → "
                        f"`{fk['target_schema']}.{fk['target_table']}.{fk['target_column']}`"
                    )

            idxs = self.get_indexes(table, schema) if cfg.include_indexes else []
            if idxs:
                out.append("\n**Indexes:**")
                for idx in idxs:
                    flags = (" [UNIQUE]" if idx["is_unique"] else "") + (
                        " [PRIMARY]" if idx["is_primary"] else ""
                    )
                    out.append(f"- `{idx['index_name']}`{flags}: {idx['definition']}")

        stats_tables: List[str] = []
        if cfg.include_stats:
            out += ["", "## COLUMN STATISTICS SUMMARY", "-" * 80]
            stats_tables = (
                tables
                if cfg.max_stats_tables is None
                else tables[: cfg.max_stats_tables]
            )

        for table in stats_tables:
            col_stats = self.get_column_statistics(table, schema, cols_by_table[table])
            if not col_stats:
                continue
            out += [
                f"\n### Table: {table}",
                "| Column | Type | Distinct Values | Null % |",
                "|--------|------|-----------------|--------|",
            ]
            for name, s in col_stats.items():
                out.append(
                    f"| `{self._format_cell(name, 200)}` | {s['type']} | {s['distinct_count']} | {s['null_percentage']}% |"
                )

        if cfg.include_jsonb_metadata:
            has_jsonb = any(
                any(c["base_type"] == "jsonb" for c in cols_by_table[t]) for t in tables
            )
            if has_jsonb:
                out += ["", "## JSONB COLUMN METADATA", "-" * 80]
                for table in tables:
                    jsonb_meta = self.get_jsonb_metadata(table, schema)
                    out += jsonb_meta

        sample_tables = tables if cfg.include_samples and cfg.sample_rows > 0 else []
        if sample_tables:
            out += ["", "## SAMPLE DATA", "-" * 80]

        for table in sample_tables:
            samples = self.get_sample_data(table, schema, columns=cols_by_table[table])
            if not samples:
                continue
            names = list(samples[0].keys())
            out += [
                f"\n### Table: {table} (first {len(samples)} rows)",
                "| "
                + " | ".join(self._format_cell(n, cfg.header_chars) for n in names)
                + " |",
                "| " + " | ".join(["---"] * len(names)) + " |",
            ]
            for row in samples:
                cells = (
                    self._format_cell(row[n], self._chars_for(table, n)) for n in names
                )
                out.append("| " + " | ".join(cells) + " |")

        common = {}
        for table in tables:
            for col in cols_by_table[table]:
                common.setdefault(col["name"], []).append(f"{table}.{col['type']}")

        limit = cfg.common_columns_limit
        common_cols = ", ".join(list(common)[:limit]) + (
            "..." if len(common) > limit else ""
        )
        out.append("=" * 80)
        logger.info("Context built: %d tables, %d lines", len(tables), len(out))
        return "\n".join(out)


def generate_rag_context(
    connection_string: str,
    schema: str = "public",
    tables_filter: Optional[List[str]] = None,
    settings: Optional[ContextSettings] = None,
) -> str:
    """Standalone helper. Pass a ContextSettings to change defaults."""
    generator = PostgresContextGenerator(
        connection_string, tables_filter=tables_filter, settings=settings
    )
    return generator.generate_rag_context(schema=schema)


DEFAULT_DB_URL = "postgresql://jethroestrada:@localhost:5432/jobs_db3"
DEFAULT_OUTPUT = (
    Path(__file__).parent
    / "generated"
    / Path(__file__).stem
    / "postgres_db_context.txt"
)


def _parse_limit(value: str) -> Optional[int]:
    if value.lower() in {"all", "none"}:
        return None
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number or 'all', got '{value}'")
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1 (or 'all')")
    return number


def _parse_column_limit(value: str):
    name, sep, number = value.rpartition("=")
    if not sep or not name or not number.isdigit() or int(number) < 1:
        raise argparse.ArgumentTypeError(
            f"expected COLUMN=CHARS (e.g. description=300), got '{value}'"
        )
    return name, int(number)


def get_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    d = ContextSettings()
    parser = argparse.ArgumentParser(
        prog="postgres_context_generator",
        description="Generate PostgreSQL schema/sample context text for LLM (RAG) prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  %(prog)s                                        # all defaults\n"
            "  %(prog)s -t jobs,entities -r 5 -c 80            # two tables, 5 rows, 80 chars\n"
            "  %(prog)s -C description=300 -C jobs.title=100   # per-column cell limits\n"
            "  %(prog)s -x email,users.phone -m all            # hide columns, stats for all tables\n"
            "  %(prog)s --no-indexes -p 0                      # smaller output, no preview\n"
        ),
    )

    conn = parser.add_argument_group("connection and output")
    conn.add_argument("-u", "--db-url", default=None, help="PostgreSQL URI")
    conn.add_argument("-s", "--schema", default="public", help="Schema to analyze")
    conn.add_argument(
        "-t",
        "--tables",
        type=str,
        metavar="TABLES",
        default=None,
        help="Comma-separated list of tables",
    )
    conn.add_argument(
        "-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="Output file path"
    )
    conn.add_argument(
        "-p",
        "--preview-chars",
        type=int,
        default=2000,
        help="Characters of the result printed to the terminal",
    )
    conn.add_argument(
        "-l",
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level",
    )

    samples = parser.add_argument_group("sample data")
    samples.add_argument(
        "-r",
        "--sample-rows",
        type=int,
        default=d.sample_rows,
        help="Sample rows per table",
    )
    samples.add_argument(
        "-c",
        "--sample-chars",
        type=int,
        default=d.sample_chars,
        help="Max characters per sample cell",
    )
    samples.add_argument(
        "-H",
        "--header-chars",
        type=int,
        default=d.header_chars,
        help="Max characters per sample column header",
    )
    samples.add_argument(
        "-C",
        "--column-chars",
        dest="column_sample_chars",
        action="append",
        type=_parse_column_limit,
        metavar="COLUMN=CHARS",
        default=None,
        help="Cell limit for one column",
    )
    samples.add_argument(
        "-x",
        "--hide-columns",
        dest="exclude_sample_columns",
        nargs="+",
        metavar="COLUMN",
        default=None,
        help="Show <hidden> instead of values",
    )
    samples.add_argument(
        "--prefer-complete",
        dest="prefer_complete_rows",
        action=argparse.BooleanOptionalAction,
        default=d.prefer_complete_rows,
        help="Prefer rows with all non-NULL values",
    )
    samples.add_argument(
        "--ensure-diversity",
        dest="ensure_sample_diversity",
        action=argparse.BooleanOptionalAction,
        default=d.ensure_sample_diversity,
        help="Ensure sample diversity",
    )
    samples.add_argument(
        "--diversity-columns",
        dest="diversity_columns",
        type=str,
        metavar="COL1,COL2",
        default=None,
        help="Comma-separated columns for diversity scoring",
    )
    samples.add_argument(
        "--max-diversity-attempts",
        dest="max_diversity_attempts",
        type=int,
        default=d.max_diversity_attempts,
        help="Max attempts to find diverse samples",
    )

    stats = parser.add_argument_group("statistics and safety")
    stats.add_argument(
        "-m",
        "--max-stats-tables",
        type=_parse_limit,
        default=d.max_stats_tables,
        metavar="N|all",
        help="Tables that get column statistics",
    )
    stats.add_argument(
        "-T",
        "--timeout-ms",
        dest="statement_timeout_ms",
        type=int,
        default=d.statement_timeout_ms,
        help="Per-query time limit in milliseconds",
    )
    stats.add_argument(
        "-n",
        "--common-columns",
        dest="common_columns_limit",
        type=int,
        default=d.common_columns_limit,
        help="Column names listed in the guidance section",
    )

    sections = parser.add_argument_group("sections (turn off with --no-<name>)")
    for flag, name, label in [
        ("foreign-keys", "include_foreign_keys", "foreign keys"),
        ("indexes", "include_indexes", "indexes"),
        ("stats", "include_stats", "column statistics"),
        ("samples", "include_samples", "sample data"),
        ("jsonb-metadata", "include_jsonb_metadata", "JSONB metadata"),
    ]:
        sections.add_argument(
            f"--{flag}",
            dest=name,
            action=argparse.BooleanOptionalAction,
            default=getattr(d, name),
            help=f"Include {label} (default: %(default)s)",
        )

    args = parser.parse_args(argv)
    if args.tables:
        args.tables = [tbl.strip() for tbl in args.tables.split(",") if tbl.strip()]
    if args.diversity_columns:
        args.diversity_columns = [
            col.strip() for col in args.diversity_columns.split(",") if col.strip()
        ]

    try:
        args.settings = build_settings(args)
    except ValueError as e:
        parser.error(str(e))
    return args


def build_settings(args: argparse.Namespace) -> ContextSettings:
    values = {f.name: getattr(args, f.name) for f in fields(ContextSettings)}
    values["column_sample_chars"] = dict(values["column_sample_chars"] or [])
    values["exclude_sample_columns"] = set(values["exclude_sample_columns"] or [])
    return ContextSettings(**values)


def main(argv: Optional[List[str]] = None) -> None:
    args = get_args(argv)
    logging.basicConfig(
        level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logger.info("Settings: %s", args.settings)

    db_url = args.db_url or os.getenv("DATABASE_URL") or DEFAULT_DB_URL
    context = generate_rag_context(
        db_url, schema=args.schema, tables_filter=args.tables, settings=args.settings
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(context)

    if args.preview_chars > 0:
        print(
            f"\nPreview (first {args.preview_chars} chars):\n{context[: args.preview_chars]}..."
        )
    logger.info("Context saved to %s", args.output)


if __name__ == "__main__":
    main()
