# database.py

from __future__ import annotations

import os
import pathlib
from typing import Optional, List, Dict, Any, Tuple, Union

import duckdb


class SpatialDatabaseError(Exception):
    """Base exception for spatial database errors."""
    pass


class ShapefileSchemaError(SpatialDatabaseError):
    """Raised when required fields are missing from the shapefile."""
    pass


class SpatialDatabase:
    """
    High-performance spatial database wrapper around DuckDB + Spatial extension.

    Responsibilities:
    - Initialize a persistent DuckDB database file.
    - Load the Spatial extension.
    - Ingest parcel shapefiles using ST_Read.
    - Normalize core columns (APN, lot square footage, base zoning).
    - Provide fast lookup/query helpers.
    """

    def __init__(
        self,
        db_path: Union[str, pathlib.Path] = "zoning_arbitrage.duckdb",
        read_only: bool = False,
    ) -> None:
        self.db_path = str(db_path)
        self.read_only = read_only
        self._conn: Optional[duckdb.DuckDBPyConnection] = None
        self._ensure_directory()
        self._connect()
        self._load_spatial_extension()
        self._init_metadata_tables()

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    def _ensure_directory(self) -> None:
        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)

    def _connect(self) -> None:
        self._conn = duckdb.connect(self.db_path, read_only=self.read_only)

    def _load_spatial_extension(self) -> None:
        """
        Load the DuckDB spatial extension.

        This will no-op if already loaded.
        """
        assert self._conn is not None
        self._conn.execute("INSTALL spatial;")
        self._conn.execute("LOAD spatial;")

    def _init_metadata_tables(self) -> None:
        """
        Create internal metadata tables if they do not exist.

        parcels: main parcel table
        ingestion_log: simple audit log of shapefile ingestions
        """
        assert self._conn is not None

        # Main parcels table
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS parcels (
                parcel_id      BIGINT PRIMARY KEY,
                apn            VARCHAR,
                lot_sqft       DOUBLE,
                base_zoning    VARCHAR,
                mailing_addr   VARCHAR,
                situs_addr     VARCHAR,
                is_absentee    BOOLEAN DEFAULT NULL,
                geom           GEOMETRY
            );
            """
        )

        # Simple ingestion log
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingestion_log (
                id              BIGINT PRIMARY KEY GENERATED ALWAYS AS IDENTITY,
                source_path     VARCHAR,
                created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                parcel_count    BIGINT
            );
            """
        )

        # Indices to accelerate lookups
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_parcels_apn ON parcels(apn);")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_parcels_base_zoning ON parcels(base_zoning);"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            raise SpatialDatabaseError("Connection is not initialized.")
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Shapefile ingestion
    # ------------------------------------------------------------------

    def ingest_parcel_shapefile(
        self,
        shp_path: Union[str, pathlib.Path],
        apn_candidates: Optional[List[str]] = None,
        lot_sqft_candidates: Optional[List[str]] = None,
        zoning_candidates: Optional[List[str]] = None,
        mailing_addr_candidates: Optional[List[str]] = None,
        situs_addr_candidates: Optional[List[str]] = None,
        clear_existing: bool = False,
    ) -> int:
        """
        Ingest a county parcel shapefile into the `parcels` table.

        Parameters
        ----------
        shp_path:
            Path to the .shp file.
        apn_candidates:
            Ordered list of candidate column names for APN.
        lot_sqft_candidates:
            Ordered list of candidate column names for lot square footage.
        zoning_candidates:
            Ordered list of candidate column names for base zoning code.
        mailing_addr_candidates:
            Ordered list of candidate column names for owner mailing address.
        situs_addr_candidates:
            Ordered list of candidate column names for property/situs address.
        clear_existing:
            If True, truncates the parcels table before ingesting.

        Returns
        -------
        int
            Number of parcels ingested.
        """
        shp_path = os.path.abspath(str(shp_path))
        if not os.path.exists(shp_path):
            raise SpatialDatabaseError(f"Shapefile path does not exist: {shp_path}")

        # Default candidate names to handle common schemas
        apn_candidates = apn_candidates or ["APN", "APN_NUM", "APN_NUMBER", "PARCELNO"]
        lot_sqft_candidates = lot_sqft_candidates or [
            "LOT_SQFT",
            "LOT_AREA",
            "SQFT",
            "AREA_SQFT",
        ]
        zoning_candidates = zoning_candidates or [
            "ZONE",
            "ZONING",
            "BASEZONE",
            "BASE_ZON",
        ]
        mailing_addr_candidates = mailing_addr_candidates or [
            "MAIL_ADDR",
            "MAIL_ADD",
            "MAILADDRESS",
            "OWNER_ADDR",
        ]
        situs_addr_candidates = situs_addr_candidates or [
            "SITUS_ADDR",
            "SITE_ADDR",
            "PROP_ADDR",
            "SITUS",
        ]

        assert self._conn is not None

        # Read shapefile into a virtual table using ST_Read
        # ST_Read returns a table where each column corresponds to a shapefile field,
        # plus a 'geom' geometry column.
        self._conn.execute(
            """
            CREATE OR REPLACE TEMPORARY TABLE _raw_shp AS
            SELECT * FROM ST_Read(?);
            """,
            [shp_path],
        )

        # Introspect schema to resolve actual column names
        columns = self._describe_table("_raw_shp")
        col_map = self._resolve_column_mapping(
            columns=columns,
            apn_candidates=apn_candidates,
            lot_sqft_candidates=lot_sqft_candidates,
            zoning_candidates=zoning_candidates,
            mailing_addr_candidates=mailing_addr_candidates,
            situs_addr_candidates=situs_addr_candidates,
        )

        if col_map["apn"] is None:
            raise ShapefileSchemaError(
                f"Could not find APN column in shapefile {shp_path} "
                f"(tried: {apn_candidates})"
            )

        if col_map["geom"] is None:
            raise ShapefileSchemaError(
                "Could not find geometry column in shapefile (expected 'geom'). "
                "Verify that ST_Read produced a 'geom' column."
            )

        if clear_existing:
            self.conn.execute("DELETE FROM parcels;")

        # Insert into parcels table, normalizing data types
        # We generate a synthetic parcel_id using row_number for now.
        insert_sql = f"""
            INSERT INTO parcels (parcel_id, apn, lot_sqft, base_zoning,
                                 mailing_addr, situs_addr, is_absentee, geom)
            SELECT
                row_number() OVER () +
                    COALESCE((SELECT MAX(parcel_id) FROM parcels), 0) AS parcel_id,
                CAST({col_map["apn"]} AS VARCHAR) AS apn,
                CASE
                    WHEN {col_map["lot_sqft"]} IS NULL THEN NULL
                    ELSE CAST({col_map["lot_sqft"]} AS DOUBLE)
                END AS lot_sqft,
                CAST({col_map["base_zoning"]} AS VARCHAR) AS base_zoning,
                CAST({col_map["mailing_addr"]} AS VARCHAR) AS mailing_addr,
                CAST({col_map["situs_addr"]} AS VARCHAR) AS situs_addr,
                CASE
                    WHEN {col_map["mailing_addr"]} IS NULL
                         OR {col_map["situs_addr"]} IS NULL THEN NULL
                    WHEN TRIM(LOWER({col_map["mailing_addr"]})) =
                         TRIM(LOWER({col_map["situs_addr"]})) THEN FALSE
                    ELSE TRUE
                END AS is_absentee,
                {col_map["geom"]} AS geom
            FROM _raw_shp;
        """

        self.conn.execute(insert_sql)

        # Log ingestion
        result = self.conn.execute("SELECT COUNT(*) FROM _raw_shp;").fetchone()
        count = int(result[0]) if result else 0

        self.conn.execute(
            "INSERT INTO ingestion_log (source_path, parcel_count) VALUES (?, ?);",
            [shp_path, count],
        )

        # Drop temp table
        self.conn.execute("DROP TABLE IF EXISTS _raw_shp;")

        return count

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_parcel_by_apn(self, apn: str) -> Optional[Dict[str, Any]]:
        """
        Fetch a single parcel by APN.
        """
        sql = """
            SELECT parcel_id, apn, lot_sqft, base_zoning,
                   mailing_addr, situs_addr, is_absentee
            FROM parcels
            WHERE apn = ?
            LIMIT 1;
        """
        result = self.conn.execute(sql, [apn]).fetchone()
        if not result:
            return None

        cols = [
            "parcel_id",
            "apn",
            "lot_sqft",
            "base_zoning",
            "mailing_addr",
            "situs_addr",
            "is_absentee",
        ]
        return dict(zip(cols, result))

    def search_parcels_by_zoning(
        self,
        zoning_code: str,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Fetch parcels matching a base zoning code (prefix match for flexibility).
        """
        sql = """
            SELECT parcel_id, apn, lot_sqft, base_zoning,
                   mailing_addr, situs_addr, is_absentee
            FROM parcels
            WHERE base_zoning ILIKE ?
            LIMIT ?;
        """
        rows = self.conn.execute(sql, [f"{zoning_code}%", limit]).fetchall()
        cols = [
            "parcel_id",
            "apn",
            "lot_sqft",
            "base_zoning",
            "mailing_addr",
            "situs_addr",
            "is_absentee",
        ]
        return [dict(zip(cols, r)) for r in rows]

    def list_parcels_for_grid(
        self,
        offset: int = 0,
        limit: int = 200,
    ) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        """
        Retrieve rows for rendering in the PyQt table.

        Returns
        -------
        (columns, rows)
        """
        sql = """
            SELECT
                apn,
                base_zoning,
                lot_sqft,
                mailing_addr,
                situs_addr,
                is_absentee
            FROM parcels
            ORDER BY parcel_id
            OFFSET ?
            LIMIT ?;
        """
        result = self.conn.execute(sql, [offset, limit])
        cols = [d[0] for d in result.description]
        rows = result.fetchall()
        return cols, rows

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _describe_table(self, table_name: str) -> List[Dict[str, Any]]:
        """
        Return a list of columns with their metadata for a given table.
        """
        sql = f"DESCRIBE {table_name};"
        rows = self.conn.execute(sql).fetchall()
        cols = ["column_name", "column_type", "null", "key", "default", "extra"]
        return [dict(zip(cols, r)) for r in rows]

    @staticmethod
    def _find_first_matching_column(
        available_columns: List[Dict[str, Any]],
        candidates: List[str],
    ) -> Optional[str]:
        """
        Given a list of columns (from DESCRIBE) and an ordered list of candidate names,
        return the first matching column (case-insensitive).
        """
        available_names = {c["column_name"].lower(): c["column_name"] for c in available_columns}
        for cand in candidates:
            if cand.lower() in available_names:
                return available_names[cand.lower()]
        return None

    def _resolve_column_mapping(
        self,
        columns: List[Dict[str, Any]],
        apn_candidates: List[str],
        lot_sqft_candidates: List[str],
        zoning_candidates: List[str],
        mailing_addr_candidates: List[str],
        situs_addr_candidates: List[str],
    ) -> Dict[str, Optional[str]]:
        """
        Resolve shapefile columns into our normalized schema.

        Returns a mapping:
        {
            "apn": "<colname>",
            "lot_sqft": "<colname or 'NULL'>",
            "base_zoning": "<colname or 'NULL'>",
            "mailing_addr": "<colname or 'NULL'>",
            "situs_addr": "<colname or 'NULL'>",
            "geom": "geom"
        }
        """
        # DuckDB ST_Read standard geometry column name
        geom_name = None
        for c in columns:
            if c["column_type"].upper().startswith("GEOMETRY") or c["column_name"].lower() == "geom":
                geom_name = c["column_name"]
                break

        apn_col = self._find_first_matching_column(columns, apn_candidates)
        lot_col = self._find_first_matching_column(columns, lot_sqft_candidates)
        zoning_col = self._find_first_matching_column(columns, zoning_candidates)
        mailing_col = self._find_first_matching_column(columns, mailing_addr_candidates)
        situs_col = self._find_first_matching_column(columns, situs_addr_candidates)

        def wrap_nullable(col: Optional[str]) -> str:
            return col if col is not None else "NULL"

        mapping = {
            "apn": apn_col,
            "lot_sqft": wrap_nullable(lot_col),
            "base_zoning": wrap_nullable(zoning_col),
            "mailing_addr": wrap_nullable(mailing_col),
            "situs_addr": wrap_nullable(situs_col),
            "geom": geom_name,
        }
        return mapping


# Convenience function for external modules (e.g., GUI)
def get_database(db_path: Union[str, pathlib.Path] = "zoning_arbitrage.duckdb") -> SpatialDatabase:
    return SpatialDatabase(db_path=db_path)
