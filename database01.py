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
    Built for scale, consistency, and rapid real estate arbitrage querying.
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

    # Enable safe 'with SpatialDatabase() as db:' context management
    def __enter__(self) -> SpatialDatabase:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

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
        """Load the DuckDB spatial extension safely."""
        assert self._conn is not None
        try:
            self._conn.execute("INSTALL spatial;")
            self._conn.execute("LOAD spatial;")
        except duckdb.Error as e:
            raise SpatialDatabaseError(
                f"FATAL: Could not load the DuckDB Spatial extension. "
                f"Ensure you have internet for the initial install. Error: {e}"
            )

    def _init_metadata_tables(self) -> None:
        """Create internal tables and high-speed indices if they do not exist."""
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

        # Simple ingestion audit log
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

        # Indices to accelerate execution speed on the UI grid
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_parcels_apn ON parcels(apn);")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_parcels_base_zoning ON parcels(base_zoning);")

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
    # Shapefile ingestion (Built for Scale)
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
        
        shp_path_str = os.path.abspath(str(shp_path))
        if not os.path.exists(shp_path_str):
            raise SpatialDatabaseError(f"Shapefile path does not exist: {shp_path_str}")

        # Default candidate names heavily optimized for standard municipal schema variations
        apn_candidates = apn_candidates or ["APN", "APN_NUM", "APN_NUMBER", "PARCELNO", "PARCEL_NUM"]
        lot_sqft_candidates = lot_sqft_candidates or ["LOT_SQFT", "LOT_AREA", "SQFT", "AREA_SQFT", "SHAPE_AREA"]
        zoning_candidates = zoning_candidates or ["ZONE", "ZONING", "BASEZONE", "BASE_ZON", "ZONING_CODE"]
        mailing_addr_candidates = mailing_addr_candidates or ["MAIL_ADDR", "MAIL_ADD", "MAILADDRESS", "OWNER_ADDR"]
        situs_addr_candidates = situs_addr_candidates or ["SITUS_ADDR", "SITE_ADDR", "PROP_ADDR", "SITUS"]

        assert self._conn is not None

        # Safely format the path for ST_Read to prevent OS-level path parsing errors
        safe_path = shp_path_str.replace('\\', '/').replace("'", "''")

        # Read shapefile into a fast virtual memory table
        self._conn.execute(
            f"""
            CREATE OR REPLACE TEMPORARY TABLE _raw_shp AS
            SELECT * FROM ST_Read('{safe_path}');
            """
        )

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
            raise ShapefileSchemaError(f"CRITICAL: APN column missing in shapefile (tried: {apn_candidates})")

        if col_map["geom"] is None:
            raise ShapefileSchemaError("CRITICAL: Geometry column 'geom' missing. ST_Read failed to parse shapes.")

        if clear_existing:
            self.conn.execute("TRUNCATE TABLE parcels;")

        # Double quotes protect against dirty column names containing spaces or dashes
        insert_sql = f"""
            INSERT INTO parcels (parcel_id, apn, lot_sqft, base_zoning,
                                 mailing_addr, situs_addr, is_absentee, geom)
            SELECT
                row_number() OVER () + COALESCE((SELECT MAX(parcel_id) FROM parcels), 0) AS parcel_id,
                CAST({col_map["apn"]} AS VARCHAR) AS apn,
                CASE
                    WHEN {col_map["lot_sqft"]} IS NULL THEN NULL
                    ELSE CAST({col_map["lot_sqft"]} AS DOUBLE)
                END AS lot_sqft,
                CAST({col_map["base_zoning"]} AS VARCHAR) AS base_zoning,
                CAST({col_map["mailing_addr"]} AS VARCHAR) AS mailing_addr,
                CAST({col_map["situs_addr"]} AS VARCHAR) AS situs_addr,
                CASE
                    WHEN {col_map["mailing_addr"]} IS NULL OR {col_map["situs_addr"]} IS NULL THEN NULL
                    WHEN TRIM(LOWER({col_map["mailing_addr"]})) = TRIM(LOWER({col_map["situs_addr"]})) THEN FALSE
                    ELSE TRUE
                END AS is_absentee,
                {col_map["geom"]} AS geom
            FROM _raw_shp;
        """

        self.conn.execute(insert_sql)

        # Log and clear memory
        result = self.conn.execute("SELECT COUNT(*) FROM _raw_shp;").fetchone()
        count = int(result[0]) if result else 0

        self.conn.execute(
            "INSERT INTO ingestion_log (source_path, parcel_count) VALUES (?, ?);",
            [shp_path_str, count],
        )

        self.conn.execute("DROP TABLE IF EXISTS _raw_shp;")
        return count

    # ------------------------------------------------------------------
    # High-Speed Query Helpers (For Terminal GUI)
    # ------------------------------------------------------------------

    def get_parcel_by_apn(self, apn: str) -> Optional[Dict[str, Any]]:
        sql = """
            SELECT parcel_id, apn, lot_sqft, base_zoning,
                   mailing_addr, situs_addr, is_absentee
            FROM parcels WHERE apn = ? LIMIT 1;
        """
        result = self.conn.execute(sql, [apn]).fetchone()
        if not result:
            return None

        cols = ["parcel_id", "apn", "lot_sqft", "base_zoning", "mailing_addr", "situs_addr", "is_absentee"]
        return dict(zip(cols, result))

    def search_parcels_by_zoning(self, zoning_code: str, limit: int = 100) -> List[Dict[str, Any]]:
        sql = """
            SELECT parcel_id, apn, lot_sqft, base_zoning,
                   mailing_addr, situs_addr, is_absentee
            FROM parcels WHERE base_zoning ILIKE ? LIMIT ?;
        """
        rows = self.conn.execute(sql, [f"{zoning_code}%", limit]).fetchall()
        cols = ["parcel_id", "apn", "lot_sqft", "base_zoning", "mailing_addr", "situs_addr", "is_absentee"]
        return [dict(zip(cols, r)) for r in rows]

    def list_parcels_for_grid(self, offset: int = 0, limit: int = 200) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        sql = """
            SELECT apn, base_zoning, lot_sqft, mailing_addr, situs_addr, is_absentee
            FROM parcels ORDER BY parcel_id OFFSET ? LIMIT ?;
        """
        result = self.conn.execute(sql, [offset, limit])
        cols = [d[0] for d in result.description]
        return cols, result.fetchall()

    # ------------------------------------------------------------------
    # Internal Saftey / Schema Resolution
    # ------------------------------------------------------------------

    def _describe_table(self, table_name: str) -> List[Dict[str, Any]]:
        sql = f"DESCRIBE {table_name};"
        rows = self.conn.execute(sql).fetchall()
        cols = ["column_name", "column_type", "null", "key", "default", "extra"]
        return [dict(zip(cols, r)) for r in rows]

    @staticmethod
    def _find_first_matching_column(available_columns: List[Dict[str, Any]], candidates: List[str]) -> Optional[str]:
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

        # Enforce strict double quoting to prevent SQL syntax errors on dirty column names
        def wrap_col(col: Optional[str]) -> str:
            return f'"{col}"' if col is not None else "NULL"

        return {
            "apn": wrap_col(apn_col) if apn_col else None,
            "lot_sqft": wrap_col(lot_col),
            "base_zoning": wrap_col(zoning_col),
            "mailing_addr": wrap_col(mailing_col),
            "situs_addr": wrap_col(situs_col),
            "geom": wrap_col(geom_name) if geom_name else None,
        }

def get_database(db_path: Union[str, pathlib.Path] = "zoning_arbitrage.duckdb") -> SpatialDatabase:
    return SpatialDatabase(db_path=db_path)
