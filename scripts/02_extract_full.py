"""
Audit-I | Full SQLite-to-Parquet Extraction

Objective:
Extract historical procurement data into Parquet
using configurable, memory-efficient batches.

Features:
- Configuration-driven extraction
- Explicit Parquet schemas
- Keyset pagination
- Checkpoint-based recovery
- Execution logging
- Source-to-target reconciliation

Author: Ankit Bisht
"""

import argparse
import json
import logging
import sqlite3
import time

from pathlib import Path
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq


# =================================================
# 1. Project configuration
# =================================================

PROJECT_PATH = Path(__file__).resolve().parents[1]

SOURCE_PATH = PROJECT_PATH / "data/source_sqlite"
OUTPUT_PATH = PROJECT_PATH / "data/parquet/archive"
LOG_PATH = PROJECT_PATH / "logs"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
LOG_PATH.mkdir(parents=True, exist_ok=True)

# Map each business table to its source database.

SOURCE_CONFIG = {
    "tenders": "tenders_vps.db",
    "tender_details": "tenders_vps.db",
    "aoc_tenders": "aoc_tenders.db",
    "aoc_details": "aoc_tenders.db"
}

DEFAULT_BATCH_SIZE = 100_000


# =================================================
# 2. Configure logging
# =================================================

# Write execution logs to both terminal and log file.

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH / "extraction.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("audit_i")


# =================================================
# 3. Define Parquet schema
# =================================================

def get_parquet_schema(conn, table_name):
    """
    Build an explicit Arrow schema based on the
    declared SQLite source column types.
    """

    type_mapping = {
        "TEXT": pa.string(),
        "INTEGER": pa.int64()
    }

    columns = conn.execute(
        f'PRAGMA table_info("{table_name}")'
    ).fetchall()

    fields = []

    for column in columns:

        column_name = column[1]
        source_type = column[2].upper()

        if source_type not in type_mapping:
            raise ValueError(
                f"Unsupported column type: {source_type}"
            )

        fields.append(
            pa.field(
                column_name,
                type_mapping[source_type],
                nullable=True
            )
        )

    return pa.schema(fields)


# =================================================
# 4. Checkpoint management
# =================================================

def save_checkpoint(checkpoint_path, state):
    """
    Save extraction progress using a temporary file
    and atomic replacement.
    """

    temp_path = checkpoint_path.with_suffix(".tmp")

    temp_path.write_text(
        json.dumps(state, indent=4),
        encoding="utf-8"
    )

    temp_path.replace(checkpoint_path)


def load_checkpoint(checkpoint_path, signature):
    """
    Resume an existing extraction or initialize
    a new checkpoint.
    """

    if checkpoint_path.exists():

        state = json.loads(
            checkpoint_path.read_text(encoding="utf-8")
        )

        # Prevent resuming with a different source file
        # or an incompatible batch configuration.

        if state["signature"] != signature:
            raise RuntimeError(
                "Source or extraction configuration "
                "has changed. Cannot safely resume."
            )

        return state

    state = {
        "signature": signature,
        "last_internal_id": None,
        "completed_batches": 0,
        "records_written": 0,
        "parts": [],
        "status": "IN_PROGRESS"
    }

    save_checkpoint(checkpoint_path, state)

    return state


# =================================================
# 5. Validate previously completed batches
# =================================================

def validate_checkpoint_files(table_path, state):
    """
    Verify that previously checkpointed Parquet
    files exist and contain their expected rows.
    """

    validated_rows = 0

    for part in state["parts"]:

        file_path = table_path / part["file"]

        if not file_path.exists():
            raise RuntimeError(
                f"Checkpointed file missing: {file_path}"
            )

        actual_rows = pq.read_metadata(
            file_path
        ).num_rows

        if actual_rows != part["rows"]:
            raise RuntimeError(
                f"Record count mismatch: {file_path}"
            )

        validated_rows += actual_rows

    if validated_rows != state["records_written"]:
        raise RuntimeError(
            "Checkpoint reconciliation failed."
        )


# =================================================
# 6. Extract a source table
# =================================================

def extract_table(table_name, batch_size, max_batches=None):
    """
    Extract one source table into Parquet files
    using primary-key-based pagination.
    """

    database_path = SOURCE_PATH / SOURCE_CONFIG[table_name]

    table_path = OUTPUT_PATH / table_name
    table_path.mkdir(parents=True, exist_ok=True)

    checkpoint_path = table_path / "_checkpoint.json"

    logger.info("Starting table: %s", table_name)

    start_time = time.perf_counter()

    with closing(
        sqlite3.connect(
            database_path.as_uri() + "?mode=ro",
            uri=True
        )
    ) as conn:

        conn.row_factory = sqlite3.Row

        schema = get_parquet_schema(conn, table_name)

        # Retrieve the exact source record count.

        source_count = conn.execute(
            f'SELECT COUNT(*) FROM "{table_name}"'
        ).fetchone()[0]

        # Null keys cannot support reliable keyset pagination.

        null_key = conn.execute(f"""
            SELECT 1
            FROM "{table_name}"
            WHERE internal_id IS NULL
            LIMIT 1
        """).fetchone()

        if null_key is not None:
            raise RuntimeError("Null source keys detected.")

        # Identify the source snapshot and configuration.

        file_info = database_path.stat()

        signature = {
            "database": database_path.name,
            "table": table_name,
            "source_size": file_info.st_size,
            "source_modified_ns": file_info.st_mtime_ns,
            "source_count": source_count,
            "batch_size": batch_size
        }

        # Prevent accidental use of untracked output files.

        if (
            not checkpoint_path.exists()
            and list(table_path.glob("*.parquet"))
        ):
            raise RuntimeError(
                "Existing Parquet files found without "
                "a corresponding checkpoint."
            )

        state = load_checkpoint(
            checkpoint_path,
            signature
        )

        validate_checkpoint_files(table_path, state)

        logger.info(
            "Resuming %s from batch %s | Rows: %s",
            table_name,
            state["completed_batches"] + 1,
            state["records_written"]
        )

        cursor = conn.cursor()

        batches_this_run = 0

        # ---------------------------------------------
        # Process records in deterministic key order
        # ---------------------------------------------

        while state["records_written"] < source_count:

            last_id = state["last_internal_id"]

            if last_id is None:

                query = f"""
                    SELECT *
                    FROM "{table_name}"
                    ORDER BY internal_id
                    LIMIT ?
                """

                cursor.execute(query, (batch_size,))

            else:

                query = f"""
                    SELECT *
                    FROM "{table_name}"
                    WHERE internal_id > ?
                    ORDER BY internal_id
                    LIMIT ?
                """

                cursor.execute(
                    query,
                    (last_id, batch_size)
                )

            records = cursor.fetchmany(batch_size)

            if not records:
                raise RuntimeError(
                    "Source exhausted before expected count."
                )

            batch_number = (
                state["completed_batches"] + 1
            )

            batch_data = [dict(row) for row in records]

            # Reject unexpected integer representations
            # instead of silently truncating source values.

            for field in schema:

                if pa.types.is_integer(field.type):

                    for row in batch_data:

                        value = row[field.name]

                        if value is not None and type(value) is not int:
                            raise TypeError(
                                f"Unexpected value type in {field.name}"
                            )

            arrow_table = pa.Table.from_pylist(
                batch_data,
                schema=schema
            )

            # Write and validate the Parquet file before
            # updating the extraction checkpoint.

            file_name = f"part_{batch_number:05d}.parquet"

            output_file = table_path / file_name

            temp_file = output_file.with_suffix(".tmp")

            pq.write_table(
                arrow_table,
                temp_file,
                compression="snappy"
            )

            written_rows = pq.read_metadata(
                temp_file
            ).num_rows

            if written_rows != len(records):
                raise RuntimeError(
                    "Batch reconciliation failed."
                )

            temp_file.replace(output_file)

            # Record successful batch completion.

            state["last_internal_id"] = records[-1]["internal_id"]
            state["completed_batches"] = batch_number
            state["records_written"] += written_rows

            state["parts"].append({
                "file": file_name,
                "rows": written_rows
            })

            save_checkpoint(
                checkpoint_path,
                state
            )

            batches_this_run += 1

            logger.info(
                "%s | Batch %s | Batch rows: %s | "
                "Total: %s/%s",
                table_name,
                batch_number,
                written_rows,
                state["records_written"],
                source_count
            )

            # Release references to processed batch data.

            del records, batch_data, arrow_table

            # Allow a controlled pause for recovery testing.

            if (
                max_batches is not None
                and batches_this_run >= max_batches
                and state["records_written"] < source_count
            ):

                logger.info(
                    "Controlled pause after %s batches.",
                    batches_this_run
                )

                return

        # ---------------------------------------------
        # Final source-to-target reconciliation
        # ---------------------------------------------

        validate_checkpoint_files(table_path, state)

        expected_files = {
            part["file"] for part in state["parts"]
        }

        actual_files = {
            file.name for file in table_path.glob("*.parquet")
        }

        if actual_files != expected_files:
            raise RuntimeError(
                "Unexpected output files detected."
            )

        if state["records_written"] != source_count:
            raise RuntimeError(
                "Final record count mismatch."
            )

        state["status"] = "COMPLETED"

        save_checkpoint(checkpoint_path, state)

        elapsed = time.perf_counter() - start_time

        logger.info(
            "SUCCESS | Table: %s | Rows: %s | "
            "Files: %s | Duration: %.2fs",
            table_name,
            source_count,
            state["completed_batches"],
            elapsed
        )


# =================================================
# 7. Main execution
# =================================================

def main():

    parser = argparse.ArgumentParser(
        description="Audit-I full procurement extraction"
    )

    parser.add_argument(
        "--table",
        choices=["all"] + list(SOURCE_CONFIG),
        default="all"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    parser.add_argument(
        "--max-batches",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("Batch size must be positive.")

    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("Maximum batches must be positive.")

    tables = (
        list(SOURCE_CONFIG)
        if args.table == "all"
        else [args.table]
    )

    try:

        for table_name in tables:

            extract_table(
                table_name,
                args.batch_size,
                args.max_batches
            )

    except KeyboardInterrupt:

        logger.warning(
            "Extraction interrupted. Resume using "
            "the same command and batch configuration."
        )

        raise SystemExit(130)

    except Exception:

        logger.exception("Extraction failed.")

        raise SystemExit(1)


if __name__ == "__main__":
    main()