"""
Audit-I | Pilot SQLite-to-Parquet Extraction

Objective:
Validate memory-efficient extraction of procurement
records from SQLite into compressed Parquet files.

Author: Ankit Bisht
"""
import argparse
import sqlite3
import time

from pathlib import Path
from contextlib import closing

import pyarrow as pa
import pyarrow.parquet as pq


# -------------------------------------------------
# 1. Define extraction configuration
# -------------------------------------------------

PROJECT_PATH = Path(__file__).resolve().parents[1]

SOURCE_DB = (
    PROJECT_PATH
    / "data/source_sqlite/aoc_tenders.db"
)

# Define configurable command-line arguments.

parser = argparse.ArgumentParser(
    description="Audit-I extraction benchmark"
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=5000
)

parser.add_argument(
    "--pilot-rows",
    type=int,
    default=10000
)

# Parse command-line arguments before accessing them.

args = parser.parse_args()

BATCH_SIZE = args.batch_size
PILOT_ROWS = args.pilot_rows

# Validate extraction parameters.

if BATCH_SIZE <= 0 or PILOT_ROWS <= 0:
    parser.error("Batch size and pilot rows must be positive")

# Define a separate output directory for each benchmark.

OUTPUT_PATH = (
    PROJECT_PATH
    / "data/parquet/benchmark"
    / f"rows_{PILOT_ROWS}"
    / f"batch_{BATCH_SIZE}"
    / "aoc_details"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# 2. Define explicit Parquet schema
# -------------------------------------------------

# Preserve the original source fields as strings.
# Business transformations will happen in Databricks.

PARQUET_SCHEMA = pa.schema([
    ("internal_id", pa.string()),
    ("tender_id", pa.string()),
    ("details_json", pa.string()),
    ("scraped_at", pa.string())
])


# -------------------------------------------------
# 3. Initialize extraction metrics
# -------------------------------------------------

batch_number = 0
total_extracted = 0
total_written = 0

start_time = time.perf_counter()


# -------------------------------------------------
# 4. Establish read-only SQLite connection
# -------------------------------------------------

with closing(
    sqlite3.connect(
        SOURCE_DB.as_uri() + "?mode=ro",
        uri=True
    )
) as conn:

    # Return records with their corresponding column names.

    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    # Select a deterministic pilot subset.

    cursor.execute("""
        SELECT
            internal_id,
            tender_id,
            details_json,
            scraped_at
        FROM aoc_details
        ORDER BY internal_id
        LIMIT ?
    """, (PILOT_ROWS,))


    # ---------------------------------------------
    # 5. Extract source records in batches
    # ---------------------------------------------

    while True:

        records = cursor.fetchmany(BATCH_SIZE)

        # Stop when no further records are available.

        if not records:
            break

        batch_number += 1
        total_extracted += len(records)

        # Convert SQLite records into dictionaries.

        batch_data = [dict(row) for row in records]

        # Convert Python dictionaries into an Arrow table.

        arrow_table = pa.Table.from_pylist(
            batch_data,
            schema=PARQUET_SCHEMA
        )


        # -----------------------------------------
        # 6. Write batch into a Parquet file
        # -----------------------------------------

        output_file = (
            OUTPUT_PATH
            / f"part_{batch_number:05d}.parquet"
        )

        # Write to a temporary file first to avoid
        # leaving a partially written final file.

        temp_file = output_file.with_suffix(".tmp")

        pq.write_table(
            arrow_table,
            temp_file,
            compression="snappy"
        )

        temp_file.replace(output_file)


        # -----------------------------------------
        # 7. Validate written record count
        # -----------------------------------------

        written_rows = pq.read_metadata(
            output_file
        ).num_rows

        if written_rows != len(records):
            raise RuntimeError(
                "Batch record count mismatch"
            )

        total_written += written_rows

        file_size_mb = (
            output_file.stat().st_size / (1024 ** 2)
        )

        print(
            f"Batch: {batch_number} | "
            f"Records: {written_rows:,} | "
            f"File size: {file_size_mb:.2f} MiB"
        )

        # Release references to processed batch objects.

        del records, batch_data, arrow_table


# -------------------------------------------------
# 8. Display extraction summary
# -------------------------------------------------

elapsed_time = time.perf_counter() - start_time

print("\n" + "=" * 50)
print("PILOT EXTRACTION SUMMARY")
print("=" * 50)

print(f"Records extracted: {total_extracted:,}")
print(f"Records written: {total_written:,}")
print(f"Parquet files generated: {batch_number}")
print(f"Execution time: {elapsed_time:.2f} seconds")

if total_extracted == total_written == PILOT_ROWS:
    print("Validation status: PASSED")
else:
    raise RuntimeError(
        "Source-to-target record count mismatch"
    )