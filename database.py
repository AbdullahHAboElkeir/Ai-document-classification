
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "documents.db"

DATABASE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATABASE CONNECTION
# ============================================================

@contextmanager
def get_connection():
    """
    Open a database connection and automatically commit or rollback.
    """
    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA busy_timeout = 30000")

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_current_timestamp() -> str:
    """Return UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def init_database():
    """
    Create all application tables if they do not already exist.
    """

    with get_connection() as conn:

        # ----------------------------------------------------
        # 1. DOCUMENTS
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,

                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,

                file_path TEXT NOT NULL,
                file_extension TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,

                predicted_theme TEXT,
                assigned_department TEXT,
                suggested_department TEXT,

                confidence REAL,
                confidence_threshold REAL,

                routing_reason TEXT,
                routing_status TEXT NOT NULL,

                extraction_status TEXT,
                error_message TEXT,

                review_status TEXT NOT NULL DEFAULT 'NOT_REQUIRED',

                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,

                reviewed_by TEXT,
                reviewed_at TEXT,

                final_department TEXT,
                review_reason TEXT
            )
        """)

        # ----------------------------------------------------
        # 2. AUDIT LOG
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                document_id TEXT NOT NULL,

                action TEXT NOT NULL,

                old_value TEXT,
                new_value TEXT,

                performed_by TEXT NOT NULL,
                notes TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE RESTRICT
            )
        """)

        # ----------------------------------------------------
        # 3. INDEXES
        # ----------------------------------------------------

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_department
            ON documents(final_department)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_theme
            ON documents(predicted_theme)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_status
            ON documents(routing_status)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_created
            ON documents(created_at)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_documents_review
            ON documents(review_status)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_document
            ON audit_logs(document_id)
        """)

    return DATABASE_PATH


# ============================================================
# DOCUMENT OPERATIONS
# ============================================================

def insert_document(document: dict) -> bool:
    """
    Insert a newly processed document.

    Returns False if the same file hash already exists.
    """

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT OR IGNORE INTO documents (
                id,
                original_filename,
                stored_filename,
                file_path,
                file_extension,
                file_size,
                file_hash,
                predicted_theme,
                assigned_department,
                suggested_department,
                confidence,
                confidence_threshold,
                routing_reason,
                routing_status,
                extraction_status,
                error_message,
                review_status,
                created_at,
                updated_at,
                final_department
            )
            VALUES (
                :id,
                :original_filename,
                :stored_filename,
                :file_path,
                :file_extension,
                :file_size,
                :file_hash,
                :predicted_theme,
                :assigned_department,
                :suggested_department,
                :confidence,
                :confidence_threshold,
                :routing_reason,
                :routing_status,
                :extraction_status,
                :error_message,
                :review_status,
                :created_at,
                :updated_at,
                :final_department
            )
        """, document)

        return cursor.rowcount == 1


def get_document(document_id: str) -> Optional[dict]:
    """Retrieve one document by its unique ID."""

    with get_connection() as conn:
        row = conn.execute("""
            SELECT *
            FROM documents
            WHERE id = ?
        """, (document_id,)).fetchone()

        return dict(row) if row else None


def get_document_by_hash(file_hash: str) -> Optional[dict]:
    """Check whether an identical file was uploaded before."""

    with get_connection() as conn:
        row = conn.execute("""
            SELECT *
            FROM documents
            WHERE file_hash = ?
        """, (file_hash,)).fetchone()

        return dict(row) if row else None


def get_documents(
    department: Optional[str] = None,
    theme: Optional[str] = None,
    status: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 500
) -> list:
    """Retrieve documents with optional filters."""

    query = "SELECT * FROM documents WHERE 1=1"
    params = []

    if department:
        query += " AND final_department = ?"
        params.append(department)

    if theme:
        query += " AND predicted_theme = ?"
        params.append(theme)

    if status:
        query += " AND routing_status = ?"
        params.append(status)

    if start_date:
        query += " AND date(created_at) >= date(?)"
        params.append(start_date)

    if end_date:
        query += " AND date(created_at) <= date(?)"
        params.append(end_date)

    if search:
        query += """
            AND (
                original_filename LIKE ?
                OR predicted_theme LIKE ?
                OR final_department LIKE ?
                OR id LIKE ?
            )
        """
        search_value = f"%{search}%"
        params.extend([search_value] * 4)

    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(max(1, min(int(limit), 5000)))

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


# ============================================================
# HUMAN REVIEW
# ============================================================

def approve_document(
    document_id: str,
    department: str,
    reviewed_by: str,
    reason: Optional[str] = None
) -> bool:
    """
    Approve a document and record the selected department.

    File movement must be handled by document_manager.py.
    """

    now = get_current_timestamp()

    with get_connection() as conn:

        row = conn.execute("""
            SELECT routing_status, final_department
            FROM documents
            WHERE id = ?
        """, (document_id,)).fetchone()

        if not row:
            return False

        if row["routing_status"] not in (
            "HUMAN_REVIEW", "PENDING_REVIEW"
        ):
            return False

        old_department = row["final_department"]

        conn.execute("""
            UPDATE documents
            SET
                final_department = ?,
                assigned_department = ?,
                routing_status = 'APPROVED',
                review_status = 'APPROVED',
                reviewed_by = ?,
                reviewed_at = ?,
                review_reason = ?,
                updated_at = ?
            WHERE id = ?
        """, (
            department,
            department,
            reviewed_by,
            now,
            reason,
            now,
            document_id
        ))

        conn.execute("""
            INSERT INTO audit_logs (
                document_id,
                action,
                old_value,
                new_value,
                performed_by,
                notes,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            document_id,
            "DEPARTMENT_APPROVED",
            old_department,
            department,
            reviewed_by,
            reason,
            now
        ))

    return True


def reject_document(
    document_id: str,
    reviewed_by: str,
    reason: str
) -> bool:
    """Reject a document from the human review queue."""

    now = get_current_timestamp()

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE documents
            SET
                routing_status = 'REJECTED',
                review_status = 'REJECTED',
                reviewed_by = ?,
                reviewed_at = ?,
                review_reason = ?,
                updated_at = ?
            WHERE id = ?
            AND routing_status IN ('HUMAN_REVIEW', 'PENDING_REVIEW')
        """, (
            reviewed_by,
            now,
            reason,
            now,
            document_id
        ))

        if cursor.rowcount == 0:
            return False

        conn.execute("""
            INSERT INTO audit_logs (
                document_id,
                action,
                performed_by,
                notes,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            document_id,
            "DOCUMENT_REJECTED",
            reviewed_by,
            reason,
            now
        ))

    return True


# ============================================================
# AUDIT LOG
# ============================================================

def add_audit_log(
    document_id: str,
    action: str,
    performed_by: str,
    old_value: Optional[str] = None,
    new_value: Optional[str] = None,
    notes: Optional[str] = None
):
    """Record a document-related action."""

    with get_connection() as conn:
        conn.execute("""
            INSERT INTO audit_logs (
                document_id,
                action,
                old_value,
                new_value,
                performed_by,
                notes,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            document_id,
            action,
            old_value,
            new_value,
            performed_by,
            notes,
            get_current_timestamp()
        ))


def get_audit_logs(document_id: Optional[str] = None) -> list:
    """Retrieve audit records."""

    query = "SELECT * FROM audit_logs"
    params = []

    if document_id:
        query += " WHERE document_id = ?"
        params.append(document_id)

    query += " ORDER BY created_at DESC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


# ============================================================
# ANALYTICS
# ============================================================

def get_dashboard_statistics() -> dict:
    """Return summary statistics for the analytics dashboard."""

    with get_connection() as conn:

        total = conn.execute("""
            SELECT COUNT(*) FROM documents
        """).fetchone()[0]

        status_rows = conn.execute("""
            SELECT routing_status, COUNT(*) AS count
            FROM documents
            GROUP BY routing_status
        """).fetchall()

        department_rows = conn.execute("""
            SELECT final_department, COUNT(*) AS count
            FROM documents
            WHERE final_department IS NOT NULL
            GROUP BY final_department
            ORDER BY count DESC
        """).fetchall()

        theme_rows = conn.execute("""
            SELECT predicted_theme, COUNT(*) AS count
            FROM documents
            WHERE predicted_theme IS NOT NULL
            GROUP BY predicted_theme
            ORDER BY count DESC
        """).fetchall()

        return {
            "total_documents": total,
            "status_counts": {
                row["routing_status"]: row["count"]
                for row in status_rows
            },
            "department_counts": [
                dict(row) for row in department_rows
            ],
            "theme_counts": [
                dict(row) for row in theme_rows
            ]
        }


# ============================================================
# INITIALIZE DATABASE WHEN RUN DIRECTLY
# ============================================================

if __name__ == "__main__":
    db_path = init_database()
    print("Database initialized successfully.")
    print(f"Database location: {db_path}")
