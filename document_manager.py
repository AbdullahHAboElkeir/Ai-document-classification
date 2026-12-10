
import hashlib
import os
import shutil
import uuid

from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

from database import (
    get_document_by_hash,
    get_document,
    add_audit_log,
    get_connection,
    get_current_timestamp,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DEPARTMENTS_DIR = BASE_DIR / "departments"
REVIEW_DIR = BASE_DIR / "review_queue"

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
}

MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB

DEPARTMENTS = [
    "Administration",
    "Business Development",
    "Compliance",
    "Customer Service",
    "Engineering",
    "Executive Management",
    "Facilities",
    "Finance",
    "HR",
    "IT Security",
    "Internal Audit",
    "Internal Communications",
    "Legal",
    "Maintenance",
    "Management",
    "Marketing",
    "Operations",
    "Procurement",
    "Project Management",
    "Public Relations",
    "Quality Assurance",
    "Risk Management",
    "Sales",
    "Technical Department",
]


# ============================================================
# DIRECTORY INITIALIZATION
# ============================================================

def initialize_storage():
    """Create all storage directories."""

    DEPARTMENTS_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    for department in DEPARTMENTS:
        (DEPARTMENTS_DIR / department).mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_file(file_name: str, file_size: int):
    """Validate filename extension and file size."""

    extension = Path(file_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension: {extension}"
        )

    if file_size <= 0:
        raise ValueError("The uploaded file is empty.")

    if file_size > MAX_FILE_SIZE:
        raise ValueError(
            "File exceeds the maximum allowed size of 25 MB."
        )

    return extension


# ============================================================
# HASHING
# ============================================================

def calculate_sha256(file_path: Path) -> str:
    """Calculate SHA-256 hash without loading the entire file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def calculate_bytes_sha256(file_bytes: bytes) -> str:
    """Calculate SHA-256 directly from uploaded bytes."""

    return hashlib.sha256(file_bytes).hexdigest()


# ============================================================
# SAFE FILENAMES
# ============================================================

def generate_stored_filename(
    document_id: str,
    extension: str
) -> str:
    """Generate a unique filename using UUID."""

    return f"{document_id}{extension.lower()}"


def safe_department_path(department: str) -> Path:
    """Return a validated department directory."""

    if department not in DEPARTMENTS:
        raise ValueError(
            f"Unknown department: {department}"
        )

    return DEPARTMENTS_DIR / department


# ============================================================
# UPLOAD AND INITIAL STORAGE
# ============================================================

def save_uploaded_document(
    uploaded_file,
    routing_result: dict,
    confidence_threshold: float,
    extraction_status: str = "SUCCESS",
    error_message: Optional[str] = None,
    performed_by: str = "System",
):
    """
    Save an uploaded file to review_queue or department storage.

    uploaded_file:
        Streamlit UploadedFile or any file-like object with
        getvalue(), name and optionally size.

    routing_result:
        Result returned by DocumentRouter.predict().
    """

    original_filename = Path(uploaded_file.name).name
    file_bytes = uploaded_file.getvalue()

    extension = validate_file(
        original_filename,
        len(file_bytes)
    )

    file_hash = calculate_bytes_sha256(file_bytes)

    # Duplicate detection before creating a new record.
    existing = get_document_by_hash(file_hash)

    if existing:
        return {
            "success": False,
            "duplicate": True,
            "message": "This document has already been uploaded.",
            "existing_document": existing,
        }

    document_id = str(uuid.uuid4())

    stored_filename = generate_stored_filename(
        document_id,
        extension
    )

    routing_status = routing_result.get(
        "routing_status",
        "HUMAN_REVIEW"
    )

    suggested_department = routing_result.get(
        "suggested_department"
    )

    # Only trusted, high-confidence predictions are saved
    # directly into department folders.
    auto_routed = (
        routing_status == "AUTO_ROUTED"
        and extraction_status == "SUCCESS"
        and suggested_department in DEPARTMENTS
    )

    if auto_routed:
        destination_dir = safe_department_path(
            suggested_department
        )
        final_department = suggested_department
        review_status = "NOT_REQUIRED"
    else:
        destination_dir = REVIEW_DIR
        final_department = None
        review_status = "PENDING"

    destination_dir.mkdir(parents=True, exist_ok=True)

    destination_path = destination_dir / stored_filename

    if destination_path.exists():
        raise FileExistsError(
            "A file with this unique ID already exists."
        )

    # Exclusive creation prevents overwriting an existing file.
    with open(destination_path, "xb") as destination:
        destination.write(file_bytes)
        destination.flush()
        os.fsync(destination.fileno())

    now = get_current_timestamp()

    document = {
        "id": document_id,
        "original_filename": original_filename,
        "stored_filename": stored_filename,
        "file_path": str(destination_path.resolve()),
        "file_extension": extension,
        "file_size": len(file_bytes),
        "file_hash": file_hash,
        "predicted_theme": routing_result.get("predicted_theme"),
        "assigned_department": routing_result.get("assigned_department"),
        "suggested_department": suggested_department,
        "confidence": routing_result.get("confidence"),
        "confidence_threshold": confidence_threshold,
        "routing_reason": routing_result.get("routing_reason"),
        "routing_status": (
            "AUTO_ROUTED" if auto_routed else "PENDING_REVIEW"
        ),
        "extraction_status": extraction_status,
        "error_message": error_message,
        "review_status": review_status,
        "created_at": now,
        "updated_at": now,
        "final_department": final_department,
    }

    try:
        from database import insert_document

        inserted = insert_document(document)

        if not inserted:
            destination_path.unlink(missing_ok=True)

            existing = get_document_by_hash(file_hash)

            return {
                "success": False,
                "duplicate": True,
                "message": "This document was uploaded simultaneously.",
                "existing_document": existing,
            }

    except Exception:
        destination_path.unlink(missing_ok=True)
        raise

    add_audit_log(
        document_id=document_id,
        action="DOCUMENT_UPLOADED",
        performed_by=performed_by,
        new_value=document["routing_status"],
        notes=f"Initial storage: {destination_dir.name}",
    )

    return {
        "success": True,
        "duplicate": False,
        "document_id": document_id,
        "file_path": str(destination_path),
        "routing_status": document["routing_status"],
        "final_department": final_department,
        "message": "Document uploaded successfully.",
    }


# ============================================================
# MANUAL APPROVAL AND FILE MOVEMENT
# ============================================================

def approve_and_move_document(
    document_id: str,
    department: str,
    reviewed_by: str,
    reason: Optional[str] = None,
):
    """
    Move a reviewed document into its approved department folder.

    Database state is updated only after successful file movement.
    """

    if department not in DEPARTMENTS:
        raise ValueError(
            f"Unknown department: {department}"
        )

    document = get_document(document_id)

    if not document:
        raise ValueError("Document not found.")

    if document["routing_status"] not in (
        "PENDING_REVIEW",
        "HUMAN_REVIEW",
    ):
        raise ValueError(
            "Document is not waiting for review."
        )

    source_path = Path(document["file_path"]).resolve()

    if not source_path.is_file():
        raise FileNotFoundError(
            "Original document file was not found."
        )

    destination_dir = safe_department_path(department)

    destination_path = (
        destination_dir / document["stored_filename"]
    )

    if destination_path.exists():
        raise FileExistsError(
            "Destination file already exists."
        )

    now = get_current_timestamp()

    # Move file first.
    shutil.move(str(source_path), str(destination_path))

    try:
        with get_connection() as conn:

            cursor = conn.execute("""
                UPDATE documents
                SET
                    file_path = ?,
                    final_department = ?,
                    assigned_department = ?,
                    routing_status = 'APPROVED',
                    review_status = 'APPROVED',
                    reviewed_by = ?,
                    reviewed_at = ?,
                    review_reason = ?,
                    updated_at = ?
                WHERE id = ?
                AND routing_status IN (
                    'PENDING_REVIEW',
                    'HUMAN_REVIEW'
                )
            """, (
                str(destination_path.resolve()),
                department,
                department,
                reviewed_by,
                now,
                reason,
                now,
                document_id
            ))

            if cursor.rowcount != 1:
                raise RuntimeError(
                    "Document review state changed unexpectedly."
                )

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
                document["final_department"],
                department,
                reviewed_by,
                reason,
                now
            ))

    except Exception:
        # Restore the original file location if DB update fails.
        if destination_path.exists():
            shutil.move(
                str(destination_path),
                str(source_path)
            )
        raise

    return {
        "success": True,
        "document_id": document_id,
        "department": department,
        "file_path": str(destination_path),
        "message": "Document approved and moved successfully.",
    }


# ============================================================
# DOCUMENT FILE ACCESS
# ============================================================

def get_document_file(document_id: str) -> Path:
    """Return the original document path after validating it."""

    document = get_document(document_id)

    if not document:
        raise ValueError("Document not found.")

    file_path = Path(document["file_path"]).resolve()

    allowed_roots = [
        DEPARTMENTS_DIR.resolve(),
        REVIEW_DIR.resolve(),
    ]

    if not any(
        file_path.is_relative_to(root)
        for root in allowed_roots
    ):
        raise PermissionError(
            "Document path is outside the storage directories."
        )

    if not file_path.is_file():
        raise FileNotFoundError(
            "Document file does not exist."
        )

    return file_path


# ============================================================
# INITIALIZE STORAGE WHEN RUN DIRECTLY
# ============================================================

if __name__ == "__main__":
    initialize_storage()

    print("Document storage initialized successfully.")
    print(f"Departments directory: {DEPARTMENTS_DIR}")
    print(f"Review queue directory: {REVIEW_DIR}")
    print(f"Number of departments: {len(DEPARTMENTS)}")
