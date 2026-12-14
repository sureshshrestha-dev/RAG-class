import os
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from minio.error import S3Error

from src.core.minio import minio_client

router = APIRouter(prefix="/minio", tags=["minio"])


def _handle_minio_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, S3Error):
        return HTTPException(status_code=502, detail=f"MinIO error: {exc}")
    return HTTPException(status_code=500, detail=str(exc))


@router.post("/files", status_code=201)
async def upload_file(
    file: UploadFile = File(...),
    folder: str | None = Query(default=None, description="Optional folder prefix inside the bucket"),
):
    """CREATE: Upload a file into MinIO object storage."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
    try:
        data = await file.read()
        object_path = minio_client.upload_bytes(
            object_name=file.filename,
            file_bytes=data,
            folder=folder,
            content_type=file.content_type,
        )
        return {
            "bucket": minio_client.bucket_name,
            "object_name": object_path,
            "size": len(data),
            "content_type": file.content_type,
        }
    except Exception as exc:
        raise _handle_minio_error(exc) from exc


@router.get("/files")
def list_files(
    prefix: str | None = Query(default=None, description="Optional folder/prefix filter"),
):
    """READ (List): List stored object keys in the bucket."""
    try:
        files = minio_client.list_files(prefix=prefix)
        return {"bucket": minio_client.bucket_name, "count": len(files), "files": files}
    except Exception as exc:
        raise _handle_minio_error(exc) from exc


@router.get("/info/{object_name:path}")
def get_file_info(object_name: str):
    """READ (Metadata): Inspect object size, ETag, and content type without downloading."""
    try:
        return minio_client.get_file_info(object_name=object_name)
    except Exception as exc:
        raise _handle_minio_error(exc) from exc


@router.get("/presigned-url/{object_name:path}")
def get_presigned_url(
    object_name: str,
    expiry_hours: int = Query(default=1, ge=1, le=168),
):
    """READ (Share): Generate a temporary direct-download URL from MinIO."""
    try:
        url = minio_client.get_presigned_url(object_name=object_name, expiry_hours=expiry_hours)
        return {"object_name": object_name, "expiry_hours": expiry_hours, "url": url}
    except Exception as exc:
        raise _handle_minio_error(exc) from exc


@router.get("/files/{object_name:path}")
def download_file(object_name: str):
    """READ (Download): Fetch raw file bytes from MinIO."""
    try:
        info = minio_client.get_file_info(object_name=object_name)
        data = minio_client.get_bytes(object_name=object_name)
        filename = os.path.basename(object_name)
        return Response(
            content=data,
            media_type=info["content_type"] or "application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as exc:
        raise _handle_minio_error(exc) from exc


@router.put("/files/{object_name:path}")
async def update_file(
    object_name: str,
    file: UploadFile = File(...),
):
    """UPDATE: Replace an existing object in MinIO with new file contents."""
    try:
        data = await file.read()
        updated_path = minio_client.update_bytes(
            object_name=object_name,
            file_bytes=data,
            content_type=file.content_type,
        )
        return {
            "message": f"Updated '{updated_path}'.",
            "object_name": updated_path,
            "size": len(data),
        }
    except Exception as exc:
        raise _handle_minio_error(exc) from exc


@router.delete("/files/{object_name:path}")
def delete_file(object_name: str):
    """DELETE: Remove an object from MinIO."""
    try:
        minio_client.delete_file(object_name=object_name)
        return {"message": f"Deleted '{object_name}' from '{minio_client.bucket_name}'."}
    except Exception as exc:
        raise _handle_minio_error(exc) from exc
