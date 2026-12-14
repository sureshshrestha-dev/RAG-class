import mimetypes
import os
from datetime import timedelta
from io import BytesIO
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from minio import Minio
from minio.error import S3Error
from pydantic import BaseModel

load_dotenv()


class MinIOConfig(BaseModel):
    minio_url: str = os.getenv("MINIO_URL", "localhost:9000")
    access_key: str = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
    secret_key: str = os.getenv("MINIO_SECRET_KEY", "minioadmin")
    bucket_name: str = os.getenv("MINIO_BUCKET", "rag-docs")
    secure: bool = os.getenv("MINIO_SECURE", "false").lower() == "true"


class MinIOClient:
    """Simple MinIO object-storage wrapper for teaching CRUD on unstructured files."""

    def __init__(self, config: Optional[MinIOConfig] = None):
        config = config or MinIOConfig()
        self.bucket_name = config.bucket_name
        self.base_url = f"{'https' if config.secure else 'http'}://{config.minio_url}"
        self.client = Minio(
            config.minio_url,
            access_key=config.access_key,
            secret_key=config.secret_key,
            secure=config.secure,
        )
        self._bucket_ready = False

    def ensure_bucket(self) -> None:
        """Create the target bucket on first use if it does not exist."""
        if self._bucket_ready:
            return
        if not self.client.bucket_exists(self.bucket_name):
            self.client.make_bucket(self.bucket_name)
        self._bucket_ready = True

    @staticmethod
    def _object_path(object_name: str, folder: Optional[str] = None) -> str:
        clean_name = object_name.lstrip("/")
        return f"{folder.strip('/')}/{clean_name}" if folder else clean_name

    @staticmethod
    def _content_type(filename: str, content_type: Optional[str] = None) -> str:
        return content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"

    def _stat_or_404(self, path: str):
        self.ensure_bucket()
        try:
            return self.client.stat_object(self.bucket_name, path)
        except S3Error as e:
            if e.code == "NoSuchKey":
                raise FileNotFoundError(f"Object '{path}' not found in bucket '{self.bucket_name}'.") from e
            raise

    # --- CREATE ---
    def upload_file(
        self,
        object_name: str,
        file_path: str,
        folder: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> str:
        self.ensure_bucket()
        path = self._object_path(object_name, folder)
        self.client.fput_object(
            self.bucket_name,
            path,
            file_path,
            content_type=self._content_type(file_path, content_type),
        )
        return path

    def upload_bytes(
        self,
        object_name: str,
        file_bytes: bytes,
        folder: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> str:
        self.ensure_bucket()
        path = self._object_path(object_name, folder)
        self.client.put_object(
            self.bucket_name,
            path,
            BytesIO(file_bytes),
            length=len(file_bytes),
            content_type=self._content_type(object_name, content_type),
        )
        return path

    # --- READ ---
    def list_files(self, prefix: Optional[str] = None) -> List[str]:
        self.ensure_bucket()
        return [
            obj.object_name
            for obj in self.client.list_objects(self.bucket_name, prefix=prefix, recursive=True)
        ]

    def get_file_info(self, object_name: str, folder: Optional[str] = None) -> Dict[str, Any]:
        path = self._object_path(object_name, folder)
        stat = self._stat_or_404(path)
        return {
            "bucket": self.bucket_name,
            "object_name": path,
            "size": stat.size,
            "content_type": stat.content_type,
            "etag": stat.etag,
            "last_modified": stat.last_modified,
        }

    def get_bytes(self, object_name: str, folder: Optional[str] = None) -> bytes:
        path = self._object_path(object_name, folder)
        self._stat_or_404(path)
        response = self.client.get_object(self.bucket_name, path)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def get_presigned_url(
        self,
        object_name: str,
        folder: Optional[str] = None,
        expiry_hours: int = 1,
    ) -> str:
        if not 1 <= expiry_hours <= 168:
            raise ValueError("expiry_hours must be between 1 and 168 (7 days).")
        path = self._object_path(object_name, folder)
        self._stat_or_404(path)
        return self.client.presigned_get_object(
            self.bucket_name, path, expires=timedelta(hours=expiry_hours)
        )

    # --- UPDATE ---
    def update_bytes(
        self,
        object_name: str,
        file_bytes: bytes,
        folder: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> str:
        """Overwrite an existing object (in object storage, updates replace the whole object)."""
        path = self._object_path(object_name, folder)
        self._stat_or_404(path)
        return self.upload_bytes(object_name, file_bytes, folder=folder, content_type=content_type)

    # --- DELETE ---
    def delete_file(self, object_name: str, folder: Optional[str] = None) -> None:
        path = self._object_path(object_name, folder)
        self._stat_or_404(path)
        self.client.remove_object(self.bucket_name, path)


minio_client = MinIOClient()