import io

from minio import Minio

from src.core.config import get_settings


class MinioService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.client = Minio(
            endpoint=self.settings.minio_endpoint,
            access_key=self.settings.minio_access_key,
            secret_key=self.settings.minio_secret_key,
            secure=self.settings.minio_secure,
        )

    def get_file_bytes(self, object_key: str) -> bytes:
        response = self.client.get_object(
            bucket_name=self.settings.minio_bucket,
            object_name=object_key,
        )

        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def upload_text(self, object_key: str, text: str) -> None:
        data = text.encode("utf-8")
        self.client.put_object(
            bucket_name=self.settings.minio_bucket,
            object_name=object_key,
            data=io.BytesIO(data),
            length=len(data),
            content_type="text/plain; charset=utf-8",
        )
