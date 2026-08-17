from pathlib import Path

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

    def download_file(self, object_key: str) -> Path:
        download_dir = Path(self.settings.local_download_dir)
        download_dir.mkdir(parents=True, exist_ok=True)

        file_name = Path(object_key).name
        local_path = download_dir / file_name

        self.client.fget_object(
            bucket_name=self.settings.minio_bucket,
            object_name=object_key,
            file_path=str(local_path),
        )

        return local_path