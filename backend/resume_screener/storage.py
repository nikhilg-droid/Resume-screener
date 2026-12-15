"""Raw PDF vault on Amazon S3. The browser uploads each PDF straight to S3 with a pre-signed
PUT URL (so large batches never pass through the Lambda request body), then asks the API to
process the uploaded keys."""
from __future__ import annotations

import re
import uuid

MAX_S3_PDF_BYTES = 10 * 1024 * 1024
PRESIGN_SECONDS = 900


class StorageError(Exception):
    pass


def upload_key(job_id: int) -> str:
    return f"uploads/job-{job_id}/{uuid.uuid4().hex}.pdf"


def valid_upload_key(key: str, job_id: int) -> bool:
    """Only keys this API handed out for this job can be read back."""
    return re.fullmatch(rf"uploads/job-{job_id}/[0-9a-f]{{32}}\.pdf", key or "") is not None


class S3Storage:
    def __init__(self, bucket: str, region: str, client=None):
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "s3", region_name=region, endpoint_url=f"https://s3.{region}.amazonaws.com",
                config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}),
            )
        self.bucket = bucket
        self._client = client

    def presign_upload(self, key: str, content_type: str = "application/pdf") -> dict:
        url = self._client.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key, "ContentType": content_type},
            ExpiresIn=PRESIGN_SECONDS,
        )
        return {"key": key, "url": url, "method": "PUT", "headers": {"Content-Type": content_type}}

    def read(self, key: str, max_bytes: int = MAX_S3_PDF_BYTES) -> bytes:
        try:
            head = self._client.head_object(Bucket=self.bucket, Key=key)
            if head.get("ContentLength", 0) > max_bytes:
                raise StorageError(f"file is larger than {max_bytes // (1024 * 1024)} MB")
            return self._client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except StorageError:
            raise
        except Exception as e:  # botocore ClientError: missing key, access denied
            raise StorageError("uploaded file could not be read from S3") from e
