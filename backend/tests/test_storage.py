import pytest

from resume_screener.storage import S3Storage, StorageError, upload_key, valid_upload_key


class StubS3:
    def __init__(self, body=b"%PDF-1.4", size=None):
        self.body, self.size = body, size if size is not None else len(body)
        self.presign_calls = []

    def generate_presigned_url(self, op, Params, ExpiresIn):
        self.presign_calls.append((op, Params, ExpiresIn))
        return f"https://bucket.s3.ap-south-1.amazonaws.com/{Params['Key']}?sig=x"

    def head_object(self, Bucket, Key):
        return {"ContentLength": self.size}

    def get_object(self, Bucket, Key):
        import io
        return {"Body": io.BytesIO(self.body)}


def test_upload_keys_are_random_and_scoped_to_the_job():
    a, b = upload_key(3), upload_key(3)
    assert a != b and a.startswith("uploads/job-3/") and a.endswith(".pdf")
    assert valid_upload_key(a, 3)
    assert not valid_upload_key(a, 4)
    assert not valid_upload_key("uploads/job-3/../secrets.pdf", 3)


def test_presign_put_url_with_pdf_content_type():
    s3 = StubS3()
    out = S3Storage("bucket", "ap-south-1", client=s3).presign_upload("uploads/job-1/abc.pdf")
    assert out["method"] == "PUT" and out["headers"] == {"Content-Type": "application/pdf"}
    op, params, expires = s3.presign_calls[0]
    assert op == "put_object" and params["ContentType"] == "application/pdf" and expires <= 900


def test_read_refuses_oversized_objects():
    store = S3Storage("bucket", "ap-south-1", client=StubS3(size=50 * 1024 * 1024))
    with pytest.raises(StorageError, match="larger"):
        store.read("uploads/job-1/abc.pdf")


def test_read_returns_bytes():
    assert S3Storage("b", "ap-south-1", client=StubS3(b"%PDF-data")).read("k") == b"%PDF-data"
