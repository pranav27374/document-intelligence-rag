import asyncio
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile

from docintel.extractors import read_upload


def test_upload_rejects_file_above_size_limit():
    upload = UploadFile(filename="large.txt", file=BytesIO(b"123456"))
    with pytest.raises(HTTPException) as error:
        asyncio.run(read_upload(upload, max_bytes=5))
    assert error.value.status_code == 413


def test_upload_rejects_unsupported_extension_before_reading():
    upload = UploadFile(filename="payload.exe", file=BytesIO(b"data"))
    with pytest.raises(HTTPException) as error:
        asyncio.run(read_upload(upload, max_bytes=100))
    assert error.value.status_code == 415


def test_upload_returns_safe_filename_and_original_bytes():
    upload = UploadFile(filename="../policy.txt", file=BytesIO(b"Safe policy text."))
    filename, data = asyncio.run(read_upload(upload, max_bytes=100))
    assert filename == "policy.txt"
    assert data == b"Safe policy text."
