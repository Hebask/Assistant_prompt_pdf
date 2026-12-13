from __future__ import annotations

from typing import Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    mongodb_uri: SecretStr
    mongodb_db: str = Field(default="assistant_db", min_length=1, max_length=63)
    operator_api_key: SecretStr
    admin_api_key: SecretStr

    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = Field(default="qwen2.5:0.5b", min_length=1, max_length=128)
    embed_model: str = Field(default="nomic-embed-text:v1.5", min_length=1, max_length=128)
    ollama_timeout_seconds: float = Field(default=90, gt=0, le=600)

    default_assistant_role: str = Field(default="Assistant", min_length=1, max_length=120)
    doc_top_k: int = Field(default=5, ge=1, le=20)
    doc_chunks_fetch_limit: int = Field(default=1000, ge=1, le=5000)
    doc_max_chunk_tokens: int = Field(default=180, ge=1, le=800)
    doc_chunk_overlap: int = Field(default=30, ge=0, le=120)
    doc_max_chars_per_chunk: int = Field(default=1400, ge=10, le=8000)
    doc_embed_max_tokens: int = Field(default=180, ge=1, le=800)
    doc_embed_max_chars: int = Field(default=1400, ge=10, le=8000)
    doc_embed_batch_size: int = Field(default=8, ge=1, le=32)
    doc_min_similarity: float = Field(default=0.5, ge=0, le=1)

    doc_max_pdf_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=25 * 1024 * 1024)
    doc_max_pdf_pages: int = Field(default=60, ge=1, le=250)
    doc_max_pdf_text_chars: int = Field(default=300_000, ge=100, le=1_000_000)
    doc_max_chunks: int = Field(default=300, ge=1, le=1000)
    max_upload_files: int = Field(default=5, ge=1, le=10)
    rate_limit_per_minute: int = Field(default=30, ge=1, le=1000)

    @field_validator("mongodb_uri", mode="after")
    @classmethod
    def validate_mongodb_uri(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith(("mongodb://", "mongodb+srv://")):
            raise ValueError("Use a MongoDB URI beginning with mongodb:// or mongodb+srv://.")
        return value

    @field_validator("operator_api_key", "admin_api_key")
    @classmethod
    def validate_key(cls, value: SecretStr) -> SecretStr:
        key = value.get_secret_value()
        if not 24 <= len(key) <= 128 or any(not 33 <= ord(char) <= 126 for char in key):
            raise ValueError("Use 24 to 128 visible ASCII characters for each key.")
        return value

    @field_validator("ollama_url")
    @classmethod
    def validate_ollama_url(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Use an HTTP(S) Ollama base URL without credentials, query or fragment."
            )
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_separate_keys(self) -> Self:
        if self.operator_api_key == self.admin_api_key:
            raise ValueError("Use different keys for operator and admin requests.")
        return self
