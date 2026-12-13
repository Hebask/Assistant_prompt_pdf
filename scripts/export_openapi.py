import json
from pathlib import Path

from openapi_spec_validator import validate

from app.main import app

if __name__ == "__main__":
    schema = app.openapi()
    validate(schema)
    target = Path(__file__).resolve().parents[1] / "openapi.json"
    target.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
