"""Measure a running local PDF RAG service with synthetic data."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


@dataclass(frozen=True)
class Document:
    filename: str
    sentence: str


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    answer_pattern: str | None = None
    filename: str | None = None
    empty_namespace: bool = False


DOCUMENTS = (
    Document("orchard.pdf", "The orchard crew meets at Cobalt Gate every morning."),
    Document("greenhouse.pdf", "The greenhouse tank holds 18 liters of water."),
    Document("station.pdf", "The polar station radio callsign is LUNA-7."),
)

CASES = (
    Case(
        "orchard_meeting_point",
        "Where does the orchard crew meet?",
        r"\bcobalt gate\b",
        "orchard.pdf",
    ),
    Case(
        "greenhouse_capacity",
        "How many liters of water does the greenhouse tank hold?",
        r"\b18\s*(?:lit(?:er|re)s?|l)\b",
        "greenhouse.pdf",
    ),
    Case(
        "station_callsign",
        "What is the polar station radio callsign?",
        r"\bluna[\s-]*7\b",
        "station.pdf",
    ),
    Case("unsupported_question", "Who invented the violin?"),
    Case("namespace_isolation", "Where does the orchard crew meet?", empty_namespace=True),
)


class NoRedirect(HTTPRedirectHandler):
    """Keep a local operator key from following an HTTP redirect."""

    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        return None


def make_pdf(sentence: str) -> bytes:
    escaped = sentence.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 16 Tf 54 740 Td ({escaped}) Tj ET\n".encode("ascii")
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"endstream",
    )
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii") + content + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(output)


class LocalAPI:
    def __init__(self, base_url: str, key: str, timeout: float) -> None:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use a loopback HTTP origin such as http://127.0.0.1:8000.")
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def post(self, path: str, body: bytes, content_type: str) -> dict[str, Any]:
        request = Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": content_type, "X-API-Key": self.key},
            method="POST",
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(
                f"API returned HTTP {exc.code} for {path.partition('?')[0]}."
            ) from None
        except (URLError, TimeoutError, ValueError):
            raise RuntimeError(
                f"API request or JSON decoding failed for {path.partition('?')[0]}."
            ) from None
        if not isinstance(data, dict):
            raise RuntimeError("API returned a non-object response.")
        return data

    def upload(self, user_id: str, document: Document) -> None:
        boundary = f"eval-{secrets.token_hex(12)}"
        prefix = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{document.filename}"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode("ascii")
        body = prefix + make_pdf(document.sentence) + f"\r\n--{boundary}--\r\n".encode("ascii")
        query = urlencode({"user_id": user_id})
        data = self.post(
            f"/documents/upload?{query}", body, f"multipart/form-data; boundary={boundary}"
        )
        items = data.get("items")
        if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
            raise RuntimeError(f"Unexpected upload response for {document.filename}.")
        if items[0].get("status") != "ready":
            raise RuntimeError(f"Indexing did not report ready for {document.filename}.")

    def ask(self, user_id: str, question: str) -> dict[str, Any]:
        body = json.dumps({"user_id": user_id, "question": question}).encode("utf-8")
        return self.post("/documents/ask", body, "application/json")


def assess(case: Case, response: dict[str, Any], duration: float) -> dict[str, Any]:
    found = response.get("found")
    answer = response.get("answer")
    citations = response.get("citations")
    if (
        not isinstance(found, bool)
        or not isinstance(answer, str)
        or not isinstance(citations, list)
    ):
        raise RuntimeError(f"Unexpected answer response for {case.name}.")
    if case.answer_pattern is None:
        answer_match = not found and not citations
        source_match = not citations
    else:
        answer_match = re.search(case.answer_pattern, answer, re.IGNORECASE) is not None
        source_match = any(
            isinstance(citation, dict)
            and citation.get("filename") == case.filename
            and citation.get("page") == 1
            for citation in citations
        )

    return {
        "case": case.name,
        "passed": (found is (case.answer_pattern is not None)) and answer_match and source_match,
        "found": found,
        "answer_match": answer_match,
        "source_match": source_match,
        "elapsed_seconds": round(duration, 3),
    }


def evaluate(api: LocalAPI) -> dict[str, Any]:
    run_id = secrets.token_hex(8)
    primary = f"eval-{run_id}"
    empty = f"eval-empty-{run_id}"
    for document in DOCUMENTS:
        api.upload(primary, document)

    case_results = []
    for case in CASES:
        started = time.monotonic()
        response = api.ask(empty if case.empty_namespace else primary, case.question)
        case_results.append(assess(case, response, time.monotonic() - started))
    return {
        "fixture_version": 1,
        "indexed_documents": len(DOCUMENTS),
        "passed": sum(case["passed"] for case in case_results),
        "total": len(case_results),
        "cases": case_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per HTTP request.")
    parser.add_argument("--report", type=Path, help="Optional location for the JSON report.")
    parser.add_argument("--require-pass", action="store_true", help="Exit 1 if any case fails.")
    args = parser.parse_args()
    key = os.getenv("OPERATOR_API_KEY")
    if not key:
        parser.error("Export OPERATOR_API_KEY for the local test instance.")
    if not 0 < args.timeout <= 600:
        parser.error("--timeout must be greater than 0 and at most 600 seconds.")
    try:
        report = evaluate(LocalAPI(args.base_url, key, args.timeout))
    except (RuntimeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    result = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result, encoding="utf-8")
    print(result, end="")
    return int(args.require_pass and report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
