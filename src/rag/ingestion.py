"""Document ingestion for the Enterprise AI Support Copilot.

Supported local formats: TXT, Markdown, PDF, DOCX, XLSX, XLS, CSV,
PPTX and HTML. Public, static HTTP(S) HTML pages are also supported.

Every loader returns ``list[langchain_core.documents.Document]``. A
source may produce one or many Documents (for example, one per PDF page,
Excel row, CSV row, or PowerPoint slide).

Limitations:
    * Scanned/image-only PDFs require OCR; OCR is not performed here.
    * Legacy DOC and PPT files must be converted to DOCX/PPTX.
    * JavaScript-rendered and authenticated websites are unsupported.
    * URL validation is defense-in-depth, not a substitute for network-level
      egress controls. DNS rebinding cannot be fully prevented by a simple
      pre-request DNS check.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from docx import Document as WordDocument
from langchain_core.documents import Document
from pptx import Presentation
from pypdf import PdfReader


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".pdf",
        ".docx",
        ".xlsx",
        ".xls",
        ".csv",
        ".pptx",
        ".html",
        ".htm",
    }
)

MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_URL_RESPONSE_MB = 10
MAX_URL_RESPONSE_BYTES = MAX_URL_RESPONSE_MB * 1024 * 1024
URL_CONNECT_TIMEOUT_SECONDS = 5
URL_READ_TIMEOUT_SECONDS = 15
CSV_CHUNK_SIZE = 1_000
EXCEL_ENGINES = {".xlsx": "openpyxl", ".xls": "xlrd"}
USER_AGENT = "EnterpriseAISupportCopilot/1.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class IngestionError(Exception):
    """Base exception for document-ingestion failures."""


class UnsupportedFormatError(IngestionError):
    """Raised when no loader is registered for a file extension."""


class SourceValidationError(IngestionError):
    """Raised when a source fails validation."""


# ---------------------------------------------------------------------------
# Common document and metadata helpers
# ---------------------------------------------------------------------------

def text_to_doc(
    content: str,
    source: str,
    file_type: str,
    metadata: dict[str, Any] | None = None,
) -> Document | None:
    """Create a normalized LangChain Document; ignore empty content.

    ``source`` and ``file_type`` are authoritative common fields. Optional
    metadata adds source-specific fields such as page_number or sheet_name.
    """
    if not isinstance(content, str) or not content.strip():
        return None

    normalized_type = str(file_type).lower().lstrip(".")
    document_metadata: dict[str, Any] = dict(metadata or {})
    document_metadata.update(
        {
            "source": str(source),
            "file_type": normalized_type,
        }
    )

    return Document(
        page_content=content.strip(),
        metadata=document_metadata,
    )


def _file_metadata(path: Path) -> dict[str, Any]:
    """Return metadata shared by all local-file loaders."""
    resolved_path = path.resolve()
    return {
        "source": str(resolved_path),
        "filename": path.name,
        "file_type": path.suffix.lower().lstrip("."),
    }


def _create_file_document(
    content: str,
    path: Path,
    **extra_metadata: Any,
) -> Document | None:
    """Create a Document with the standard local-file metadata."""
    metadata = _file_metadata(path)
    metadata.update(extra_metadata)
    return text_to_doc(
        content=content,
        source=metadata["source"],
        file_type=path.suffix,
        metadata=metadata,
    )


def _clean_cell_value(value: Any) -> str | None:
    """Convert a scalar tabular value to readable text, ignoring nulls."""
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        # Non-scalar values are not expected in ordinary spreadsheet cells.
        pass

    value_text = str(value).strip()
    if not value_text or value_text.casefold() in {"nan", "nat", "none"}:
        return None
    return value_text


def _normalize_columns(dataframe: pd.DataFrame) -> list[str]:
    """Return usable, unique column names and update the DataFrame."""
    normalized: list[str] = []
    seen: dict[str, int] = {}

    for index, column in enumerate(dataframe.columns, start=1):
        try:
            is_missing = bool(pd.isna(column))
        except (TypeError, ValueError):
            is_missing = False

        name = f"column_{index}" if is_missing or not str(column).strip() else str(column).strip()
        occurrence = seen.get(name, 0) + 1
        seen[name] = occurrence
        if occurrence > 1:
            name = f"{name}_{occurrence}"
        normalized.append(name)

    dataframe.columns = normalized
    return normalized


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _check_file(path: Path) -> bool:
    """Validate a local file before attempting extraction."""
    if not path.exists():
        logger.warning("Source does not exist: %s", path)
        return False
    if not path.is_file():
        logger.warning("Source is not a file: %s", path)
        return False
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        logger.warning("Unsupported file extension: %s", path.suffix)
        return False

    try:
        file_size = path.stat().st_size
    except OSError:
        logger.exception("Unable to inspect file: %s", path)
        return False

    if file_size == 0:
        logger.warning("Skipping empty file: %s", path)
        return False
    if file_size > MAX_FILE_SIZE_BYTES:
        logger.warning(
            "Skipping file larger than %s MB: %s",
            MAX_FILE_SIZE_MB,
            path,
        )
        return False
    return True


# ---------------------------------------------------------------------------
# TXT and Markdown loader
# ---------------------------------------------------------------------------

def load_txt(path: str | Path) -> list[Document]:
    """Load a TXT or Markdown file as one LangChain Document.

    UTF-8 with BOM support is tried first; CP1252 is the fallback.
    """
    file_path = Path(path)
    try:
        try:
            content = file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            content = file_path.read_text(encoding="cp1252")
            logger.info("Decoded text file using CP1252: %s", file_path)

        document = _create_file_document(content, file_path)
        return [document] if document else []
    except (OSError, UnicodeError):
        logger.exception("Unable to read text file: %s", file_path)
        raise


# ---------------------------------------------------------------------------
# PDF loader
# ---------------------------------------------------------------------------

def load_pdf(path: str | Path) -> list[Document]:
    """Extract text page by page; each non-empty page becomes a Document."""
    file_path = Path(path)
    documents: list[Document] = []

    try:
        reader = PdfReader(str(file_path))
        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as error:
                raise IngestionError("Unable to decrypt PDF with an empty password") from error
            if not decrypted:
                raise IngestionError(f"Password-protected PDF is unsupported: {file_path}")

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                content = page.extract_text() or ""
                document = _create_file_document(
                    content,
                    file_path,
                    page_number=page_number,
                )
                if document:
                    documents.append(document)
            except Exception:
                # A damaged page should not prevent extraction of other pages.
                logger.exception("Failed to extract PDF page %s: %s", page_number, file_path)

        logger.info("Extracted %d non-empty PDF pages: %s", len(documents), file_path)
        return documents
    except Exception:
        logger.exception("Unable to process PDF: %s", file_path)
        raise


# ---------------------------------------------------------------------------
# DOCX loader
# ---------------------------------------------------------------------------

def load_docx(path: str | Path) -> list[Document]:
    """Extract DOCX paragraphs and tables into one Document."""
    file_path = Path(path)
    content_parts: list[str] = []

    try:
        word_document = WordDocument(str(file_path))

        for paragraph in word_document.paragraphs:
            paragraph_text = paragraph.text.strip()
            if paragraph_text:
                content_parts.append(paragraph_text)

        for table_number, table in enumerate(word_document.tables, start=1):
            content_parts.append(f"Table {table_number}:")
            for row_number, row in enumerate(table.rows, start=1):
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    content_parts.append(f"Row {row_number}: " + " | ".join(cells))

        document = _create_file_document("\n".join(content_parts), file_path)
        if not document:
            logger.warning("No extractable text found in DOCX: %s", file_path)
            return []

        logger.info("Successfully processed DOCX: %s", file_path)
        return [document]
    except Exception:
        logger.exception("Unable to process DOCX: %s", file_path)
        raise


# ---------------------------------------------------------------------------
# Excel loader
# ---------------------------------------------------------------------------

def _dataframe_rows_to_documents(
    dataframe: pd.DataFrame,
    path: Path,
    *,
    sheet_name: str | None = None,
    first_data_row_number: int = 2,
) -> list[Document]:
    """Convert non-empty DataFrame rows into normalized Documents."""
    if dataframe.empty:
        return []

    column_names = _normalize_columns(dataframe)
    documents: list[Document] = []

    # Excel/CSV header is treated as row 1, so first data row is row 2.
    for row_number, values in enumerate(
        dataframe.itertuples(index=False, name=None),
        start=first_data_row_number,
    ):
        row_content: list[str] = []
        for column_name, value in zip(column_names, values):
            clean_value = _clean_cell_value(value)
            if clean_value is not None:
                row_content.append(f"{column_name}: {clean_value}")

        if not row_content:
            continue

        extra_metadata: dict[str, Any] = {"row_number": row_number}
        if sheet_name is not None:
            extra_metadata["sheet_name"] = str(sheet_name)

        document = _create_file_document(
            "\n".join(row_content),
            path,
            **extra_metadata,
        )
        if document:
            documents.append(document)

    return documents


def load_excel(path: str | Path) -> list[Document]:
    """Extract every non-empty row from every worksheet using Pandas.

    XLSX requires ``openpyxl``. XLS requires ``xlrd``.
    Each row is returned as an individual LangChain Document.
    """
    file_path = Path(path)
    extension = file_path.suffix.lower()
    engine = EXCEL_ENGINES.get(extension)
    if engine is None:
        raise UnsupportedFormatError(f"Unsupported Excel extension: {extension}")

    try:
        worksheets = pd.read_excel(
            file_path,
            sheet_name=None,
            engine=engine,
            dtype=object,
        )
        documents: list[Document] = []

        for sheet_name, dataframe in worksheets.items():
            if dataframe.empty:
                logger.debug("Skipping empty worksheet '%s': %s", sheet_name, file_path)
                continue
            documents.extend(
                _dataframe_rows_to_documents(
                    dataframe,
                    file_path,
                    sheet_name=str(sheet_name),
                )
            )

        logger.info("Extracted %d Excel row documents: %s", len(documents), file_path)
        return documents
    except ImportError:
        logger.exception("Missing Excel dependency; install '%s' for %s files", engine, extension)
        raise
    except Exception:
        logger.exception("Unable to process Excel file: %s", file_path)
        raise


# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

def load_csv(path: str | Path) -> list[Document]:
    """Extract non-empty CSV rows using Pandas.

    The file is read in chunks to limit peak memory use. Each non-empty data
    row becomes an individual Document with its original CSV row number.
    UTF-8 with BOM is preferred; CP1252 is used as a fallback.
    """
    file_path = Path(path)

    for encoding in ("utf-8-sig", "cp1252"):
        documents: list[Document] = []
        data_row_offset = 0

        try:
            chunks = pd.read_csv(
                file_path,
                encoding=encoding,
                dtype=object,
                chunksize=CSV_CHUNK_SIZE,
                on_bad_lines="error",
            )

            for chunk in chunks:
                documents.extend(
                    _dataframe_rows_to_documents(
                        chunk,
                        file_path,
                        first_data_row_number=data_row_offset + 2,
                    )
                )
                data_row_offset += len(chunk)

            logger.info("Extracted %d CSV row documents: %s", len(documents), file_path)
            return documents

        except UnicodeDecodeError:
            if encoding == "cp1252":
                logger.exception("Unable to decode CSV using supported encodings: %s", file_path)
                raise
            logger.info("Retrying CSV with CP1252 encoding: %s", file_path)

        except Exception:
            logger.exception("Unable to process CSV: %s", file_path)
            raise

    return []


# ---------------------------------------------------------------------------
# PowerPoint loader
# ---------------------------------------------------------------------------

def load_pptx(path: str | Path) -> list[Document]:
    """Extract text and tables slide by slide from a PPTX presentation."""
    file_path = Path(path)
    documents: list[Document] = []

    try:
        presentation = Presentation(str(file_path))
        for slide_number, slide in enumerate(presentation.slides, start=1):
            slide_parts: list[str] = []

            for shape in slide.shapes:
                try:
                    if getattr(shape, "has_table", False):
                        for row in shape.table.rows:
                            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                            if any(cells):
                                slide_parts.append(" | ".join(cells))
                    elif getattr(shape, "has_text_frame", False):
                        shape_text = shape.text.strip()
                        if shape_text:
                            slide_parts.append(shape_text)
                except Exception:
                    logger.exception(
                        "Failed to extract a shape on slide %d: %s",
                        slide_number,
                        file_path,
                    )

            document = _create_file_document(
                "\n".join(slide_parts),
                file_path,
                slide_number=slide_number,
            )
            if document:
                documents.append(document)

        logger.info("Extracted %d non-empty PPTX slides: %s", len(documents), file_path)
        return documents
    except Exception:
        logger.exception("Unable to process PPTX: %s", file_path)
        raise


# ---------------------------------------------------------------------------
# HTML extraction and local HTML loader
# ---------------------------------------------------------------------------

def _extract_html_text(html_content: str) -> dict[str, str]:
    """Extract the title and readable text from an HTML document."""
    soup = BeautifulSoup(html_content, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    for element in soup(
        ["script", "style", "noscript", "nav", "footer", "header", "svg", "form"]
    ):
        element.decompose()

    main_content = soup.find("main") or soup.find("article") or soup.body or soup
    return {
        "title": title,
        "text": main_content.get_text(separator="\n", strip=True),
    }


def load_html(path: str | Path) -> list[Document]:
    """Load a local HTML/HTM file as one Document."""
    file_path = Path(path)
    try:
        html_content = file_path.read_text(encoding="utf-8", errors="replace")
        extracted = _extract_html_text(html_content)
        document = _create_file_document(
            extracted["text"],
            file_path,
            title=extracted["title"],
        )
        if not document:
            logger.warning("No readable HTML content found: %s", file_path)
            return []
        return [document]
    except Exception:
        logger.exception("Unable to process HTML file: %s", file_path)
        raise


# ---------------------------------------------------------------------------
# Public URL validation and loader
# ---------------------------------------------------------------------------

def _validate_public_url(url: str) -> bool:
    """Allow only HTTP(S) URLs whose resolved addresses are globally routable.

    Note: a DNS check before the HTTP request alone cannot eliminate DNS
    rebinding. Production deployments must additionally restrict outbound
    network traffic at the infrastructure/container level.
    """
    try:
        parsed = urlparse(url)
        scheme = parsed.scheme.lower()

        if scheme not in {"http", "https"} or not parsed.hostname:
            logger.warning("Only valid HTTP/HTTPS URLs are accepted.")
            return False
        if parsed.username or parsed.password:
            logger.warning("URLs containing credentials are not accepted.")
            return False

        port = parsed.port or (443 if scheme == "https" else 80)
        if port not in {80, 443}:
            logger.warning("Non-standard URL port rejected: %s", port)
            return False

        hostname = parsed.hostname.rstrip(".").lower()
        if hostname == "localhost" or hostname.endswith(".localhost"):
            return False

        addresses = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        if not addresses:
            return False

        for address_info in addresses:
            address = ipaddress.ip_address(address_info[4][0])
            if not address.is_global:
                logger.warning("URL resolves to a non-public IP address: %s", address)
                return False
        return True
    except (ValueError, OSError, socket.gaierror):
        logger.exception("Public URL validation failed.")
        return False


def load_url(url: str, *, strict: bool = False) -> list[Document]:
    """Fetch and extract a public, static HTML page.

    Redirects are deliberately disabled so a validated public URL cannot
    redirect the client to an unvalidated internal destination.
    """
    if not _validate_public_url(url):
        message = "URL is invalid or does not resolve exclusively to public IP addresses."
        if strict:
            raise SourceValidationError(message)
        logger.warning("Skipping invalid or non-public URL.")
        return []

    try:
        with requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=(URL_CONNECT_TIMEOUT_SECONDS, URL_READ_TIMEOUT_SECONDS),
            allow_redirects=False,
            stream=True,
        ) as response:
            if 300 <= response.status_code < 400:
                logger.warning("Redirect not followed for URL: %s", urlparse(url).netloc)
                return []

            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
                logger.warning("URL did not return HTML content: %s", urlparse(url).netloc)
                return []

            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    if int(content_length) > MAX_URL_RESPONSE_BYTES:
                        logger.warning("URL response exceeds %d MB limit", MAX_URL_RESPONSE_MB)
                        return []
                except ValueError:
                    logger.warning("Ignoring invalid Content-Length response header.")

            response_chunks: list[bytes] = []
            downloaded_bytes = 0
            for chunk in response.iter_content(chunk_size=8_192):
                if not chunk:
                    continue
                downloaded_bytes += len(chunk)
                if downloaded_bytes > MAX_URL_RESPONSE_BYTES:
                    logger.warning("URL response exceeded %d MB limit", MAX_URL_RESPONSE_MB)
                    return []
                response_chunks.append(chunk)

            raw_content = b"".join(response_chunks)
            encoding = response.encoding or "utf-8"
            html_content = raw_content.decode(encoding, errors="replace")

        extracted = _extract_html_text(html_content)
        parsed_url = urlparse(url)
        filename = Path(parsed_url.path).name or parsed_url.netloc
        document = text_to_doc(
            content=extracted["text"],
            source=url,
            file_type="url",
            metadata={
                "filename": filename,
                "title": extracted["title"],
            },
        )
        if not document:
            logger.warning("No readable content found at URL: %s", urlparse(url).netloc)
            return []

        logger.info("Successfully ingested public URL: %s", urlparse(url).netloc)
        return [document]
    except requests.RequestException:
        logger.exception("HTTP request failed for URL: %s", urlparse(url).netloc)
        raise
    except Exception:
        logger.exception("Unable to process public URL: %s", urlparse(url).netloc)
        raise


# ---------------------------------------------------------------------------
# Generic loader registry and dispatcher
# ---------------------------------------------------------------------------

LoaderFunction = Callable[[str | Path], list[Document]]

LOADERS: dict[str, LoaderFunction] = {
    ".txt": load_txt,
    ".md": load_txt,
    ".markdown": load_txt,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".xlsx": load_excel,
    ".xls": load_excel,
    ".csv": load_csv,
    ".pptx": load_pptx,
    ".html": load_html,
    ".htm": load_html,
}


def load_document(path: str | Path, *, strict: bool = False) -> list[Document]:
    """Load one supported local file and return a flat list of Documents.

    When ``strict`` is False, invalid files and extraction failures are logged
    and represented by an empty list. When True, failures are raised.
    """
    file_path = Path(path)
    extension = file_path.suffix.lower()
    loader = LOADERS.get(extension)

    if loader is None:
        error = UnsupportedFormatError(f"Unsupported file format: {extension or '<no extension>'}")
        if strict:
            raise error
        logger.warning("%s: %s", error, file_path)
        return []

    if not _check_file(file_path):
        if strict:
            raise SourceValidationError(f"File failed validation: {file_path}")
        return []

    try:
        logger.info("Starting ingestion: %s", file_path)
        documents = loader(file_path)
        logger.info("Loaded %d Document object(s): %s", len(documents), file_path)
        return documents
    except Exception:
        if strict:
            raise
        logger.exception("Failed to ingest file: %s", file_path)
        return []


# Backward-compatible private name used by the earlier implementation.
def _load_single_file(path: Path) -> list[Document]:
    """Backward-compatible wrapper around :func:`load_document`."""
    return load_document(path, strict=False)


# ---------------------------------------------------------------------------
# Main public ingestion API
# ---------------------------------------------------------------------------

def load_documents(
    sources: str | Path | Iterable[str | Path],
    recursive: bool = True,
    strict: bool = False,
) -> list[Document]:
    """Load files, directories, or public URLs into one flat Document list.

    Args:
        sources: One source or an iterable of file paths, directory paths,
            and public HTTP(S) URLs.
        recursive: Recursively search subdirectories when a directory is given.
        strict: Raise on invalid sources or extraction failures. If False,
            log the failure and continue processing remaining sources.

    Returns:
        A flat list of LangChain Document objects from all successfully
        processed sources.
    """
    if isinstance(sources, (str, Path)):
        source_items: Iterable[str | Path] = [sources]
    else:
        source_items = sources

    all_documents: list[Document] = []

    for source in source_items:
        if not isinstance(source, (str, Path)):
            message = f"Invalid source type: {type(source).__name__}"
            if strict:
                raise TypeError(message)
            logger.error(message)
            continue

        source_text = str(source).strip()
        if not source_text:
            message = "Empty source path provided."
            if strict:
                raise SourceValidationError(message)
            logger.warning(message)
            continue

        if source_text.lower().startswith(("http://", "https://")):
            try:
                all_documents.extend(load_url(source_text, strict=strict))
            except Exception:
                if strict:
                    raise
                logger.exception("Skipping URL after ingestion failure.")
            continue

        path = Path(source_text).expanduser()
        if not path.exists():
            message = f"Source does not exist: {path}"
            if strict:
                raise FileNotFoundError(message)
            logger.warning(message)
            continue

        if path.is_file():
            all_documents.extend(load_document(path, strict=strict))
            continue

        if path.is_dir():
            try:
                iterator = path.rglob("*") if recursive else path.glob("*")
                files = sorted(item for item in iterator if item.is_file())
            except OSError:
                if strict:
                    raise
                logger.exception("Unable to enumerate directory: %s", path)
                continue

            if not files:
                logger.warning("No files found in directory: %s", path)
                continue

            for file_path in files:
                if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    logger.debug("Skipping unsupported file: %s", file_path)
                    continue
                all_documents.extend(load_document(file_path, strict=strict))
            continue

        message = f"Source is neither a file nor a directory: {path}"
        if strict:
            raise SourceValidationError(message)
        logger.warning(message)

    logger.info("Ingestion completed. Total Document objects: %d", len(all_documents))
    return all_documents


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "IngestionError",
    "UnsupportedFormatError",
    "SourceValidationError",
    "text_to_doc",
    "load_txt",
    "load_pdf",
    "load_docx",
    "load_excel",
    "load_csv",
    "load_pptx",
    "load_html",
    "load_url",
    "load_document",
    "load_documents",
]
