import csv
import logging
from pathlib import Path
from typing import Union

logger = logging.getLogger("J.A.R.V.I.S")

class DocumentParser:
    """Utility service to extract text content from PDF, DOCX, CSV, TXT, and MD files."""

    @staticmethod
    def parse(file_path: Union[str, Path]) -> str:
        path = Path(file_path)
        ext = path.suffix.lower()

        logger.info("[PARSER] Attempting to parse %s (ext: %s)", path.name, ext)

        if ext == ".txt" or ext == ".md" or ext == ".py" or ext == ".json":
            return DocumentParser._parse_text(path)
        elif ext == ".pdf":
            return DocumentParser._parse_pdf(path)
        elif ext == ".docx":
            return DocumentParser._parse_docx(path)
        elif ext == ".csv":
            return DocumentParser._parse_csv(path)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Jarvis supports .pdf, .docx, .csv, .txt, and .md.")

    @staticmethod
    def _parse_text(path: Path) -> str:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read().strip()
        except Exception as e:
            logger.error("[PARSER] Text parse failed for %s: %s", path.name, e)
            raise IOError(f"Failed to read text file: {e}")

    @staticmethod
    def _parse_pdf(path: Path) -> str:
        try:
            from pypdf import PdfReader
            reader = PdfReader(path)
            text_parts = []
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text.strip())
            
            full_text = "\n\n".join(text_parts).strip()
            if not full_text:
                raise ValueError("No text could be extracted from PDF (it might be scanned/image-only).")
            return full_text
        except ImportError:
            logger.error("[PARSER] pypdf library is missing")
            raise ImportError("pypdf is required to parse PDF files.")
        except Exception as e:
            logger.error("[PARSER] PDF parse failed for %s: %s", path.name, e)
            raise IOError(f"Failed to parse PDF: {e}")

    @staticmethod
    def _parse_docx(path: Path) -> str:
        try:
            import docx
            doc = docx.Document(path)
            text_parts = []

            # 1. Extract paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_parts.append(paragraph.text.strip())

            # 2. Extract tables
            for table in doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        text_parts.append(" | ".join(cells))

            full_text = "\n\n".join(text_parts).strip()
            if not full_text:
                raise ValueError("No text could be extracted from Word document.")
            return full_text
        except ImportError:
            logger.error("[PARSER] python-docx library is missing")
            raise ImportError("python-docx is required to parse DOCX files.")
        except Exception as e:
            logger.error("[PARSER] DOCX parse failed for %s: %s", path.name, e)
            raise IOError(f"Failed to parse Word document: {e}")

    @staticmethod
    def _parse_csv(path: Path) -> str:
        try:
            text_parts = []
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                headers = []
                for i, row in enumerate(reader):
                    if i == 0:
                        headers = [col.strip() for col in row]
                        text_parts.append(f"CSV Headers: {', '.join(headers)}")
                        continue
                    
                    row_data = [col.strip() for col in row]
                    if not any(row_data):
                        continue
                    
                    if headers and len(row_data) == len(headers):
                        items = [f"{headers[j]}='{row_data[j]}'" for j in range(len(row_data))]
                        text_parts.append(f"Row {i}: {', '.join(items)}")
                    else:
                        text_parts.append(f"Row {i}: {', '.join(row_data)}")

            full_text = "\n".join(text_parts).strip()
            if not full_text:
                raise ValueError("No rows found in CSV.")
            return full_text
        except Exception as e:
            logger.error("[PARSER] CSV parse failed for %s: %s", path.name, e)
            raise IOError(f"Failed to parse CSV: {e}")
