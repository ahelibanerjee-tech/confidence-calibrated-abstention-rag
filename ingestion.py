from pathlib import Path

from pypdf import PdfReader

from config import DATA_DIR


def clean_text(text):
    """Clean extracted PDF text."""

    if not text:
        return ""

    text = text.replace("\x00", "")

    return text.strip()


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF page by page."""

    pdf_path = Path(pdf_path)

    reader = PdfReader(pdf_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = clean_text(page.extract_text() or "")

        if text:
            extracted_pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "text": text
            })

    return extracted_pages


def load_all_pdfs(data_dir=DATA_DIR):
    """Load and extract text from all PDF files in the data folder."""

    data_dir = Path(data_dir)

    pdf_files = sorted(data_dir.glob("*.pdf"))

    all_pages = []

    if not pdf_files:
        print("No PDF files found in the data folder.")
        return all_pages

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_file in pdf_files:

        print(f"\nProcessing: {pdf_file.name}")

        try:
            pages = extract_text_from_pdf(pdf_file)
        except Exception as e:
            print(f"Could not read {pdf_file.name}: {e}")
            continue

        all_pages.extend(pages)

        print(f"Extracted {len(pages)} pages.")

    return all_pages
