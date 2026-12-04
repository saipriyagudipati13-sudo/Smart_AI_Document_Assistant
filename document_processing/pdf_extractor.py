
import pymupdf
import pytesseract

from PIL import Image
from io import BytesIO


# Configure Tesseract OCR for Windows
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_pages_from_pdf(pdf_path):
    """
    Extract text page by page.
    Uses PyMuPDF for normal PDFs and Tesseract OCR
    for scanned pages.
    """

    pages = []
    document = None

    try:
        document = pymupdf.open(pdf_path)

        for page_number, page in enumerate(document):

            # Step 1: Extract normal PDF text
            text = page.get_text().strip()

            # Step 2: Apply OCR if no selectable text exists
            if not text:

                print(
                    f"Applying OCR to page {page_number + 1}"
                )

                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False
                )

                image = Image.open(
                    BytesIO(pix.tobytes("png"))
                )

                text = pytesseract.image_to_string(
                    image,
                    lang="eng"
                ).strip()

            # Step 3: Store page number and extracted text
            pages.append({
                "page_number": page_number + 1,
                "text": text
            })

        return pages

    except Exception as e:
        print("Error extracting PDF pages:", e)
        return []

    finally:
        if document is not None:
            document.close()


def extract_text_from_pdf(pdf_path):
    """
    Extract complete text from PDF using page-wise extraction.
    """

    pages = extract_pages_from_pdf(pdf_path)

    extracted_text = ""

    for page in pages:

        extracted_text += (
            f"\n--- Page {page['page_number']} ---\n"
            f"{page['text']}\n"
        )

    return extracted_text
