
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

try:
    version = pytesseract.get_tesseract_version()

    print("SUCCESS: Tesseract OCR is working!")
    print("Version:", version)

except Exception as e:
    print("OCR Error:", e)
