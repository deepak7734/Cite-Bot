import fitz  # PyMuPDF


def load_pdf(file_path: str) -> str:
    """
    Extract text from a PDF using PyMuPDF (fitz).
    
    Args:
        file_path (str): Path to the PDF file.
    
    Returns:
        str: Extracted text from the PDF.
    """
    text = ""
    with fitz.open(file_path) as doc:
        for page in doc:
            text += page.get_text("text") + "\n"
    return text.strip()
