"""Convert the v10 IEEE PDF to Word preserving the visual layout (pdf2docx)."""
import warnings
warnings.filterwarnings("ignore")
from pdf2docx import Converter

SRC = "manuscript/latex_v10/main.pdf"
DST = "manuscript/latex_v10/v10_main_ieee_layout.docx"

cv = Converter(SRC)
cv.convert(DST)
cv.close()
print("wrote", DST)
