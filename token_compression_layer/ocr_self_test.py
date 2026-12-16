"""Functional local OCR test: executable availability is not proof of recognition.

Uses a generated high-contrast test image; no external downloads or AI models.
"""
from askly_layer.ocr_health import ocr_status

status = ocr_status()
print('OCR availability:', status)
if not status['available']:
    print('Install pytesseract and native Tesseract OCR. Check TESSERACT_CMD/PATH.')
    raise SystemExit(1)

from PIL import Image, ImageDraw, ImageFont
import pytesseract

text = 'ASKLY OCR 123'
font = None
for candidate in (
    r'C:\Windows\Fonts\arial.ttf',
    r'C:\Windows\Fonts\segoeui.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',
):
    try:
        font = ImageFont.truetype(candidate, 52)
        break
    except OSError:
        continue
if font is None:
    font = ImageFont.load_default(size=52)  # Pillow >= 10 supports size
image = Image.new('RGB', (700, 140), 'white')
ImageDraw.Draw(image).text((28, 30), text, font=font, fill='black')
recognized = pytesseract.image_to_string(image, config='--psm 7').strip()
print('Expected text:', repr(text))
print('Recognized text:', repr(recognized))
if ''.join(recognized.upper().split()) != ''.join(text.split()):
    print('FAIL: OCR is installed but did not recognize the sample correctly.')
    raise SystemExit(1)
print('PASS: OCR recognized the generated test image. Actual documents still require verification.')
