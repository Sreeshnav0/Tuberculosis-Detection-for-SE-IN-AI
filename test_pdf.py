from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import os

try:
    print("Testing ReportLab...")
    c = canvas.Canvas("test_report.pdf", pagesize=letter)
    c.drawString(100, 750, "Hello World from ReportLab!")
    c.save()
    print("PDF generated successfully: test_report.pdf")
    if os.path.exists("test_report.pdf"):
        print("File verification passed.")
        os.remove("test_report.pdf")
    else:
        print("File verification FAILED.")
except Exception as e:
    print(f"ReportLab failed: {e}")
    import traceback
    traceback.print_exc()
