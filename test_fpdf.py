from fpdf import FPDF
import os

try:
    print("Testing FPDF...")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Hello World from FPDF!", ln=1, align="C")
    pdf.output("test_report_fpdf.pdf")
    
    print("PDF generated successfully: test_report_fpdf.pdf")
    if os.path.exists("test_report_fpdf.pdf"):
        print("File verification passed.")
        os.remove("test_report_fpdf.pdf")
    else:
        print("File verification FAILED.")
except Exception as e:
    print(f"FPDF failed: {e}")
    import traceback
    traceback.print_exc()
