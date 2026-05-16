from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet


def generate_property_report(filename, data):
    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("AI Property Valuation Report", styles["Title"]))
    elements.append(Spacer(1, 20))

    for key, value in data.items():
        elements.append(
            Paragraph(f"<b>{key}</b>: {value}", styles["BodyText"])
        )
        elements.append(Spacer(1, 10))

    doc.build(elements)