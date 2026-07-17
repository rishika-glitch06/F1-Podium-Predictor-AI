from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet


def create_report(probability, prediction):

    styles = getSampleStyleSheet()

    doc = SimpleDocTemplate("Prediction_Report.pdf")

    story = []

    story.append(
        Paragraph("<b>F1 Podium Predictor AI</b>", styles["Title"])
    )

    story.append(
        Paragraph(f"Podium Probability : {probability:.2f}%", styles["BodyText"])
    )

    if prediction == 1:

        text = "Prediction : PODIUM"

    else:

        text = "Prediction : NON PODIUM"

    story.append(
        Paragraph(text, styles["BodyText"])
    )

    doc.build(story)