"""Render docs/demo.png from the ferry example report."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.core import analyse, load_rows  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def main() -> None:
    train = load_rows((ROOT / "examples" / "train.csv").read_text(), "train.csv")
    test = load_rows((ROOT / "examples" / "test.csv").read_text(), "test.csv")
    report = analyse(train, test)
    image = Image.new("RGB", (1200, 640), "#f4f6f8")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(BOLD, 44)
    big = ImageFont.truetype(BOLD, 54)
    body = ImageFont.truetype(FONT, 24)
    small = ImageFont.truetype(FONT, 21)
    draw.text((50, 36), "SplitGuard AI, ferry example", font=title, fill="#17202a")
    cards = [
        (str(report['score']), f"of 100, grade {report['grade']}, verdict {report['verdict']}", "#b91c1c"),
        (str(report["exact_leaks"]["count"]), "exact leak in 6 test rows", "#b91c1c"),
        (str(report["near_leaks"]["count"]), "near leak at 0.8333 similarity", "#b91c1c"),
        (str(report["personal_data"]["test_rows"]), "test row with an email address", "#b91c1c"),
    ]
    for index, (value, caption, colour) in enumerate(cards):
        x = 50 + index * 280
        draw.rounded_rectangle([x, 120, x + 255, 280], radius=16,
                               fill="#ffffff", outline="#d7dee5", width=2)
        draw.text((x + 22, 145), value, font=big, fill=colour)
        words, line, lines = caption.split(), "", []
        for word in words:
            if len(line + " " + word) > 24:
                lines.append(line)
                line = word
            else:
                line = (line + " " + word).strip()
        lines.append(line)
        for offset, text in enumerate(lines):
            draw.text((x + 22, 220 + offset * 28), text, font=small, fill="#3c4a57")
    draw.text((50, 330), "Exact, train row 0 = test row 0", font=body, fill="#17202a")
    draw.text((50, 372), "the morning ferry crossed the harbour in twenty minutes...",
              font=small, fill="#3c4a57")
    draw.text((50, 440), "Near, train row 6 and test row 1, similarity 0.8333",
              font=body, fill="#17202a")
    draw.text((50, 482), "the evening crossing was calm and the sunset... was lovely",
              font=small, fill="#3c4a57")
    draw.text((50, 560), "Label shift, total variation 0.375. Train 8 rows, test 6 rows.",
              font=body, fill="#17202a")
    out = ROOT / "docs" / "demo.png"
    image.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
