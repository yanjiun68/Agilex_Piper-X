#!/usr/bin/env python3
"""Generate the configured, dimensionally accurate landscape A4 ChArUco board."""

import argparse
from pathlib import Path

import cv2
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from charuco_common import DEFAULT_CONFIG, load_settings, make_board


PIXELS_PER_MM = 12  # approximately 305 dpi


def main():
    """Render the configured ChArUco board to PNG and exact-scale landscape A4 PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'calibration')
    args = parser.parse_args()
    params = load_settings(args.config)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"charuco_{params['squares_x']}x{params['squares_y']}_{float(params['square_length'])*1000:g}mm_A4"
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"

    board = make_board(params)

    # Convert physical board dimensions (mm) to raster pixels for crisp printing.
    board_width_mm = int(params['squares_x']) * float(params['square_length']) * 1000
    board_height_mm = int(params['squares_y']) * float(params['square_length']) * 1000
    image_size = (
        round(board_width_mm * PIXELS_PER_MM),
        round(board_height_mm * PIXELS_PER_MM),
    )
    image = board.generateImage(image_size, marginSize=0, borderBits=1)
    if not cv2.imwrite(str(png_path), image):
        raise RuntimeError(f"Could not write {png_path}")

    page_width, page_height = landscape(A4)
    board_width = board_width_mm * mm
    board_height = board_height_mm * mm
    # Reserve 25 mm vertically for the bottom print-scale verification rule.
    if board_width > page_width or board_height > page_height - 25 * mm:
        raise ValueError('Board does not fit on landscape A4 with a print-scale margin')
    origin_x = (page_width - board_width) / 2.0
    origin_y = (page_height - board_height) / 2.0

    pdf = canvas.Canvas(str(pdf_path), pagesize=landscape(A4), pageCompression=1)
    pdf.drawImage(
        ImageReader(str(png_path)),
        origin_x,
        origin_y,
        width=board_width,
        height=board_height,
        preserveAspectRatio=True,
        mask="auto",
    )
    # Independent print-scale check in the lower page margin.
    line_y = 10 * mm
    line_x = (page_width - 100 * mm) / 2.0
    pdf.setLineWidth(0.4 * mm)
    pdf.line(line_x, line_y, line_x + 100 * mm, line_y)
    pdf.setLineWidth(0.2 * mm)
    pdf.line(line_x, line_y - 2 * mm, line_x, line_y + 2 * mm)
    pdf.line(line_x + 100 * mm, line_y - 2 * mm,
             line_x + 100 * mm, line_y + 2 * mm)
    pdf.setFont("Helvetica", 8)
    pdf.drawCentredString(page_width / 2.0, 5.5 * mm,
                          "100 mm print-scale check")
    pdf.showPage()
    pdf.save()

    print(pdf_path)
    print(png_path)


if __name__ == "__main__":
    main()
