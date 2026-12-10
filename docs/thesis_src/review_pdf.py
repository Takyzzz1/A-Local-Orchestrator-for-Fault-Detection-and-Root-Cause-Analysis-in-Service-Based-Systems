"""Render every verification page and compact sheets for the layout pass."""
import argparse
from pathlib import Path

import fitz
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pdf', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(args.pdf)
    thumbs = []
    for i, page in enumerate(doc, 1):
        pix = page.get_pixmap(matrix=fitz.Matrix(1.25,1.25), alpha=False)
        path = args.directory / f'page-{i:03d}.png'
        pix.save(path)
        with Image.open(path) as raw:
            raw.thumbnail((203,290))
            thumbs.append(raw.copy())
    for i in range(0, len(thumbs), 16):
        sheet = Image.new('RGB', (864,1264), '#d7dce2')
        draw = ImageDraw.Draw(sheet)
        for k, thumb in enumerate(thumbs[i:i+16]):
            x,y=(k%4)*216+6,(k//4)*316+6
            sheet.paste(thumb,(x,y))
            draw.text((x,y+294),f'PDF {i+k+1}',fill='black')
        sheet.save(args.directory / f'sheet-{i//16+1:02d}.png')
    print(len(doc), 'pages')


if __name__=='__main__':main()
