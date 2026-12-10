"""Populate page numbers in LibreOffice PDF indexes from the exported link targets."""
import sys
from pathlib import Path
import fitz

source, target = map(Path, sys.argv[1:3])
expected_entries = int(sys.argv[3]) if len(sys.argv) > 3 else 116
index_pages = tuple(map(int, sys.argv[4:])) or (5, 6, 9, 10)
with fitz.open(source) as pdf:
    count = 0
    for index in index_pages:
        page = pdf[index]
        links = page.get_links()
        for block in page.get_text('rawdict')['blocks']:
            for line in block.get('lines', []):
                chars = line['spans'][-1]['chars']
                if ''.join(char['c'] for char in chars[-5:]) != '.....':
                    continue
                _, baseline = chars[-1]['origin']
                destinations = {
                    link['page'] for link in links
                    if link['kind'] == fitz.LINK_GOTO and link['from'].x1 > 495
                    and link['from'].y0 <= baseline <= link['from'].y1
                }
                assert len(destinations) == 1, (index, baseline, destinations)
                destination = destinations.pop()
                footer = pdf[destination].get_text(clip=fitz.Rect(275, 791, 322, 841)).strip()
                assert footer and (footer.isdigit() or set(footer) <= set('ivxlcdm')), (destination, footer)
                right = 538.65
                width = fitz.get_text_length(footer, fontname='tiro', fontsize=11)
                left = right - width - 3
                tail = list(reversed(chars))
                for char in tail:
                    if char['bbox'][2] <= left:
                        break
                    assert char['c'] in '. ', char
                    left = min(left, char['bbox'][0]) if char['bbox'][0] > right-width-6 else left
                page.draw_rect(fitz.Rect(left, baseline-3, right+1, baseline+1), color=None, fill=(1,1,1))
                page.insert_text((right-width, baseline),footer, fontname='tiro', fontsize=11)
                count += 1
    assert count == expected_entries, count
    pdf.save(target, garbage=4, deflate=True)



