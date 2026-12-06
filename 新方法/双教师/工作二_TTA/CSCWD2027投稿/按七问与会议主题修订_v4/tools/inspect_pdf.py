"""Measure and render the actual Overleaf PDF for page-layout inspection."""
import argparse
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

parser = argparse.ArgumentParser()
parser.add_argument('pdf')
parser.add_argument('--out', required=True)
args = parser.parse_args()
output = Path(args.out)
output.mkdir(parents=True, exist_ok=False)
document = fitz.open(args.pdf)
summary = {'pages': len(document), 'page_details': []}
thumbs = []
for index, page in enumerate(document):
    blocks = page.get_text('blocks')
    words = page.get_text('words')
    left = [b[3] for b in blocks if b[6] == 0 and b[0] < 300]
    right = [b[3] for b in blocks if b[6] == 0 and b[0] >= 300]
    lines = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            text = ''.join(span['text'] for span in line['spans'])
            if any(word in text.lower() for word in ('definition', 'method', 'experiment', 'conclusion', 'references', 'table', 'fig.', 'reconstruction', 'ablation')):
                lines.append({'y': round(line['bbox'][1], 1), 'text': text[:170]})
    summary['page_details'].append({'page': index + 1, 'size': [page.rect.width, page.rect.height],
                                   'words': len(words), 'left_bottom': round(max(left), 1) if left else None,
                                   'right_bottom': round(max(right), 1) if right else None,
                                   'headings': lines, 'last_text': page.get_text()[-500:]})
    pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
    path = output / f'page-{index + 1}.png'
    pixmap.save(path)
    thumb = Image.open(path).convert('RGB')
    thumb.thumbnail((459, 594))
    canvas = Image.new('RGB', (479, 624), 'white')
    canvas.paste(thumb, (10, 24))
    ImageDraw.Draw(canvas).text((10, 5), f'Page {index + 1}', fill='black')
    thumbs.append(canvas)
contact = Image.new('RGB', (479 * 2, 624 * ((len(thumbs) + 1) // 2)), '#d9d9d9')
for index, image in enumerate(thumbs):
    contact.paste(image, ((index % 2) * 479, (index // 2) * 624))
contact.save(output / 'contact.png')
with (output / 'layout.json').open('x', encoding='utf-8') as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
