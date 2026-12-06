"""Assemble a portable one-file Overleaf manuscript with native vector figures."""
import argparse
import hashlib
import json
import re
import textwrap
import zlib
from pathlib import Path

from PIL import Image


def native_image(path):
    """Store an actual RGB raster as a standard PDF image XObject, without shell escape."""
    with Image.open(path) as image:
        image = image.convert('RGB')
        width, height = image.size
        payload = zlib.compress(image.tobytes(), 9).hex().upper() + '>'
    wrapped = '\n'.join(textwrap.wrap(payload, 120))
    code = r'''\begingroup
\pdfcompresslevel=0
\immediate\pdfobj stream attr{
/Type /XObject /Subtype /Image /Width @WIDTH@ /Height @HEIGHT@
/ColorSpace /DeviceRGB /BitsPerComponent 8
/Filter [/ASCIIHexDecode /FlateDecode]
}{@HEXDATA@}
\xdef\QualSceneObject{\the\pdflastobj}
\endgroup
\edef\QualSceneResources{\the\pdfpageresources\space /XObject << /QualScene \QualSceneObject\space 0 R >>}
\expandafter\pdfpageresources\expandafter{\QualSceneResources}
\newcommand{\qualitativeimage}{%
\raisebox{0pt}[@DISPLAYHEIGHT@ bp][0pt]{\makebox[504bp][l]{%
\pdfliteral{q 504 0 0 @DISPLAYHEIGHT@ 0 0 cm /QualScene Do Q}}}}
'''
    displayheight = 504 * height / width
    code = code.replace('@WIDTH@', str(width)).replace('@HEIGHT@', str(height))
    code = code.replace('@DISPLAYHEIGHT@', f'{displayheight:.6f}').replace('@HEXDATA@', wrapped)
    return code, width, height


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--case-metadata', type=Path, required=True)
    parser.add_argument('--out-name', default='main.tex')
    args = parser.parse_args()
    root = args.root
    body = (root / 'manuscript_body.tex').read_text(encoding='utf-8')
    assert not (root / args.out_name).exists(), 'Use a new assembled output name'
    vectors = {}
    for tag, filename in [('OVERVIEW','overview.tikz'),('GAINS','paired_gains.tikz')]:
        vectors[tag] = (root / filename).read_text(encoding='utf-8')
        body = body.replace(f'%%{tag}%%', r'\resizebox{\textwidth}{!}{%' + '\n' + vectors[tag] + '\n}')
    body = body.replace('%%MAIN_TABLE%%', (root / 'main_results.tex').read_text(encoding='utf-8'))
    image_code, w, h = native_image(args.image)
    body = body.replace('%%IMAGE_OBJECTS%%', image_code)
    body = body.replace('%%QUALITATIVE%%', r'\resizebox{\textwidth}{!}{\qualitativeimage}')
    # Concrete claims are fixed after the post-hoc case counts have been verified.
    qualitative_text = (
        r'Figure~\ref{fig:qualitative} uses original query geometry and the saved HOP3D '
        r'and readout predictions from five-shot registration 1, inference seed 20261106. '
        r'The selected regions show coherent semantic recovery: the whiteboard in '
        r'ScanNet++ scene \texttt{21d970d8de}, the sink in \texttt{3864514494}, and '
        r'the office-chair region in ScanNet200 \texttt{scene0575\_02}. Target-class IoU '
        r'within these fixed crops rises from 44.70 to 88.51 for whiteboard, from '
        r'6.29 to 62.71 for sink, and from 4.38 to 84.86 for office chair. The crop '
        r'metrics use all original points and count both false positives and false '
        r'negatives. All panels in a row use identical geometry, camera, spatial crop, '
        r'and semantic colors. The examples were selected after full-scene evaluation '
        r'to make the local decision changes visible.'
    )
    caption = (
        r'Real point-cloud comparisons regenerated on the server from sealed five-shot '
        r'predictions. Columns show query RGB, ground truth, HOP3D reproduction, and '
        r'the same model with the support-guided readout. Rows highlight a whiteboard '
        r'and a sink in ScanNet++, and office chairs in ScanNet200. Matching spatial '
        r'crops and colors expose the recovery of coherent target regions. Target and '
        r'confusion classes are colored; remaining and ignored classes are gray in '
        r'every semantic panel. Table~\ref{tab:main} evaluates the complete query sets.'
    )
    body = body.replace('%%QUALITATIVE_TEXT%%', qualitative_text)
    body = body.replace('%%QUALITATIVE_CAPTION%%', caption)
    assert not re.search(r'%%[A-Z_]+%%', body)
    commands = lambda name: re.findall(r'\\' + name + r'\{([^}]+)\}', body)
    citations = [v for group in commands('cite') for v in group.split(',')]
    bib = commands('bibitem')
    assert set(citations) == set(bib)
    assert list(dict.fromkeys(citations)) == bib
    assert len(bib) == len(set(bib))
    assert set(commands('(?:ref|eqref)')) <= set(commands('label'))
    body.encode('ascii')
    destination = root / args.out_name
    destination.write_text(body, encoding='utf-8', newline='\n')
    receipt = {
        'source': str(destination.resolve()), 'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
        'image': str(args.image.resolve()), 'image_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
        'image_pixels': [w, h], 'case_metadata': str(args.case_metadata.resolve()),
        'case_metadata_sha256': hashlib.sha256(args.case_metadata.read_bytes()).hexdigest(),
        'pdf_image_filters': ['ASCIIHexDecode','FlateDecode'],
        'citations': bib, 'labels': commands('label'),
        'vector_sources': {k:hashlib.sha256(v.encode('utf-8')).hexdigest() for k,v in vectors.items()},
    }
    receipt_path = root / 'verification' / (destination.stem + '_assembly.json')
    assert not receipt_path.exists()
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['citations','labels']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
