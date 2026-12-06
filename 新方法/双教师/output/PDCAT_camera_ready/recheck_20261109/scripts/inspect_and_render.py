from pathlib import Path
import pymupdf
import hashlib
import json
import re

root=Path('C:/Ai/a800/新方法/双教师/output/PDCAT_camera_ready/recheck_20261109')
p=root/'du_pdcat_rechecked_final.pdf'
doc=pymupdf.open(p)
texts=[]
fonts={}
pages=[]
render=root/'render_final'
render.mkdir(exist_ok=True)
for i,pg in enumerate(doc,1):
    t=pg.get_text(); texts.append(t)
    for f in pg.get_fonts(full=True):
        if f[0] not in fonts:
            ex=doc.extract_font(f[0]); fonts[f[0]]={'name':f[3],'embedded':bool(ex[3]),'ext':ex[1]}
    pages.append({'page':i,'width_pt':pg.rect.width,'height_pt':pg.rect.height,'chars':len(t),'has_table':bool(re.search(r'Table [123]',t))})
    pg.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5),alpha=False).save(render/f'page_{i:02d}.png')
text='\n'.join(texts)
(root/'evidence/final_pdf_text.txt').write_text(text,encoding='utf-8')
qa={'file':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'page_count':len(doc),'pages':pages,'fonts':list(fonts.values()),'all_fonts_embedded':all(f['embedded'] for f in fonts.values()),'unresolved_double_question':'??' in text,'has_unsupported_51_8':'51.8' in text,'has_extra_annotation_disclosure':'strict K-shot' in text,'has_corrected_figure_text':'base labels preserved' in text,'has_normalization_figure_text':'normalizes weights' in text,'has_new_table3_counts':'325,342' in text,'metadata':doc.metadata}
(root/'evidence/pdf_checks.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(qa,ensure_ascii=False,indent=2))
