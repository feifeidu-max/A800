from pathlib import Path
import os
import json
import shutil
import pymupdf

root=Path('C:/Ai/a800/新方法/双教师')
p=root/'output/PDCAT_submit_20261029/ol_push/fig1_final.pdf'
backup=p.with_name('fig1_before_recheck_20261109.pdf')
assert not backup.exists()
shutil.copy2(p,backup)
doc=pymupdf.open(p)
page=doc[0]
fontfile=Path(os.environ['WINDIR'])/'Fonts/times.ttf'
font=pymupdf.Font(fontfile=str(fontfile))
items=[]
changes={
    'base path untouched (Eq. 9)':'base labels preserved (Eq. 9)',
    'keeps the loss scale (Eq. 6)':'normalizes weights (Eq. 6)',
}
for b in page.get_text('dict')['blocks']:
    for line in b.get('lines',[]):
        text=''.join(s['text'] for s in line['spans'])
        if text in changes:
            span=line['spans'][0]
            rect=pymupdf.Rect(line['bbox'])
            items.append((text,changes[text],rect,span['size'],span['origin']))
assert len(items)==2
for _,_,rect,_,_ in items:
    page.add_redact_annot(rect,fill=(1,1,1),cross_out=False)
page.apply_redactions(images=0,graphics=0)
for old,new,rect,size,origin in items:
    fs=min(size,rect.width/font.text_length(new,fontsize=1))
    width=font.text_length(new,fontsize=fs)
    page.insert_text((rect.x0+(rect.width-width)/2,origin[1]),new,fontsize=fs,fontname='AuditTimes',fontfile=str(fontfile),color=(0,0,0))
    print(json.dumps({'old':old,'new':new,'fontsize':fs}))
out=p.with_name('fig1_audited.pdf')
assert not out.exists()
doc.save(out,garbage=4,deflate=True)
doc.close()
shutil.copy2(out,p)
print('Updated two vector text labels; preserved original figure and backup.')
