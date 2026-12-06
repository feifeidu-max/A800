import os
import re
import shutil
import zipfile
import io
import pickle
import pathlib
import requests

base = pathlib.Path('output/PDCAT_submit_20261029')
out = base / 'audit_src'
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)

d = pickle.load(pathlib.Path('D:/Users/feifei/.olsauth/.olauth').open('rb'))
s = requests.Session()
s.cookies = d['cookie']
r = s.get('https://www.overleaf.com/project/6ae1669bf86e28565c4353f9/download/zip', timeout=60)
zipfile.ZipFile(io.BytesIO(r.content)).extractall(out)

main = (out / 'main.tex').read_text(encoding='utf-8')
refs = (out / 'references.tex').read_text(encoding='utf-8')

keys = re.findall(r'\\bibitem\{([^}]+)\}', refs)
cited = []
for m in re.finditer(r'\\cite\{([^}]+)\}', main):
    cited += [k.strip() for k in m.group(1).split(',')]

print('bibitems', len(keys), 'unique', len(set(keys)))
print('undefined_cites', sorted(set(cited) - set(keys)))
print('uncited_refs', sorted(set(keys) - set(cited)))
print('duplicate_keys', [k for k in set(keys) if keys.count(k) > 1])
print('figures', sorted(f for f in os.listdir(out) if f.endswith('.pdf')))
print('includegraphics', re.findall(r'\\includegraphics\[[^]]*\]\{([^}]+)\}', main))
print('description_count', main.count('\\Description'))
print('has_doi_macro', '\\doi{' in refs)
print('disclosure_present', 'Disclosure of Interests' in main)
print('notably_present', 'Notably, the framework requires no additional annotations' in main)
print('documentclass', re.search(r'\\documentclass.*', main).group(0))
