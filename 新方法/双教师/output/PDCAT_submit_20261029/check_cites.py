import re

main = open('pdcat_src/main.tex', encoding='utf-8', errors='ignore').read()
refs = open('pdcat_src/references.tex', encoding='utf-8', errors='ignore').read()

items = re.findall(r'\\bibitem\{([^}]+)\}', refs)
order = {k: i + 1 for i, k in enumerate(items)}
print('bibitems', len(items))

cited = []
for m in re.finditer(r'\\cite\{([^}]+)\}', main):
    for k in m.group(1).split(','):
        cited.append(k.strip())

uniq = []
for k in cited:
    if k not in uniq:
        uniq.append(k)

missing = [k for k in uniq if k not in order]
uncited = [k for k in items if k not in uniq]
print('cited_keys', len(set(cited)), 'missing', missing, 'uncited', uncited)

# first-appearance order vs list order
first_seq = [order[k] for k in uniq if k in order]
print('first_appearance_numbers', first_seq[:12], '...')
print('is_ascending_first_appearance', first_seq == sorted(first_seq))

# multiple citations numeric order inside brackets
bad = []
for m in re.finditer(r'\\cite\{([^}]+)\}', main):
    nums = [order.get(k.strip()) for k in m.group(1).split(',') if k.strip() in order]
    if nums != sorted(nums):
        bad.append((m.group(1), nums))
print('nonascending_brackets', bad[:5], 'count', len(bad))

for k in ('mixssc2025', 'mobileunet2022', 'humanimage2025'):
    print(k, 'number', order[k], 'cited_times', cited.count(k))
