import re

s = open('ol_push/main.tex', encoding='utf-8').read()


def strip(t):
    t = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?', '', t)
    return re.sub(r'[{}$~]', ' ', t)


a = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', s, re.S).group(1)
print('abstract words:', len(strip(a).split()))

k = re.search(r'\\keywords\{(.*?)\}\s*$', s, re.M | re.S).group(1)
print('keywords:', [x.strip() for x in k.split('\\and')])

print('Description count:', s.count('\\Description'))
print('sections:', re.findall(r'\\section\*?\{([^}]*)\}', s))
print('tables:', len(re.findall(r'\\begin\{table\}', s)),
      'figures:', len(re.findall(r'\\begin\{figure\}', s)))
print('vertical rules:', re.findall(r'\\begin\{tabular[a-z]*\}\{[^}]*\|[^}]*\}', s))
print('rowcolor:', s.count('\\rowcolor'))
print('cite count:', len(re.findall(r'\\cite\{', s)))
print('ack:', 'Acknowledgment' in s, '| disclosure:', 'Disclosure of Interests' in s)
