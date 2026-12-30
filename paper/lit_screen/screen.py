import json, re, glob
rows = []
for f in sorted(glob.glob('p[123].json')):
    for w in json.load(open(f))['results']:
        ii = w.get('abstract_inverted_index') or {}
        pos = sorted((p, t) for t, ps in ii.items() for p in ps)
        ab = ' '.join(t for _, t in pos)
        rows.append({'id': w['id'], 'doi': w.get('doi'), 'title': w.get('title') or '', 'year': w.get('publication_year'), 'abs': ab})
ids = {r['id'] for r in rows}; print('papers', len(rows), 'unique', len(ids), 'with abstract', sum(bool(r['abs']) for r in rows))
txt = lambda r: (r['title'] + ' ' + r['abs']).lower()
ts = re.compile(r'time[- ]series|vibration|signal|sensor|lstm|recurrent|temporal|sequence|current|acoustic|accelerometer|bearing|motor|robot')
shap = re.compile(r'\bshap\b|shapley')
check = re.compile(r'ground[- ]truth|sanity|faithful|fidelity|randomi[sz]ation test|deletion|known (fault|location)|evaluat\w* (the )?(explanation|attribution|interpretab)|explanation (quality|accuracy|evaluation)|quantitative\w* (evaluat|assess)\w* of (the )?(explanation|attribution)|verif\w* (the )?(explanation|attribution)|validat\w* (the )?(explanation|attribution|shap)|physic\w*[- ]consisten|consistent with (the )?(physics|domain|expert)|agree\w* with (domain|expert|physic)')
A = [r for r in rows if shap.search(txt(r))]
B = [r for r in A if ts.search(txt(r))]
C = [r for r in B if check.search(txt(r))]
print('mention SHAP', len(A), 'and time-series/sensor', len(B), 'and an explanation-check keyword', len(C))
json.dump(C, open('flagged.json', 'w'), indent=1)
json.dump(B, open('tsshap.json', 'w'), indent=1)
for r in C:
    m = check.findall(txt(r))
    print('-', r['year'], r['title'][:110], '|', set(x if isinstance(x,str) else x[0] for x in m))
