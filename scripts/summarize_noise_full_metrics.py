from pathlib import Path
import re
import csv

root = Path('.')
logs = sorted(root.glob('noise*/run_*/test.log'))
if not logs:
    raise SystemExit('No noise*/run_*/test.log found. Please run this script inside the noise result root.')

def get_section(text, name, next_names):
    start = text.find(f'[{name}]')
    if start < 0:
        return ''
    ends = []
    for n in next_names:
        p = text.find(f'[{n}]', start + 1)
        if p >= 0:
            ends.append(p)
    end = min(ends) if ends else len(text)
    return text[start:end]

def parse_report(section):
    acc_m = re.search(r'\n\s*accuracy\s+([0-9.]+)\s+(\d+)', section)
    macro_m = re.search(r'\n\s*macro avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)', section)
    weighted_m = re.search(r'\n\s*weighted avg\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)', section)
    return {
        'acc': float(acc_m.group(1)) if acc_m else None,
        'n': int(acc_m.group(2)) if acc_m else None,
        'macro_precision': float(macro_m.group(1)) if macro_m else None,
        'macro_recall': float(macro_m.group(2)) if macro_m else None,
        'macro_f1': float(macro_m.group(3)) if macro_m else None,
        'weighted_precision': float(weighted_m.group(1)) if weighted_m else None,
        'weighted_recall': float(weighted_m.group(2)) if weighted_m else None,
        'weighted_f1': float(weighted_m.group(3)) if weighted_m else None,
    }

rows = []
for log in logs:
    text = log.read_text(errors='ignore')
    condition = log.parents[1].name
    m = re.match(r'noise(\d+)_(.+)', condition)
    noise_ratio = int(m.group(1)) if m else ''
    modality = m.group(2) if m else ''

    joint = parse_report(get_section(text, 'joint', ['intent', 'scene', 'intent_head', 'scene_head', 'saved']))
    intent = parse_report(get_section(text, 'intent', ['scene', 'intent_head', 'scene_head', 'saved']))
    scene = parse_report(get_section(text, 'scene', ['intent_head', 'scene_head', 'saved']))

    rows.append({
        'condition': condition,
        'noise_ratio_percent': noise_ratio,
        'modality': modality,
        'joint_acc': joint['acc'],
        'joint_macro_f1': joint['macro_f1'],
        'joint_weighted_f1': joint['weighted_f1'],
        'intent_acc': intent['acc'],
        'intent_macro_f1': intent['macro_f1'],
        'intent_weighted_f1': intent['weighted_f1'],
        'scene_acc': scene['acc'],
        'scene_macro_f1': scene['macro_f1'],
        'scene_weighted_f1': scene['weighted_f1'],
        'test_samples': joint['n'],
        'test_log': str(log),
    })

rows = sorted(rows, key=lambda r: (r['modality'], r['noise_ratio_percent']))
out = root / 'noise_full_metrics_summary.csv'
with out.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print('saved:', out)
for r in rows:
    print(r)
