from pathlib import Path
import re
import csv

root = Path('.')
logs = sorted(root.glob('noise*/run_*/test.log'))
if not logs:
    raise SystemExit('No noise*/run_*/test.log found. Please run this script inside the noise result root.')

def get_joint_section(text):
    start = text.find('[joint]')
    end = text.find('[intent]', start + 1)
    if start < 0 or end < 0:
        return ''
    return text[start:end]

rows = []
for log in logs:
    text = log.read_text(errors='ignore')
    condition = log.parents[1].name
    section = get_joint_section(text)
    class_rows = []
    for line in section.splitlines():
        m = re.match(r'\s*([A-Za-z_]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)\s*$', line)
        if not m:
            continue
        label = m.group(1)
        precision = float(m.group(2))
        recall = float(m.group(3))
        f1 = float(m.group(4))
        support = int(m.group(5))
        class_rows.append((label, precision, recall, f1, support))
    if class_rows:
        worst = sorted(class_rows, key=lambda x: x[3])[0]
        rows.append({
            'condition': condition,
            'worst_joint_class': worst[0],
            'precision': worst[1],
            'recall': worst[2],
            'f1': worst[3],
            'support': worst[4],
            'test_log': str(log),
        })

out = root / 'noise_worst_joint_classes.csv'
with out.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print('saved:', out)
for r in rows:
    print(r)
