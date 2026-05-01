import re, os

frontend = r'd:\Project\Social Media Engagement Prediction\frontend'
files = ['signal_intel.html','What-If_Lab.html','deep-dive.html','command_center.html','instant_scoring.html','mobile_gateway.html','A-B_compare.html']

def remove_instant_scoring(content):
    lines = content.split('\n')
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        # Check if this line is the start of an instant_scoring nav entry
        if 'instant_scoring.html' in line:
            # If it's a self-closing single-line <a>...</a>, skip it
            if '</a>' in line:
                i += 1
                continue
            # If it's a self-closing single-line <button>...</button>, skip it
            if '</button>' in line:
                i += 1
                continue
            # Multi-line <a> block — skip until </a>
            if line.strip().startswith('<a ') or line.strip().startswith('<a\n'):
                while i < len(lines) and '</a>' not in lines[i]:
                    i += 1
                i += 1  # skip the </a> line
                continue
            # Multi-line <button> block
            if '<button' in line:
                while i < len(lines) and '</button>' not in lines[i]:
                    i += 1
                i += 1
                continue
            # Standalone href line inside a multi-line <a> already removed
            i += 1
            continue
        result.append(line)
        i += 1
    return '\n'.join(result)

for fname in files:
    path = os.path.join(frontend, fname)
    content = open(path, encoding='utf-8').read()
    orig = content

    # Remove instant_scoring entries
    content = remove_instant_scoring(content)

    # Rename Topology -> Dataset Topology in nav labels only
    content = content.replace('>Topology</a>', '>Dataset Topology</a>')
    content = content.replace('>Topology</span>', '>Dataset Topology</span>')

    if content != orig:
        open(path, 'w', encoding='utf-8').write(content)
        print('Updated:', fname)
    else:
        print('No change:', fname)
