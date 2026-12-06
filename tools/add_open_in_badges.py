"""Insert (or refresh) an "open in Colab / Kaggle" badge cell at the top of course notebooks.

Run from the repository root after adding or renaming a notebook:
    python tools/add_open_in_badges.py                                   # every notebook
    python tools/add_open_in_badges.py 'sessions/01_learning/notebooks'  # only under these folders
Refreshing only the session you changed avoids rewriting every other notebook.
"""
import glob, sys, urllib.parse, nbformat as nbf
REPO = 'EAFIT-IA/si7011-DeepLearning'
MARK = '<!-- open-in-badges -->'

# Published Kaggle notebooks (students click "Copy & Edit"). Others import from GitHub.
KAGGLE = {
    'sessions/01_learning/notebooks/sesion_01_pytorch_60min.ipynb':
        'https://www.kaggle.com/code/juanmartinezv4399/si7011-sesion-01-pytorch-60min-ipynb',
    'sessions/06_foundation_models/notebooks/sesion_06_1_autoatencion.ipynb':
        'https://www.kaggle.com/code/juanmartinezv4399/sesion-06-1-autoatencion',
}


def badges(path):
    blob = f'https://github.com/{REPO}/blob/main/{path}'
    return (f"{MARK}\n"
            f"[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{REPO}/blob/main/{path}) "
            f"[![Abrir en Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)]"
            f"({KAGGLE.get(path, 'https://kaggle.com/kernels/welcome?src=' + blob)})")


if __name__ == '__main__':
    carpetas = sys.argv[1:]
    for path in sorted(glob.glob('sessions/*/notebooks/**/*.ipynb', recursive=True)):
        if carpetas and not any(path.startswith(c.rstrip('/') + '/') for c in carpetas):
            continue
        nb = nbf.read(path, as_version=4)
        cell = nbf.v4.new_markdown_cell(badges(path))
        if nb.cells and nb.cells[0].cell_type == 'markdown' and MARK in nb.cells[0].source:
            nb.cells[0] = cell
        else:
            nb.cells.insert(0, cell)
        nbf.write(nb, path)
        print('ok', path)
