"""Generate the server-metric anomaly detection report."""

import nbformat as nbf

nb = nbf.v4.new_notebook()

nb.metadata["kernelspec"] = {
    "name": "metricsad",
    "display_name": "Python (metricsad)",
    "language": "python",
}

nb.metadata["authors"] = [
    {"name": "Tariq Hussain"}
]

nb.cells = [
    nbf.v4.new_markdown_cell(
        "# Server-metric anomaly detection report\n\n"
        "**Author: Tariq Hussain**\n\n"
        "Evaluation of three anomaly detection models "
        "using synthetic server metrics."
    ),

    nbf.v4.new_code_cell("""
import json
import pandas as pd
from IPython.display import Image, display

meta = json.load(open('../models/model_meta.json'))
print('threshold:', meta['threshold'])
print('versions:', meta['versions'])
print('best parameters:', meta['best_params'])
""".strip()),

    nbf.v4.new_code_cell("""
comp = json.load(open('../reports/comparison.json'))

pd.DataFrame(comp).T[[
    'precision',
    'recall',
    'f1',
    'roc_auc',
    'average_precision'
]].round(6)
""".strip()),

    nbf.v4.new_code_cell(
        "display(Image(filename='../reports/pr_curve.png'))"
    ),

    nbf.v4.new_code_cell(
        "display(Image(filename='../reports/timeline_web-01.png'))"
    ),
]

nbf.validate(nb)
nbf.write(nb, "notebooks/report.ipynb")

print("Notebook cells:", len(nb.cells))
