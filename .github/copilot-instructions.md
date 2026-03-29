# Project Guidelines

## Overview

This is a **marimo** data science notebook project. Marimo is a reactive Python notebook framework where cells form a directed acyclic graph (DAG) and re-execute automatically when dependencies change.

## Key Conventions

- Use `polars` for data manipulation (not pandas)
- Use `altair` for visualizations — return chart objects directly, include tooltips
- Import all modules in the **first cell**, always including `import marimo as mo`
- Never redeclare variables across cells
- UI element values accessed via `.value`; never access `.value` in the same cell where the element is defined
- For matplotlib: use `plt.gca()` as the last expression instead of `plt.show()`
- SQL cells: `df = mo.sql(f"""<query>""")`  — no comments inside `mo.sql()` calls

## Editing Notebooks

Only edit contents **inside** `@app.cell` function bodies. marimo manages the function signature and return statement automatically. Each edit should look like:

```python
@app.cell
def _():
    <your code here>
    return
```

After editing a marimo notebook, run `uvx marimo check --fix <file>` to validate it.

## Skills

Load the **marimo-editor** skill when creating or editing marimo notebooks.
Load the **anywidget-generator** skill when creating custom interactive widgets.

## Build & Run

```bash
uvx marimo edit <notebook.py>   # open in browser editor
uvx marimo check --fix <file>   # validate notebook structure
```
