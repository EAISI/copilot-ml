---
description: "Run uvx marimo check --fix on a notebook and fix any reported issues"
argument-hint: "Path to the marimo notebook (.py file)"
---

Run `uvx marimo check --fix $input` in the terminal and capture the output.

Only if the output contains warnings or errors: read the file `$input`, then fix the issues reported. Do not make any edits if there are no issues.
