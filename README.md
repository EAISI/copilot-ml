# Copilot ML setup

A starter kit for learning machine learning with VS Code, GitHub Copilot, and marimo notebooks. Designed for beginners who want to use AI-assisted coding to explore tabular ML with a modern, reproducible Python stack.

## Our stack

* **[uv](https://docs.astral.sh/uv/)** for managing Python environments smoothly
* **[marimo](https://github.com/marimo-team/marimo):** a next-generation reactive notebook for Python. No more hidden state or out-of-order execution errors.
* **[scikit-learn](https://scikit-learn.org/):** the standard library for tabular machine learning in Python — linear models, tree-based models, clustering, and model evaluation.

<details>
<summary>Why we use marimo</summary>
<br>
Traditional notebooks such as Jupyter notebooks as well as commercial notebooks such as Deepnote and Hex are ill-suited for use with agentic coding tools.

- **File format.** By default Jupyter notebooks are stored as JSON with base64-encoded outputs, not Python. But LLMs work best when generating code, and marimo is stored as Python, not JSON, empowering agents to do their best work.

- **Reproducibility.** Jupyter notebooks, as well as their commercial skins, suffer from a reproducibility crisis: they are not well-formed programs but instead have hidden state and hidden bugs. This trips up not only humans but also agents. In contrast, marimo notebooks are reproducible Python programs with well-defined execution semantics, backed by a dataflow graph.

- **Composability and programmability.** Commercial notebooks like Hex and Deepnote provide a point-and-click UI for creating interactive elements such as sliders, text boxes, dropdowns, and more. LLM-based agents struggle with this; in contrast, marimo is code-first, letting humans and agents alike create powerful UIs with just Python.

(Of course, commercial notebooks are proprietary, so you couldn't author them locally from your terminal even if you wanted to. Because marimo is open-source, you can use it locally, on cloud servers, wherever you like.)

- **Introspection.** Agents work best when they can test what they've done. marimo notebooks are Python programs, so agents can run them and inspect outputs; the same is not true for Jupyter notebooks.

For more details, see [this blogpost](https://marimo.io/blog/claude-code)
</details>

## Getting started

### Install uv (if not already installed)

1. Open a terminal (`Terminal > New Terminal` in VS Code)
2. Run the following command:

    - macOS/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
    - Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`

### Install VS Code

1. Download and install [Visual Studio Code](https://code.visualstudio.com) for your operating system.
2. Open VS Code and install the **GitHub Copilot** extension:
   - Click the Extensions icon in the left sidebar (or press `Ctrl+Shift+X` / `Cmd+Shift+X`)
   - Search for **GitHub Copilot**
   - Click **Install**

### Add the marimo extension

1. In the Extensions panel, search for **marimo** and install the [marimo extension](https://marketplace.visualstudio.com/items?itemName=marimo-team.vscode-marimo).

2. You can open a marimo notebook (any `.py` file that starts with `import marimo`) in two ways:
   - **Click the marimo icon** in the top-right corner of the editor when the file is open.
   - **Right-click** the `.py` file in the Explorer and select **"Open with Marimo"**.

### Install this repository

1. Download this repository [here](https://github.com/EAISI/copilot-ml/archive/refs/heads/main.zip)
2. Unzip the files and move the whole folder to your working directory
3. In VS Code, open the folder via `File > Open Folder...`

### Install Python dependencies

In the terminal, install the Python dependencies:

- Standard installation: `uv sync`
- Apple Silicon with TensorFlow support: `uv sync --extra tf-apple`
- Other systems with TensorFlow support: `uv sync --extra tf`


## Configuring Copilot

### 1. Get a Copilot subscription

To use GitHub Copilot you need an active subscription. There are several options:

| Plan | Cost | What you get |
|------|------|--------------|
| **Copilot Free** | Free | 2,000 inline suggestions + 50 premium requests per month |
| **Copilot Pro** | Paid (30-day free trial available) | 300 premium requests/month |
| **Copilot Pro+** | Paid | 1,500 premium requests/month + full model access |
| **Via organization/enterprise** | Covered by your org | Request access at [github.com/settings/copilot](https://github.com/settings/copilot) |
| **Students** | Free | Sign up at [GitHub Education](https://education.github.com/students) |
| **Teachers / open-source maintainers** | Free | See [free access for educators](https://docs.github.com/en/copilot/managing-copilot/managing-copilot-as-an-individual-subscriber/getting-free-access-to-copilot-as-a-student-teacher-or-maintainer) |

> [!NOTE]
> Claude Sonnet consumes **premium requests**. Copilot Free users have 50 per month; Copilot Pro and higher have more. For general inline code completions, any plan is sufficient.

### 2. Sign in to GitHub Copilot in VS Code

1. Click the **Accounts** icon at the bottom of the VS Code Activity Bar (left sidebar).
2. Select **Sign in with GitHub to use GitHub Copilot**.
3. Follow the browser prompts to authorize VS Code.

Once signed in, the Copilot icon will appear in the VS Code title bar.

### 3. Set the model to Claude Sonnet

GitHub Copilot supports multiple AI models. For coding tasks — especially writing and editing marimo notebooks — **Claude Sonnet** is recommended for its strong reasoning and instruction-following capabilities.

To switch to Claude Sonnet in VS Code:

1. Open Copilot Chat by clicking the **Copilot icon** in the VS Code title bar.
2. At the bottom of the chat view, click the **currently selected model name** (e.g. "GPT-4o") to open the model picker.
3. Select **Claude Sonnet 4.6** (or the latest Claude Sonnet version listed).

> [!TIP]
> If Claude Sonnet is not visible in the list, click **Manage Models** at the bottom of the picker. Select **Anthropic** as the provider and enable the Claude Sonnet model(s) you want.

The selected model will be used for all subsequent Copilot Chat interactions. You can switch models at any time using the same dropdown.

> [!NOTE]
> Changing the chat model does **not** affect inline code completions (the suggestions that appear while you type). Those use a separate model. See [Changing the AI model for inline suggestions](https://docs.github.com/en/copilot/how-tos/use-ai-models/change-the-completion-model) if you want to change that too.


## Your first machine learning notebook

> [!TIP]
>
> You can open a marimo notebook (`.py` file in the root of this repository) using the VS Code UI:
>
> 1. **Navigate to the notebook file** in the VS Code file explorer (e.g., `ames_housing.py`)
> 2. **Click the marimo icon** in the top-right corner of the editor:
>
>    ![Open Marimo Icon](open-marimo.png)
>
> 3. The notebook will open in an integrated panel within VS Code, showing all cells and outputs
>
> Alternatively, you can right-click on any `.py` marimo notebook file and select **"Open with Marimo"** from the context menu.




## Attribution & license
This project is licensed under the MIT License.
