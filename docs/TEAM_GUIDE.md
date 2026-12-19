# market-making-learning team setup and daily workflow (Mac / Windows)

Use GitHub Desktop for Git. Use a terminal only for Python and Conda commands. The research README remains the source for the research design.

## Team rules

- Keep stable, reviewed work on main. Start one short-lived `feature/ISSUE-short-task` branch per task from updated main; do not keep permanent personal branches.
- Open a PR into main, get one teammate's approval, and pass the GitHub Actions test check before merging. Review rotation: A's work → C; B's → A; C's → B. Ask the other teammate if needed.
- Never force-push main or replace another person's branch. Keep any branch with unmerged work until its owner confirms the work is preserved.
- Use the committed requirements.txt (10 exact direct-dependency pins) and pyproject.toml. Change dependencies through a separate reviewed PR. These pins do not lock every transitive dependency or guarantee identical Mac/Windows numerical results.
- Do not commit Conda environments, secrets, caches, large data, or generated bulk results. Check the changed-file list before every commit. Record code version, configuration, seed, runtime, and output location for experiments.

## 1. Install tools and access the repository

Install GitHub Desktop, VS Code, and Miniconda from their official websites. In VS Code, install Microsoft's Python and Jupyter extensions. Sign in to GitHub Desktop with the GitHub account invited to market-making-learning; accept the invitation if still pending.

**Expected Result:** You can open the private repository https://github.com/Zerune0/market-making-learning while signed in.

Mac: choose the Miniconda installer matching Apple Silicon or Intel. Windows: use the Windows installer; open Miniconda/Anaconda Prompt for the commands below. Mac: use Terminal after reopening it following installation.

Run:

~~~text
conda --version
~~~

**Expected Output:** conda followed by a version number. If the command is missing, reopen the terminal or use the installed Conda prompt; do not continue in an unrelated Python environment.

## 2. Clone once, or update your existing clone

In Desktop: File → Clone Repository → URL → https://github.com/Zerune0/market-making-learning → choose a local folder → Clone. For an existing clone, including a folder still named `QD`, use File → Add Local Repository. In Repository Settings → Remote, verify that the primary remote points to `https://github.com/Zerune0/market-making-learning.git`. Keep the local folder name.

Before switching branches, save and commit your existing work on its current task branch. If Desktop asks about moving changes, keep them on their original branch. Do not discard changes to make the prompt disappear.

Select main in Current Branch. Click Fetch origin, then Pull origin if offered. Choose Repository → Open in Visual Studio Code (configure the external editor in Desktop settings if needed).

**Expected Result:** Current Repository points to market-making-learning, Current Branch is main, and Desktop offers Fetch origin with no pending pull. VS Code shows README.md, requirements.txt, pyproject.toml, src, tests, data, notebooks, results, and .github/workflows/python-ci.yml.

## 3. Create the shared Python environment

Open the terminal described in Step 1. Change into your local market-making-learning folder. Replace the example path with the local path shown in Desktop → Repository → Show in Finder / Explorer.

Mac example:

~~~text
cd "/Users/your-name/Documents/GitHub/market-making-learning"
~~~

Windows example (Miniconda/Anaconda Prompt):

~~~text
cd /d "C:\Users\your-name\Documents\GitHub\market-making-learning"
~~~

**Expected Result:** The terminal is in the folder containing requirements.txt and pyproject.toml.

If qfc-research does not exist yet, run:

~~~text
conda create -n qfc-research python=3.13 pip -y
~~~

**Expected Result:** Conda creates qfc-research successfully. If it already exists, keep it and verify it below; do not delete an existing environment blindly.

~~~text
conda activate qfc-research
python --version
python -c "import sys; print(sys.executable)"
~~~

**Expected Output:** Python 3.13.x and an interpreter path inside envs/qfc-research (Mac) or envs\qfc-research (Windows). The prompt usually begins with (qfc-research). If the existing environment uses another Python version, stop and coordinate its update before installing packages.

~~~text
python -m pip install -r requirements.txt
python -m pip check
~~~

**Expected Result:** Installation exits successfully; already installed packages may say Requirement already satisfied. pip check prints No broken requirements found. Do not substitute package versions if installation fails: share the first error, OS, and Python version with the team.

The initial pins on main are:

~~~text
numpy==2.5.4
pandas==3.1.1
scipy==1.18.1
matplotlib==3.11.2
seaborn==0.13.2
scikit-learn==1.9.1
jupyterlab==4.6.6
ipykernel==7.4.0
ruff==0.17.4
pytest==9.2.0
~~~

After future dependency PRs merge, use the current requirements.txt rather than this historical list.

## 4. Select Python and the notebook kernel

In the activated terminal:

~~~text
python -m ipykernel install --user --name qfc-research --display-name "Python (qfc-research)"
~~~

**Expected Output:** Installed kernelspec qfc-research in a user Jupyter kernels folder.

In VS Code, open the market-making-learning folder. Open the Command Palette (Mac: Cmd+Shift+P; Windows: Ctrl+Shift+P), choose Python: Select Interpreter, and select the qfc-research Python 3.13 interpreter. For each notebook, use Select Kernel → Python Environments / Jupyter Kernel and choose the same environment.

In a notebook cell, run:

~~~python
import sys

print(sys.version)
print(sys.executable)
~~~

**Expected Output:** Python 3.13.x and the qfc-research environment path. Selecting a VS Code interpreter alone does not verify the notebook kernel. Keep any scratch notebook uncommitted unless it belongs to the task.

Optional browser notebooks: run python -m jupyterlab from the activated environment and market-making-learning folder.

**Expected Result:** JupyterLab opens locally; select Python (qfc-research). Stop its server with Ctrl+C when finished. Do not share its token URL.

## 5. Run the same checks as CI

From the market-making-learning root with qfc-research active:

~~~text
python -m pip check
python -m ruff format --check .
python -m ruff check .
python -m pytest -q
~~~

**Expected Output:** No broken requirements found; Ruff reports files already formatted and All checks passed!; pytest reports all collected tests passed (initial setup: 2 passed). Counts and timings can change as tests are added. Any failure must be resolved before merge. CI currently runs these checks on Ubuntu with Python 3.13; each teammate must also run them locally on their own OS.

If formatting fails, run python -m ruff format . on your task branch, inspect the changes in Desktop, then rerun all checks. For lint/test failures, fix the cause; do not delete tests or weaken checks to obtain a green result.

**Expected Result:** All four commands finish successfully. Each member records their OS, Python patch version, and actual check results in the setup task/PR; three-machine setup is complete only after all three members report success.

## 6. Start each task in Desktop

Save/commit current work on its original branch. Switch to main → Fetch origin → Pull origin if offered → Branch → New Branch → `feature/ISSUE-short-task`. Example: feature/44-agent-interface-stub. Click Create Branch, then Publish branch.

**Expected Result:** Current Branch shows your new feature branch, based on updated main, and the branch appears on GitHub. Create a new branch for each task rather than reusing a merged branch.

Use the existing `src/qd2` package for market-making modules. Keep the existing `src/qfc_research` package intact. Put tests in `tests`, exploratory notebooks in `notebooks`, inputs in `data/raw` or `data/processed`, and experiment outputs in `results`. Follow .gitignore and the team's data-sharing plan; ignored local files are not automatically shared.

**Expected Result:** The task changes only relevant files and has tests appropriate to its behavior. Existing research content is preserved.

## 7. Commit, push, and open a PR

Run Step 5. In Desktop → Changes, inspect every diff, select only task files, enter a clear summary (for example, test: add inventory boundary cases), and click Commit to your feature branch → Push origin → Create Pull Request. On GitHub, confirm base: main and compare: your feature branch. Describe the change, related issue, commands/results, and known limitations; submit the PR and request the designated teammate's review.

**Expected Result:** The PR targets main and shows the intended files. GitHub Actions starts the test check after the PR opens; a feature-branch push without a PR does not trigger the current workflow.

## 8. Update, review, and merge

If main changes while your task is open: commit your work, Fetch origin, update local main, switch back to your feature branch, then Branch → Update from main (or Choose a branch to merge into your branch → main). Resolve conflicts in VS Code with the affected teammate, complete the merge in Desktop, rerun Step 5, and Push origin.

**Expected Result:** Your branch contains the latest main plus your task changes; no conflict markers remain; the latest PR check is green.

Reviewer: inspect Files changed, check behavior/tests, and submit Approve or Request changes. Author: address feedback, push fixes, and get approval of the final version. Merge only when one teammate approves, test passes for the latest changes, and all blocking comments are resolved. Use Squash and merge for a normal single-task PR.

**Expected Result:** GitHub displays Merged and the task changes are on main. An author's own review does not count as the teammate approval.

After confirming the task branch has no additional unmerged work, click Delete branch on the merged PR. In Desktop, switch to main → Fetch origin → Pull origin; delete the old local task branch only after confirming it has no unique local commits. Never use a discard/force-delete option to remove unexplained work.

**Expected Result:** Updated main contains the completed task; the completed remote task branch is removed. Other active task branches remain intact.

## Owner check: main protection

Settings → Rules → Rulesets → Protect main: keep Active, target main, Require pull request with 1 approval, required GitHub Actions test, Restrict deletions, and Block force pushes. Check for any private-repository plan warning; Active alone is not proof of enforcement. If GitHub reports a plan restriction, follow the review/check process manually until the owner resolves the plan; do not make the repository public to work around it.

**Expected Result:** The settings show the intended rules without an enforcement restriction. A fresh PR should visibly require the teammate review and test check before merge. Do not test protection by force-pushing or deleting main.
