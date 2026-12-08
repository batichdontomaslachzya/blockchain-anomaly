# Repository engineering rules

- Maintain a research-grade repository organized by functional purpose. Never use task,
  research-stage numbers or temporary work labels in filenames, directories, branches,
  commits, pull requests, documentation or source code.
- Maintain one ignored local report at `.local/REPORT.md` in Russian; update it after
  each completed work item. Never track it or create separate task reports or redundant docs.
- Use English for modules, variables, technical comments, commits and pull requests.
- Use relative paths and configuration; never track user-specific absolute paths.
- Separate application code, configuration, datasets, tests and experimental artifacts.
- Make experiments reproducible; prevent train/validation/test leakage.
- Use established graph, statistical and machine-learning methods. Do not invent results
  or claim mathematical novelty without scientific support.
- Never publish datasets, weights, credentials or local artifacts without owner approval.
- Use thematic branches: feature/*, fix/*, chore/*, research/*, docs/*, refactor/*.
  Use Conventional Commits; keep commits logically related.
- Review diff, architecture, correctness, tests, secrets, extraneous files and compliance
  before completing work.
- Never push directly to main, force-push, automatically merge or rewrite history without
  owner approval. Publish a thematic branch only with explicit approval. If the remote is
  empty, prepare local history and request approval before creating a remote base branch.
- Treat external legacy data as read-only; do not copy old architecture, models or reports.
