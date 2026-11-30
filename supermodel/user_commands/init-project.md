---
description: Start a Supermodel project: create a blank project, then tell Claude what you want to build
argument-hint: [what you want to build, optional]
---
The modeler wants to start a Supermodel project: $ARGUMENTS

If supermodel.yaml already exists here, stop and offer /setup (to reconfigure before freeze) or /brief (to update the brief) instead.

1. Create the project in its own folder: `supermodel init <name>`, with `<name>` the name the modeler gave or a short kebab-case slug from $ARGUMENTS (`supermodel-project` if there is nothing to go on); add `--project-id <id>` if they named one. It creates `./<name>` with a blank project (`kind: unset`); tell the modeler its path and do the remaining steps there. Only when this folder is empty, or holds nothing but this project's data, use `supermodel init --here` instead. Do not ask any questions first.
2. New projects use `trust: standard`: the guard hooks are already installed in the project and nothing needs sudo, so don't add an install step. Only if `supermodel init` printed a sudo command (a `trust: strict` project), relay that exact command for the modeler to run in their own terminal.
3. If $ARGUMENTS already holds context (a sentence, a doc path or a data path), run /setup with it now. Otherwise end with exactly this line:

Tell me what you want to build: a sentence, a doc or a data path is enough.

Ask the modeler no questions. Setup happens from whatever context they give, in /setup.
