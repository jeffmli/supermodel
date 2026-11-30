---
description: Start a Supermodel project: create a blank project, then tell Claude what you want to build
argument-hint: [what you want to build, optional]
---
The modeler wants to start a Supermodel project: $ARGUMENTS

If supermodel.yaml already exists here, stop and offer /setup (to reconfigure before freeze) or /brief (to update the brief) instead.

1. Run `supermodel init` (add `--project-id <id>` if the modeler named one). This creates a blank project with `kind: unset`. Do not ask any questions first. If it refuses because this folder holds other work (home, Desktop, a folder of repos), run `supermodel init <name>` instead, with `<name>` a short kebab-case slug from $ARGUMENTS (or `supermodel-project`), tell the modeler the new folder's path, and do the remaining steps there.
2. New projects use `trust: standard`: the guard hooks are already installed in the project and nothing needs sudo, so don't add an install step. Only if `supermodel init` printed a sudo command (a `trust: strict` project), relay that exact command for the modeler to run in their own terminal.
3. If $ARGUMENTS already holds context (a sentence, a doc path or a data path), run /setup with it now. Otherwise end with exactly this line:

Tell me what you want to build: a sentence, a doc or a data path is enough.

Ask the modeler no questions. Setup happens from whatever context they give, in /setup.
