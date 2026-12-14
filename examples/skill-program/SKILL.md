---
name: repo_search
description: Search repository text through a deterministic first-class trantor command.
---

# Repository search

Use this tool only when the current provider request advertises it. The prose
explains intent; it does not register or execute the command.

```trantor-program
{"version":"trantor.skill-program/v1","name":"repo_search","input_schema":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]},"executor":{"argv":["trantor","code","search","--json"],"adapter":{"version":"trantor.command-adapter/v1","argv":[{"field":"query","flag":"--query"}],"result":"json"}},"aliases":{"codex":"functions.shell_command","openai":"repo_search"}}
```
