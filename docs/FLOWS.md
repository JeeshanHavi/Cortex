# Execution Flows

Verified call paths — module names checked against the real tree by tests/test_docs.py.

## Chat request (CLI/GUI)

1. ui/app.py or cortex.deploy() receives text
2. core.pipeline.handle_command -> core.intents.normalize
3. core.router.classify -> route (meta|math|instant|images|wiki|web|topic|llm)
4. core.commands.* handlers for deterministic intents
5. brain.llm.invoke -> provider chain (mode-aware fallback)
6. brain.conversation persists turn

Modules: `ui.app`, `cortex`, `core.pipeline`, `core.intents`, `core.router`, `core.commands`, `brain.llm`, `brain.conversation`

## Tool execution (sandboxed)

1. tool declares ToolSpec capabilities (core.sandbox)
2. core.policy.authorize -> Decision (deny-by-default)
3. core.sandbox.safe_path jail for fs access
4. core.sandbox.run / run_subprocess (shell=False, scrubbed env)
5. core.securelog audit record

Modules: `core.sandbox`, `core.policy`, `core.securelog`, `tools.web_auto`

## Rule automation

1. core.eventbus publishes typed event
2. core.rules.handle_event / tick evaluates triggers
3. conditions checked (whitelist ops, no eval)
4. privileged actions -> core.policy.authorize
5. results -> bounded history

Modules: `core.eventbus`, `core.rules`, `core.policy`

## Plugin lifecycle

1. core.plugin_sdk.PluginHost.discover scans plugins/
2. validate -> api/app-version compat + signature
3. enable -> hooks isolated per-callback
4. PluginContext is the ONLY object plugins receive

Modules: `core.plugin_sdk`, `core.eventbus`

## DNN training (brain/neural)

1. brain.neural.datapipe prepares tensors
2. brain.neural.engine wraps torch training loop
3. gradcheck validates gradients
4. export serializes weights_only-safe

Modules: `brain.neural.engine`, `brain.neural.datapipe`, `brain.neural.gradcheck`, `brain.neural.export`
