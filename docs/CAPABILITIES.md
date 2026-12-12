# Capability Status

Honest split: implemented / experimental / planned / unsupported / unverified. Verified by tests/test_docs.py.

| Area | Feature | Status | Evidence |
|---|---|---|---|
| inference | Ollama/LM Studio local | **implemented** | brain.llm PROVIDERS + compute.backends |
| inference | 10 OpenAI-compatible cloud providers | **implemented** | brain.llm PROVIDERS; compat-tested via brain.provider_compat mocks — NOT live-verified for all |
| inference | speculative decoding | **experimental** | brain.speculative — capability-gated, ollama unsupported |
| inference | tensor parallel / multi-GPU | **unsupported** | compute.placement.validate_plan rejects for ollama |
| nlp | intent classification | **implemented** | core.intents + DataBase/intents.json |
| nlp | self-programming codegen | **experimental** | brain.self_programmer — LLM-gated, syntax-checked writes |
| dnn | PyTorch training engine | **implemented** | brain.neural.engine + train.py |
| dnn | CUDA acceleration | **unverified** | torch 2.15.0+cpu baseline — no CUDA in test env |
| memory | conversation persistence | **implemented** | brain.conversation + DataBase/ChatData.txt |
| memory | profile/custom commands | **implemented** | brain.user_profile |
| memory | vector KB search | **implemented** | brain.semsearch/VectorStore |
| security | policy engine | **implemented** | core.policy — deny-by-default, approval grants |
| security | OS-level sandbox | **unsupported** | core.sandbox is API-boundary enforcement, NOT OS isolation (documented limitation) |
| security | signed plugin updates | **implemented** | core.updater HMAC — symmetric key, integrity not authenticity |
| automation | rule engine | **implemented** | core.rules — triggers/conditions/actions, policy-gated |
| automation | scheduled workflows | **implemented** | core.scheduler + core.workflows |
| tools | web/media/iot automation | **implemented** | tools/* — hardware-dependent, manual-tier tested |
| tools | CCTV/vision pipelines | **experimental** | tools.cctv, vision/* — device-dependent |
| plugins | local plugin SDK | **implemented** | core.plugin_sdk — sandboxed trust default |
| plugins | remote marketplace | **planned** | deferred — would reuse updater signature verification |
| ui | Flet desktop app | **implemented** | ui/app.py 4.6k LOC monolith + ui.tabs + ui.a11y |
| ui | screen-reader verified | **unverified** | static a11y audit only — needs runtime validation |
