# Phase 23 — Optional LLM failover

This phase is for mock interviews and authorized AI-assisted conversations. The patch does not change audio, STT, RAG, the current system prompt or the Answers layout.

## Default operation
Cerebras remains your configured primary provider. Without an explicitly authorized Groq fallback, the existing primary-only retry and streaming behaviour remains. No background test or duplicate request is sent to Groq on a healthy primary response. No key is bundled and no dependency is added.

## Install (Phase 22 required)
Stop Streamlit using Ctrl+C. Review Git status and save a checkpoint of any earlier edits, then extract at your existing project root:
```cmd
tar -xf "%USERPROFILE%\Downloads\phase23_llm_failover.zip" -C .
python -m tests.test_llm_failover
python -m tests.test_session_recovery
python -m tests.test_streamlit_bridge
```

## Configure Groq
If you want failover, use your own permitted Groq account and generate an API key at https://console.groq.com/keys. Review your account's quota, model access, data-handling terms and billing. Keep the existing Cerebras configuration unchanged. Add to your private .env (not to Git, never paste a real key into chat):
```env
GROQ_API_KEY=YOUR_OWN_GROQ_KEY
GROQ_MODEL=openai/gpt-oss-120b
```
The default is a configurable documented model, not a guarantee of availability to every account. If needed, select an exact model ID from your own Groq account's list. The GPT-OSS models use low reasoning effort; other model IDs are passed without that parameter.

Optional settings:
```env
CA_LLM_PRIMARY_ATTEMPT_MS=1200
CA_LLM_FALLBACK_RESERVE_MS=800
CA_LLM_PROVIDER_COOLDOWN_MS=15000
CA_GROQ_MAX_TOKENS=4096
```
Existing CA_ANSWER_BUDGET_MS=3000 remains the default total deadline from **orchestrator submission**, not audio end or browser render. Restart after .env edits. The primary attempt cap applies only when secondary failover is authorized, available, and enough time remains to reserve a useful secondary window. With fallback disabled, primary deadlines/retries remain as before.

## Optional live connectivity check
This is distinct from the offline unit tests and makes one real Groq generation request using a synthetic prompt. It does not send microphone data, documents, conversation history or a primary generation request, and does not disturb your Wi-Fi. It requires a working local application configuration and the configured Groq key. It measures live connection and generation time on your account; this is not a latency benchmark.
```cmd
python -m tests.check_groq_connection
```
If successful, start Streamlit:
```cmd
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```
Choose "Allow Groq fallback for this session" in Session setup and approve the main processing permission. You can leave it unchecked. This is a separate opt-in because the secondary provider may receive the same reviewed resume/JD, transcript alternatives, recent conversation history, approved hints, and retrieved excerpts as the primary. Only use shareable data with both providers. During an authorized session, Transcript view shows provider/model, fallback reason, and counts. Answers view remains answer-focused.

## Design and failure behavior
- Prepare one prompt and one bounded local retrieval per turn. Both providers receive the same messages, but independent provider-specific parameters, clients and credentials. Buffered failed answers are discarded; no concatenation, duplicate committed answers or transparent replacement of already-displayed streaming chunks. The legacy direct token-streaming API and CLI remain primary-only.
- When both providers are available, allow one primary request and, only for a recognized operational failure (rate limit, timeout, network/server failure, empty/reasoning-only response, incomplete/invalid stream), at most one secondary request within the remaining total deadline. No routine parallel requests or extra semantic classification. The primary cap is a trade-off: a slow but otherwise valid response may be abandoned. A real fallback is not guaranteed to fit in the deadline, especially with long prompts or cold connections.
- Rate limit/network/server/timeouts place that provider in a temporary cooldown. A valid Retry-After seconds or HTTP-date extends the wait; do not probe before that time. Future turns may go straight to Groq during primary cooldown. After cooldown, try the primary again on the next eligible turn. Both unavailable means explicit failure; no recursive retry storm. Other transient output errors can switch without provider cooldown. A bad secondary key, invalid request or unexpected HTTP status disables the secondary for the rest of the session. Authentication, configuration, token limit, explicit content filtering and unknown provider rejections do not trigger automatic failover. No attempt to bypass a safety decision.
- All per-turn provider work shares the existing buffered-response deadline, including local retrieval, cancellation, and sequential attempts. Transport or cancellation cleanup can overshoot; no 3-second real-time guarantee. Provider/model status is diagnostic, not a guarantee of correctness. Model answers may differ. Confirm actual facts and evaluate both providers.
- If Groq is unavailable or not authorized, ordinary Cerebras use still works. The fallback is not a substitute for an internet connection, valid account access, or Windows/browser recovery. If both providers are offline, answers cannot be generated. Do not test network outages during a real meeting.

## Offline tests
```cmd
python -m tests.test_llm_failover
```
Faults are injected into mocked HTTP transports only. Tests cover healthy primary, rate limiting (including cooldown and Retry-After), server/network failure, timeout, partial/empty output recovery, auth/content filter refusal to switch, both providers unavailable, cancellation, reuse of one retrieval and message set, credential isolation, single context commit, and health counters. No live provider traffic or Wi-Fi disconnection. A local Windows connectivity check and 30/60/120-minute authorized endurance test are still required.

## Official documentation
- Groq OpenAI compatibility: https://console.groq.com/docs/openai
- GPT-OSS 120B: https://console.groq.com/docs/model/openai%2Fgpt-oss-120b
- API reference: https://console.groq.com/docs/api-reference
- Rate limits: https://console.groq.com/docs/rate-limits
