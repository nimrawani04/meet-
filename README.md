# Synnoia — Real-Time Meeting & Discussion Intelligence

> **Understand every voice. In any size discussion.**

**Synnoia** is a real-time, voice-first meeting and discussion intelligence platform built for **team meetings, university seminars, classroom discussions, group debates, and town halls** of any size.

Instead of reading through a flat wall of transcript text, Synnoia listens to real audio, distinguishes speakers automatically, colors every person uniquely across all charts, tracks exact speaking order, flags conflicts and topic shifts, identifies whose ideas influenced the room most, and writes concise summaries with conclusions and quote references.

---

## Key Features

- **Unlimited Participants (No Cap)** — Works for 2-person chats, 20-person launch reviews, or 60+ student classroom discussions. First 20 speakers get curated palette colors; every additional speaker gets a unique golden-angle color automatically.
- **Real Microphone Recording + Local Whisper ASR** — Records genuine 16 kHz mono WAV audio directly in the browser (Chrome, Edge, Firefox, Safari, Android, iOS) and transcribes the actual spoken words using local `faster-whisper` (or optional Sarvam AI when configured).
- **Speaker Separation, Inline Rename & Merge** — Lock the expected speaker count (e.g., `2 Speakers`) or keep it on `Auto`. Rename `Speaker 1`, `Speaker 2`, … to real teammate or student names right beneath the recorder, or merge duplicate clusters inside *Speakers & Audio*.
- **Smart Auto-Naming & Conclusions** — Automatically names each recorded session from what was discussed plus the date & time (e.g., `Pricing Strategy & Launch Timeline Discussion · Dec 24, 2026 · 6:52 PM`), along with a synthesized **Conclusion**, **Speaker Relations**, and **Key Quote References** tied to exact turn numbers.
- **Color-Coded Graphs & Analytics**
  - **Order & Timeline:** Swimlane Gantt chart showing who spoke first, second, third, and every turn after, overlaid with topic shifts and conflict rings.
  - **Influence Graph & Idea Lineage:** Interactive dual-ring network graph showing who built upon, supported, adopted, or challenged whose ideas — plus Top 5 speaker bars colored uniquely by person.
  - **Who Spoke & How Much:** Per-speaker turn count, speaking seconds, and share percentage with unique colors.
  - **Conflicts & Decisions:** Side-by-side disagreement cards with one-click *Resolved / Compromise / Reopen* controls.
  - **Topics & Flow:** Agenda shift map, speaking-share vs. influence scatter plot (to spot quiet high-impact voices), and participation breakdown.
- **Dedicated `/about` Page & Cross-Platform Downloads** — Full explanation, step-by-step desktop tips, and install instructions for **Windows**, **macOS**, **Linux**, **Android (PWA + Gradle APK)**, and **iOS (PWA + Xcode)**.
- **Export Anytime** — Download complete meeting records as **CSV** (ideal for teachers grading group discussions) or **JSON**.

---

## Quick Start

```powershell
python run.py
```

Opens **http://localhost:8000** automatically.

- Click **`OPEN STUDIO`** to jump into the live dashboard.
- Click **`ABOUT & GUIDE`** in the top nav bar (or visit **`/about`**) for the full guide and install options.
- Click **`INSTALL APP`** to install Synnoia directly on your **Windows / macOS / Linux** laptop or **Android / iOS** phone.

---

## Tech Stack

| Layer | Stack |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS v4, Zustand, Recharts, WebGL2 Stage, PWA |
| Backend | Python 3.11+, FastAPI, WebSockets, Pydantic v2, SQLite |
| Speech & Diarization | Local `faster-whisper` ASR, MFCC + pitch acoustic voice clustering, pause-based turn segmentation, optional `sherpa-onnx` & Sarvam AI |
| Optional Cloud LLM | Google Gemini structured summarization with automatic 60s fallback to local rules |
| Mobile & Hosting | Capacitor (**Android Gradle** & **iOS Xcode** projects) + **Vercel** config (`vercel.json`) |

---

## Repository Structure

```
synnoia/
├── run.py                          One-command setup, build & launch
├── vercel.json                     Vercel deployment & SPA routing config
├── server/
│   ├── app/main.py                 FastAPI REST API, /ws/meeting WebSocket & SPA serving
│   ├── app/engine.py               Central MeetingEngine (state, diarization, merge, export)
│   ├── app/auth.py                 scrypt auth, HttpOnly sessions & voiceprint store
│   ├── app/db.py                   SQLite persistence for meetings & events
│   ├── app/models.py               Pydantic v2 contract models
│   ├── app/analyzer/rules.py       Dynamic analyzer, auto-naming, conclusions & references
│   ├── app/analyzer/llm.py         Optional Gemini analyzer with automatic local fallback
│   ├── app/asr/transcriber.py      Local faster-whisper + optional Sarvam ASR
│   ├── app/pipeline/               Speaker router & audio diarization pipeline
│   ├── data/sample_20_speakers.json Sample 20-speaker dataset
│   └── requirements.txt            Core Python dependencies (+ requirements-voice.txt optional)
└── web/
    ├── capacitor.config.ts         Capacitor mobile configuration
    ├── android/                    Native Android Gradle project
    ├── ios/                        Native iOS Xcode project
    ├── public/                     PWA manifest, icon & service worker
    └── src/
        ├── App.tsx                 Scroll-driven WebGL2 stage, nav & /about routing
        ├── components/             Dashboard, AboutPage, InstallAppButton, LiveRecorder & charts
        └── store/useMeetingStore.ts Zustand + WebSocket state management
```


---

## Optional Semantic Idea Matching

Synnoia's default analyzer uses deterministic keyword, topic, and recency signals and
continues to work without cloud API keys. An optional sentence-embedding layer can
also connect semantically related ideas when participants use different wording.

To enable it, install the optional dependency set from the repository root:

```bash
pip install -r server/requirements.txt
pip install -r server/requirements-semantic.txt
```

Then set these variables in the server `.env` file:

```env
SEMANTIC_MATCHING_ENABLED=true
SEMANTIC_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
SEMANTIC_SIMILARITY_THRESHOLD=0.58
SEMANTIC_SIMILARITY_WEIGHT=0.75
```

The model is loaded lazily on the first semantic lookup and its embeddings are cached
in memory. The first lookup may download the model. If the optional package or model
cannot be loaded, Synnoia falls back to its existing keyword matcher. Semantic
matching is disabled by default, so existing deployments do not gain a new dependency
or model download until explicitly enabled.

This is an initial semantic-matching baseline, not evidence of research novelty.
Similarity thresholds and the embedding model should be validated against annotated
meeting transcripts before being treated as reliable research results.

---

## Cognitive Graph, Timeline & Decision Review APIs

The backend exposes derived, read-only graph views for research and visualization:

- `GET /api/meeting/graph` — latest graph for the active meeting.
- `GET /api/meeting/graph?through_seq=20` — graph reconstructed from records observed through a turn.
- `GET /api/meeting/graph/timeline?step=5` — incremental graph snapshots across turn prefixes.
- `GET /api/meeting/decision-review` — evidence-linked review cues for adopted ideas.
- `GET /api/meetings/{meeting_id}/graph` — graph for a stored meeting; accepts the same optional `through_seq`.
- `GET /api/meetings/{meeting_id}/graph/timeline?step=5` — timeline for a stored meeting.
- `GET /api/meetings/{meeting_id}/decision-review` — review cues for a stored meeting.

The graph represents meeting, speaker, topic, utterance, idea, conflict, and decision-event nodes. Typed edges represent recorded participation, proposals, support, refinement, opposition, contradictions, topic references, speaker influence, and links from each decision event to its actor and affected idea/conflict or supporting utterance. Decision-event nodes preserve event type, source, status transition, speaker-name snapshot, recording timestamp, transcript sequence, and linked IDs from the append-only ledger. Nodes and edges include turn-sequence validity metadata; edges retain supporting turn sequences and utterance IDs when available. Timeline responses contain deltas for nodes/edges added or updated at each sampled prefix.

**Historical-data limitation:** the current application stores the latest idea and conflict status, but not a complete status-change event log. Historical graph prefixes therefore suppress mutable idea/conflict status rather than pretending to reconstruct it. The timeline reconstructs observed entities and evidence, not every past database state.

**Decision-review limitation:** review cues are transparent heuristics for human inspection, not a probability or proof of premature consensus, coercion, participant intent, or decision quality. Missing disagreement in a transcript is not proof of agreement. Validate the cues on manually annotated meetings before research claims.
## Decision Provenance Timeline API

Synnoia records decision-relevant changes in an append-only event ledger stored with each meeting.

- `GET /api/meeting/decision-timeline` — event history for the active meeting.
- `GET /api/meetings/{meeting_id}/decision-timeline` — event history for a stored meeting without activating it.
- Optional `through_seq` limits events to a transcript turn; optional `event_type` filters by event category.

Events cover idea proposals, support, refinements, adoption/compromise, detected conflicts, and manual idea/conflict status changes. Each record includes its event ID, transcript sequence, audio-relative time, wall-clock recording time, source (analyzer or manual), and relevant speaker/idea/conflict references. Analyzer events link to the utterance that produced them. Manual changes are timestamped after the latest transcript turn and are not falsely linked to a spoken utterance. Speaker names are snapshotted when the event is recorded.

The ledger is introduced prospectively. Older meeting records remain loadable, but the API does not invent missing historical events from current statuses; it reports when no decision history is available.

## Decision Path Analytics API

The decision-path projection summarizes each idea's recorded lifecycle using only the append-only event ledger:

- `GET /api/meeting/decision-paths` — decision paths for the active meeting.
- `GET /api/meetings/{meeting_id}/decision-paths` — decision paths for a stored meeting without activating it.
- Optional `through_seq` limits the report to events recorded through a transcript turn.

Per-idea paths report proposal-event availability, support and refinement events, unique participating speakers, linked conflicts, status transitions, recorded outcome, and proposal-to-outcome latency when both timestamped endpoints exist. The summary reports event counts, outcome categories, average measurable latency, and the participant count within the requested scope.

**Evidence limitation:** the report does not infer proposal or outcome events from the current `Idea.status`. Legacy meetings without event history remain visible but their paths are marked incomplete. A recorded analyzer event is an application-generated classification, not proof of objective agreement, decision quality, or participant intent. Manual status changes remain distinguishable from transcript-derived events.

## Decision Event Evaluation

Synnoia includes an offline evaluation tool for comparing analyzer-generated decision events with human annotations. It reports micro and per-event-type precision, recall, and F1, plus actor-ID accuracy and sequence/timestamp localization errors.

Run it from the `server/` directory:

```bash
python -m app.evaluation.decision_events path/to/annotated_meetings.jsonl
```

Optional sequence tolerance and JSON output:

```bash
python -m app.evaluation.decision_events path/to/annotated_meetings.jsonl --seq-tolerance 1 --output evaluation_report.json
```

Each JSONL record contains a `meeting_id`, `predicted_events` (or `meeting_state.decision_events`), and `gold_events`. Gold events must be manually annotated; the illustrative format and recommended annotation workflow are documented in [the decision-event evaluation protocol](research/decision-event-evaluation.md). The default sequence tolerance is zero, and any non-zero tolerance should be justified and reported.

The report evaluates event extraction against annotations. It is not a score of consensus, decision quality, fairness, or participant intent. Use meeting-level held-out data and independent annotation/adjudication before making research claims.

## Key API Endpoints

- `GET /api/health` — System, ASR & LLM readiness status
- `GET /api/meeting` — Active meeting state, analytics, summary, conclusion & references
- `POST /api/audio/upload` — Upload or record real audio (`append`, `expected_speakers`) for diarization & Whisper transcription
- `POST /api/import` — Import `.txt`, `.csv`, or `.json` transcripts
- `PATCH /api/speakers/{id}` — Rename a detected speaker
- `POST /api/speakers/merge` — Merge two speaker clusters and recompute all graphs
- `PATCH /api/conflicts/{id}` — Resolve, compromise, or reopen a conflict
- `GET /api/export/csv` | `GET /api/export/json` — Download full session report
- `WS /ws/meeting` — Real-time sync stream

---

## License

MIT


## Inter-Annotator Agreement

Before scoring Synnoia against adjudicated human labels, compare two independent
annotation passes with the agreement tool. It reports one-to-one event matching
(precision, recall, and F1 by event type), exact-turn Cohen's kappa for binary
event presence, and speaker-ID agreement on matched events.

Run from the `server/` directory:

```bash
python -m app.evaluation.annotator_agreement path/to/paired_annotations.jsonl
```

Optional event-turn tolerance and JSON output:

```bash
python -m app.evaluation.annotator_agreement path/to/paired_annotations.jsonl --seq-tolerance 1 --output agreement_report.json
```

Each JSONL record contains `meeting_id`, `turn_count`, two distinct annotator IDs,
and `annotator_a_events` / `annotator_b_events`. Sequences are one-based by default;
set `seq_origin` to `0` for zero-based transcripts. Event matching can use a
sequence tolerance, but Cohen's kappa always uses exact turn positions. See
[the annotation and evaluation protocol](research/decision-event-evaluation.md)
for the schema and interpretation limits.

This report measures agreement between human annotators, not model accuracy.
