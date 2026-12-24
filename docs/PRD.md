# Product Requirements Document (PRD)

## 1. Background

Job seekers whose first language is non-English and who interview in English often run into three problems on HR phone screens: they miss or misunderstand what is said, they have to translate in their head, and they cannot quickly assemble an English answer that matches their real experience.

AIPhoneAssistant is a Windows desktop assistant. The phone is on speaker, the laptop microphone picks up the audio, and the app produces English captions, Chinese translations, and English reply suggestions in real time. After the call it runs a review.

## 2. Business goals

1. **Understand the call.** Show accurate English captions and Chinese translations throughout the call, so the user is not led into answering the wrong question because of a missed phrase.
2. **Have an answer ready.** Within 1 seconds after an HR question, offer English replies the user can say, grounded in the user's real experience.
3. **Avoid costly mistakes.** When salary, dates, names, or other key facts are unclear, flag them and offer a polite request to repeat.
4. **Stay trustworthy.** Answers use only experience the user has confirmed, never invented facts. Private data stays on the machine by default.
5. **Improve over time.** Review results from each call become memory for the next interview.

Success is measured as follows:

- At least 90% of utterances meet the latency targets in section 5.1.
- Local ASR word error rate, measured by `eval/run_eval.py` on speakerphone recordings, is at most 15%.
- When matching memory exists, every suggestion includes a basis that cites confirmed memory.
- No crash or interruption causes a recording to be lost.

## 3. Target user and usage

The primary user is a Chinese-speaking job seeker taking an English phone interview. In a typical setup the phone is on speaker, 20–30 cm from the laptop microphone, and the user listens while watching the call page of the always-on-top main window.

The target environment is a Windows 10/11 laptop. An NVIDIA GPU is recommended for local Whisper. The network may be unstable, or the user may need to stay fully offline.

## 4. Product requirements

### F1 First-run setup

On first launch the main window shows a three-step setup before the call, memory, review, and settings pages are usable:

- **Environment check.** Microphone subsystem, writable data directory, ffmpeg, and Ollama reachability.
- **Sound check.** Record for 10 seconds, detect levels that are too quiet or clipping, and suggest an adjustment.
- **Voice enrollment.** Record about 30 seconds of the user's own voice so speakers can be told apart.

### F2 Live captions

- The user can start and stop a call. The whole call is recorded, and recording can be disabled in config.
- English captions are either partial (gray, replaceable) or final (locked in after a pause).
- Each line is labeled with the speaker (HR, me, or unknown). A hotkey lets the user mark "I am speaking".
- Low-confidence words are underlined.

### F3 Live translation

Each final English line gets a concise Chinese translation. The translation must not add facts that are absent from the source. Low-confidence words appear in the translation as `[]`.

### F4 Reply suggestions

After an HR question, the app automatically offers 2–3 short, spoken-style English replies, plus 3 keywords and a basis summary.

Replies may use only memory items whose status is `confirmed`. If nothing matches, the suggestion must say so and must not invent experience.

Hotkeys support regenerating a suggestion and producing a shorter version.

### F5 Clarification

The app detects low-confidence words or key information such as salary, offer, date, name, range, amounts, and numbers. It offers candidate words and an English request to repeat, for example "Sorry, could you repeat the salary range?". The request is available via a hotkey.

### F6 Memory

Memory has five layers:

- `profile`: personal profile.
- `experience`: work experience.
- `preference`: job-search preferences.
- `job_context`: role, JD, and glossary terms.
- `call`: facts extracted from past calls.

A resume or JD imported as txt or md is split into items pending confirmation. The approval flow is `pending` to `confirmed` or `superseded`. Only `confirmed` items are used to generate replies. Glossary terms become ASR hotwords once confirmed.

### F7 Call review

After the call is stopped, review extracts key facts such as amounts, dates, and weekdays. It can optionally re-transcribe and compare against the live captions. Proposed `call`-layer memory items stay `pending` until the user confirms them.

### F8 Settings

Settings cover the local-only switch, the provider choice for translation and suggestions, and the cloud API key, which is stored in the OS credential manager. They also cover hotkey configuration, recording on or off, auto-delete days, and the privacy notice toggle.

### F9 Single-window shell

The application presents one main window for the whole session, from first launch through exit.

- After setup, the window defaults to the call page. Captions, translations, and suggestions stay on that page, in one view.
- Memory, review, and settings are pages in the same window, reached by in-window navigation.
- Compact mode shrinks the same window, hides navigation, the suggestion list, and the basis, and keeps captions, the current question, keywords, clarification, and Start / Stop visible.
- During a live call, and whenever compact mode is on, the main window stays on top. Outside a call the user can turn always-on-top off.
- Switching pages during a call keeps updating the call page. Returning to it shows the captions and suggestions collected so far.
- Closing the main window exits the application. If a call is recording, the app asks for confirmation first.
- System dialogs such as a file picker or the exit confirmation are allowed. Setup, call, memory, review, and settings must not open as extra application windows.

## 5. Non-functional requirements

### 5.1 Latency

Latency is measured from the end of the relevant speech event:

- A partial English caption appears within 0.8 seconds.
- A final English caption appears within 1 second after a pause.
- Chinese translation starts within 1 second after a final English line.
- A reply suggestion appears within 2.5 seconds after an HR question ends.

### 5.2 Reliability

- Local ASR runs in a separate process. If that process crashes it restarts automatically, and recording continues.
- If a cloud call fails or times out, the app falls back to the other provider. Local-only mode must not fall back to the cloud at all.
- With local-only enabled and the network down, captions keep working.

### 5.3 Privacy and security

- The app is local-first by default. Installed builds store user data only on the machine, under `%LOCALAPPDATA%\AIPhoneAssistant`.
- When data is sent to the cloud, the user must be able to tell. The status bar shows the active provider.
- API keys must not be written to disk in plaintext. See [SECURITY.md](SECURITY.md).

### 5.4 Usability

The main window stays on top during a call and supports a compact mode. Primary actions have global hotkeys. An installer, `AIPhoneAssistant-Setup.exe`, is provided so a normal user never needs a command line. The full window behavior is in F9.

### 5.5 Resources

Local mode targets an NVIDIA GPU with at least 6 GB of VRAM, running Whisper large-v3-turbo plus a quantized 7B LLM. The UI must not freeze during a call. Memory use must stay stable on long calls of 60 minutes or more.

## 6. Out of scope

- Connecting to a phone line or VoIP, injecting audio into the call, or speaking on the user's behalf.
- Platforms other than Windows.
- Multilingual interviews. ASR is fixed to English; translation is fixed to Chinese.
- Writing anything into memory that can be used for replies, without the user's confirmation.

## 7. Acceptance

Acceptance steps and criteria are in [TESTING.md](TESTING.md). Current progress and gaps are in [ROADMAP.md](ROADMAP.md).
