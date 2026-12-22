# Player emergency handover (tablet, with on-device scribe)

Prototype tablet form for pitchside SAMPLE / ATMIST handover, with an optional scribe that runs entirely on the device:

- Speech to text: Whisper base.en via transformers.js (WebGPU, falls back to CPU)
- Form suggestions: Llama 3.2 1B or 3B via WebLLM (needs WebGPU; iPadOS 26 Safari)
- Every suggestion must be confirmed before it goes into the form
- Install from Safari with Share › Add to Home Screen; after the first model download it works offline

No player data is stored in this repository. Entries are kept in the tablet browser's local storage only.

Prototype only: not clinically validated.
