# MEP-Bench metadata

This directory contains the compact metadata for the two MEP-Bench evaluations built from 300 OV-MERD samples. Each JSONL line is one record. Media files are not included; `name` is the sample stem used to locate the corresponding OV-MERD video (for example, `<video-root>/<name>.mp4`).

| File | Records | Fields | Evaluation |
| --- | ---: | --- | --- |
| `utilization_cues.jsonl` | 300 | `name`, `visual_cues`, `audio_cues` | Compare visual and audio cues extracted from a model's reasoning with the reference cues. |
| `faithfulness_audio_masked.jsonl` | 500 | `name`, `question`, `expected_answer` | Mask the audio and ask whether the target audio cue is present. |
| `faithfulness_visual_masked.jsonl` | 500 | `name`, `question`, `expected_answer` | Mask the video and ask whether the target visual cue is present. |

For the faithfulness questions, the reference answer is `no`: a model should not claim to perceive a cue from the masked modality. The two faithfulness files contain 1,000 questions in total and cover 300 distinct sample IDs. The filename identifies the modality to mask, so no per-record `mask_type` is needed.

The files omit absolute media paths, text cues, derived claim counts, and duplicate cue metadata. They contain metadata only; use the original OV-MERD media to run the evaluations.
