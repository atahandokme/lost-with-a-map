# Third-party notices

The code in this repository is released under the MIT License (`LICENSE`). The material below belongs to others and keeps its own terms.

## Included in this repository

**MultiWOZ database tables** (`lostmap/assets/multiwoz_db/{hotel,restaurant,attraction}_db.json`). Unchanged copies of three database files of MultiWOZ (Budzianowski et al., 2018; version 2.2: Zang et al., 2020), from https://github.com/budzianowski/multiwoz. MIT License, Copyright (c) 2019 Paweł Budzianowski; the license text is in `lostmap/assets/multiwoz_db/LICENSE`. Slot values from these tables also appear in the tests, the fixtures and the prompts' examples.

**Recorded model outputs** (`lostmap/fixtures/`). A few short outputs of `Qwen/Qwen2.5-7B-Instruct` (Apache License 2.0), including the system turns of the hotel example, and three user lines produced by the template language generator of ConvLab-3 (Apache License 2.0).

## Used but not included

You download or install these yourself; nothing from them is redistributed here.

| Material | Used for | Terms |
|---|---|---|
| MultiWOZ 2.2 dialogues | probes of Section 3, interventions of Section 4.1, training sites of the slot-presence probe and T5-DST, human-authored replay | MIT License |
| EmoWOZ | preprocessing overlay on MultiWOZ in Section 3 | CC BY-NC 4.0 (non-commercial) |
| Schema-Guided Dialogue | update events of Sections 3.3 and 4.3 | CC BY-SA 4.0 |
| ConvLab-3, commit `49503995689a6e80c5f09e83162a6f6c2c2ac8fb` | user simulator, template language generation, language understanding, evaluator, unified data format | Apache License 2.0 |
| Model checkpoints listed in `configs/models.yaml` | all experiments | the license of each checkpoint (Apache License 2.0 for Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3, Mistral-Small-24B-Instruct-2501 and OLMo 2; Llama 3.1 Community License; Qwen License for Qwen2.5-72B-Instruct) |
| `t5-small`, `sentence-transformers/all-mpnet-base-v2` | T5-DST baseline, exemplar retrieval | Apache License 2.0 |
| `gpt-4o-mini` through the provider's API | optional paraphrase protocol only (`--paraphrase`); never called by default | the provider's terms |

Check the current terms of each source before use; the summary above is not legal advice.
