# Third-party code, data and models

## Summary

| Item | Used for | Version | License |
|---|---|---|---|
| [EgoANT](https://github.com/ShuaiZhou302/EgoANT) | data preparation, the `egoant_raw` prompt, frame sampling, the transcribed judge rubric; reference Gemini verdicts for the judge-agreement check | commit `b27ea59f5f` | MIT (text below) |
| [Macrodata write-up](https://macrodata.co/blog/annotating-robot-video-subtasks) | the judge rubric and the evaluation protocol | — | — |
| [NVlabs/Flora](https://github.com/NVlabs/Flora) | one line in [`serve_hf.py`](serve_hf.py) that keeps two weight groups of `nvidia/flora-captioner` in fp32 | commit `d8b755ec9a990418b1f31c7f48c75341c7229ea6` | NVIDIA License, non-commercial (text below) |
| [WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench) | evaluation data | revision `1c86a62e5302` | CC BY-NC-SA 4.0 |
| [FineART](https://huggingface.co/datasets/lerobot/FineART) (`lerobot/FineART`) | evaluation data (FineART-100: 100 episodes, top camera, subtask annotations) | revision in [`specs/fineart100_episodes.json`](specs/fineart100_episodes.json) | CC BY 4.0 |
| [`nvidia/Flora-Captioner`](https://huggingface.co/nvidia/Flora-Captioner) `batch_utils` | called (not copied) by [`flora_native.py`](flora_native.py) for FLORA's native input pipeline; downloaded at run time | revision `95afc201` (code), weights as pinned in its `models.json` | see its model card |
| [`Qwen/Qwen3-32B-AWQ`](https://huggingface.co/Qwen/Qwen3-32B-AWQ) | judge | `0499c3ac83fdef8810b907a23894ba91e95eddd8` | Apache 2.0 |
| Labelers in [`results/`](results/README.md) | evaluated models | revisions in each `run.md` | see each model card; `nvidia/flora-captioner` is NVIDIA License, non-commercial |

Because the evaluation data and some of the evaluated models are non-commercial, the committed results (predictions, verdicts and scores) are for non-commercial research use only.

The current releases of the FLORA captioner weights and of NVlabs/Flora are under Apache 2.0; the versions listed here were released under the NVIDIA License.

## Code adapted from EgoANT

| File here | EgoANT source |
|---|---|
| [`wgo_prepare.py`](wgo_prepare.py) | `scripts/prepare_wgo_bench.py` |
| [`label.py`](label.py) (prompt `egoant_raw`, frame sampling) | `scripts/wgo_bench/label_gold_segments.py` |
| [`judge.py`](judge.py) (rubric text) | `scripts/wgo_gemini_rescore.py` |

The rubric itself is the one published in the Macrodata write-up. [`judge_agreement.py`](judge_agreement.py) reads the Gemini verdicts EgoANT released in `reference_outputs/wgo_homer_v5_1/scores/semantic_e2e_gemini35.json`.

## Code taken from NVlabs/Flora

`FloraModel.__init__` in [`serve_hf.py`](serve_hf.py) sets `_keep_in_fp32_modules_strict` on `Qwen3_5PreTrainedModel` to also cover `A_log` and `dt_bias`. This is the same single line as `_keep_native_gdn_fp32` in `captioner/batch_utils/vendor/production_gdn_fix.py` of NVlabs/Flora. That repository and the `nvidia/flora-captioner` weights are under the NVIDIA License (non-commercial); this harness uses both for evaluation only.

## License texts

### EgoANT (MIT)

```
MIT License

Copyright (c) 2026 EgoANT contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### NVIDIA License (NVlabs/Flora code referenced above and `nvidia/flora-captioner` weights)

```
                                        NVIDIA License

1. Definitions

"Licensor" means any person or entity that distributes its Work.

"Work" means (a) the original work of authorship made available under this license, which may
include software, documentation, or other files, and (b) any additions to or derivative works thereof
that are made available under this license.

The terms "reproduce," "reproduction," "derivative works," and "distribution" have the meaning as
provided under U.S. copyright law; provided, however, that for the purposes of this license,
derivative works shall not include works that remain separable from, or merely link (or bind by name)
to the interfaces of, the Work.

Works are "made available" under this license by including in or with the Work either (a) a copyright
notice referencing the applicability of this license to the Work, or (b) a copy of this license.

2. License Grant

      2.1 Copyright Grant. Subject to the terms and conditions of this license, each Licensor grants
      to you a perpetual, worldwide, non-exclusive, royalty-free, copyright license to use, reproduce,
      prepare derivative works of, publicly display, publicly perform, sublicense and distribute its
      Work and any resulting derivative works in any form.

3. Limitations

      3.1 Redistribution. You may reproduce or distribute the Work only if (a) you do so under this
      license, (b) you include a complete copy of this license with your distribution, and (c) you
      retain without modification any copyright, patent, trademark, or attribution notices that are
      present in the Work.

      3.2 Derivative Works. You may specify that additional or different terms apply to the use,
      reproduction, and distribution of your derivative works of the Work ("Your Terms") only if (a)
      Your Terms provide that the use limitation in Section 3.3 applies to your derivative works, and
      (b) you identify the specific derivative works that are subject to Your Terms. Notwithstanding
      Your Terms, this license (including the redistribution requirements in Section 3.1) will continue
      to apply to the Work itself.

      3.3 Use Limitation. The Work and any derivative works thereof only may be used or intended
      for use non-commercially. Notwithstanding the foregoing, NVIDIA Corporation and its affiliates
      may use the Work and any derivative works commercially. As used herein, "non-
      commercially" means for research or evaluation purposes only.

      3.4 Patent Claims. If you bring or threaten to bring a patent claim against any Licensor
      (including any claim, cross-claim or counterclaim in a lawsuit) to enforce any patents that you
      allege are infringed by any Work, then your rights under this license from such Licensor
      (including the grant in Section 2.1) will terminate immediately.

      3.5 Trademarks. This license does not grant any rights to use any Licensor's or its affiliates'
      names, logos, or trademarks, except as necessary to reproduce the notices described in this
      license.

      3.6 Termination. If you violate any term of this license, then your rights under this license
      (including the grant in Section 2.1) will terminate immediately.

4. Disclaimer of Warranty.

THE WORK IS PROVIDED "AS IS" WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING WARRANTIES OR CONDITIONS OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, TITLE OR NON-
INFRINGEMENT. YOU BEAR THE RISK OF UNDERTAKING ANY ACTIVITIES UNDER THIS
LICENSE.

5. Limitation of Liability.

EXCEPT AS PROHIBITED BY APPLICABLE LAW, IN NO EVENT AND UNDER NO LEGAL
THEORY, WHETHER IN TORT (INCLUDING NEGLIGENCE), CONTRACT, OR OTHERWISE
SHALL ANY LICENSOR BE LIABLE TO YOU FOR DAMAGES, INCLUDING ANY DIRECT,
INDIRECT, SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES ARISING OUT OF OR
RELATED TO THIS LICENSE, THE USE OR INABILITY TO USE THE WORK (INCLUDING BUT
NOT LIMITED TO LOSS OF GOODWILL, BUSINESS INTERRUPTION, LOST PROFITS OR DATA,
COMPUTER FAILURE OR MALFUNCTION, OR ANY OTHER DAMAGES OR LOSSES), EVEN IF
THE LICENSOR HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.
```
