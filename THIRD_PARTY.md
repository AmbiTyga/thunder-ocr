# Upstream projects and assets

Thunder OCR is a desktop client and background-job service built around these upstream projects. It is not an official Baidu or Rune release.

| Component | Source | Pinned revision | License / notes |
| --- | --- | --- | --- |
| Unlimited-OCR inference protocol, converter, and custom SGLang wheel | [baidu/Unlimited-OCR](https://github.com/baidu/Unlimited-OCR) | `37cf646758611a3b81f53863d1e91128a98d58b1` | MIT; retained in `vendor/unlimited-ocr/LICENSE`. The local `infer.py` is adapted from upstream; `utils/process_unlimitedOCR2.py` is retained from upstream. |
| Unlimited-OCR-2 model | [baidu/Unlimited-OCR-2 on Hugging Face](https://huggingface.co/baidu/Unlimited-OCR-2) | `cb16b920ec2249c4b280f3aa67942e00b5099122` | MIT according to the pinned model card metadata. Downloaded separately; weights are not in this repository. |
| Mac SGLang serving runtime | [sgl-project/sglang](https://github.com/sgl-project/sglang) | `b38abf4280b4991d9b794bda0897b7f30229e357` | Source downloaded separately to ignored `build/sglang-mps`; see its upstream LICENSE and platform dependencies. |
| Rune desktop UI | [anomalyco/rune](https://github.com/anomalyco/rune) | `99811fa653d384a0096dbeab25c0d1a36c47973d` | See `vendor/rune/LICENSE` and the notices for its vendored dependencies. |
| Custom SGLang wheel | [`wheel/` in Unlimited-OCR](https://github.com/baidu/Unlimited-OCR/tree/37cf646758611a3b81f53863d1e91128a98d58b1/wheel) | `sglang-0.5.20.dev13+g75b9b06b02-py3-none-any.whl` | Distributed through the upstream submodule's Git LFS. Its package metadata contains the pinned serving dependencies; do not substitute stock SGLang. |
| Pikachu icon | `app/assets/pixel-pikachu.jpg` | User-supplied asset | Its original source and license were not supplied. No license to this third-party artwork is asserted by this project's MIT license. |

The MIT notice in the root `LICENSE` preserves Baidu's notice for the adapted inference code. Dependencies retain their own licenses. The desktop application's name is Thunder OCR; upstream model names and protocol identifiers remain `Unlimited-OCR-2` and `unlimited-ocr` for compatibility.
