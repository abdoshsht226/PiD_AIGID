# Demo samples

20 real photos and 20 AI-generated images for trying the detector, in the local app or the
[online demo](https://huggingface.co/spaces/TheHomelander226/pid-ai-image-detector).
The file name starts with the true class (`real_` or `fake_`), then the dataset and the generator.

All images come from the **test splits** only, so the model never saw them during training.
They are unchanged original files (no resizing or re-saving), because the PiD residual depends on the exact pixels.

Two images are kept on purpose as honest mistakes and end in `_MISSED`:
`real_20` (a DOCCI photo, called AI at 51 %) and `fake_20` (a Recraft v3 image, called real).

| File | True class | Source / generator | Dataset | v2.2 says | P(AI) | Correct |
|---|---|---|---|---|---|---|
| `real_01_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_02_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_03_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_04_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_05_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_06_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_07_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_08_genimage_imagenet.jpg` | Real | ImageNet | GenImage (test split) | Real | 0.0 % | yes |
| `real_09_openfake_imagenet.jpg` | Real | ImageNet | OpenFake (test split) | Real | 0.0 % | yes |
| `real_10_openfake_imagenet.jpg` | Real | ImageNet | OpenFake (test split) | Real | 0.0 % | yes |
| `real_11_openfake_imagenet.jpg` | Real | ImageNet | OpenFake (test split) | Real | 0.0 % | yes |
| `real_12_openfake_imagenet.jpg` | Real | ImageNet | OpenFake (test split) | Real | 0.0 % | yes |
| `real_13_openfake_imagenet.jpg` | Real | ImageNet | OpenFake (test split) | Real | 0.0 % | yes |
| `real_14_openfake_docci.jpg` | Real | DOCCI | OpenFake (test split) | Real | 0.7 % | yes |
| `real_15_openfake_docci.jpg` | Real | DOCCI | OpenFake (test split) | Real | 1.0 % | yes |
| `real_16_openfake_docci.jpg` | Real | DOCCI | OpenFake (test split) | Real | 5.1 % | yes |
| `real_17_openfake_docci.jpg` | Real | DOCCI | OpenFake (test split) | Real | 6.4 % | yes |
| `real_18_openfake_docci.jpg` | Real | DOCCI | OpenFake (test split) | Real | 8.5 % | yes |
| `real_19_openfake_docci.jpg` | Real | DOCCI | OpenFake (test split) | Real | 9.3 % | yes |
| `real_20_openfake_docci_MISSED.jpg` | Real | DOCCI | OpenFake (test split) | AI-generated | 51.1 % | NO |
| `fake_01_genimage_adm.png` | AI-generated | ADM | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_02_genimage_midjourney.png` | AI-generated | Midjourney | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_03_genimage_midjourney.png` | AI-generated | Midjourney | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_04_genimage_vqdm.png` | AI-generated | VQDM | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_05_genimage_glide.png` | AI-generated | glide | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_06_genimage_stable-diffusion-v-1-4.png` | AI-generated | stable_diffusion_v_1_4 | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_07_genimage_stable-diffusion-v-1-5.png` | AI-generated | stable_diffusion_v_1_5 | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_08_genimage_wukong.png` | AI-generated | wukong | GenImage (test split) | AI-generated | 100.0 % | yes |
| `fake_09_openfake_midjourney-7.png` | AI-generated | midjourney-7 | OpenFake (test split) | AI-generated | 100.0 % | yes |
| `fake_10_openfake_gpt-image-1.5.png` | AI-generated | gpt-image-1.5 | OpenFake (test split) | AI-generated | 100.0 % | yes |
| `fake_11_openfake_flux.2-klein-9b.jpg` | AI-generated | flux.2-klein-9b | OpenFake (test split) | AI-generated | 99.7 % | yes |
| `fake_12_openfake_z-image-turbo.png` | AI-generated | z-image-turbo | OpenFake (test split) | AI-generated | 100.0 % | yes |
| `fake_13_openfake_illustrious.png` | AI-generated | illustrious | OpenFake (test split) | AI-generated | 100.0 % | yes |
| `fake_14_openfake_veo-3.jpg` | AI-generated | veo-3 | OpenFake (test split) | AI-generated | 96.8 % | yes |
| `fake_15_openfake_wan-video-2.5.jpg` | AI-generated | wan-video-2.5 | OpenFake (test split) | AI-generated | 84.9 % | yes |
| `fake_16_openfake_ideogram-2.0.png` | AI-generated | ideogram-2.0 | OpenFake (test split) | AI-generated | 100.0 % | yes |
| `fake_17_openfake_sora-2.jpg` | AI-generated | sora-2 | OpenFake (test split) | AI-generated | 97.9 % | yes |
| `fake_18_openfake_ernie-image-turbo.jpg` | AI-generated | ernie-image-turbo | OpenFake (test split) | AI-generated | 83.0 % | yes |
| `fake_19_openfake_gpt-image-2.jpg` | AI-generated | gpt-image-2 | OpenFake (test split) | AI-generated | 80.8 % | yes |
| `fake_20_openfake_recraft-v3_MISSED.jpg` | AI-generated | recraft-v3 | OpenFake (test split) | Real | 0.0 % | NO |

The same table is in `samples.csv`, with the dataset file each image came from.

## Sources and licenses

* GenImage test split, via [nebula/GenImage-arrow](https://huggingface.co/datasets/nebula/GenImage-arrow), CC BY-NC-SA 4.0. Real images are from ImageNet.
* OpenFake `core` test split, [ComplexDataLab/OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake), CC BY-NC 4.0. Real images are from ImageNet and DOCCI.

The images are included for non-commercial research and teaching only, under those licenses. The rights in each image stay with its original owners.
