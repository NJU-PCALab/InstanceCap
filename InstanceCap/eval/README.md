<div align="center">

# Caption Quantitative Evaluation

[![Test set](https://img.shields.io/badge/🤗HF-Test_set-yellow)](https://huggingface.co/datasets/AnonMegumi/InstanceVid/tree/main)

</div>

The [CVPR 2025 camera-ready paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Fan_InstanceCap_Improving_Text-to-Video_Generation_via_Instance-aware_Structured_Caption_CVPR_2025_paper.pdf), Section 4.1, uses **3DVAE score** (lower is better) and **VQA score / VQAScore** (higher is better) for automatic caption evaluation. Use `vqascore.py` for the current text-video alignment metric; CLIP SenbySen is retained only for historical experiments.

Download the released evaluation files from [InstanceVid/test.tar](https://huggingface.co/datasets/AnonMegumi/InstanceVid/blob/main/test.tar), or prepare your own matched videos and captions. Run the commands below from the repository's evaluation directory:

```bash
# From the repository root
cd InstanceCap/eval
mkdir -p results
```

## VQA score (recommended)

Use a separate Python 3.10 environment with CUDA-enabled PyTorch. Install the scoring package and the script's video/image dependencies:

```bash
conda create -n instancecap-eval python=3.10 -y
conda activate instancecap-eval
python -m pip install "t2v-metrics==3.0" opencv-python pillow tqdm
```

The version pin follows the [upstream legacy-version guidance](https://github.com/linzhiqiu/t2v_metrics#%EF%B8%8F-reproducing-paper-results-legacy-version): CLIP-FlanT5 is available in v3.0, while v3.1 changes the supported model lineup. See the [v3.0 installation guide](https://github.com/linzhiqiu/t2v_metrics/blob/main/V_3.0_README.md) for model-specific dependencies and GPU setup. The scorer loads its model weights through `t2v_metrics`; upstream recommends a GPU with about 40 GB of memory for `clip-flant5-xxl`. The current script does not pass its local `device` variable to the scorer, so use a working CUDA environment for this command.

Prepare the inputs as follows:

- `--dir_videos`: a directory containing readable `.mp4` files directly inside it. Files are sorted by natural filename order, e.g. `video1.mp4`, `video2.mp4`, `video10.mp4`.
- `--prompts`: a text file with exactly one caption per line, in the same order as the videos. Use no header or blank lines. The script pairs by position, not by a video ID in the text. A structured caption must occupy a single physical line; the whole line is passed as text without JSON parsing or sentence splitting.
- `--num`: an optional integer (default `0`) used only in the temporary directory name `temp<num>`; it does not set the number of videos or sampled frames.

```bash
python vqascore.py \
  --dir_videos /absolute/path/to/videos \
  --prompts /absolute/path/to/captions.txt \
  --num 0
```

The script uses `t2v_metrics.VQAScore(model='clip-flant5-xxl')`, samples six frame positions at uniform intervals per video, averages their scores against the corresponding caption, and reports the mean across videos. It writes per-video and final scores to `results/vqa_record.txt`, replacing any previous log. Temporary frame images are removed after scoring. Run evaluations sequentially from the same working directory: different `--num` values separate temporary images but still share the log file.

## 3DVAE score

Install the additional dependencies in the evaluation environment:

```bash
python -m pip install diffusers torchvision numpy imageio imageio-ffmpeg tqdm
```

Download the [CogVideoX-5b VAE](https://huggingface.co/THUDM/CogVideoX-5b/tree/main/vae) and pass the local directory containing its configuration and weights via `--model-path`. Prepare the original videos and videos reconstructed from their captions in separate directories; this script scores existing videos and does not generate them. Both directories must contain the same number of `.mp4` files, with corresponding pairs in natural filename order.

```bash
mkdir -p results
python cal_3dvae_score.py \
  --model-path /absolute/path/to/CogVideoX-5b/vae \
  --ori_videos /absolute/path/to/original_videos \
  --gen_videos /absolute/path/to/reconstructed_videos
```

The script writes `results/3dvae_record.txt`, replacing any previous log. Create `results` before running: the current script creates `.results` but writes logs to `results`.

## CLIP SenbySen (historical)

`senbysen.py` implements the earlier sentence-wise CLIP metric. It uses `sentencex.segment("en", prompt)` on each input line; this is not a parser for structured JSON captions. As explained in [Issue #4](https://github.com/NJU-PCALab/InstanceCap/issues/4#issuecomment-3038562373), VQA score replaced this metric in the camera-ready version following reviewer feedback. Use VQA score for the current evaluation.

For historical experiments, additionally install `sentencex` and `transformers` alongside PyTorch, OpenCV, and tqdm, and place the [CLIP model and tokenizer](https://huggingface.co/openai/clip-vit-base-patch32) in `InstanceCap/checkpoints/clip-vit-base-patch32`. From `InstanceCap/eval`, the retained script can be invoked with:

```bash
mkdir -p results
python senbysen.py \
  --dir_videos /absolute/path/to/videos \
  --prompts /absolute/path/to/plain_text_captions.txt
```

The same natural video ordering and one-caption-per-line convention apply. The script writes `results/meaningless_record.txt`, replacing any previous log.

The commands and input/output descriptions above have been checked against the script source and upstream documentation. Dependency installation, model loading, and end-to-end GPU evaluation have not been run as part of this documentation update.

<img src="../../assets/eval.png" width="50%" align="center"/>
