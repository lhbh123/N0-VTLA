# N0-VTLA ARX 训练与部署

`vtla_arx_heat` 使用 head、右腕 D405 RGB 和右夹爪双侧 BASIC SDK heat 彩图。六个右臂关节和夹爪使用七维绝对位置，模型内部补齐到 32 维，部署还原为七维输出。训练时每段 episode 的第一帧作为本段触觉基准。

## 1. 准备环境和权重

在训练服务器的 Bash 中进入 N0-VTLA 仓库根目录，以下训练命令都从该目录运行。创建独立 Python 3.11 环境，安装上游依赖并应用 Transformers 补丁。

```bash
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" -r requirements.txt
uv pip install --python "$VIRTUAL_ENV/bin/python" -e . --no-deps
transformers_dir="$(python -c 'import importlib.util; print(next(iter(importlib.util.find_spec("transformers").submodule_search_locations)))')"
cp -r n0vtla/models_pytorch/transformers_replace/. "$transformers_dir/"
nvidia-smi
```

每次新开训练或推理终端，先在仓库根目录运行 `source .venv/bin/activate`。用 `python -c 'import sys; print(sys.executable)'` 确认当前解释器位于本仓库的 `.venv/bin/`。下面的权重命令使用直连网络。

### DINOv2 触觉编码器

从魔搭下载到本地目录，训练和部署入口会自动使用 `models/dinov2-base/`，也可用 `VTLA_DINOV2_PATH` 指定其他位置。下载约 330 MiB，SDK heat 配置继续复用该冻结骨干。

```bash
export HF_HOME="$PWD/models/huggingface"
export N0VTLA_DATA_HOME="$PWD/../openpi-arx/model_assets"
mkdir -p models/dinov2-base
for file in config.json preprocessor_config.json model.safetensors; do
  curl --noproxy '*' --fail --location --retry 3 --continue-at - \
    --connect-timeout 15 \
    "https://modelscope.cn/api/v1/models/facebook/dinov2-base/repo?Revision=master&FilePath=$file" \
    --output "models/dinov2-base/$file"
done
export VTLA_DINOV2_PATH="$PWD/models/dinov2-base"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python - <<'PY'
import os
from transformers import AutoModel

AutoModel.from_pretrained(os.environ["VTLA_DINOV2_PATH"], local_files_only=True)
print("DINOv2 本地权重加载成功")
PY
```

2026-12-08 从当前训练服务器直连魔搭下载 DINOv2 的 32 MiB 分段，速度约 36.9 MiB/s。已完整下载并校验 `model.safetensors` 的 SHA256 为 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`。

### N0-VTLA 底座

上游当前 HF 仓库为 `NeoteAIEmbodied/n0-vtla-base`。截至 2026-12-08，已检查魔搭的 `NeoteAI/n0-vtla-base` 和 `NeoteAIEmbodied/n0-vtla-base`，均返回 404。HF Mirror 可访问底座元数据和 `config.json`，约 7.69 GiB 的 `model.safetensors` 跳转到 `cas-bridge.xethub.hf.co` 后直连超时。因此下面的 HF Mirror 命令属于备用下载入口，需要在运行机器确认大文件连通性。

```bash
export VTLA_PRETRAINED_CHECKPOINT="$PWD/checkpoints/n0-vtla-base"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  -u http_proxy -u https_proxy -u all_proxy NO_PROXY='*' no_proxy='*' \
  HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
  hf download NeoteAIEmbodied/n0-vtla-base \
  --local-dir "$VTLA_PRETRAINED_CHECKPOINT" --max-workers 2
```

也可将已下载的完整底座目录同步到 `checkpoints/n0-vtla-base/`。权重文件应直接位于该目录，大小为 `8253873284` 字节，SHA256 为 `4aafb1da22a2671e637884d175ddc1569344ac5fd2dde8b53f3a34720533051c`。这些校验值来自 HF 文件元数据。

`N0VTLA_DATA_HOME` 指向包含 `big_vision/paligemma_tokenizer.model` 的缓存根目录。默认复用同级 OpenPI 的该文件。底座目录内需要完整的 `model.safetensors`，DINOv2 目录内需要 `config.json` 和权重。依赖安装细节见 [上游安装文档](INSTALL.md)。

## 2. 选择数据并计算统计

默认读取同级 `openpi-arx/dataset/tweezer_wrist_d405_basic_right_20261207`。源数据使用 LeRobot v2.1、30 Hz，包含七维 `observation.state` 和 `action`、任务文本以及 head、右腕 D405 和双侧 SDK heat 视频。

```bash
bash scripts/train_arx.sh stats
```

如果相机与动作布局相同，可以直接把另一个 LeRobot 目录交给同一训练配置。为每份数据和训练划分使用独立的统计标识。

```bash
export VTLA_ARX_DATASET='/absolute/path/to/new_train_dataset'
export VTLA_ARX_ASSET_ID=task_b_v1
bash scripts/train_arx.sh stats
```

统计输出到 `assets/vtla_arx_heat/task_b_v1/norm_stats.json`，正式训练默认实验名为 `task_b_v1_heat_s42`。后续命令沿用同一数据路径和统计标识。默认使用输入目录中的全部 episode。若需独立评估，按整个 episode 预先划分，数据路径指向训练子集。

## 3. 试跑、正式训练与恢复

```bash
bash scripts/train_arx.sh smoke
bash scripts/train_arx.sh train
```

试跑默认单卡、全局 batch 1、100 步，每步记录 loss，每 50 步保存。确认 loss 有限且 checkpoint 写完后再启动正式训练。正式训练默认 GPU 0 和 1、PyTorch DDP、全局 batch 4、20,000 步、seed 42，每 100 步记录指标，每 10,000 步及最终一步保存。W&B 默认离线。可设置 `CUDA_VISIBLE_DEVICES`、`NPROC_PER_NODE` 和 `EXP_NAME`。训练入口启动前会检查 GPU、底座 checkpoint、数据、统计和 DINOv2 本地配置。

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 EXP_NAME=task_b_v1_heat_s42 \
  bash scripts/train_arx.sh train --resume
```

恢复时沿用原配置、数据标识、实验名和总步数，并保留 checkpoint 的优化器状态。默认数据完成 20,000 步后的最终目录为 `checkpoints/vtla_arx_heat/tweezer_wrist_d405_basic_right_20261207_heat_s42/20000`。清理优化器状态后的存档用于推理部署，不能直接恢复优化器续训。

## 4. 准备基准帧并启动普通部署

从与示教首帧相同的采集条件取得两片 SDK heat 彩图，保持左右顺序、分辨率与在线 BASIC bridge 一致，保存成 RGB 图像。用实际路径替换下列 `left_heat.png` 和 `right_heat.png`。

```bash
python - <<'PY'
import numpy as np
from PIL import Image

np.savez(
    "arx_heat_baseline.npz",
    tactile_left=np.asarray(Image.open("left_heat.png").convert("RGB")),
    tactile_right=np.asarray(Image.open("right_heat.png").convert("RGB")),
)
PY

CUDA_VISIBLE_DEVICES=0 python -m scripts.serve_arx \
  checkpoints/vtla_arx_heat/tweezer_wrist_d405_basic_right_20261207_heat_s42/20000 \
  --baseline arx_heat_baseline.npz --asset-id tweezer_wrist_d405_basic_right_20261207 --port 8000
```

部署使用 checkpoint 内的 `model.safetensors` 和 `assets/<asset-id>/norm_stats.json`。换数据训练后，将 checkpoint 路径和 `--asset-id` 都改为该次训练对应的值，例如 `--asset-id task_b_v1`。同步推理环境时同时携带 `models/dinov2-base/`、PaliGemma tokenizer 和两张 heat 基准图。使用其他 DINOv2 路径时设置 `VTLA_DINOV2_PATH`。

服务监听推理机的 `127.0.0.1:8000`。在机器人端建立 SSH 隧道。将 `user@inference-host` 换为推理机的 SSH 用户和地址，非默认 SSH 端口用 `-p` 指定。

```bash
ssh -fN -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18000:127.0.0.1:8000 user@inference-host
curl --noproxy '*' --max-time 10 http://127.0.0.1:18000/healthz
```

进入机器人端的 `openpi-arx` 仓库，在图形桌面终端启动硬件。等 RealSense 和 BASIC 触觉桥就绪，再在客户端终端加载原有 ROS2 和 Python 环境，使用与硬件一致的 ROS domain。默认右腕话题为 `/camera/camera_r/color/image_rect_raw/compressed`。可用 `ARX_RIGHT_WRIST_TOPIC` 指定现有话题，或设置 `ARX_RIGHT_WRIST_SERIAL` 由启动脚本拉起 D405。

```bash
ROS_DOMAIN_ID=112 bash examples/arx/start_robot.sh tactile --wrist
```

```bash
export ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
bash examples/arx/deploy_arx.sh heat --host 127.0.0.1 --port 18000
```

默认只请求一个动作块，预期返回形状为 `(50, 7)`。确认动作数值和延迟后，使用 OpenPI ARX 普通部署文档中的 ROS2 环境、限位和单块运动流程，客户端模态参数使用 `raw`。

## 5. 新增摄像头时如何切换

当前 `ARX_IMAGES` 将 head 和右腕映射到 N0 的 RGB 槽，左腕 RGB 槽用无效掩码。增加相机时定义独立的 ARX 配置，将新数据的视频列映射到可用的左腕 RGB 槽，其他缺失视角继续使用无效掩码。为在线 `ArxObservation` 和 ROS2 客户端添加相同的观测键。两路触觉仍进入独立的触觉槽及基准帧处理。训练和部署使用同一配置与同一视角映射。对于超过现有 RGB 槽的相机布局，还需核对并扩展模型输入。单独修改 `VTLA_ARX_DATASET` 不会启用额外视角。
