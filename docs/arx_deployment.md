# N0-VTLA ARX 真机部署

本页使用远程模型服务与本地 openpi-arx ROS2 客户端。输入包含 head、右腕 D405 RGB、双侧 BASIC SDK heat、六关节与夹爪的绝对状态及任务文本，控制频率 30 Hz。训练和数据准备见 [训练文档](arx_training.md)。

示例推理仓库为 `/data/xqh/N0-VTLA`，机器人客户端为 `$HOME/openpi-arx`。路径与实际安装不同时，替换命令中的仓库路径。各端新开终端需要重新设置对应环境变量。

## 推理服务器环境

首次安装时在推理服务器执行。PyPI 使用清华源，Git 和锁文件的直接下载地址仍由对应站点提供：

```bash
cd /data/xqh/N0-VTLA
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" -r requirements.txt
uv pip install --python "$VIRTUAL_ENV/bin/python" -e . --no-deps
transformers_dir="$(python -c 'import importlib.util; print(next(iter(importlib.util.find_spec("transformers").submodule_search_locations)))')"
cp -r n0vtla/models_pytorch/transformers_replace/. "$transformers_dir/"
python -c 'import torch, n0vtla; print(torch.__version__, torch.cuda.is_available())'
test -s /data/xqh/openpi-arx/model_assets/big_vision/paligemma_tokenizer.model
nvidia-smi
```

N0 存档包含 `model.safetensors` 和 `assets/tweezer_wrist_d405_basic_right_20261207/norm_stats.json`。额外保留 `models/dinov2-base/` 和 heat 基准文件。DINOv2 的下载命令见 [训练文档](arx_training.md)。

## 准备 N0 基准帧

N0 使用两片触觉的参考图与在线图共同推理。参考状态须匹配训练示教首帧条件，图像尺寸与在线 BASIC SDK heat 相同。先按本页硬件启动章节启动硬件，在机器人端静止参考状态下运行：

```bash
cd "$HOME/ROS2_AC-one_Play"
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0
/usr/bin/python3 tools/check_dual_tactile.py \
  --mode basic --frames 20 --timeout 15 \
  --snapshot-dir /tmp/n0_arx_heat_reference
/usr/bin/python3 - <<'PY'
from pathlib import Path
import cv2
import numpy as np
from tactile_data import unpack_frame

folder = Path("/tmp/n0_arx_heat_reference")
baseline = {}
for side in ("left", "right"):
    packet = unpack_frame((folder / f"tactile_{side}.npz").read_bytes())
    baseline[f"tactile_{side}"] = cv2.cvtColor(packet["sdk_heat"], cv2.COLOR_BGR2RGB)
np.savez(folder / "arx_heat_baseline.npz", **baseline)
print(folder / "arx_heat_baseline.npz")
PY
scp -F /dev/null -P 49821 \
  /tmp/n0_arx_heat_reference/arx_heat_baseline.npz \
  root@10.140.80.10:/data/xqh/N0-VTLA/arx_heat_baseline.npz
```

检查工具每侧保存最后一帧有效包，左右可能有时间差。在静止参考条件下采样，重新归零或更改装夹后核对基准。已有匹配基准时直接复用。

## 启动模型服务

在推理服务器独立终端中执行，checkpoint 使用实际训练完成的目录：

```bash
cd /data/xqh/N0-VTLA
export CHECKPOINT=/data/xqh/N0-VTLA/checkpoints/vtla_arx_heat/tweezer_wrist_d405_basic_right_20261207_heat_s42/20000
test -s "$CHECKPOINT/model.safetensors"
source .venv/bin/activate
export N0VTLA_DATA_HOME=/data/xqh/openpi-arx/model_assets
export VTLA_DINOV2_PATH="$PWD/models/dinov2-base"
CUDA_VISIBLE_DEVICES=0 python -m scripts.serve_arx \
  "$CHECKPOINT" --baseline "$PWD/arx_heat_baseline.npz" \
  --asset-id tweezer_wrist_d405_basic_right_20261207 --port 8000
```

服务监听回环地址 `127.0.0.1:8000`，另开服务器终端验证：

```bash
curl --noproxy '*' --max-time 10 http://127.0.0.1:8000/healthz
```

预期返回 `OK`。N0-VTLA dry-run 预期动作块为 `(50, 7)`，实际 horizon 以 checkpoint 配置与返回值为准。七维依次为六关节和夹爪。推理环境保持与训练相同的依赖和补丁。

## 机器人端环境与硬件

以下命令在机器人机器的 Bash 图形桌面终端执行。客户端仓库为 `$HOME/openpi-arx`，ROS Humble 使用 act 的 Python 3.10。推理服务使用独立 Python 3.11 环境。

首次安装客户端依赖：

```bash
cd "$HOME/openpi-arx"
source /opt/ros/humble/setup.bash
source "$HOME/LIFT/ARX_X5/ROS2/X5_ws/install/setup.bash"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate act
export PYTHONNOUSERSITE=1 ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
"$HOME/miniconda3/envs/act/bin/python" -m pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  -e packages/openpi-client 'websockets>=14'
```

启动右臂、head D405、右腕 D405 和双侧 BASIC 触觉。启动前保持两片触觉无接触，等待 SDK 归零：

```bash
cd "$HOME/openpi-arx"
ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0 \
  bash examples/arx/start_robot.sh tactile
```

腕部相机默认已启用。head SDK 序列号为 `315122271441`，右腕为 `260322272800`。右臂使用 `can3`，按键 CAN 为 `can6`。默认采集工程为 `$HOME/ROS2_AC-one_Play`，控制器工程为 `$HOME/LIFT/ARX_X5`。如安装位置变化，在启动前设置 `ARX_ACONE_REPO` 和 `ARX_CONTROL_DIR`。触觉依赖已有的 `tactile_sdk` 环境和采集工程的 `config_tactile_pair.json`。

可用下面的只读检查确认机械臂和双侧 BASIC 数据：

```bash
source /opt/ros/humble/setup.bash
source "$HOME/LIFT/ARX_X5/ROS2/X5_ws/install/setup.bash"
export ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0
/usr/bin/python3 "$HOME/ROS2_AC-one_Play/tools/check_arm_status.py" \
  --arm right --timeout 5
/usr/bin/python3 "$HOME/ROS2_AC-one_Play/tools/check_dual_tactile.py" \
  --mode basic --frames 20 --timeout 15
ls -l /dev/v4l/by-id/*USB_Camera*video-index0
```

双触觉应分别识别到序列号 `2026022` 和 `20261112209`。只有节点或设备文件存在时，仍需检查是否持续出帧。

## SSH 隧道

先在推理服务器完成模型加载，再在机器人机器建立隧道。当前服务器 SSH 为 `root@10.140.80.10:49821`，服务为 `127.0.0.1:8000`，机器人访问 `127.0.0.1:18000`。

先检查已有隧道：

```bash
curl --noproxy '*' --max-time 10 http://127.0.0.1:18000/healthz
```

若已返回 `OK`，继续使用。没有监听时创建带控制套接字的隧道，便于实验结束时关闭：

```bash
mkdir -p "$HOME/.ssh"
ssh -F /dev/null -M -S "$HOME/.ssh/arx-inference-tunnel.sock" \
  -fN -p 49821 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18000:127.0.0.1:8000 root@10.140.80.10

curl --noproxy '*' --max-time 10 http://127.0.0.1:18000/healthz
```

若报 `Address already in use`，用 `ss -ltnp 'sport = :18000'` 核对监听进程。健康检查只证明服务可达，具体模态由客户端握手进一步校验。

## 试跑与普通运动

机器人客户端入口会自动加载 ROS 和 act Python。新终端先设置本次通信环境：

```bash
cd "$HOME/openpi-arx"
export ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0 PYTHONNOUSERSITE=1
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
```

先请求一个动作块进行 dry-run：

```bash
bash examples/arx/deploy_arx.sh heat \
  --host 127.0.0.1 --port 18000 --video off
```

检查动作块维度、有限数值、模态与推理延迟。首次加载或编译可能较慢，先预热服务。确认返回路径和夹爪状态后，执行单块短测试：

```bash
bash examples/arx/deploy_arx.sh heat \
  --host 127.0.0.1 --port 18000 \
  --execute --replan-steps 5 --max-chunks 1
```

省略 `--limits` 时，客户端使用内置步长与跟踪误差检查。绝对位置范围由实际审核过的限位 JSON 提供，可在命令中追加 `--limits "$HOME/openpi-arx/examples/arx/reviewed_limits.json"`，先确认该文件真实存在。每次执行会返回 `examples/arx/start_pose.json` 示教起点，可通过 `--start-pose` 指定另一个右臂七维起点。

短测试通过后执行较长测试：

```bash
bash examples/arx/deploy_arx.sh heat \
  --host 127.0.0.1 --port 18000 \
  --execute --replan-steps 15 --max-chunks 100
```

空格暂停/恢复，`q` 或 Ctrl+C 结束运行。回位期间 `q` 或空格取消回位。图像异常时客户端默认暂停发布并最多等待 0.5 秒，必要时可显式追加 `--image-recovery-timeout 1.0`。本页命令使用普通模式，RTC 需要服务端提供相应引导推理能力。

普通模式启动时选择是否录像，结束时确认是否同时保存视频与轨迹。录像从回位完成并取得新鲜观测后开始。运行参数和诊断日志保存到 `reports/<模态>/<模式>/<head类型>/<运行类型>/<时间_ID>/`。

## 自动录像评测

评测模式每轮等待 Enter 开始回位，回位后开始录像，结束后自动保存视频和轨迹。每轮输入 `s` 成功、`f` 失败、`i` 无效，失败/无效可填写备注。成功率为成功数除以成功加失败数，提交标记后立即更新。轮间 `u` 修改上一轮标记，`q` 退出本场。每轮执行期间按 `q` 结束当前轮，随后仍需标记。

下面的 checkpoint 必须与服务端实际启动路径一致。旧服务端手动参数记录为 `manual`。若握手已有模型身份，客户端会核对它与手动参数是否一致。

在机器人机器运行：

```bash
cd "$HOME/openpi-arx"
export ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0 PYTHONNOUSERSITE=1
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
bash examples/arx/deploy_arx.sh heat \
  --host 127.0.0.1 --port 18000 \
  --execute --test --test-name n0_heat_baseline \
  --replan-steps 15 --max-chunks 100 --test-rounds 20 \
  --model-name vtla_arx_heat \
  --checkpoint /data/xqh/N0-VTLA/checkpoints/vtla_arx_heat/tweezer_wrist_d405_basic_right_20261207_heat_s42/20000
```

`--max-chunks` 为每轮上限，`--test-rounds` 为本场包含无效轮次的总上限。结果统一保存在 `reports/evaluation/<时间>_n0_heat_baseline_<ID>/`。每场包含 `session.json`、`results.csv`、`summary.json` 和各轮视频、轨迹及日志。回位失败且没有视频帧时保留诊断信息，由操作者标记无效或失败。

恢复时先设置 `EVALUATION_SESSION` 为原场次绝对路径，再运行：

```bash
cd "$HOME/openpi-arx"
read -r -p "已有评测场次的绝对路径: " EVALUATION_SESSION
export ROS_DOMAIN_ID=112 ROS_LOCALHOST_ONLY=0 PYTHONNOUSERSITE=1
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
bash examples/arx/deploy_arx.sh heat \
  --host 127.0.0.1 --port 18000 \
  --execute --test-resume "$EVALUATION_SESSION" \
  --replan-steps 15 --max-chunks 100 --test-rounds 20 \
  --model-name vtla_arx_heat \
  --checkpoint /data/xqh/N0-VTLA/checkpoints/vtla_arx_heat/tweezer_wrist_d405_basic_right_20261207_heat_s42/20000
```

恢复会先补标记待定轮次。部署参数、任务文本、起点内容和模型来源应与原场次相同。

## 中断、关闭与下次重启

1. 在部署客户端按 `q` 或 Ctrl+C，完成本轮保存或标记后退出。评测的准备/标记提示中输入 `q` 退出场次。
2. 放下物体并支撑机械臂，然后停止硬件驱动。
3. 在模型服务终端按 Ctrl+C。
4. 关闭 SSH 隧道。

出现抽搐、碰撞或失控时先使用物理急停。停止发布指令后，底层可能继续保持上一目标。停止控制器前支撑机械臂，软件退出或关闭 CAN 不等于电机断电。

机器人端先预览停止范围：

```bash
bash "${ARX_ACONE_REPO:-$HOME/ROS2_AC-one_Play}/tools/stop_collect.sh" \
  --arm right --dry-run
```

关闭相机、双触觉 SDK、按键和右臂控制器，保留 CAN 供下次启动：

```bash
bash "${ARX_ACONE_REPO:-$HOME/ROS2_AC-one_Play}/tools/stop_collect.sh" \
  --arm right
```

若需同时关闭右臂 can3、按键 can6 和对应 slcand，使用下面这条替代命令，期间可能提示 sudo 密码：

```bash
bash "${ARX_ACONE_REPO:-$HOME/ROS2_AC-one_Play}/tools/stop_collect.sh" \
  --arm right --with-can
```

检查驱动是否残留：

```bash
pgrep -af '[d]eploy.py|[X]5Controller|[t]actile_sdk_bridge.py|[t]actile_sdk_worker.py|[r]ealsense2_camera_node' || true
```

推理服务正常停止方式是在启动它的服务器终端按 Ctrl+C。如果终端找不到，先在服务器查询：

```bash
pgrep -af '[p]ython.*scripts.serve_arx'
```

核对输出中的仓库和 checkpoint 后，将实际 PID 填入并发送 SIGINT：

```bash
read -r -p "要停止的已核实模型服务 PID: " MODEL_SERVER_PID
kill -INT "$MODEL_SERVER_PID"
```

机器人端关闭本页创建的受控 SSH 隧道：

```bash
ssh -F /dev/null -S "$HOME/.ssh/arx-inference-tunnel.sock" \
  -O exit -p 49821 root@10.140.80.10
```

旧隧道若没有控制套接字，先运行 `ss -ltnp 'sport = :18000'` 和 `pgrep -af '[s]sh.*18000:127.0.0.1:8000'`，核对后通过 `kill -TERM <实际隧道PID>` 关闭。下次使用相同目录下的起点、checkpoint 和参数重启。上述关闭命令只在操作者实际执行时生效。

## 常见问题

- `rclpy._rclpy_pybind11` 导入失败时，检查客户端使用 act Python 3.10，推理服务使用仓库 Python 3.11。
- 触觉缺失时，检查两片 USB 枚举、SDK BASIC 归零与 `/tactile_sdk/frames`，再启动客户端。
- 回位失败时查看 `console.log` 的 `position_axes`、`velocity_axes`、`last_command` 和反馈误差，处理夹爪受阻或目标不一致。
- 更换模型时先停止原服务并核对新 checkpoint。每个模型使用独立评测场次，避免混合统计。
