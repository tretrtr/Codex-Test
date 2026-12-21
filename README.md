# MixedFlow · 人机混行状态预测

[Codex-Test](https://github.com/tretrtr/Codex-Test) 是我们合作开发的预测模型项目。第一版研究一个具体问题。

> 同一段路口历史下，若自车现在申请通行、4 秒后申请或始终等待，其他人车在接下来的 12 秒会排多长的队？

模型读入四个入口过去 8 秒的区域观测和外部给定的自车计划，逐秒预测其他参与者的排队量、累计进入路口的数量和拥堵概率。它不生成路线，不给动作排序，也不输出车辆控制指令。

![同一场景下的预测、仿真与仅历史对照](docs/preview.png)

## 在本地跑通

在仓库根目录执行。推荐 Python 3.11–3.13。项目已在 Windows、Python 3.13 和 PyTorch 2.8 CPU 上验证。以下命令不会改动系统 Python。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m mixedflow run --config configs/local.yaml --resume
Invoke-Item .\runs\local\report.html
```

**Linux CPU**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m mixedflow run --config configs/local.yaml --resume
```

首次执行 `run` 会生成仿真数据、训练两个模型、评估独立测试集、生成报告并执行一次独立预测。以后加上 `--resume` 可从每个模型上一次完成的轮次继续。已有模型达到轮次上限时，直接重新评估。省略 `--resume` 会保护已有训练记录。

打开 `runs/local/report.html`，选择场景和申请时间，拖动时间轴观察队列变化。点击图上任一时刻也可查看读数。图中只显示其他参与者，自车本身不会被算进队列。报告可以单独复制到另一台电脑离线查看。

## 三个实验规模

| 配置 | 设备 | 训练 / 验证 / 测试场景 | 计划数 | 轮数 |
|---|---|---:|---:|---:|
| [smoke](configs/smoke.yaml) | CPU | 24 / 8 / 8 | 3 | 2 |
| [local](configs/local.yaml) | CPU | 768 / 128 / 192 | 3 | 30 |
| [cloud](configs/cloud.yaml) | 单张 CUDA GPU | 8192 / 1024 / 1024 | 6 | 60 |

一组场景包含所有计划，共用历史、到达过程和潜在反应噪声。划分数据时整组保留。快速检查只验证流程，不用于判断精度。

## 常用命令

以下用当前虚拟环境的 `python`。在未激活虚拟环境的 Windows 终端，将 `python` 换为 `.\.venv\Scripts\python.exe`。默认配置为 `configs/local.yaml`。

```bash
python -m mixedflow run --config configs/smoke.yaml --resume
python -m mixedflow simulate
python -m mixedflow train --resume
python -m mixedflow evaluate
python -m mixedflow predict --input runs/local/example.json --output runs/local/my_prediction.json
python -m mixedflow probe --delays 2 6 8 10
```

- `simulate` 仅依赖 NumPy 和 PyYAML，在 CPU 上生成数据。
- `train` 只读训练和验证集。给定计划与仅历史两组使用相同网络结构、初始化和批次顺序。
- `evaluate` 使用验证集选出的最佳权重，生成 `test_metrics.json`、`report.html` 与 `example.json`。
- `predict` 只需配置、`conditioned/best.pt` 和一份输入 JSON。复制 `example.json`，保留 `history`，将 `request_delays` 改成 `[2, 6, 12]` 即可试自己的计划。详见[输入与输出](docs/method.md#输入与输出)。
- `probe` 保持测试历史不变，重放训练未见过的申请时间，生成 `probe.json`。
- `--out` 可指定独立实验目录。更改模拟规则、样本量或网络尺寸后请换新目录。

## 云端训练和迁移

使用有持久存储的 Linux GPU 实例。在已经安装匹配驱动的 CUDA 版 PyTorch 环境里执行下列命令。缺少 PyTorch 时可使用 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 选择与机器相符的版本。下面的 `RUN` 是示例，请换成实际持久存储路径。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
RUN="$HOME/mixedflow-runs/cloud"
python -m mixedflow run --config configs/cloud.yaml --device cuda --out "$RUN" --resume
```

显示 `False` 时先检查 CUDA 环境。显式指定 CUDA 后，程序会在无法使用 GPU 时给出错误。无显示器、浏览器或图形桌面的服务器也能完成训练。可将输出的 `report.html` 下载到本地查看。

- **把本地训练接到云端**。复制原实验的配置、两个模型目录下的 `best.pt` 和 `last.pt`。使用**原配置**与 `--out` 指向复制后的目录，加 `--device cuda --resume --epochs 60`。这里的 60 表示总轮数。保留数据缓存可以避免重新生成。更换平台后允许数值有微小不同。
- **启动更大的独立实验**。用 `configs/cloud.yaml` 开新目录。它的网络宽度和训练计划集合与本地不同，无法直接载入本地权重。
- **带回本地预测**。把云端输出目录中的配置、`conditioned/best.pt` 与输入文件复制到本地，执行 `python -m mixedflow predict --device cpu --config runs/cloud/config.yaml --out runs/cloud --input runs/cloud/example.json`。

## 如何判断模型学到了什么

[实验说明](docs/method.md) 包含模拟规则、输入字段、预测网络、对照设计、指标和局限。[首次本地实验](docs/results.md) 给出了实测结果。训练数据、虚拟环境和权重均保存在本地或云端实验目录，不随代码提交。

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

所有样本都是可复现的合成数据。当前程序适合研究预测假设，尚未经过真实车间数据验证。
