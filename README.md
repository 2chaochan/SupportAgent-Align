# SupportAgent-Align

中文电商客服大模型微调与本地问答工作台。基于 Qwen2.5-3B-Instruct，完成 SOP 数据构建、QLoRA SFT、DPO 和离线评测，提供 FastAPI + SQLite 多轮界面。当前使用固定 SOP 边界提示，没有真实订单后台或实时 RAG。

## 项目与实验

- 30 项 SOP 研究快照；6,000 条合成 SFT 数据，按业务与相似度分组拆为 4,800 / 600 / 600。
- 对训练集每题生成三个本地候选；结合 SOP 与 DeepSeek Flash 审核，最终使用人工修订的 637 组偏好对完成 DPO。
- 在 RTX 3080 10GB 上完成 4-bit NF4 QLoRA 训练。

600 道合成题、同轮匿名模型裁判评分：

| 指标 | SFT | SFT+DPO |
|---|---:|---:|
| 综合得分 | 73.64 | 80.26 |
| 任务通过率 | 31.50% | 48.83% |
| 严重错误判定率 | 3.17% | 0.67% |

这些是离线模型裁判结果，不是人工金标准确率或真实业务解决率。双顺序比较存在争议题，部分业务也有退步，详见 [DPO报告](reports/eval_test_600_sft_vs_dpo_user637_v1/DPO测试报告.md)。8 个多轮合成案例、16 个用户轮次的工作台测试采用文本断言和状态检查，与这组单轮分数分开看。

## 环境与模型

实测 Python 3.10、Windows、PyTorch 2.7.1+cu118、Transformers 5.3.0、TRL 0.29.1、PEFT 0.19.1。GPU 推理需要支持 bf16 的 CUDA 环境。

```powershell
git clone https://github.com/2chaochan/SupportAgent-Align.git
cd SupportAgent-Align
conda create -n support-align python=3.10 -y
conda activate support-align
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

基础模型可从 [Qwen 官方模型仓库](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)下载并保留原许可证。权重与适配器不随 Git 分发，需从本地归档恢复或自行训练：

```text
models/Qwen2.5-3B-Instruct/
outputs/qwen25_3b_sft_v1/final_adapter/
outputs/qwen25_3b_dpo_user637_v1/final_adapter/
```

DPO 已从 SFT 继续训练，推理时加载基础模型 + DPO 适配器，不再叠加 SFT 适配器。缺少权重也可先运行无 GPU 的单元测试。

## 本地客服工作台

在 `my_agent` 目录中启动。沿用交接文档中的 CUDA 推理环境，服务依赖 FastAPI 和 Uvicorn。

```powershell
conda activate rl_env
python -m uvicorn support_agent.app:create_app --factory --host 127.0.0.1 --port 8765
```

打开 [客服工作台](http://127.0.0.1:8765)。新会话默认用 DPO，可在首次发送前切换为 SFT。基础模型负责输出意图与回复方式，微调适配器负责生成回复。模型首次使用时加载，切换适配器时会重新加载。会话历史和状态保存在 `.cache/support_agent.sqlite3`。模型使用最近最多 12 个完整对话轮次，并按 3072 token 的输入预算裁剪。

服务提供中文问答、自助办理指引和必要追问。问答依赖本地微调模型与固定的 SOP 边界提示。实际业务进度请以购买平台为准。

### 多轮回归评测

```powershell
python -m support_agent.evaluate
python -m support_agent.evaluate --variant dpo --case delivery_followup
```

完整评测使用独立编写的合成对话，逐轮接入候选模型自己的前序回复。原 600 题单轮评测见 [DPO 测试报告](reports/eval_test_600_sft_vs_dpo_user637_v1/DPO测试报告.md)。

运行结果保存在 `reports/agent_multiturn_v1/`。每次生成汇总和逐轮 JSONL，完整双模型运行会更新工作台的评测页。状态准确率检查意图和用例显式标注的回复方式。回复通过率由文本断言计算，覆盖用例中指定的措辞和行为。风险拦截统计原始生成触发规则并改用通用指引的轮次。评测建议在工作台空闲时运行，避免争用显存。

## 训练、数据与复现

```powershell
python -m unittest discover -s tests -v
python scripts/validate_reviewed_split.py
python scripts/train_reviewed_sft.py --output-dir outputs/sft_reproduction
python scripts/train_user_dpo.py --data data/processed/dpo_sop_pairs_v1/user_revised_637/train.jsonl --output-dir outputs/dpo_reproduction
python scripts/infer_finetuned.py --variant dpo --query "物流显示签收但没有收到怎么办？"
```

DPO 从已有 SFT 适配器初始化；若重训到新路径，应调整训练脚本的 SFT 路径配置。不要覆盖已归档运行目录。历史下载、冒烟和数据生成脚本可能依赖没有随 Git 发布的原始文件、本地路径或外部 API，并非一键复现入口。

- `support_agent/`：服务、对话状态、SQLite、前端及多轮评测。
- `scripts/`：清洗、训练、推理和评测脚本。
- `data/processed/sft_reviewed_v1/`：正式 SFT 拆分与审核溯源。
- `data/processed/dpo_sop_pairs_v1/user_revised_637/`：实际使用的人工修订训练文件。
- `data/processed/dpo_sop_pairs_v1/partial/`：修订前阶段数据，仅供溯源。
- `data/synthetic/ecommerce_sop_v1/source_snapshot/`：公开资料整理的 SOP 研究快照，不是实时平台规则。
- `reports/`：评测摘要及冻结题卡。详细 API 缓存、逐题大文件保留本地。
- [微调交接文档](微调项目交接.md)：完整本地归档的说明，其中引用的权重、API缓存和环境快照不全部随 Git 发布。

训练数据为合成内容，不冒充真实客户对话。历史 manifest 中的绝对路径仅作来源记录。API 密钥、原始下载语料、权重、检查点和会话数据库均未纳入 Git。

## Git 同步

首次推送后，本地 main 跟踪 origin/main。后续手动同步：

```powershell
powershell -File scripts/sync_github.ps1 -Message "Update agent and evaluation"
```

脚本暂存改动，先检查常见密钥、权重和文件大小，再提交与推送；不会后台自动上传。若远端有新提交，先查看差异并合并，不要强制推送。
