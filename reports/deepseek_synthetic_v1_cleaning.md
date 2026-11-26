# DeepSeek 电商 SFT 数据清洗记录（v1）

## 结论

本轮按“保守隔离、不静默改写业务事实”的原则处理了 1,000 条合成客服数据：

- 高置信 SFT 候选：9 条
- 需要有效 SOP 或人工核验：991 条
- 结构性拒绝：0 条

这批数据的 JSON 结构、必填字段和唯一性整体良好；主要风险不是格式，而是生成回答中存在未经证实的平台规则、订单或后台状态、客服代执行动作、退款赔付承诺、责任归属、具体时限与金额等内容。因此，`synthetic_sft_review.jsonl` 不是废数据，而是后续 SOP 对齐与改写的主要原料。

`synthetic_sft_ready.jsonl` 仅包含经过规则过滤并逐条人工复核的低风险候选。它只有 9 条，不足以单独训练，只适合用于格式联调或合并进后续经核验的数据集。

## 清洗策略

1. 以 UTF-8 JSONL 读取原始文件，校验 JSON、必填字段、文本长度和常见 PII。
2. 按问题与答案内容生成稳定 `source_id`，检测完全重复与场景内近重复。
3. 统一转换为 ms-swift 可用的 `messages` 格式，并保留原始元数据和源行号。
4. 对以下风险进行分流：
   - 假装已经或将要查询、联系、催促、退款、补发、登记等；
   - 声称仓库、物流、售后或安装人员必然执行某动作；
   - 未经核验的平台规则、资格判定、责任归属、库存和订单状态；
   - 具体时间、金额、赔偿、绝对结果和敏感人群安全建议；
   - 食品退回等需要额外安全核验的流程。
5. 对规则未命中的 56 条逐条人工复核，仅批准 9 条不依赖平台专属事实的回答；其余 47 条标记为 `manual_semantic_review_required`。
6. 不自动改写答案，避免把未经授权的“修正”重新当成业务真相。

## 输出文件

- `synthetic_sft_ready.jsonl`：9 条高置信候选；每条含 `messages`、`metadata` 和 `audit`。
- `synthetic_sft_review.jsonl`：991 条待核验样本；`audit.reasons` 给出一个或多个分流原因。
- `synthetic_sft_rejected.jsonl`：本次为空。
- `synthetic_sft_cleaning_report.json`：完整计数、场景分布、风险原因与输出信息。
- `manual_review_decisions.json`：人工批准的 `source_id` 及理由。

## 复现命令

在 `H:\Files\电商客服偏好对齐\my_agent` 执行：

```powershell
& 'C:\Users\nanhu\miniconda3\envs\rl_env\python.exe' `
  '.\scripts\clean_synthetic_sft.py' `
  --input 'H:\Files\智能客服项目\ecom_sft_generator\ecom_sft_generator\raw_data\sft_ecommerce_data.jsonl' `
  --output-dir '.\data\cleaned\deepseek_synthetic_v1' `
  --sops-py 'H:\Files\智能客服项目\ecom_sft_generator\ecom_sft_generator\scripts_generate\sops.py' `
  --manual-decisions '.\data\cleaned\deepseek_synthetic_v1\manual_review_decisions.json'
```

注意：`sops.py` 在本轮只用于检查场景名是否存在，并未被视为权威业务真相。

## 校验结果

- 原始记录：1,000
- JSON/必填字段有效：1,000
- 唯一来源 ID：1,000
- ready/review/rejected 交叉重复：0
- ready 与人工批准 ID 完全一致：是
- 原始文件未被覆盖

SHA-256：

- 原始数据：`C47938016ED1EDEDD0517868C9C00AA23DDCF57D7F76306E8F13F909D50F003E`
- ready：`4E77927C6EC9117DF79E1975098357D305D22432B89601E387C2A1D2CDAD21A2`
- review：`3A78364A4C5935453C95B4D54A1CB6037F52B22A270EDCF4FF7B3B59601B59B2`

## 下一阶段建议

不要现在就把 991 条 review 随机切成训练集和测试集。应先把有效业务 SOP 整理成可检索、可引用的规则表，再按 `audit.reasons` 优先核验：

1. `tool_action_claim`：改成条件式步骤或明确转人工，不假装已经操作。
2. `policy_eligibility_decision`、`unsupported_business_policy`：逐条绑定 SOP 条款后决定保留、改写或删除。
3. 金额、时效、赔付、责任与敏感安全问题：进行双人抽检。
4. 形成经核验的 gold test；不要用同一个生成模型产出的样本同时充当训练集和最终测试集。
