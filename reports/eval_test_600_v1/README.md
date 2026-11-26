# 600条测试集评测

入口：[测试对比报告](测试对比报告.md)、[逐题结果](逐题结果.md)、[待复核案例](待复核案例.md)。

基线为Qwen2.5-3B-Instruct，SFT为其4-bit QLoRA训练后final_adapter；两组均为4-bit NF4、贪心解码、max_new_tokens=256、batch_size=16。输入严格来自冻结test.jsonl，未使用参考答案评分或补训。

维度与权重、通过门槛、严重错误边界沿用50题验证校准的v2.1试用规则。`rubric_final.json`、`rubric_v2.json`、`rubric_v2_addendum.txt`逐字复制自验证试评。每题两个必要检查项由DeepSeek结合用户问题与SOP快照生成，在推理前冻结。测试题卡未经独立专家核验，因此本轮绝对通过率与编辑编写题卡的50题试评不能直接比较。

保留匿名评分、严重错误复核、双顺序比较的原始API响应、请求ID及token用量。匿名请求不包含模型身份；`candidate_mapping_private.json`仅本地解码用。初始batch4少量未完成输出归档在`initial_batch4_partial`，正式两组均从头用batch16重跑，不混用初始输出。

已知抽查争议：TEST-001题卡/裁判对平台渠道要求偏细，TEST-058可能把条件式建议判成确定权益承诺。原评分不改；相关题在`裁判抽查疑点.md`列出。自动评分不等于专家金标，也不等于真实业务自动解决率。

复现与断点续跑（在项目工作区，用rl_env Python）：

```powershell
python my_agent/scripts/evaluate_test_600.py prepare --workers 8
python my_agent/scripts/evaluate_test_600.py generate
python my_agent/scripts/evaluate_test_600.py score --workers 16
python my_agent/scripts/evaluate_test_600.py pairwise --workers 16
python my_agent/scripts/evaluate_test_600.py report
```

结果见`final_summary.json`；输入/模型/规则/输出哈希见`protocol.json`、`cards_frozen.json`、`experiment_manifest.json`。`independent_validation.json`检查来源、数量、算分和关键引文，不能证明语义判断正确。
