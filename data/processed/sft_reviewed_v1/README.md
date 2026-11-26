# 已审核SFT划分

用户确认审核通过，训练内容保持不变。

- train.jsonl：4800条
- validation.jsonl：600条
- test.jsonl：600条

各文件仅含messages；对应manifest保留用户审核结论、来源、分组ID。历史自动复查和原始来源audit保留，不冒充当时已经人工审核。

训练仅使用train；validation用于选模型，test保留到训练与选择结束。相似组不跨集合，具体规则和限制见split_report.json。
