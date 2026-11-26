param(
    [Parameter(Mandatory = $true)]
    [string]$SftAdapter,
    [string]$Model = "Qwen/Qwen3-1.7B",
    [int]$Epochs = 1
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Swift = "C:\Users\nanhu\miniconda3\envs\rl_env\Scripts\swift.exe"
$TrainData = Join-Path $ProjectRoot "data\teaching_ecommerce_v1\preference\train.jsonl"
$ValData = Join-Path $ProjectRoot "data\teaching_ecommerce_v1\preference\val.jsonl"
$OutputDir = Join-Path $ProjectRoot "outputs\teaching_dpo_v1"
$ResolvedAdapter = (Resolve-Path -LiteralPath $SftAdapter).Path

if (-not (Test-Path -LiteralPath $Swift)) { throw "ms-swift CLI not found: $Swift" }

$env:CUDA_VISIBLE_DEVICES = "0"
$env:MODELSCOPE_CACHE = Join-Path $ProjectRoot ".cache\modelscope"
$env:HF_HOME = Join-Path $ProjectRoot ".cache\huggingface"
$env:TOKENIZERS_PARALLELISM = "false"

& $Swift rlhf `
    --rlhf_type dpo `
    --model $Model `
    --adapters $ResolvedAdapter `
    --ref_adapters $ResolvedAdapter `
    --tuner_type lora `
    --dataset $TrainData `
    --val_dataset $ValData `
    --split_dataset_ratio 0 `
    --torch_dtype bfloat16 `
    --attn_impl sdpa `
    --quant_bits 4 `
    --quant_method bnb `
    --bnb_4bit_compute_dtype bfloat16 `
    --bnb_4bit_quant_type nf4 `
    --bnb_4bit_use_double_quant true `
    --max_length 512 `
    --num_train_epochs $Epochs `
    --per_device_train_batch_size 1 `
    --per_device_eval_batch_size 1 `
    --gradient_accumulation_steps 8 `
    --gradient_checkpointing true `
    --learning_rate 5e-5 `
    --beta 0.1 `
    --rpo_alpha 0.1 `
    --warmup_ratio 0.05 `
    --eval_strategy steps `
    --eval_steps 25 `
    --save_strategy steps `
    --save_steps 25 `
    --save_total_limit 2 `
    --logging_steps 5 `
    --dataset_num_proc 1 `
    --dataloader_num_workers 0 `
    --output_dir $OutputDir `
    --report_to none `
    --seed 42 `
    --data_seed 42

if ($LASTEXITCODE -ne 0) { throw "Teaching DPO failed with exit code $LASTEXITCODE" }

