param(
    [int]$MaxSteps = 5,
    [string]$Model = "Qwen/Qwen3-1.7B"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = "C:\Users\nanhu\miniconda3\envs\rl_env\python.exe"
$Swift = "C:\Users\nanhu\miniconda3\envs\rl_env\Scripts\swift.exe"
$Dataset = Join-Path $ProjectRoot "data\smoke\sft_smoke.jsonl"
$OutputDir = Join-Path $ProjectRoot "outputs\smoke_sft"

if (-not (Test-Path -LiteralPath $Python)) { throw "rl_env Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Swift)) { throw "ms-swift CLI not found: $Swift" }

$env:CUDA_VISIBLE_DEVICES = "0"
$env:MODELSCOPE_CACHE = Join-Path $ProjectRoot ".cache\modelscope"
$env:HF_HOME = Join-Path $ProjectRoot ".cache\huggingface"
$env:TOKENIZERS_PARALLELISM = "false"

& $Python (Join-Path $ProjectRoot "scripts\validate_sft.py") $Dataset
if ($LASTEXITCODE -ne 0) { throw "Dataset validation failed." }

& $Swift sft `
    --model $Model `
    --tuner_type lora `
    --dataset $Dataset `
    --torch_dtype bfloat16 `
    --attn_impl sdpa `
    --quant_bits 4 `
    --quant_method bnb `
    --bnb_4bit_compute_dtype bfloat16 `
    --bnb_4bit_quant_type nf4 `
    --bnb_4bit_use_double_quant true `
    --target_modules all-linear `
    --lora_rank 8 `
    --lora_alpha 32 `
    --max_length 512 `
    --per_device_train_batch_size 1 `
    --per_device_eval_batch_size 1 `
    --gradient_accumulation_steps 4 `
    --gradient_checkpointing true `
    --learning_rate 1e-4 `
    --max_steps $MaxSteps `
    --warmup_ratio 0.05 `
    --split_dataset_ratio 0.2 `
    --eval_strategy steps `
    --eval_steps 2 `
    --save_strategy steps `
    --save_steps $MaxSteps `
    --save_total_limit 1 `
    --logging_steps 1 `
    --dataset_num_proc 1 `
    --dataloader_num_workers 0 `
    --loss_scale ignore_empty_think `
    --output_dir $OutputDir `
    --report_to none `
    --seed 42 `
    --data_seed 42

if ($LASTEXITCODE -ne 0) { throw "Smoke SFT failed with exit code $LASTEXITCODE" }

