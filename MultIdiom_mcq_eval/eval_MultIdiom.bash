#!/bin/bash

#SBATCH --job-name=multidiom        # Job name
#SBATCH --error=logs/%j%x.err       # error file
#SBATCH --output=logs/%j%x.out      # output log file
#SBATCH --nodes=1                   # Run all processes on a single node    
#SBATCH --ntasks=1                  # Run on a single CPU
#SBATCH --mem=40G                   # Total RAM to be used
#SBATCH --cpus-per-task=8           # Number of CPU cores
#SBATCH --gres=gpu:1                # Number of GPUs (per node)
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos                   
#SBATCH --time=12:00:00             # Specify the time needed for your experiment


echo "Starting MultIdiom Evaluation......................."

export n_fewshot=0

# Uncomment to add your HF token and wandb api key
#export WANDB_API_KEY="add yours"
#export HF_TOKEN="add yours"

## Create results folder if it does not exist
mkdir -p results
mkdir -p logs

# Models to evaluate
MODELS=(
  "Qwen/Qwen3-4B-Instruct-2507"
  "meta-llama/Llama-3.1-8B-Instruct"
)

# MultIdiom configs
# default:      Figurative + Literal, Sentence + Dialogue (full benchmark)
# reasoning:    Figurative only, with meaning hint
# memorization: Figurative only, no context
# bias:         ISO split, binary A/B choice
CONFIGS=("default" "reasoning" "memorization" "bias")

for MODEL in "${MODELS[@]}"; do
  MODEL_NAME=$(echo $MODEL | cut -d'/' -f2)
  export MODEL_NAME

  echo ""
  echo "========================================"
  echo "MODEL: $MODEL"
  echo "========================================"

  for CONFIG in "${CONFIGS[@]}"; do
    echo ""
    echo "======== Config: $CONFIG ========"

    # Set task name based on config
    if [[ "$CONFIG" == "default" ]]; then
      TASK_NAME="MultIdiom"
    else
      TASK_NAME="MultIdiom_${CONFIG}"
    fi

    OUTPUT_PATH_BASE="results/MultIdiom/${CONFIG}/${MODEL_NAME}"

    # Check if there is already a directory for the model config, if there is, skip
    if [ -d "$OUTPUT_PATH_BASE" ]; then
      echo "Results exist for $CONFIG, skipping..."
      continue
    fi

    echo "Task: $TASK_NAME"
    echo "Output: $OUTPUT_PATH_BASE"
    mkdir -p "$OUTPUT_PATH_BASE"

    CMD="lm_eval \
      --model hf \
      --model_args pretrained=$MODEL,trust_remote_code=true,parallelize=True \
      --tasks $TASK_NAME \
      --batch_size auto \
      --output_path $OUTPUT_PATH_BASE \
      --include_path lm-evaluation-harness/lm_eval/tasks/ \
      --num_fewshot $n_fewshot \
      --log_samples \
      --wandb_args project=MultIdiom,name=${MODEL_NAME}_${CONFIG},group=${CONFIG} \
      --write_out \
      --gen_kwargs do_sample=False"

    # Add --apply_chat_template if the model name contains "Instruct", "chat", or "it"
    if [[ "$MODEL_NAME" =~ [Ii]nstruct|[Cc]hat|[Ii][Tt] ]]; then
      echo "Applying chat template"
      CMD="$CMD --apply_chat_template"
    fi

    echo ""
    echo "Running command:"
    echo "$CMD"
    echo ""

    # Execute the command
    eval $CMD

    echo ""
    echo "Completed: $CONFIG for $MODEL_NAME"
    echo "----------------------------------------"
  done
done

echo ""
echo "========================================"
echo "MultIdiom Evaluation Complete!"
echo "========================================"
echo ""
echo "Results saved in: results/MultIdiom/<config>/<model>/"
