#!/bin/bash
set -euo pipefail

PYTHON="/home/biswas/miniforge3/envs/fl/bin/python"
SCRIPT_DIR="./slurm/scripts"
LOG_BASE="./slurm/logs"

mkdir -p "$SCRIPT_DIR" "$LOG_BASE"

MODEL="simple-cnn"
DATASET="cifar10"
ALG="fedadamw"
BATCH_SIZE=64
EPOCHS=10
N_PARTIES=10
RHO=0.9
COMM_ROUND=50
BETA=0.5
DATADIR="./data/"
LOGDIR="./logs/drift/no_eps_adamw/"
K=1000
SAMPLE=1.0
GAMMA=0.5

## SET 1 Experiments
# PARTITIONS=("homo" "noniid-labeldir" "iid-diff-quantity" "noniid-#label1" "noniid-#label2" "noniid-#label3" "homo")
# NOISES=(0 0 0 0 0 0 0.1)

PARTITIONS=("homo" "noniid-#label2")
NOISES=(0 0 0 0)

# PARTITIONS=("noniid-#label1" "noniid-#label2" "noniid-#label3")
# NOISES=(0 0 0)

# LRS=(0.005 0.001 0.0005)
LRS=(0.0001)
SEEDS=(0 1 2)
# SEEDS=(0)

# Declare associative array (map)
declare -A lr_map

# Populate the map
lr_map["fedmuon"]="0.01"
lr_map["fedmuonbc"]="0.001"
lr_map["fedadamw"]="0.001"
lr_map["fedsophia"]="0.0001"

NUM_SUBMITTED=0

# for LR in "${LRS[@]}"; do

LR=${lr_map[$ALG]}

for i in "${!PARTITIONS[@]}"; do
    PART="${PARTITIONS[$i]}"
    NOISE_VAL="${NOISES[$i]}"
    JOB_NAME="exp_${i}_${PART}_lr${LR}"
    JOB_SCRIPT="${SCRIPT_DIR}/${JOB_NAME}.sbatch"
    JOB_LOG_DIR="${LOG_BASE}/${JOB_NAME}"
    mkdir -p "$JOB_LOG_DIR"

    # Write the SLURM header once
    cat <<EOF > "$JOB_SCRIPT"
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --output=${JOB_LOG_DIR}/%j_out.txt
#SBATCH --error=${JOB_LOG_DIR}/%j_err.txt
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --account=math-454
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00

set -euo pipefail

echo "Running ${JOB_NAME} (Job ID: \$SLURM_JOB_ID) on host \$(hostname)"
echo "Partition=${PART}, Noise=${NOISE_VAL}, LR=${LR}"
echo "Seeds to run: ${SEEDS[*]}"

EOF

    # Append one experiment invocation per seed
    idx=0
    for SEED_VAL in "${SEEDS[@]}"; do
        cat <<EOF >> "$JOB_SCRIPT"
echo "=== Seed ${SEED_VAL} (run $((idx+1)) of ${#SEEDS[@]}) ==="
${PYTHON} experiments.py \\
    --model="${MODEL}" \\
    --dataset="${DATASET}" \\
    --alg="${ALG}" \\
    --lr="${LR}" \\
    --batch-size="${BATCH_SIZE}" \\
    --epochs="${EPOCHS}" \\
    --n_parties="${N_PARTIES}" \\
    --rho="${RHO}" \\
    --comm_round="${COMM_ROUND}" \\
    --partition="${PART}" \\
    --beta="${BETA}" \\
    --noise="${NOISE_VAL}" \\
    --device="cuda:0" \\
    --datadir="${DATADIR}" \\
    --logdir="${LOGDIR}" \\
    --K="${K}" \\
    --sample="${SAMPLE}" \\
    --gamma="${GAMMA}" \\
    --track_precond_drift 1 \\
    --init_seed="${SEED_VAL}"
echo "=== Seed ${SEED_VAL} finished ==="

EOF
        idx=$((idx+1))
    done

    chmod +x "$JOB_SCRIPT"
    sbatch "$JOB_SCRIPT"
    NUM_SUBMITTED=$((NUM_SUBMITTED+1))
    sleep 1
done
# done

echo "Submitted ${NUM_SUBMITTED} SLURM jobs (each running ${#SEEDS[@]} seeds sequentially)."