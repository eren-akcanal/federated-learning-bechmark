#!/bin/bash
set -euo pipefail

PYTHON="/home/biswas/miniforge3/envs/fl/bin/python"
SCRIPT_DIR="./slurm/scripts"
LOG_BASE="./slurm/logs"

mkdir -p "$SCRIPT_DIR" "$LOG_BASE"

# Base arguments that don't change
MODEL="simple-cnn"
DATASET="mnist"
ALG="fedadamw"
BATCH_SIZE=64
EPOCHS=10
N_PARTIES=10
RHO=0.9
COMM_ROUND=50
BETA=0.5
DATADIR="./data/"
LOGDIR="./logs/"
# LR=0.01
K=1000
GAMMA=0.8

## SET 1 Experiments
PARTITIONS=("homo" "noniid-labeldir" "iid-diff-quantity" "noniid-#label1" "noniid-#label2" "noniid-#label3" "homo")
PARTITIONS=("noniid-#label1" "noniid-#label2" "noniid-#label3")
NOISES=(0 0 0)

# PARTITIONS=("homo")
# NOISES=(0)



# LRS=(0.1 0.05 0.01 0.005 0.001 0.0005 0.0001)
LRS=(0.001)
SEEDS=(0 1 2 3 4)
# SEED=0



for SEED in "${SEEDS[@]}"; do

for LR in "${LRS[@]}"; do

for i in "${!PARTITIONS[@]}"; do
    PART="${PARTITIONS[$i]}"
    NOISE_VAL="${NOISES[$i]}"
    SEED_VAL="${SEED}"
    JOB_NAME="exp_${i}_${PART}"
    JOB_SCRIPT="${SCRIPT_DIR}/${JOB_NAME}.sbatch"
    JOB_LOG_DIR="${LOG_BASE}/${JOB_NAME}"
    mkdir -p "$JOB_LOG_DIR"

    cat <<EOF > "$JOB_SCRIPT"
#!/bin/bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --output=${JOB_LOG_DIR}/%j_out.txt
#SBATCH --error=${JOB_LOG_DIR}/%j_err.txt
#SBATCH --nodes=1
#SBATCH --account=master
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00

# If your cluster uses --gres instead of --gpus, replace "#SBATCH --gpus=1" with:

echo "Running ${JOB_NAME} (Job ID: \$SLURM_JOB_ID) on host \$(hostname)"
echo "Partition=${PART}, Noise=${NOISE_VAL}, LR=${LR}, Seed=${SEED_VAL}"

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
    --gamma="${GAMMA}" \\
    --init_seed="${SEED_VAL}"
EOF

    chmod +x "$JOB_SCRIPT"
    sbatch "$JOB_SCRIPT"
    sleep 1
done

done

done

echo "Submitted ${#LRS[@]} SLURM jobs."
