#!/usr/bin/env bash
# 实验队列：按顺序跑完所有剩余实验（串行，避免抢显存）
#
# 用法（远端）：
#     nohup bash tools/run_queue.sh > runs/queue.log 2>&1 &
#
# 设计原则：
#   1. 串行而非并行——每个实验都要独占 GPU 才能测准吞吐
#   2. 每步失败不中断后续（记录退出码，最后汇总）
#   3. 每步都有独立日志，便于回查

set -u
P=/public/home/zengzhicun/user/huanghaijun/projects/course_ctr_fcn_20261118
cd "$P" || exit 1
source /opt/dtk-26.04/env.sh 2>/dev/null

PY=/usr/local/bin/python3
LOG_DIR="$P/runs/queue_logs"
mkdir -p "$LOG_DIR"

step() {
    local name="$1"; shift
    echo ""
    echo "================================================================"
    echo "[$(date +%H:%M:%S)] 开始: $name"
    echo "================================================================"
    "$@" > "$LOG_DIR/${name}.log" 2>&1
    local rc=$?
    echo "[$(date +%H:%M:%S)] 结束: $name  退出码=$rc"
    echo "$name,$rc,$(date +%H:%M:%S)" >> "$LOG_DIR/_summary.csv"
    return 0   # 不因失败中断后续
}

echo "队列开始: $(date)" > "$LOG_DIR/_summary.csv"

# ---------- 1. LCA 5L 组剩余档（r025 已在跑，脚本会自动 skip 已完成的）----------
step lca_5L $PY -X utf8 tools/run_lca_scan.py \
    --group 5L --workdir . --gpu 0 --epochs 100

# ---------- 2. LCA 9L 组（4 档）----------
step lca_9L $PY -X utf8 tools/run_lca_scan.py \
    --group 9L --workdir . --gpu 0 --epochs 100

# ---------- 3. 其余数据集复现（各 1 种子）----------
step repro_ipinyou $PY -X utf8 tools/run_repro_multi.py \
    --dataset ipinyou --seeds 2025 --workdir . --epochs 100

step repro_kkbox $PY -X utf8 tools/run_repro_multi.py \
    --dataset kkbox --seeds 2025 --workdir . --epochs 100

# ---------- 4. BSW 消融（8 种子，验证改进是否可分辨）----------
# run_improved_driver.py 一次只跑一个 expid，所以分两次调用。
# 两个 expid 必须用**同一份 seed_list**，否则配对失效（driver 会自动复用）。
step bsw_base $PY -X utf8 tools/run_improved_driver.py \
    --configs code/configs --expid FCNv2_C_base \
    --workdir . --data-root data --out-subdir bsw_base \
    --epochs 100 --gpu 0 --model-root "$P/runs/bsw_ckpt/base/"

step bsw_b045 $PY -X utf8 tools/run_improved_driver.py \
    --configs code/configs --expid FCNv2_C_bsw_b045 \
    --workdir . --data-root data --out-subdir bsw_b045 \
    --epochs 100 --gpu 0 --model-root "$P/runs/bsw_ckpt/b045/"

echo ""
echo "================================================================"
echo "队列结束: $(date)"
echo "================================================================"
cat "$LOG_DIR/_summary.csv"
