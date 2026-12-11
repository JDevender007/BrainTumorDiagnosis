#!/bin/bash
# 13 single-run workers. Usage: bash parallel_queue13.sh <1..13>
cd /shared-docker/brain-tumor || exit 1
mkdir -p outputs
W=$1
LOG=outputs/queue_w${W}.log
echo "=== WORKER $W START $(date -u +%FT%TZ) ===" >> $LOG
run_and_eval () {
  local desc="$1"; local rundir="$2"; shift 2
  if [ -f "$rundir/training_result.json" ]; then
    echo ">>> SKIP (done) $desc" >> $LOG
  else
    echo ">>> RUN $desc $(date -u +%FT%TZ)" >> $LOG
    python3 -m experiments.run "$@" >> $LOG 2>&1
    echo "<<< DONE $desc rc=$? $(date -u +%FT%TZ)" >> $LOG
  fi
  if [ -f "$rundir/best.pt" ] && [ ! -f "$rundir/eval_official_test/metrics.json" ]; then
    python3 -m evaluation.evaluate --checkpoint "$rundir/best.pt" --config "$rundir/config_used.yaml" --split val >> $LOG 2>&1
    python3 -m evaluation.evaluate --checkpoint "$rundir/best.pt" --config "$rundir/config_used.yaml" --split official_test >> $LOG 2>&1
    echo "<<< EVAL DONE $rundir $(date -u +%FT%TZ)" >> $LOG
  fi
}
MT="configs/brisc_multitask.yaml"
BL="configs/brisc_baselines.yaml"
case "$W" in
  1) run_and_eval "concat s43" "outputs/runs/brisc_reliability_densenet121-concat_s43" --config $MT --seed 43 --fusion concat ;;
  2) run_and_eval "attention s43" "outputs/runs/brisc_reliability_densenet121-attention_s43" --config $MT --seed 43 --fusion attention ;;
  3) run_and_eval "cons s43" "outputs/runs/brisc_reliability_densenet121-reliability_cons0.5_s43" --config $MT --seed 43 --fusion reliability --consistency-weight 0.5 ;;
  4) run_and_eval "densenet-cls s43" "outputs/runs/brisc_baseline_cls-densenet121_s43" --config $BL --seed 43 --backbone densenet121 ;;
  5) run_and_eval "reliability s44" "outputs/runs/brisc_reliability_densenet121-reliability_s44" --config $MT --seed 44 --fusion reliability ;;
  6) run_and_eval "concat s44" "outputs/runs/brisc_reliability_densenet121-concat_s44" --config $MT --seed 44 --fusion concat ;;
  7) run_and_eval "attention s44" "outputs/runs/brisc_reliability_densenet121-attention_s44" --config $MT --seed 44 --fusion attention ;;
  8) run_and_eval "cons s44" "outputs/runs/brisc_reliability_densenet121-reliability_cons0.5_s44" --config $MT --seed 44 --fusion reliability --consistency-weight 0.5 ;;
  9) run_and_eval "densenet-cls s44" "outputs/runs/brisc_baseline_cls-densenet121_s44" --config $BL --seed 44 --backbone densenet121 ;;
  10) run_and_eval "resnet50-cls" "outputs/runs/brisc_baseline_cls-resnet50_s42" --config $BL --seed 42 --backbone resnet50 ;;
  11) run_and_eval "efficientnet-cls" "outputs/runs/brisc_baseline_cls-efficientnet_v2_s_s42" --config $BL --seed 42 --backbone efficientnet_v2_s ;;
  12) run_and_eval "convnext-cls" "outputs/runs/brisc_baseline_cls-convnext_tiny_s42" --config $BL --seed 42 --backbone convnext_tiny ;;
  13) run_and_eval "swin-cls" "outputs/runs/brisc_baseline_cls-swin_t_s42" --config $BL --seed 42 --backbone swin_t ;;
esac
echo "=== WORKER $W COMPLETE $(date -u +%FT%TZ) ===" >> $LOG
