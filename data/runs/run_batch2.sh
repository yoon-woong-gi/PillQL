#!/bin/zsh
# 2차 리뷰 대응 실험: 같은 버전·같은 조건의 비용 비교 + D11 strict 전체 재실행
cd /Users/yoon/snu/BKMS1/PillQL
python3 scripts/cold_cache.py seed
PILLQL_CACHE_DIR=data/cache_cold python3 -u scripts/run_query.py -q Q1 --no-prefilter --name v6_cold_dedupe_only > data/runs/v6_cold_dedupe_only.log 2>&1
python3 scripts/cold_cache.py seed
PILLQL_CACHE_DIR=data/cache_cold python3 -u scripts/run_query.py -q Q1 --name v6_cold_prefilter80 > data/runs/v6_cold_prefilter80.log 2>&1
[ -d data/runs/final ] && mv data/runs/final data/runs/final_v5_route_standin && mv data/runs/final.log data/runs/final_v5_route_standin.log
python3 -u scripts/run_query.py --name final > data/runs/final.log 2>&1
python3 -u scripts/run_query.py --route-policy strict --name final_d11_strict > data/runs/final_d11_strict.log 2>&1
echo BATCH_DONE
