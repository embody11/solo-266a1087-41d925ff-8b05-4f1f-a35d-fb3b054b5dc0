#!/usr/bin/env bash
# End-to-end demo for the single-process buffer pool API.
#
# Assumes the service is reachable at ${BASE_URL} (default http://localhost:8000).
# Start it with:  docker compose up --build
#
# The demo walks through:
#   1. write -> read (revision vs flushed_revision) -> flush
#   2. slow disk: a flush in progress does not block a same-page rewrite,
#      and other cached pages keep working
#   3. failing disk: flush fails explicitly and page replacement (eviction
#      flush) fails with 503 while the victim's modification is preserved
#   4. bitmap slot claims: atomic all-or-nothing groups, concurrent claims
#      (overlap -> exactly one winner), cold-page conflicts answered without
#      eviction/flush, and eviction-flush failure failing the claim
#   5. recovery after a restart reads the last flushed revision only
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
ID="demo-$$"

need() { command -v "$1" >/dev/null 2>&1 || { echo "missing dependency: $1" >&2; exit 1; }; }
need curl
need jq
need date
need base64
need od

req() { curl -sS -H 'Content-Type: application/json' "$@"; }
bar() { printf '\n=== %s ===\n' "$1"; }

bar "0. health"
req "$BASE_URL/health" | jq .

bar "1. write/read/flush: revision and flushed_revision"
P="p-$ID"
req -X PUT "$BASE_URL/pages/$P" -d '{"text":"revision-1"}' | jq .
echo "-- read before flush (dirty, flushed_revision=0):"
req "$BASE_URL/pages/$P" | jq '{revision, flushed_revision, dirty, text_utf8}'
echo "-- flush (only rev 1 is acknowledged as newly written):"
req -X POST "$BASE_URL/pages/$P/flush" | jq .
echo "-- flush again with nothing new (newly_flushed_revision=null):"
req -X POST "$BASE_URL/pages/$P/flush" | jq .
req -X PUT "$BASE_URL/pages/$P" -d '{"text":"revision-2"}' | jq .
echo "-- read after second write (revision=2, flushed_revision=1):"
req "$BASE_URL/pages/$P" | jq '{revision, flushed_revision, dirty, text_utf8}'

bar "2. SLOW DISK: same-page rewrite while flush is in progress"
req -X POST "$BASE_URL/admin/faults" -d '{"delay_seconds": 3}' | jq .
SLOW="slow-$ID"
req -X PUT "$BASE_URL/pages/$SLOW" -d '{"text":"slow-v1"}' >/dev/null
# Kick off a flush that will take ~3s, then immediately rewrite the same page.
req -X POST "$BASE_URL/pages/$SLOW/flush" >/tmp/flush-result.$$ &
FLUSH_PID=$!
sleep 1
echo "-- rewrite same page while flush still running (returns immediately):"
START=$(date +%s%N)
req -X PUT "$BASE_URL/pages/$SLOW" -d '{"text":"slow-v2"}' | jq .
END=$(date +%s%N)
echo "   rewrite returned in $(( (END - START) / 1000000 ))ms (flush itself takes ~3s)"
echo "-- another cached page remains readable meanwhile:"
req "$BASE_URL/pages/$P" | jq '{revision, flushed_revision, dirty}'
wait "$FLUSH_PID"
echo "-- flush response (acknowledges only rev 1; rev 2 still dirty):"
jq . /tmp/flush-result.$$
rm -f /tmp/flush-result.$$
req "$BASE_URL/pages/$SLOW" | jq '{revision, flushed_revision, dirty, text_utf8}'
req -X POST "$BASE_URL/admin/faults" -d '{"delay_seconds": 0}' >/dev/null

bar "3. FAILING DISK: flush failure + page replacement failure"
req -X POST "$BASE_URL/admin/faults" -d '{"fail": true}' | jq .
echo "-- direct flush of a dirty page fails with HTTP 507, stays dirty:"
req -o /tmp/err.$$ -w "HTTP %{http_code}\n" -X POST "$BASE_URL/pages/$SLOW/flush"
jq . /tmp/err.$$
req "$BASE_URL/pages/$SLOW" | jq '{revision, flushed_revision, dirty}'
echo "-- fill the cache (size comes from BP_MAX_CACHED_PAGES, default 3):"
CAP=$(req "$BASE_URL/stats" | jq .max_cached_pages)
# Make every cached page dirty so eviction always needs a real disk write.
for pid in $(req "$BASE_URL/stats" | jq -r '.cached_page_ids[]'); do
  req -X PUT "$BASE_URL/pages/$pid" -d '{"text":"forced-dirty"}' >/dev/null
done
for i in $(seq 1 "$CAP"); do
  req -X PUT "$BASE_URL/pages/fill-$ID-$i" -d "{\"text\":\"fill-$i\"}" >/dev/null
done
echo "-- next write requires eviction; eviction flush fails -> HTTP 503:"
req -o /tmp/err.$$ -w "HTTP %{http_code}\n" -X PUT "$BASE_URL/pages/overflow-$ID" -d '{"text":"x"}'
jq . /tmp/err.$$
rm -f /tmp/err.$$
echo "-- cache is unchanged (victim modification preserved):"
req "$BASE_URL/stats" | jq '{cached_pages, dirty_pages, cached_page_ids}'
echo "-- restore disk health; the previously blocked write now succeeds:"
req -X POST "$BASE_URL/admin/faults" -d '{"fail": false}' >/dev/null
req -X PUT "$BASE_URL/pages/overflow-$ID" -d '{"text":"x"}' | jq .
req "$BASE_URL/stats" | jq '{cached_pages, cached_page_ids}'

bar "4. SLOT CLAIMS: atomic bitmap slot allocation"
BM="bitmap-$ID"
echo "-- create an all-zero bitmap page (slot 0 = LSB of byte 0; a 0 bit means free):"
req -X PUT "$BASE_URL/pages/$BM" -d '{"text":""}' | jq '{page_id, revision, dirty}'
echo "-- claim slots 0,1,2 atomically (all-or-nothing, revision +1, stays in memory):"
req -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[0,1,2]}' | jq .
echo "-- bitmap byte 0 is now 0x07:"
req "$BASE_URL/pages/$BM" | jq -r '.data_b64' | base64 -d | od -A n -t x1 | head -1
echo "-- group [2,3] conflicts on slot 2 -> HTTP 409, whole group rejected, occupied slots named:"
req -o /tmp/claim-err.$$ -w "HTTP %{http_code}\n" -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[2,3]}'
jq . /tmp/claim-err.$$
echo "-- revision and bitmap are unchanged (slot 3 was NOT set):"
req "$BASE_URL/pages/$BM" | jq '{revision, dirty}'
req "$BASE_URL/pages/$BM" | jq -r '.data_b64' | base64 -d | od -A n -t x1 | head -1

bar "4b. CONCURRENT CLAIMS on free slots: overlap -> exactly one winner"
echo "-- fire two overlapping claims [10,11,12] and [12,13,14] in parallel:"
req -w '\nHTTP %{http_code}\n' -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[10,11,12]}' >/tmp/claimA.$$ &
req -w '\nHTTP %{http_code}\n' -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[12,13,14]}' >/tmp/claimB.$$ &
wait
echo "-- exactly one succeeded (200); the loser was rejected naming slot 12 (409):"
cat /tmp/claimA.$$ /tmp/claimB.$$
echo "-- two disjoint claims [20,21] and [30,31] in parallel both succeed:"
req -w '\nHTTP %{http_code}\n' -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[20,21]}' >/tmp/claimC.$$ &
req -w '\nHTTP %{http_code}\n' -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[30,31]}' >/tmp/claimD.$$ &
wait
cat /tmp/claimC.$$ /tmp/claimD.$$
rm -f /tmp/claimA.$$ /tmp/claimB.$$ /tmp/claimC.$$ /tmp/claimD.$$

bar "4c. COLD bitmap page: conflict without eviction, eviction failure, cold success"
echo "-- flush the bitmap page so it can leave the cache:"
req -X POST "$BASE_URL/pages/$BM/flush" | jq '{newly_flushed_revision, dirty}'
CAP=$(req "$BASE_URL/stats" | jq .max_cached_pages)
echo "-- fill the cache ($CAP pages) with other pages; the bitmap page is evicted:"
for i in $(seq 1 "$CAP"); do
  req -X PUT "$BASE_URL/pages/coldfill-$ID-$i" -d "{\"text\":\"filler-$i\"}" >/dev/null
done
req "$BASE_URL/stats" | jq '{cached_page_ids}'
echo "-- the bitmap page is COLD now. Make every disk write fail:"
req -X POST "$BASE_URL/admin/faults" -d '{"fail": true}' | jq .
echo "-- a) conflicting claim [0] on the cold page -> HTTP 409 straight away,"
echo "   answered from the on-disk bitmap; no eviction and no flush were needed"
echo "   (both would have failed on the broken disk):"
req -o /tmp/claim-err.$$ -w "HTTP %{http_code}\n" -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[0]}'
jq . /tmp/claim-err.$$
echo "-- cache is untouched:"
req "$BASE_URL/stats" | jq '{cached_page_ids, dirty_pages}'
echo "-- b) claiming a FREE slot [40] needs room in the cache; the eviction flush"
echo "   fails -> HTTP 503, the claim is rejected, the on-disk bitmap is preserved:"
req -o /tmp/claim-err.$$ -w "HTTP %{http_code}\n" -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[40]}'
jq . /tmp/claim-err.$$
rm -f /tmp/claim-err.$$
echo "-- heal the disk and retry claim [40]: now it succeeds (page loaded, bit set in memory):"
req -X POST "$BASE_URL/admin/faults" -d '{"fail": false}' >/dev/null
req -X POST "$BASE_URL/pages/$BM/claim" -d '{"slots":[40]}' | jq .
echo "-- final bitmap (slots 0,1,2 + the 10..14 winner + 20,21 + 30,31 + 40):"
req "$BASE_URL/pages/$BM" | jq -r '.data_b64' | base64 -d | od -A n -t x1 | head -1

bar "5. RESTART recovery: only the last flushed revision comes back"
R="restart-$ID"
req -X PUT "$BASE_URL/pages/$R" -d '{"text":"v1"}' >/dev/null
req -X POST "$BASE_URL/pages/$R/flush" >/dev/null
req -X PUT "$BASE_URL/pages/$R" -d '{"text":"v2-flushed"}' >/dev/null
req -X POST "$BASE_URL/pages/$R/flush" >/dev/null
req -X PUT "$BASE_URL/pages/$R" -d '{"text":"v3-never-flushed"}' >/dev/null
echo "-- now restart the service, e.g.: docker compose restart bufferpool"
echo "-- then re-run:  curl -s $BASE_URL/pages/$R | jq"
echo "   expected: text_utf8=\"v2-flushed\", revision=2, flushed_revision=2"

bar "done"
