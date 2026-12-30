#!/bin/bash
# Configure or teardown ConnectX-7 hardware NIC hairpin forwarding on a 4x DGX Spark ring
# to enable direct 1-hop opposite-rank RoCE v2 RDMA (DSGB10_RING_DIRECT=3 + DSGB10_RING_RSBAL=1)
# at ~2.3 us 2-hop latency, 13.0 GB/s per domain, and 0% CPU relay overhead.
#
# Architecture:
#   1. Sender NIC RDMA-TX steering (cx7_tx_tag, MLX5DV_FLOW_TABLE_TYPE_RDMA_TX) tags outgoing
#      opposite-rank RoCE v2 packets (UDP/4791 -> opposite rank IP) with EtherType 0x88b5.
#   2. Transit NIC bypasses RDMA RX steering (non-0x0800), matches `tc flower skip_sw protocol 0x88b5`,
#      restores EtherType 0x0800 + rewrites L2 MACs in ASIC hardware, and redirects via the
#      8192-deep ConnectX-7 hardware hairpin queue out the sibling port (0 software packets).
#   3. Receiver NIC gets standard 0x0800 RoCE v2 packets directly into its opposite-rank QP.
#
# Prerequisites:
#   - Generate hairpin.conf via: bash networking/generate-hairpin-conf.sh ./fleet.conf
#   - Compile cx7_tx_tag via:    gcc -O2 -Wall cx7_tx_tag.c -o cx7_tx_tag -libverbs -lmlx5
#
# Usage (WITH sudo on EACH of the 4 Sparks):
#   sudo bash setup-nic-hairpin.sh up
#   sudo bash setup-nic-hairpin.sh status
#   sudo bash setup-nic-hairpin.sh down
#   bash setup-nic-hairpin.sh print-routes [HOST]   # the opposite-rank routes, as ip commands
#   bash setup-nic-hairpin.sh print-check           # commands that fail unless hairpin is up (run as root)

set -euo pipefail

ACTION="${1:-}"
HOST="$(hostname -s)"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONF_FILE="${HAIRPIN_CONF:-$SCRIPT_DIR/hairpin.conf}"
TX_TAG_BIN="${TX_TAG_BIN:-$SCRIPT_DIR/cx7_tx_tag}"
PID_FILE="/run/cx7_tx_tag.pid"
LOG_FILE="/run/cx7_tx_tag.log"

if [ ! -f "$CONF_FILE" ]; then
  echo "[$HOST] ERROR: $CONF_FILE not found."
  echo "Run: bash networking/generate-hairpin-conf.sh ./fleet.conf"
  exit 1
fi

# shellcheck disable=SC1090
source "$CONF_FILE"

add_hairpin_pair() {
  local in_dev="$1" out_dev="$2" new_smac="$3" new_dmac="$4"
  tc qdisc replace dev "$in_dev" ingress 2>/dev/null || true
  tc qdisc replace dev "$out_dev" ingress 2>/dev/null || true
  ethtool -K "$in_dev" hw-tc-offload on >/dev/null
  ethtool -K "$out_dev" hw-tc-offload on >/dev/null
  # Match TX-tagged 0x88b5 packets, restore IPv4 EtherType 0x0800 + rewrite L2 MACs, hairpin in ASIC
  tc filter add dev "$in_dev" ingress protocol 0x88b5 pref 100 flower skip_sw \
    action pedit ex munge eth type set 0x0800 munge eth dst set "$new_dmac" munge eth src set "$new_smac" pipe \
    action mirred egress redirect dev "$out_dev"
}

bump_hairpin_queues() {
  local reloaded=0
  for pci in pci/0000:01:00.0 pci/0000:01:00.1 pci/0002:01:00.0 pci/0002:01:00.1; do
    cur=$(devlink dev param show "$pci" name hairpin_queue_size 2>/dev/null \
      | awk '/value/{for(i=1;i<=NF;i++) if($i=="value"){print $(i+1); exit}}' || echo "")
    if [ -n "$cur" ] && [ "$cur" -lt 8192 ] 2>/dev/null; then
      echo "[$HOST] Setting $pci hairpin_queue_size=8192 (was $cur) and reiniting driver..."
      devlink dev param set "$pci" name hairpin_queue_size value 8192 cmode driverinit
      devlink dev reload "$pci" action driver_reinit
      reloaded=1
    fi
  done
  if [ "$reloaded" -eq 1 ]; then
    echo "[$HOST] Waiting for all 4 ring interfaces to regain carrier + IPv4..."
    # The address comes back before the carrier does, and until the link is up the kernel refuses
    # `ip route replace ... via <peer>` ("Nexthop has invalid gateway"), which stops `up` before the tc
    # hairpin filters and the TX tagger: the opposite-rank QPs then die with "transport retry counter
    # exceeded". Wait for both, and on the peer's side of each cable too (it may be rebooting as well).
    for _ in $(seq 1 120); do
      ok=1
      for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
        [ "$(cat "/sys/class/net/$dev/carrier" 2>/dev/null)" = 1 ] || ok=0
        ip -4 addr show dev "$dev" | grep -q "inet " || ok=0
      done
      [ "$ok" -eq 1 ] && break
      sleep 0.5
    done
    [ "$ok" -eq 1 ] || { echo "[$HOST] ring interfaces still without carrier + IPv4 after 60 s"; exit 3; }
  fi
}

stop_tx_tag() {
  if [ -f "$PID_FILE" ]; then
    kill "$(cat "$PID_FILE")" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  pkill -x cx7_tx_tag 2>/dev/null || true
}

start_tx_tag() {
  stop_tx_tag
  if [ ! -x "$TX_TAG_BIN" ]; then
    echo "[$HOST] ERROR: $TX_TAG_BIN missing; compile cx7_tx_tag.c first"
    exit 1
  fi
  nohup "$TX_TAG_BIN" "$@" >"$LOG_FILE" 2>&1 </dev/null &
  echo $! > "$PID_FILE"
  sleep 0.3
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "[$HOST] ERROR: cx7_tx_tag failed to start:"
    cat "$LOG_FILE"
    exit 1
  fi
  cat "$LOG_FILE"
}

# The opposite-rank host routes hairpin needs on HOST, one "dst via dev src" per line. Another stack on
# the same Sparks may route these addresses its own way: start.sh re-applies them before every launch.
routes_for() {
  case "$1" in
    "$R0_HOST")  # Rank 0 <-> Rank 2 (D0 via R1, D1 via R3)
      echo "$R2_D0_F1_IP $R1_D0_F1_IP $D0_F0 $R0_D0_F0_IP"
      echo "$R2_D1_F0_IP $R3_D1_F0_IP $D1_F1 $R0_D1_F1_IP" ;;
    "$R1_HOST")  # Rank 1 <-> Rank 3 (D0 via R2, D1 via R0)
      echo "$R3_D0_F1_IP $R2_D0_F1_IP $D0_F0 $R1_D0_F0_IP"
      echo "$R3_D1_F0_IP $R0_D1_F0_IP $D1_F1 $R1_D1_F1_IP" ;;
    "$R2_HOST")  # Rank 2 <-> Rank 0 (D0 via R1, D1 via R3)
      echo "$R0_D0_F0_IP $R1_D0_F0_IP $D0_F1 $R2_D0_F1_IP"
      echo "$R0_D1_F1_IP $R3_D1_F1_IP $D1_F0 $R2_D1_F0_IP" ;;
    "$R3_HOST")  # Rank 3 <-> Rank 1 (D0 via R2, D1 via R0)
      echo "$R1_D0_F0_IP $R2_D0_F0_IP $D0_F1 $R3_D0_F1_IP"
      echo "$R1_D1_F1_IP $R0_D1_F1_IP $D1_F0 $R3_D1_F0_IP" ;;
  esac
}

route_commands() {  # host -> the ip commands that set its routes
  routes_for "$1" | while read -r dst via dev src; do
    echo "ip route replace $dst/32 via $via dev $dev src $src"
  done
}

# Shell commands that exit 1, saying what is missing, unless `up` has completed on the node that runs them:
# the TX tagger, and the two transit filters in the ASIC. start.sh runs them on every node before a launch.
check_commands() {
  cat <<EOF
bad=""
pgrep -x cx7_tx_tag >/dev/null || bad="cx7_tx_tag is not running; "
n=0
for dev in $D0_F0 $D0_F1 $D1_F0 $D1_F1; do
  if tc filter show dev "\$dev" ingress pref 100 2>/dev/null | grep -qw in_hw; then n=\$((n + 1)); fi
done
[ "\$n" -eq 2 ] || bad="\${bad}\$n of 2 tc hairpin filters in hardware; "
[ -z "\$bad" ] || { echo "hairpin is down: \${bad%; }"; exit 1; }
EOF
}

clear_tc() {
  for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
    tc filter del dev "$dev" ingress pref 100 2>/dev/null || true
  done
}

case "$ACTION" in
  up)
    if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo"; exit 1; fi
    sysctl -qw net.ipv4.ip_forward=1
    sysctl -qw net.ipv4.conf.all.rp_filter=0
    sysctl -qw net.ipv4.conf.default.rp_filter=0
    for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
      sysctl -qw "net.ipv4.conf.${dev}.rp_filter=0"
    done
    bump_hairpin_queues
    clear_tc
    route_commands "$HOST" | sh -e
    if [ "$HOST" = "$R0_HOST" ]; then
      # Rank 0 <-> Rank 2 (D0 via R1, D1 via R3); Rank 0 hairpins R1 <-> R3 on D1
      add_hairpin_pair "$D1_F0" "$D1_F1" "$R0_D1_F1_MAC" "$R3_D1_F0_MAC"
      add_hairpin_pair "$D1_F1" "$D1_F0" "$R0_D1_F0_MAC" "$R1_D1_F1_MAC"
      start_tx_tag "${IB_D0_F0}:${R2_D0_F1_IP}" "${IB_D1_F1}:${R2_D1_F0_IP}"
    elif [ "$HOST" = "$R1_HOST" ]; then
      # Rank 1 <-> Rank 3 (D0 via R2, D1 via R0); Rank 1 hairpins R0 <-> R2 on D0
      add_hairpin_pair "$D0_F1" "$D0_F0" "$R1_D0_F0_MAC" "$R2_D0_F1_MAC"
      add_hairpin_pair "$D0_F0" "$D0_F1" "$R1_D0_F1_MAC" "$R0_D0_F0_MAC"
      start_tx_tag "${IB_D0_F0}:${R3_D0_F1_IP}" "${IB_D1_F1}:${R3_D1_F0_IP}"
    elif [ "$HOST" = "$R2_HOST" ]; then
      # Rank 2 <-> Rank 0 (D0 via R1, D1 via R3); Rank 2 hairpins R1 <-> R3 on D0
      add_hairpin_pair "$D0_F1" "$D0_F0" "$R2_D0_F0_MAC" "$R3_D0_F1_MAC"
      add_hairpin_pair "$D0_F0" "$D0_F1" "$R2_D0_F1_MAC" "$R1_D0_F0_MAC"
      start_tx_tag "${IB_D0_F1}:${R0_D0_F0_IP}" "${IB_D1_F0}:${R0_D1_F1_IP}"
    elif [ "$HOST" = "$R3_HOST" ]; then
      # Rank 3 <-> Rank 1 (D0 via R2, D1 via R0); Rank 3 hairpins R0 <-> R2 on D1
      add_hairpin_pair "$D1_F0" "$D1_F1" "$R3_D1_F1_MAC" "$R2_D1_F0_MAC"
      add_hairpin_pair "$D1_F1" "$D1_F0" "$R3_D1_F0_MAC" "$R0_D1_F1_MAC"
      start_tx_tag "${IB_D0_F1}:${R1_D0_F0_IP}" "${IB_D1_F0}:${R1_D1_F1_IP}"
    else
      echo "Unknown host: $HOST (expected one of: $R0_HOST $R1_HOST $R2_HOST $R3_HOST)"
      exit 2
    fi
    echo "[$HOST] Hardware ConnectX-7 hairpin UP"
    ;;
  down)
    if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo"; exit 1; fi
    stop_tx_tag
    clear_tc
    for ip in \
      "$R0_D0_F0_IP" "$R0_D1_F1_IP" "$R1_D0_F0_IP" "$R1_D1_F1_IP" \
      "$R2_D0_F1_IP" "$R2_D1_F0_IP" "$R3_D0_F1_IP" "$R3_D1_F0_IP"; do
      ip route del "${ip}/32" 2>/dev/null || true
    done
    echo "[$HOST] Hardware ConnectX-7 hairpin rules, TX tagger, and host routes removed"
    ;;
  print-routes)  # no root: what `up` and start.sh run on ${2:-this host}
    route_commands "${2:-$HOST}"
    ;;
  print-check)  # no root: what start.sh runs on every node
    check_commands
    ;;
  status)
    echo "=== [$HOST] cx7_tx_tag daemon ==="
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "running (pid $(cat "$PID_FILE"))"
      cat "$LOG_FILE" 2>/dev/null || true
    else
      echo "NOT running"
    fi
    echo "=== [$HOST] Hardware tc flower hairpin filters ==="
    for dev in "$D0_F0" "$D0_F1" "$D1_F0" "$D1_F1"; do
      out=$(tc -s filter show dev "$dev" ingress 2>/dev/null || true)
      if [ -n "$out" ]; then
        echo "--- $dev ---"
        echo "$out" | grep -E "eth_type|in_hw|pedit|mirred|Sent "
      fi
    done
    echo "=== [$HOST] opposite-rank routes ==="
    ip -4 route show | grep " via " || true
    echo "=== [$HOST] hairpin_queue_size ==="
    for pci in pci/0000:01:00.0 pci/0000:01:00.1 pci/0002:01:00.0 pci/0002:01:00.1; do
      echo -n "$pci: "
      devlink dev param show "$pci" name hairpin_queue_size 2>/dev/null \
        | awk '/value/{for(i=1;i<=NF;i++) if($i=="value"){print $(i+1); exit}}'
    done
    ;;
  *)
    echo "Usage: sudo bash $0 {up|down|status} | bash $0 {print-routes [HOST]|print-check}"
    exit 2
    ;;
esac
