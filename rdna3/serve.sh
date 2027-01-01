#!/usr/bin/env bash
# Serve a model with the freetoken-rdna3 image, on one card or two.
#
#   rdna3/serve.sh --model DIR [options] [-- extra ft serve flags]
#   rdna3/serve.sh NAME --model DIR    a fixed setup by its name (--list), with the same options
#   rdna3/serve.sh --check [--model DIR] [NAME] [options]
#                                      check this machine (driver, Docker, image, GPUs, host settings, the checkpoint) and
#                                      say what fits in its RAM; changes nothing
#   rdna3/serve.sh --list              the names: VRAM of each card, context, K/V pool, requests at once
#   rdna3/serve.sh --list-gpus         the GPUs, as HIP numbers them (index, PCI address, VRAM, model)
#   rdna3/ui.py                        the same choices on a local web page, with a monitor
#
# The settings come from rdna3/profiles, by the model, the cards, --agents and --ctx (docs/rdna3/profiles.md).
#
# options:
#   --model DIR        checkpoint directory (e.g. .../Qwen3.8-Flash-Next-NVFP4), mounted read-only, or a .gguf file
#   --gpus LIST        the card or the two cards to use, by HIP index, rank 0 (the larger one) first. Default: the two
#                      largest, or the only one
#   --agents N         N concurrent requests, each with room for --ctx tokens. Default: one on one card; on two, four that
#                      share one --ctx. Past 262,144 tokens in all the K/V goes to host RAM (docs/rdna3/long-context.md)
#   --ctx N            context length of one request (default: 131,072 tokens on one card, 262,144 on two)
#   --port N           HTTP port (default 1919): OpenAI-compatible API at http://HOST:N/v1
#   --host ADDR        bind address (default 127.0.0.1; 0.0.0.0 to serve your LAN)
#   --image REF        image to run (default freetoken-rdna3:latest, built with Dockerfile.rdna3)
#   --name NAME        container name (default freetoken-rdna3)
#   --served-name ID   model id the API reports (default qwen3.8-flash-next; qwen4-35b-a3b for a Qwen4-35B-A3B checkpoint)
#   --max-ram GIB      the most RAM the server may take, in GiB: refuses a setup that does not fit in it, limits the
#                      container to it and loads the experts one file at a time (a slower start; the parallel loader
#                      takes more for a moment than the server does afterwards). Less than usual leaves room for other
#                      programs; more (up to 6 GiB under the machine's RAM) is for a machine kept for the server.
#                      `--check --max-ram 64` says what fits
#   --memory SIZE      container RAM limit (default: the settings' MEMORY): a ceiling alone, a server that passes it is
#                      killed
#   --vision           accept image input: builds the vision tower on the first card, on both with Qwen4-35B-A3B (measured on two cards and on one:
#                      docs/rdna3/benchmarks.md); images are scaled down to 1024 tokens of 32x32 pixels (Mistral 5 Nano:
#                      3025 of 28x28, its own limit), `-- --image-max-tokens N` changes it
#   --low-ram          for a machine with ~64 GB of RAM and an EXL3 3.05 bpw checkpoint, with the K/V in VRAM: no RAM tier
#                      (a conversation pushed off the GPUs is read again when it comes back), the experts loaded one file
#                      at a time, the container limited to the machine's RAM minus 6 GiB; ~52 GiB locked on two cards,
#                      ~47 on one (docs/rdna3/limits.md)
#   --no-mtp           decode without the MTP draft head (it speeds up a request alone, and up to four at once on two
#                      cards; docs/rdna3/limits.md)
#   --hybrid           compute part of each decode step's expert misses on the CPU instead of copying them (off by
#                      default, NVFP4: +46 % on an RX 7900 XTX, +51 % on an XT, on the two +2 % for one request and +15 %
#                      with 4; EXL3: +5 % on an XTX, even on the two; docs/rdna3/cpu-experts.md)
#   --dry-run          print the docker command instead of running it
#
# Requests that send no temperature get 0.6 (`ft serve --default-temperature 0.6`; the checkpoint's generation_config
# says 1.0): `-- --default-temperature T` changes it.
#
# The kernel cache (JIT + autotune results) lives in a docker volume named after the image id, so it is built once
# per image. See docs/rdna3/getting-started.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER="$(command -v docker || echo docker)"
# where the machine is read from; tests/rdna3/test_serve_sh.py points these at a fake one
MEMINFO="${SERVE_SH_MEMINFO:-/proc/meminfo}" KFD_NODES="${SERVE_SH_KFD_NODES:-/sys/class/kfd/kfd/topology/nodes}"
KFD_DEV="${SERVE_SH_KFD_DEV:-/dev/kfd}"
image="freetoken-rdna3:latest" name="freetoken-rdna3" served="qwen3.8-flash-next" host=127.0.0.1 port=1919
model="" ctx="" agents="" gpus="" memory="" dry="" no_mtp="" hybrid="" low_ram="" max_ram="" profile="" check="" kind="" extra=() mm_args=(--text-model-only)

list_gpus() {  # "hip_index vram_bytes pci_address gfx_arch simd_count" per GPU, from the kernel's KFD topology (no GPU
  # context opened): HIP numbers the GPU nodes in topology order
  local i=0 n p loc dom mem s b simd gv
  [ -d "$KFD_NODES" ] || return 0
  for n in $(ls "$KFD_NODES" | sort -n); do
    case "$n" in *[!0-9]*) continue ;; esac
    n="$KFD_NODES/$n" p="$n/properties"
    simd=$(awk '/^simd_count/{print $2}' "$p")
    [ "$simd" = 0 ] && continue
    loc=$(awk '/^location_id/{print $2}' "$p"); dom=$(awk '/^domain/{print $2}' "$p"); mem=0
    gv=$(awk '/^gfx_target_version/{print $2}' "$p")
    for b in "$n"/mem_banks/*/properties; do s=$(awk '/^size_in_bytes/{print $2}' "$b"); [ "$s" -gt "$mem" ] && mem=$s; done
    printf '%s %s %04x:%02x:%02x.%x gfx%d%x%x %s\n' "$i" "$mem" "$dom" $((loc >> 8)) $(((loc >> 3) & 31)) $((loc & 7)) \
      $((gv / 10000)) $((gv / 100 % 100)) $((gv % 100)) "$simd"
    i=$((i + 1))
  done
}

pick_gpus() {  # the list_gpus lines the automatic choice may take: the cards of the gfx arch of the one with the most
  # compute units. An integrated GPU reports a share of the system's RAM as its memory (more than a 24 GB card), so
  # sorting on memory alone made it rank 0
  list_gpus | awk '{ l[NR] = $0; a[NR] = $4; if ($5 + 0 > m) { m = $5 + 0; best = $4 } }
                   END { for (i = 1; i <= NR; i++) if (a[i] == best) print l[i] }'
}

card_name() {  # $1 = one list_gpus line: its gfx arch, after the RX 7900 model when VRAM and compute units match one
  LC_ALL=C awk '{ g = int($2 / 1073741824 + 0.5); n = ""
    if ($4 == "gfx1100" && $5 == 192 && g == 24) n = "RX 7900 XTX "
    if ($4 == "gfx1100" && $5 == 168 && g == 20) n = "RX 7900 XT "
    if ($4 == "gfx1100" && $5 == 160 && g == 16) n = "RX 7900 GRE "
    print n $4 }' <<< "$1"
}

pval() {  # value of KEY $2 in profile file $1, without quotes or trailing comment (default $3)
  awk -F= -v k="$2" -v d="$3" '$1 == k { v = $2; sub(/[ \t]*#.*/, "", v); gsub(/"/, "", v); print v; f = 1; exit }
                                 END { if (!f) print d }' "$1"
}

pair_fits() {  # $1 = an ENTRY=pair profile: true if the machine's cards meet its VRAM_GIB in any order
  local r=0 m
  local -a need cards
  mapfile -t need < <(pval "$1" VRAM_GIB 0 | tr ' ' '\n' | sort -nr)
  mapfile -t cards < <(pick_gpus | sort -k2,2nr)
  [ "${#cards[@]}" -ge "${#need[@]}" ] || return 1
  for m in "${need[@]}"; do
    LC_ALL=C awk -v v="$(cut -d' ' -f2 <<< "${cards[$r]}")" -v m="$m" 'BEGIN { exit !(v >= m * 1073741824 * 0.97) }' || return 1
    r=$((r + 1))
  done
}

ckpt_kind() {  # $1 = checkpoint directory: nvfp4, nvfp4-35b (Qwen4-35B-A3B), exl3-<bits>, mistral5-nano
  # (Mistral consolidated params.json) or unknown, from its config.json (or params.json)
  local c b
  if [ ! -f "$1/config.json" ]; then
    if [ -f "$1/params.json" ] && [ -f "$1/consolidated.safetensors.index.json" ]; then echo mistral5-nano; fi
    return 0
  fi
  c="$(tr -d ' \t\n' < "$1/config.json")"
  if [[ "$c" == *'"quant_method":"exl3"'* ]]; then
    b="$(grep -o '"bits":[0-9.]*' <<< "$c" | head -1 | cut -d: -f2)"; echo "exl3-${b:-?}"
  elif [[ "$c" == *'"quant_algo":"NVFP4"'* ]]; then
    if [[ "$c" == *'"model_type":"qwen4_moe"'* ]]; then echo nvfp4-35b; else echo nvfp4; fi
  else echo unknown; fi
}

ckpt_label() { case "$1" in nvfp4) echo NVFP4 ;; nvfp4-35b) echo "Qwen4-35B-A3B NVFP4" ;; exl3-*) echo "EXL3 ${1#exl3-} bpw" ;; mistral5-nano) echo "Mistral 5 Nano" ;; *) echo "this checkpoint" ;; esac; }

# What a server locks in host RAM (all of it is locked), in GiB, right after its start: the experts and the processes
# (the measured totals of docs/rdna3/limits.md minus the RAM tier, plus 1.2 for what this build keeps in RAM beyond
# them: the input embedding, FREETOKEN_EMBED_HOST, and the PLE row cache; +1.18 measured on xtx-xt with NVFP4, +1.19
# on one card with EXL3), plus either the RAM tier (FREETOKEN_HOST_KV: 9.5 GiB on two cards, ~5 per 131,072 tokens on
# one) or, with the K/V in host RAM (FREETOKEN_QSA_KV_HOST), the K/V pool at 14,144 bytes per token and card; and the
# GatedDeltaNet states the profiles keep in RAM (FREETOKEN_GDN_SNAP_HOST: on two cards 20 of 108 MiB over the two,
# 2.2 GiB; NVFP4 3 x 262k: 94.9-95.2 GiB locked without them, 97.0-97.6 with; xtx-xt: 84.9-85.2 and 87.1-87.4; on one
# card 7 of 110 MiB, 0.8 GiB), which --low-ram leaves in VRAM. Within 2 GiB of the four measured layouts with the K/V
# in RAM (EXL3 3.05 bpw 4 x 262k and 1M, NVFP4 3 and 4 x 262k). One 262k conversation takes 262,500 tokens of pool
# (the decode's spare page included): 6.9 GiB on two cards. The states kept in RAM grow with the requests a server runs at
# once: three each and two of the prefix cache (linear_state_pool.py), so 7 for one request, 20 for four, 80 for sixteen.
# Qwen4-35B-A3B NVFP4 (nvfp4-35b): on two cards 30.5 GiB locked with a 262,528-token K/V pool in RAM, 47.0 with
# 1,050,048, 32.3 on xtx-xt with the K/V in VRAM; on one card 25.6 (xtx and xt, the whole of it: its split between
# the experts, the tier and the states was not measured, nor --low-ram). Its K/V takes 11,267 bytes per token and card, its RAM
# tier 7.3 GiB and its GatedDeltaNet states 1.2 GiB, which leaves 23.8 GiB for the experts and the processes in the
# three layouts.
ram_kv_bytes() {  # K/V in RAM: bytes per token and card of checkpoint $1 on $2 cards, measured on two
  local b
  case "$1" in nvfp4-35b) b=11267 ;; mistral5-nano) b=4096 ;; *) b=14144 ;; esac
  # the Qwen models have two K/V heads, one a card: one card holds both. Mistral's only one is on every card
  [ "$2" != 1 ] || [ "$1" = mistral5-nano ] || b=$((2 * b))
  echo "$b"
}
KV_IN_VRAM=262144  # the most tokens, all requests together, whose K/V stays in VRAM
vram_kv_bytes() {  # what a token of a pool in host RAM still takes on each of $2 cards: the attention's index and one
  # layer staged for the prefill (computed from kvcache/qsa_pool.py and sdsa_pool.py; 1.4M tokens more: +2.5 GiB measured)
  case "$1" in nvfp4-35b) echo $((716 + 2048 / $2)) ;; mistral5-nano) echo 1696 ;; *) echo $((844 + 2048 / $2)) ;; esac
}
ram_kv_extra() { case "$1" in mistral5-nano) echo 1 ;; *) echo 0 ;; esac; }      # measured host-mapped lock charge beyond the K/V's bytes
ram_tier_two() { case "$1" in nvfp4-35b) echo 7.3 ;; *) echo 9.5 ;; esac; }      # the RAM tier on two cards, GiB
ram_states() {  # the GatedDeltaNet states in RAM of checkpoint $1 on $2 cards at the default number of requests, GiB, and one more's
  case "$1:$2" in mistral5-nano:*) echo "0 0" ;; nvfp4-35b:2) echo "1.2 0.06" ;; nvfp4-35b:*) echo "0.8 0.06" ;; *:2) echo "2.2 0.11" ;; *) echo "0.8 0.11" ;; esac
}
ram_vision() { case "$1:$2" in nvfp4-35b:2) echo 3.1 ;; nvfp4-35b:*) echo 2.1 ;; nvfp4:*|exl3-*) echo 0.8 ;; mistral5-nano:*) echo 3.2 ;; *) echo 0 ;; esac; }
# --vision, checkpoint $1 on $2 cards: 47.0 -> 50.1 GiB locked with Qwen4-35B-A3B, a tower on each card, 51.6 -> 54.8 with Mistral 5 Nano (48.9 -> 52.0 on one card); for the
# others the tower's weights, pinned (docs/rdna3/options.md)
ram_core() {
  local c
  c="$(ram_core_text "$1" "$2")"
  if [ -n "$c" ] && [ "${mm_args[0]}" != --text-model-only ]; then
    c="$(LC_ALL=C awk -v c="$c" -v v="$(ram_vision "$2" "$1")" 'BEGIN { print c + v }')"
  fi
  echo "$c"
}
ram_core_text() {
  [ -z "${ram_core_given:-}" ] || { echo "$ram_core_given"; return 0; }  # ram_plan: measured or estimated by the caller
  case "$1:$2" in
    2:nvfp4-35b) echo 23.8 ;; 1:nvfp4-35b) echo 19.8 ;;
    2:nvfp4) echo 73.7 ;; 2:exl3-3.05) echo 51.7 ;;
    1:nvfp4) echo 69.2 ;; 1:exl3-3.05) echo 47.2 ;;
    2:mistral5-nano) echo 51.6 ;; 1:mistral5-nano) echo 48.9 ;;  # measured after /health (ram-locked.sh)
  esac
}
ram_awk() {  # $1 GPUs, $2 checkpoint, $3 awk statements that use locked(pool, tier, requests), then awk's -v options. The K/V pool in
  # host RAM and the RAM tier (FREETOKEN_HOST_KV_TOKENS) are in tokens, 0 without them. Unrounded: the verdicts and the
  # number of requests --check offers judge the same value, so what it offers is judged the same when asked for
  local g="$1" k="$2" do="$3" c st
  shift 3
  c="$(ram_core "$g" "$k")"
  [ -n "$c" ] || return 0
  st="$(ram_states "$k" "$g")"
  LC_ALL=C awk -v core="$c" -v g="$g" -v states="${st% *}" -v state="${st#* }" -v bytes="$(ram_kv_bytes "$k" "$g")" \
    -v two="$(ram_tier_two "$k")" -v more="$(ram_kv_extra "$k")" "$@" '
    function slots(n) { return 5 * n > 3 * n + 4 ? 5 * n : 3 * n + 4 }
    function locked(pool, tier, n) {
      if (pool > 0) return core + states + (slots(n) - slots(g == 2 ? 4 : 1)) * state + pool * bytes * g / 1073741824 + more
      if (tier == 0) return core  # --low-ram: the states stay in VRAM
      return core + states + (slots(n) - slots(g == 2 ? 4 : 1)) * state + (g == 2 ? two : 5 * tier / 131072)
    }
    function run(n) { return n > 1 || g == 2 ? (n > 4 ? n : 4) : 1 }  # what a server told to take n requests runs at once
    BEGIN { '"$do"' }'
}
ram_locked() {  # $1 GPUs, $2 checkpoint, $3 K/V pool in host RAM, $4 the RAM tier's tokens, $5 requests at once: GiB locked
  ram_awk "$1" "$2" 'printf "%.3f", locked(p, t, n)' -v p="$3" -v t="${4:-0}" -v n="${5:-$(($1 == 2 ? 4 : 1))}"
}
gib() { LC_ALL=C awk -v x="$1" 'BEGIN { printf "%.0f", x }'; }  # a ram_locked value as the messages show it
# What the machine needs beside the server, measured on the 126 GiB reference machine (journey.md, sections 22 and
# 30): a server grows by a few GiB in use (NVFP4 with 3 x 262k in RAM, an earlier build: 94.4 GiB locked after its
# start, ~97 GiB hours later); with ~31 GiB left it served for hours, with ~29 GiB left and 13-15 GiB of other programs beside the desktop
# the host ran out of memory, and with ~25 GiB left (and benchmark tools) it did too. So: GiB left after the server's
# use >= RAM_KEEP fits, >= RAM_KEEP_MIN only with little else running, below that does not.
RAM_GROWTH=3 RAM_KEEP=30 RAM_KEEP_MIN=25
# --low-ram: a machine kept for the server (a light desktop at most). The container gets the machine's RAM minus
# RAM_KEEP_LOW, in whole GiB, and that limit must hold what the server locks plus RAM_GROWTH (EXL3 3.05 bpw on xtx-xt
# under a 56 GiB limit: 52.3 GiB locked after the start, 54.1 GiB that cannot be dropped at the most while it served)
RAM_KEEP_LOW=6
ram_low_cap() { LC_ALL=C awk -v t="$(ram_total)" -v k="$RAM_KEEP_LOW" -v x="$max_ram" 'BEGIN { c = int(t - k); print (x != "" && x < c ? x : c) }'; }
ram_low_fits() {  # $1 GiB locked after start: true if the --low-ram container limit of this machine can hold it
  LC_ALL=C awk -v c="$(ram_low_cap)" -v l="$1" -v g="$RAM_GROWTH" 'BEGIN { exit !(c + 0.001 >= l + g) }'
}
ram_total() { LC_ALL=C awk '/^MemTotal/ { printf "%.1f", $2 / 1048576 }' "$MEMINFO"; }
ram_max_fits() { LC_ALL=C awk -v x="$max_ram" -v l="$1" -v g="$RAM_GROWTH" 'BEGIN { exit !(x == "" || x + 0.001 >= l + g) }'; }  # --max-ram
ram_verdict() {  # $1 GiB locked after start: ok, tight or over (what fits a --max-ram given is at worst tight)
  ram_max_fits "$1" || { echo over; return 0; }
  LC_ALL=C awk -v t="$(ram_total)" -v l="$1" -v g="$RAM_GROWTH" -v k="$RAM_KEEP" -v m="$RAM_KEEP_MIN" -v x="$max_ram" \
    'BEGIN { left = t - l - g + 0.001; print (left >= k ? "ok" : (left >= m || x != "" ? "tight" : "over")) }'
}
ram_most() {  # $1 GPUs, $2 checkpoint, $3 context, $4 the RAM tier's tokens, $5 GiB to leave beside the server: the most
  # requests of that context at once this machine's RAM holds, and the GiB they lock
  ram_awk "$1" "$2" 'a = total - keep; if (max != "" && (max < a || keep == min)) a = max
    for (n = 1; n <= 256; n++) {
      v = n * ctx > vram ? locked(n * (ctx + 356), 0, run(n)) : locked(0, tier, run(n))
      if (v + grow > a + 0.001) break
      best = v
    }
    printf "%d %.0f\n", n - 1, best' \
    -v ctx="$3" -v tier="$4" -v keep="$5" -v total="$(ram_total)" -v grow="$RAM_GROWTH" -v max="$max_ram" -v min="$RAM_KEEP_MIN" -v vram="$KV_IN_VRAM"
}

# What rdna3/ui.py asks: rows "GPUS CHECKPOINT POOL TIER [core=GIB|experts=GIB] [requests=N]" on stdin (POOL and TIER in tokens,
# as ram_locked takes them; TIER "low" for --low-ram), one answer a row: GiB locked, of which the model and the engine, of
# which the K/V pool or the RAM tier, the verdict, what --vision adds, the VRAM a pool in RAM takes on each card, and the
# GiB of one GatedDeltaNet state. "experts=" estimates a checkpoint with no figure above from the size of its experts: the
# four measured ones lock 5.4-8.2 GiB more than theirs (the MTP head's included) on two cards, 1.2-5.4 on one
ram_plan() {
  local g k p t x l v low n
  echo "limits $(ram_total) $RAM_GROWTH $RAM_KEEP $RAM_KEEP_MIN $(ram_low_cap)"
  while read -r g k p t x; do
    ram_core_given="" low="" n=""
    for v in $x; do
      case "$v" in
        core=*) ram_core_given="${v#core=}" ;;
        experts=*) ram_core_given="$(LC_ALL=C awk -v e="${v#experts=}" -v g="$g" 'BEGIN { printf "%.2f", e + (g == 2 ? 8.2 : 5.4) }')" ;;
        requests=*) n="${v#requests=}" ;;
      esac
    done
    if [ "$t" = low ]; then low=1 t=0; fi
    l="$(ram_locked "$g" "$k" "$p" "$t" "$n")"
    v="$(ram_verdict "$l")"
    if [ -n "$low" ] && [ "$v" = over ] && ram_low_fits "$l"; then v=tight; fi
    x="$(ram_states "$k" "$g")"
    LC_ALL=C awk -v l="$l" -v v="$v" -v g="$g" -v p="$p" -v t="$t" -v b="$(ram_kv_bytes "$k" "$g")" -v t2="$(ram_tier_two "$k")" -v i="$(ram_vision "$k" "$g")" -v w="$(vram_kv_bytes "$k" "$g")" -v x="${x#* }" 'BEGIN {
      s = (p > 0 ? p * b * g / 1073741824 : (t == 0 ? 0 : (g == 2 ? t2 : 5 * t / 131072)))
      printf "%.3f %.3f %.3f %s %s %.3f %s\n", l, l - s, s, v, i, p * w / 1073741824, x }'
  done
}

extra_pool() {  # the --kv-reserve-tokens passed after -- (the last one, as ft serve's parser keeps), if any
  local i v=""
  for ((i = 0; i < ${#extra[@]}; i++)); do
    case "${extra[$i]}" in
      --kv-reserve-tokens) v="${extra[$((i + 1))]:-}" ;;
      --kv-reserve-tokens=*) v="${extra[$i]#*=}" ;;
    esac
  done
  echo "$v"
}
# ---- the settings of a server: rdna3/profiles, one file a model family and a number of cards. Its first lines always apply,
# a [section] when each of its words does: even or uneven (two cards with the same VRAM or not), 16gib (a card under
# 20 GB), several (more than one request at once), ram (the K/V in host RAM), 35b (Qwen4-35B-A3B NVFP4). A later line
# replaces an earlier one, an empty value removes the setting, and REQUESTS as a value is the number of requests at once.
# GPUS to SERVED_NAME below drive this script; the other keys are the container's environment. The ERNIE files are read
# the same way, by their name (ENTRY=pair: a family's own server instead of `ft serve`, models/ernie55/pair_server.py)
declare -A conf=()
keys=() vram=() running=1
load() {  # $1 file, $2 the words that apply; then the values a name sets (over)
  local line key val on=1
  conf=() keys=()
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      ''|\#*) continue ;;
      \[*) on=1; for key in $(tr -d '[]' <<< "$line"); do [[ " $2 " == *" $key "* ]] || on=""; done; continue ;;
    esac
    [ -n "$on" ] || continue
    key="${line%%=*}" val="${line#*=}"
    case "$val" in  # a quoted value ends at its closing quote; an unquoted one at a " # comment"
      \"*) val="${val#\"}" val="${val%%\"*}" ;;
      *) val="${val%%[[:space:]]#*}" val="${val%"${val##*[![:space:]]}"}" ;;
    esac
    [ "$val" != REQUESTS ] || val="$running"
    [ -n "${conf[$key]+x}" ] || keys+=("$key")
    conf[$key]="$val"
  done < <(cat "$1"; echo '[]'; tr ' ' '\n' <<< "$over")
}

find_file() {  # the settings file of the name given, or of the model and the number of cards: file, need (the VRAM of each card
  # a name asks for), over; false with the reason in why
  local n f v o
  file="" need="" over=""
  if [ -z "$profile" ]; then
    case "$1" in 1) file=one-card ;; *) file=two-cards ;; esac
    [ "$kind" != mistral5-nano ] || file="mistral5-nano-$file"
    file="$HERE/profiles/$file.env"; return 0
  fi
  if [ -f "$HERE/profiles/$profile.env" ] && [ "$(pval "$HERE/profiles/$profile.env" ENTRY engine)" = pair ]; then
    file="$HERE/profiles/$profile.env" need="$(pval "$HERE/profiles/$profile.env" VRAM_GIB 0)"; return 0
  fi
  while read -r n f v o; do
    [ "$n" = "$profile" ] || continue
    file="$HERE/profiles/$f.env" need="${v//,/ }" over="$o"; return 0
  done < "$HERE/profiles/names.txt"
  why="no setup named '$profile' (rdna3/serve.sh --list); a name is not needed"; return 1
}

choose_cards() {  # the cards of --gpus, of the name given, or the machine's: gpus, vram (GiB of each), picked and notes (what to
  # say); false with the reason in why
  local r m card
  local -a all want pick=()
  picked="" notes=()
  find_file 1 || return 1
  read -r -a want <<< "$need"
  mapfile -t all < <(pick_gpus | sort -k2,2nr)
  if [ -z "$gpus" ] && [ -n "$need" ] && [ -n "$(pval "$file" GPU_ORDER "")" ]; then
    # the ERNIE pair runs a process a card, and the follower (the 3.07 GiB head as well as its 21 layers) wants the larger one
    gpus="$(pval "$file" GPU_ORDER "")" picked="$gpus (order pinned by the profile's GPU_ORDER)"
  fi
  if [ -n "$gpus" ]; then
    for r in ${gpus//,/ }; do
      card="$(list_gpus | awk -v i="$r" '$1 == i')"
      [ -n "$card" ] || [ -n "$need" ] || { why="no GPU $r here (rdna3/serve.sh --list-gpus)"; return 1; }
      pick+=("$card")
    done
    [ -n "$need" ] || [ "${#pick[@]}" -le 2 ] || { why="--gpus $gpus: one card or two"; return 1; }
  else
    r=$(( $(list_gpus | wc -l) - ${#all[@]} ))
    [ "$r" = 0 ] || notes+=("note: $r GPU(s) of another architecture than the largest card's left out of the automatic choice (an integrated GPU; --gpus picks any card, rdna3/serve.sh --list-gpus)")
    if [ -z "$need" ]; then  # the largest one and the next, when each has 16 GB
      for card in "${all[@]:0:2}"; do has_gib "$card" 16 && pick+=("$card"); done
      [ "${#pick[@]}" -gt 0 ] || { why="no card with 16 GiB of VRAM (--gpus picks a smaller one)"; return 1; }
    elif [ "${#want[@]}" = 1 ]; then  # the smallest card that has it: keeps a bigger one free
      while read -r card; do has_gib "$card" "${want[0]}" && pick+=("$card"); done < <(printf '%s\n' "${all[@]}" | sort -k2,2n)
      pick=("${pick[@]:0:1}")
    else pick=("${all[@]:0:${#want[@]}}"); fi
    [ "${#pick[@]}" -ge "${#want[@]}" ] || { why="$profile needs ${#want[@]} GPU(s) with $need GiB; found: $(list_gpus | wc -l) GPU(s) (rdna3/serve.sh --list-gpus)"; return 1; }
    for r in "${!want[@]}"; do
      has_gib "${pick[$r]}" "${want[$r]}" || notes+=("warning: rank $r has less than the ${want[$r]} GiB of $profile; lower --ctx or pick the cards with --gpus")
    done
    gpus="$(printf '%s\n' "${pick[@]}" | cut -d' ' -f1 | paste -sd,)"
    picked="$(printf '%s\n' "${pick[@]}" | LC_ALL=C awk '{printf "%sHIP %s (PCI %s, %.0f GiB)", (NR > 1 ? ", " : ""), $1, $3, $2 / 1073741824}')"
  fi
  vram=("${want[@]}")
  [ -n "$need" ] || mapfile -t vram < <(printf '%s\n' "${pick[@]}" | LC_ALL=C awk '{ printf "%.1f\n", $2 / 1073741824 }')
}
has_gib() { LC_ALL=C awk -v v="$(cut -d' ' -f2 <<< "$1")" -v m="$2" 'BEGIN { exit !(v + 0 >= m * 1073741824 * 0.97) }'; }

setup() {  # the settings for $kind on the cards of vram: conf and keys, p_gpus, ctx, running (requests at once), kv (the pool
  # they share, in tokens), in_ram (its place), tier (tokens of the RAM tier)
  local words="" all two=""
  p_gpus="${#vram[@]}"
  find_file "$p_gpus" || return 1
  [ "$kind" != nvfp4-35b ] || words="35b"
  if [ "$p_gpus" = 2 ]; then
    two="$(LC_ALL=C awk -v a="${vram[0]}" -v b="${vram[1]}" 'BEGIN { d = a / b; print (d > 0.97 && d < 1.03 ? "even" : "uneven"), (a >= 23.3 && b >= 19.4) }')"
    words+=" ${two% *}"
  elif ! LC_ALL=C awk -v a="${vram[0]}" 'BEGIN { exit !(a >= 19.4) }'; then words+=" 16gib"; fi
  load "$file" "$words"
  ctx="${user_ctx:-${conf[CTX]:-131072}}"
  # the K/V pool the requests share: one context (or what a name sets), or with --agents a context each plus the decode's
  # spare page (262,500 tokens for 262,144)
  kv="${conf[KV_TOKENS]:-$ctx}" running="${conf[REQUESTS]:-1}"
  [ "$kv" -ge "$ctx" ] || kv="$ctx"
  all="$kv"
  if [ -n "$agents" ]; then
    kv=$((agents * (ctx + 356))) all=$((agents * ctx))
    [ "$agents" = 1 ] || [ "$running" -ge 4 ] || running=4
    [ "$agents" -le "$running" ] || running="$agents"
  fi
  [ "$running" = 1 ] || words+=" several"
  in_ram=""
  if [ "${conf[KV]:-}" = ram ] || [ "$all" -gt "$KV_IN_VRAM" ]; then in_ram=1 words+=" ram"; fi
  load "$file" "$words"
  [ "$two" != "uneven 0" ] || conf[TESTED]=0  # not an RX 7900 XTX and an XT
  tier="${conf[FREETOKEN_HOST_KV_TOKENS]:-262144}"
  [ "${conf[FREETOKEN_HOST_KV]:-1}" = 1 ] || tier=0
}
what() {  # the server of setup, in words
  local n="$running" where="K/V in VRAM"
  [ -z "$in_ram" ] || where="K/V in RAM"
  if [ -n "$agents" ]; then printf '%s x %s tokens' "$agents" "$ctx"
  elif [ "$n" = 1 ]; then printf 'one request of %s tokens' "$ctx"
  else printf 'up to %s requests sharing %s tokens' "$n" "$kv"; fi
  printf ' on %s, %s' "$( [ "$p_gpus" = 1 ] && echo "one card" || echo "two cards")" "$where"
}

next_command() {  # the command --check suggests: the arguments given, without --check, with next_gpus / next_agents / next_ctx
  # in place of theirs when set, and --low-ram when next_low is
  local a skip="" after="" pre=() post=()
  for a in "${orig_args[@]}"; do
    if [ -n "$skip" ]; then [ "$skip" = drop ] || pre+=("$a"); skip=""; continue; fi
    if [ -n "$after" ]; then
      case "$a" in  # --agents sizes the pool instead
        --kv-reserve-tokens) [ -z "$next_agents" ] || { skip=drop; continue; } ;;
        --kv-reserve-tokens=*) [ -z "$next_agents" ] || continue ;;
      esac
      post+=("$a"); continue
    fi
    case "$a" in
      --check|--dry-run) continue ;;
      --) after=1; continue ;;
      --gpus) [ -z "$next_gpus" ] || { skip=drop; continue; }; skip=1 ;;
      --agents) [ -z "$next_agents" ] || { skip=drop; continue; }; skip=1 ;;
      --ctx) [ -z "$next_ctx" ] || { skip=drop; continue; }; skip=1 ;;
      --model|--port|--host|--image|--name|--served-name|--memory|--max-ram) skip=1 ;;
    esac
    pre+=("$a")
  done
  [ -n "$model" ] || pre+=(--model DIR)
  [ -z "$next_gpus" ] || pre+=(--gpus "$next_gpus")
  [ -z "$next_agents" ] || pre+=(--agents "$next_agents")
  [ -z "$next_ctx" ] || pre+=(--ctx "$next_ctx")
  [ -z "$next_low" ] || [ -n "$low_ram" ] || pre+=(--low-ram)
  printf 'rdna3/serve.sh'
  for a in "${pre[@]}"; do printf ' %q' "$a"; done
  if [ "${#post[@]}" -gt 0 ]; then printf ' --'; for a in "${post[@]}"; do printf ' %q' "$a"; done; fi
  echo
}

check_ram() {  # --check: what checkpoint $1 locks on the cards chosen, whether this machine holds it, and how many requests it does
  local kind="$1" given="$2" locked low l t a b row first=1
  setup
  [ -n "$(ram_core "$p_gpus" "$kind")" ] || return 0
  pool="$(extra_pool)"; [ -n "$pool" ] || pool="$kv"
  [ -n "$in_ram" ] || pool=0
  [ -z "$low_ram" ] || tier=0
  locked="$(ram_locked "$p_gpus" "$kind" "$pool" "$tier" "$running")" low="$(ram_locked "$p_gpus" "$kind" 0 0)"
  if [ "$(ram_verdict "$locked")" = over ] && [ -n "$given" ] && [ "$p_gpus" = 2 ] && [ -z "$profile$gpus_set" ]; then
    # one card locks less than two: the largest one, when that is what fits
    l=("${vram[@]}") vram=("${vram[0]}"); setup
    [ -z "$low_ram" ] || tier=0
    t="$(ram_locked 1 "$kind" "$( [ -n "$in_ram" ] && echo "$kv" || echo 0)" "$tier" "$running")"
    if [ "$(ram_verdict "$t")" != over ]; then
      warn "$(ckpt_label "$kind") on two cards: locks ~$(gib "$locked") GiB, more than this machine can hold; one card takes less"
      locked="$t" next_gpus="${gpus%%,*}"; [ -z "$in_ram" ] || pool="$kv"
    else vram=("${l[@]}"); setup; [ -z "$low_ram" ] || tier=0; fi
  fi
  row="$(ckpt_label "$kind"), $(what)${low_ram:+, --low-ram}: locks ~$(gib "$locked") GiB"
  case "$(ram_verdict "$locked")" in
    ok) ok "$row"; fits=1 ;;
    tight) warn "$row: fits with little else running"; fits=1 ;;
    *) if [ -z "$in_ram" ] && ram_low_fits "$low"; then
         # a machine kept for the server holds it without the RAM tier: said, and suggested when it is the way left
         if [ -n "$low_ram" ]; then warn "$row: fits a machine that runs little else (not measured on a real one)"
         else
           warn "$row, more than this machine can hold"
           printf '        with --low-ram (no RAM tier, the experts loaded one file at a time): ~%s GiB, fits a machine that runs little else\n' "$(gib "$low")"
           [ -z "$given" ] || next_low=1
         fi
         fits=1
       elif [ -n "$given" ]; then
         # fewer requests of that context, else a shorter context for one
         read -r a t < <(ram_most "$p_gpus" "$kind" "$ctx" "$tier" "$RAM_KEEP_MIN")
         if [ -n "$in_ram" ] && [ "${a:-0}" -ge 1 ]; then warn "$row, more than this machine can hold"; next_agents="$a" fits=1
         elif [ -n "$in_ram" ] && [ "$ctx" -gt "$KV_IN_VRAM" ] && read -r a t < <(ram_most "$p_gpus" "$kind" "$KV_IN_VRAM" "$tier" "$RAM_KEEP_MIN") && [ "${a:-0}" -ge 1 ]; then
           warn "$row, more than this machine can hold"; next_ctx="$KV_IN_VRAM" next_agents="$a" fits=1
         else
           fail "$row, more than this machine can hold"
           [ "$kind" = exl3-3.05 ] || ! ram_low_fits "$(ram_locked "$p_gpus" exl3-3.05 0 0)" ||
             printf '        an EXL3 3.05 bpw checkpoint fits this machine with --low-ram (~%s GiB locked)\n' "$(gib "$(ram_locked "$p_gpus" exl3-3.05 0 0)")"
         fi
       else warn "$row, more than this machine can hold"; fi ;;
  esac
  [ "${conf[TESTED]:-1}" = 1 ] || printf '        estimated: these cards are not the ones measured\n'
  tier="${conf[FREETOKEN_HOST_KV_TOKENS]:-262144}"; [ "$kind" != mistral5-nano ] || tier=0
  for t in 262144 500000 1000000; do
    a="$(ram_most "$p_gpus" "$kind" "$t" "$tier" "$RAM_KEEP")" b="$(ram_most "$p_gpus" "$kind" "$t" "$tier" "$RAM_KEEP_MIN")"
    [ -z "$first" ] || printf '        how many requests at once (--agents), by context (--ctx):\n'
    first=""
    printf '          %9s tokens: %s%s\n' "$t" "$( [ "${a% *}" -ge 1 ] && echo "${a% *} (~${a#* } GiB)" || echo none)" \
      "$( [ "${b% *}" -le "${a% *}" ] || echo ", ${b% *} with little else running (~${b#* } GiB)")"
  done
}

check_machine() {  # --check: what this machine has, what is missing, what fits; exit status 1 if a start would fail
  local bad=0 v f n best="" prov commit tree head htree dirty arch total g fits=0 pool used
  local next_gpus="" next_agents="" next_ctx="" next_low="" pair holders
  ok() { printf '  ok    %s\n' "$*"; }
  warn() { printf '  warn  %s\n' "$*"; }
  fail() { printf '  FAIL  %s\n' "$*"; bad=1; }

  echo "System"
  if [ -e "$KFD_DEV" ]; then ok "$(uname -sr), amdgpu compute driver present (/dev/kfd)"
  else fail "no /dev/kfd: the amdgpu kernel driver is not loaded (Linux only; nothing else to install on the host)"; fi
  if ! "$DOCKER" info >/dev/null 2>&1; then
    fail "cannot reach Docker: install it, start it, and add your user to the 'docker' group (then log in again)"
  else
    ok "Docker reachable"
    if "$DOCKER" image inspect "$image" >/dev/null 2>&1; then
      # the build records the commit it was made from and the tree of the files it copied (Dockerfile.rdna3)
      prov="$("$DOCKER" run --rm --entrypoint cat "$image" /opt/FreeToken-BUILD-PROVENANCE.txt 2>/dev/null || true)"
      commit="$(awk '$1 == "commit" { print $2 }' <<< "$prov")" tree="$(awk '$1 == "tree" { print $2 }' <<< "$prov")"
      head="$(git -C "$HERE/.." rev-parse HEAD 2>/dev/null || true)"
      htree="$(git -C "$HERE/.." rev-parse 'HEAD^{tree}' 2>/dev/null || true)"
      dirty="$({ git -C "$HERE/.." status --porcelain 2>/dev/null || true; } | head -1)"  # no checkout: empty
      if [ -z "$commit" ] || [ -z "$head" ]; then ok "image $image"
      elif [ "$commit" = "$head" ] && { [ -n "$dirty" ] || [ -z "$tree" ] || [ "$tree" = "$htree" ]; }; then
        # a dirty checkout's files have no tree to compare without writing one into .git: only say they differ
        ok "image $image, built from this checkout's commit (${head:0:7})"
        [ -z "$dirty" ] || printf '        the checkout has local changes: an image built before them does not run them\n'
      elif [ "$commit" = "$head" ]; then
        warn "image $image was built from commit ${head:0:7} with changes not in it: rebuild to run the commit"
        printf '        docker build -f Dockerfile.rdna3 -t %s .\n' "$image"
      elif [ -n "$tree" ] && [ "$tree" = "$htree" ] && [ -z "$dirty" ]; then
        ok "image $image, built from the files of this checkout's commit (${head:0:7})"
      else
        warn "image $image was built from commit ${commit:0:7}, this checkout is at ${head:0:7}: rebuild to run it"
        printf '        docker build -f Dockerfile.rdna3 -t %s .\n' "$image"
      fi
      arch="$("$DOCKER" image inspect "$image" --format '{{range .Config.Env}}{{println .}}{{end}}' |
              sed -n 's/^FREETOKEN_ROCM_ARCH=//p')"
    else
      fail "no image $image: build it (once, ~25 GB download):"
      printf '        docker build -f Dockerfile.rdna3 -t %s .\n' "$image"
    fi
  fi
  [ -n "$(getent group video)" ] && [ -n "$(getent group render)" ] ||
    fail "the 'video' and 'render' groups are missing: they own /dev/kfd and /dev/dri (amdgpu driver)"

  echo "GPUs"
  mapfile -t found < <(list_gpus)
  [ "${#found[@]}" -gt 0 ] || fail "no GPU in the KFD topology"
  for v in "${found[@]}"; do
    LC_ALL=C awk -v c="$(card_name "$v")" '{ printf "        HIP %s  %-20s %5.1f GiB  PCI %s\n", $1, c, $2 / 1073741824, $3 }' <<< "$v"
    g="$(cut -d' ' -f4 <<< "$v")"
    # cards under 16 GB (an integrated GPU) are never picked: their arch does not matter
    if [ -n "${arch:-}" ] && [ "$g" != "$arch" ] &&
       LC_ALL=C awk -v b="$(cut -d' ' -f2 <<< "$v")" 'BEGIN { exit !(b >= 16 * 1073741824 * 0.97) }'; then
      warn "HIP $(cut -d' ' -f1 <<< "$v") is $g, the image is built for $arch: rebuild with --build-arg GPU_ARCH=$g (untested)"
    fi
  done
  if [ "${#found[@]}" -gt 0 ]; then
    if choose_cards && setup; then
      best=1
      ok "the server takes HIP ${gpus//,/ and }${profile:+ ($profile)}$( [ -n "$profile$gpus_set" ] || [ "${#vram[@]}" = 1 ] || echo "; --gpus ${gpus%%,*} for one card alone")"
      for v in "${notes[@]}"; do case "$v" in warning:*) fail "$profile needs ${#vram[@]} GPU(s) with $need GiB"; break ;; esac; done
    else fail "$why"; fi
    # the setups that run a family's own server, by name only
    pair="$(for f in "$HERE"/profiles/*.env; do
      if [ "$(pval "$f" ENTRY engine)" = pair ] && pair_fits "$f"; then basename "$f" .env; fi; done | paste -sd, | sed 's/,/, /g')"
    [ -z "$pair" ] || [ -n "$model$profile" ] || printf '        ERNIE 5.5 Flash Preview has a server of its own (docs/rdna3/ernie55.md): %s\n' "$pair"
  fi

  total="$(ram_total)"
  echo "RAM: $total GiB${max_ram:+, at most $max_ram for the server (--max-ram)}. A server locks its RAM; beside it, keep ~$RAM_KEEP GiB for the system and your programs" \
       "($RAM_KEEP_MIN at the least; docs/rdna3/limits.md#how-much-ram-do-i-need)"
  [ -z "$kind" ] || [ -n "$(ram_core 2 "$kind")" ] || warn "$(ckpt_label "$kind"): its RAM use is not known here"
  if [ -n "$best" ] && [ "${conf[ENTRY]:-engine}" = engine ]; then
    if [ -n "$kind" ]; then check_ram "$kind" 1
    elif [ -z "$model" ]; then for v in nvfp4 exl3-3.05; do check_ram "$v" ""; done; fi
    if [ -z "$model" ] && [ "$fits" = 0 ]; then fail "no checkpoint fits this machine's RAM (docs/rdna3/limits.md#how-much-ram-do-i-need)"; fi
  fi
  # the running containers with /dev/kfd: a server of any image (an older one after a rebuild) holds the GPUs
  holders=""
  "$DOCKER" info >/dev/null 2>&1 &&
    holders="$("$DOCKER" ps -q 2>/dev/null |
               xargs -r "$DOCKER" inspect --format '{{.Name}} {{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' 2>/dev/null |
               awk '/ \/dev\/kfd / { sub(/^\//, "", $1); print $1 }' | paste -sd, || true)"
  if [ -n "$holders" ]; then
    warn "a container with the GPUs is running ($holders): a server holds the GPUs and its RAM until it stops"
  else
    # the verdicts above leave RAM_KEEP_MIN GiB at least to the other programs: said when these use more right now
    n="$(awk '/^MemAvailable/ { printf "%d", $2 / 1048576 }' "$MEMINFO")"
    used="$(LC_ALL=C awk '/^MemTotal/ { t = $2 } /^MemAvailable/ { a = $2 } END { printf "%.0f", (t - a) / 1048576 }' "$MEMINFO")"
    [ "$used" -le "$RAM_KEEP_MIN" ] ||
      warn "only $n GiB of RAM free right now, your other programs use $used: close some before starting a server that needs more than $n"
  fi

  echo "Host settings"
  if [ "$(cat /proc/sys/vm/compact_unevictable_allowed 2>/dev/null)" = 0 ] &&
     [ "$(cat /proc/sys/vm/compaction_proactiveness 2>/dev/null)" = 0 ]; then
    ok "memory compaction kept off locked memory"
  else
    warn "memory compaction can stop the GPUs for 5-22 s while serving; to fix it, once:"
    printf '%s\n' "        printf 'vm.compaction_proactiveness=0\\nvm.compact_unevictable_allowed=0\\n' | sudo tee /etc/sysctl.d/99-llm-gpu.conf && sudo sysctl --system"
  fi
  for v in "${found[@]}"; do
    f="/sys/bus/pci/devices/$(cut -d' ' -f3 <<< "$v")/pp_power_profile_mode"
    [ -r "$f" ] || continue
    if grep -q 'COMPUTE *\*' "$f"; then ok "HIP $(cut -d' ' -f1 <<< "$v"): COMPUTE power profile"
    else
      warn "HIP $(cut -d' ' -f1 <<< "$v"): not on the COMPUTE power profile: the first request after a pause waits ~10 s; until reboot:"
      printf '        echo 5 | sudo tee %s\n' "$f"
    fi
  done
  if [ -n "$(ss -ltnH "sport = :$port" 2>/dev/null)" ]; then
    warn "port $port is already in use (a server running? docker ps) - stop it or pick --port"
  fi

  if [ -n "$model" ]; then
    echo "Model: $model${model_file:+/$model_file}"
    if [ -n "$model_file" ]; then
      # a GGUF given by its first file: every file of the split must be there, whole (the size a download ends at
      # is not known here: a download tool's leftovers are what shows an unfinished one)
      count="$(sed -n 's/.*-of-0*\([0-9][0-9]*\)\.gguf$/\1/p' <<< "$model_file")"
      n=0
      for i in $(seq 1 "${count:-1}"); do
        f="$model_file"
        [ -z "$count" ] || f="$(sed "s/-[0-9]\{5\}-of-/-$(printf '%05d' "$i")-of-/" <<< "$model_file")"
        [ -s "$model/$f" ] || n=$((n + 1))
      done
      if [ "$n" != 0 ]; then fail "GGUF checkpoint: $n of its ${count:-1} files missing"
      elif [[ "$model_file" == Qwen4-35B-A3B* ]]; then
        ok "Qwen4-35B-A3B GGUF checkpoint, ${count:-1} file(s) (experimental: no RAM estimate for this one)"
      else warn "GGUF checkpoint: only Qwen4-35B-A3B's is served this way"
      fi
    elif [ ! -f "$model/config.json" ] && [ ! -f "$model/params.json" ]; then
      fail "no config.json: not a checkpoint directory, or the download has not started"
    else
      case "$kind" in
        nvfp4) ok "Qwen3.8-Flash-Next NVFP4 checkpoint" ;;
        nvfp4-35b) ok "Qwen4-35B-A3B NVFP4 checkpoint" ;;
        exl3-3.05) ok "Qwen3.8-Flash-Next EXL3 checkpoint, 3.05 bits per weight" ;;
        exl3-*) warn "EXL3 checkpoint, ${kind#exl3-} bits per weight: only 3.05 bpw is measured here, no RAM estimate for this one" ;;
        mistral5-nano) ok "Mistral 5 Nano checkpoint (consolidated params.json)" ;;
        *) warn "not one of the checkpoints the settings are made for (NVFP4, EXL3, Mistral 5 Nano)" ;;
      esac
      if [ -f "$model/config.json" ]; then
        grep -q -e '"qwen4_exp"' -e '"qwen4_moe"' "$model/config.json" ||
          warn "model_type is neither qwen4_exp (Qwen3.8-Flash-Next) nor qwen4_moe (Qwen4-35B-A3B): untested here"
        idx="model.safetensors.index.json"
      else
        idx="consolidated.safetensors.index.json"
      fi
      # every weight file the checkpoint's index names must be there, none half-written
      n=0
      [ ! -f "$model/$idx" ] ||
        n="$( { grep -o '"[^"]*\.safetensors"' "$model/$idx" || true; } | tr -d '"' | sort -u |
             while read -r f; do [ -f "$model/$f" ] || echo "$f"; done | wc -l)"
      if [ ! -f "$model/$idx" ]; then
        fail "no $idx: the download is not finished, run it again"
      elif [ "$n" != 0 ] || [ -n "$(find "$model/.cache/huggingface/download" -name '*.incomplete' 2>/dev/null | head -1)" ]; then
        fail "download not finished ($n weight files missing): run the download again"
      fi
    fi
  fi

  echo
  if [ "$bad" = 0 ] && [ -n "$best" ]; then
    echo "Next: $(next_command)"
  elif [ "$bad" != 0 ]; then
    echo "Fix the FAIL lines first (docs/rdna3/getting-started.md)."
  fi
  return "$bad"
}

need() { [ $# -ge 2 ] || { echo "option $1 needs a value (see --help)" >&2; exit 2; }; }
orig_args=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --model) need "$@"; model="$2"; shift 2 ;;
    --port) need "$@"; port="$2"; shift 2 ;;
    --host) need "$@"; host="$2"; shift 2 ;;
    --ctx) need "$@"; ctx="$2"; shift 2 ;;
    --agents) need "$@"; agents="$2"; shift 2
      [[ "$agents" =~ ^[1-9][0-9]*$ ]] || { echo "--agents needs a whole number of requests (see --help)" >&2; exit 2; } ;;
    --gpus) need "$@"; gpus="$2"; shift 2 ;;
    --image) need "$@"; image="$2"; image_set=1; shift 2 ;;
    --name) need "$@"; name="$2"; shift 2 ;;
    --served-name) need "$@"; served="$2"; served_set=1; shift 2 ;;
    --memory) need "$@"; memory="$2"; shift 2 ;;
    --max-ram) need "$@"; max_ram="$2"; shift 2
      [[ "$max_ram" =~ ^[1-9][0-9]*$ ]] || { echo "--max-ram needs a whole number of GiB (see --help)" >&2; exit 2; } ;;
    --vision) mm_args=(--image-max-tokens 1024); shift ;;
    --dry-run) dry=1; shift ;;
    --no-mtp) no_mtp=1; shift ;;
    --hybrid) hybrid=1; shift ;;
    --low-ram) low_ram=1; shift ;;
    --check) check=1; shift ;;
    --list)
      printf '%-28s %-10s %9s %9s  %s\n' name "VRAM, GiB" context "K/V pool" "requests at once"
      while read -r profile file v over; do
        case "$profile" in ''|\#*) continue ;; esac
        read -r -a vram <<< "${v//,/ }"; kind=""; setup
        printf '%-28s %-10s %9s %9s  %s\n' "$profile" "${v//,/ + }" "$ctx" "$kv" "$running"
      done < "$HERE/profiles/names.txt"
      for v in "$HERE"/profiles/*.env; do
        [ "$(pval "$v" ENTRY engine)" != pair ] ||
          printf '%-28s %-10s %9s %9s  %s\n' "$(basename "$v" .env)" "$(pval "$v" VRAM_GIB 0 | sed 's/ / + /')" "$(pval "$v" CTX 131072)" \
            "$(pval "$v" CTX 131072)" "$(pval "$v" PARALLEL 2)"
      done
      exit 0 ;;
    --list-gpus) while read -r v; do
        LC_ALL=C awk -v c="$(card_name "$v")" '{ printf "HIP %s  PCI %s  %.1f GiB VRAM  %s\n", $1, $3, $2 / 1073741824, c }' <<< "$v"
      done < <(list_gpus); exit 0 ;;
    --ram-plan) ram_plan; exit 0 ;;                       # for rdna3/ui.py, as the next three
    # rows "CHECKPOINT VRAM [VRAM]" on stdin -> the settings of that model on these cards, one line each
    --settings) while read -r kind v; do
        read -r -a vram <<< "$v"; setup
        echo "$ctx $running ${conf[FREETOKEN_TP_SPLIT]:-0.5} ${conf[MEMORY_RATIO]} $tier $( [ "${conf[FREETOKEN_MTP]:-}" = 1 ] || [[ "${conf[FT_ARGS]}" == *--speculative-* ]] && echo 1 || echo 0)"
      done; exit 0 ;;
    --pick-gpus) while read -r v; do echo "$(cut -d' ' -f1-3 <<< "$v") $(card_name "$v")"; done < <(pick_gpus); exit 0 ;;
    --ckpt-kind) shift; for v in "$@"; do echo "$(ckpt_kind "$v")"; done; exit 0 ;;
    -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    --) shift; extra=("$@"); break ;;
    -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
    *) [ -z "$profile" ] || { echo "one name only" >&2; exit 2; }; profile="$1"; shift ;;
  esac
done
if [ -n "$max_ram" ] && [ "$max_ram" -gt "$(max_ram="" ; ram_low_cap)" ]; then
  echo "--max-ram $max_ram: this machine has $(ram_total) GiB and its system needs $RAM_KEEP_LOW at the least: $(max_ram="" ; ram_low_cap) at most" >&2; exit 2
fi
# a llama.cpp GGUF: --model names the file (the first one of a split GGUF), its folder is what gets mounted
model_file=""
if [ -f "$model" ] && [[ "$model" == *.gguf ]]; then model_file="$(basename "$model")" model="$(dirname "$model")"; fi
user_ctx="$ctx" gpus_set="$gpus"
[ -z "$model" ] || kind="$(ckpt_kind "$model")"
if [ -n "$check" ]; then check_machine; exit $?; fi
[ -n "$model" ] || { echo "usage: rdna3/serve.sh --model DIR   (rdna3/serve.sh --check says what this machine can run)" >&2; exit 2; }
[ -n "$profile" ] || [[ "${model_file,,}" != *ernie* ]] ||
  { echo "ERNIE 5.5 Flash has a server of its own: name its setup (rdna3/serve.sh --list; docs/rdna3/ernie55.md)" >&2; exit 2; }
choose_cards || { echo "$why" >&2; exit 2; }
[ -d "$model" ] || { echo "--model must be the checkpoint directory, or the .gguf file of a GGUF checkpoint" >&2; exit 2; }
model="$(cd "$model" && pwd)"
if [ "$(pval "$file" ENTRY engine)" = pair ]; then
  [ -z "$agents" ] || { echo "--agents: $profile runs a server of its own, with its own layout" >&2; exit 2; }
  [ -z "$max_ram" ] || { echo "--max-ram: $profile runs a server of its own, whose RAM is not computed here" >&2; exit 2; }
fi
if [ -n "$agents" ]; then
  [[ " ${extra[*]} " != *" --kv-reserve-tokens "* ]] || { echo "--agents sizes the K/V pool: leave '-- --kv-reserve-tokens' out" >&2; exit 2; }
  [ "${ctx:-0}" -le 1048576 ] || { echo "--agents with --ctx $ctx: 1,048,576 positions at most" >&2; exit 2; }
fi
setup

envs=() ft_args=()
drop() {  # leaves the flags of ft_args that match $1 out, each with its value
  local i kept=()
  for ((i = 0; i < ${#ft_args[@]}; i++)); do
    # shellcheck disable=SC2254  # a pattern on purpose
    case "${ft_args[i]}" in $1) i=$((i + 1)) ;; *) kept+=("${ft_args[i]}") ;; esac
  done
  ft_args=("${kept[@]}")
}
for key in "${keys[@]}"; do
  [ -n "${conf[$key]}" ] || continue
  case "$key" in
    GPUS|VRAM_GIB|TESTED|CTX|REQUESTS|KV|KV_TOKENS|MEMORY|MEMORY_RATIO|EXL3_RATIO|PREFILL|ENTRY|SLOTS|CHUNK|PARALLEL|GPU_ORDER|IMAGE|SERVED_NAME|FT_ARGS) ;;
    FREETOKEN_MTP|FREETOKEN_SPEC_*) [ -n "$no_mtp" ] || envs+=(-e "$key=${conf[$key]}") ;;  # --no-mtp drops the head's settings
    *) envs+=(-e "$key=${conf[$key]}") ;;
  esac
done
read -r -a ft_args <<< "${conf[FT_ARGS]:-}"
if [ "${conf[ENTRY]:-engine}" = engine ]; then
  if [ "$running" -gt 1 ]; then drop --cuda-graph-max-bs; ft_args+=(--cuda-graph-max-bs "$running"); fi
  ft_args+=(--max-running-requests "$running" --max-prefill-length "${conf[PREFILL]}" --memory-ratio "${conf[MEMORY_RATIO]}")
fi
[ -z "$no_mtp" ] || drop '--speculative-*'  # the head of Mistral 5 Nano, turned on with the engine's flags
user_memory="$memory" memory="${memory:-${conf[MEMORY]:-110g}}"
# a context past the positions the checkpoint declares: its rope table runs further, unchanged below them
# (docs/rdna3/long-context.md)
declared="$({ cat "$model/config.json" "$model/params.json" 2>/dev/null || true; } | tr -d ' \t\n' | { grep -o '"max_position_embeddings":[0-9]*' || true; } | cut -d: -f2 | sort -n | tail -1)"
if [ -n "$declared" ] && [ "${conf[ENTRY]:-engine}" = engine ] && [ "$ctx" -gt "$declared" ] && [ -z "${conf[FREETOKEN_ROPE_MAX_POSITION]:-}" ]; then
  envs+=(-e FREETOKEN_ROPE_MAX_POSITION=1048576)
  echo "note: --ctx $ctx is past the $declared positions this checkpoint declares: its rope table is extended" >&2
fi
[ -n "${image_set:-}" ] || image="${conf[IMAGE]:-$image}"
if [ -z "${served_set:-}" ]; then
  if [ -n "${conf[SERVED_NAME]:-}" ]; then served="${conf[SERVED_NAME]}"
  elif [ "$kind" = nvfp4-35b ] || [[ "$model_file" == Qwen4-35B-A3B* ]]; then served="qwen4-35b-a3b"; fi
fi
# its encoder takes 1540x1540 pixels at most, 55x55 tokens (a 16:9 screenshot: 1705): scaled down further, small print is misread
if [ "$kind" = mistral5-nano ] && [ "${mm_args[0]}" = --image-max-tokens ]; then mm_args=(--image-max-tokens 3025); fi
# the pictures of a prompt go through the tower together, on the matrix cores, each card its share (docs/rdna3/options-internals.md)
if [ "$kind" = nvfp4-35b ] && [ "${mm_args[0]}" = --image-max-tokens ]; then
  envs+=(-e FREETOKEN_VIT_GROUP=10240 -e FREETOKEN_VIT_WMMA=1)
  [ "$p_gpus" = 1 ] || envs+=(-e FREETOKEN_VIT_SPLIT=1)
fi
if [ -n "$model_file" ]; then
  # the GGUF's dense tensors in bf16 through the checkpoints' own loader (tensor parallelism, the int8 dense kernels);
  # the experts keep their packed rows (docs/rdna3/options.md)
  envs+=(-e FREETOKEN_GGUF_DENSE_BF16=1)
  # a Q8_0 GGUF's experts do not all fit in VRAM as the NVFP4 ones do, so the expert cache takes whatever the ratio
  # gives it: at 0.81 the 7900 XTX ended a 247k-token conversation 0.3 GiB under full VRAM, at 0.68 it keeps 3.6 GiB for
  # a desktop and decode loses ~5 %. `-- --memory-ratio X` wins.
  if [ "$p_gpus" = 2 ]; then
    drop --memory-ratio; ft_args+=(--memory-ratio 0.68)
    echo "note: GGUF checkpoint on two cards: --memory-ratio 0.68 instead of ${conf[MEMORY_RATIO]:-the usual one} ('-- --memory-ratio X' overrides)" >&2
  fi
fi
[ "${conf[TESTED]:-1}" = 1 ] || echo "note: UNTESTED on these cards: the settings are estimated from those of an RX 7900 XTX and XT; please report what you measure" >&2

# EXL3 checkpoints on two cards: the expert slices round to 384 / 256, so the card holding 384 bounds the
# expert cache, and at 0.80 the 7900 XTX peaked 200 MiB under full VRAM; 0.77 keeps ~0.5 GiB free
# with the K/V in VRAM. The settings' EXL3_RATIO replaces the 0.77 (K/V in RAM: 0.78, measured with 3.05 bpw). A checkpoint
# heavier than the measured 3.05 bpw (4 bits per weight or more) gets 0.76 whatever they say: its experts leave less room. `-- --memory-ratio X` wins.
cfg=""
if [ -f "$model/config.json" ]; then cfg="$(tr -d ' \t\n' < "$model/config.json" 2>/dev/null || true)"; fi
if [[ "$cfg" == *'"quant_method":"exl3"'* ]] && [ "$p_gpus" = 2 ]; then
  bits="$(grep -o '"bits":[0-9.]*' <<< "$cfg" | head -1 | cut -d: -f2)"
  ratio="${conf[EXL3_RATIO]:-0.77}"
  awk -v b="${bits:-0}" 'BEGIN { exit !(b >= 4) }' && ratio=0.76
  drop --memory-ratio; ft_args+=(--memory-ratio "$ratio")
  echo "note: EXL3 checkpoint (${bits:-?} bpw) on two cards: --memory-ratio $ratio instead of ${conf[MEMORY_RATIO]} ('-- --memory-ratio X' overrides)" >&2
  # the experts' intermediate is five 128-wide Hadamard blocks: two ranks hold 3 and 2 of them, never 2.5 each, so
  # an even split (identical cards) becomes the 0.6 the server would otherwise refuse to start without, and
  # the other layers the other way round (0.4): rank 1's free VRAM takes them, rank 0's goes to the expert cache
  # (reported from two RX 7900 XTX: 10,332 expert slots instead of 9,190, decode +7 %)
  if [[ " ${envs[*]} " != *" FREETOKEN_TP_SPLIT="* ]]; then
    envs+=(-e FREETOKEN_TP_SPLIT=0.6)
    [[ " ${envs[*]} " == *" FREETOKEN_TP_SPLIT_DENSE="* ]] || envs+=(-e FREETOKEN_TP_SPLIT_DENSE=0.4)
    echo "note: EXL3 experts split in whole 128-wide blocks: FREETOKEN_TP_SPLIT=0.6 instead of an even split (rank 0 holds 384 of 640, rank 1 256), the other layers at 0.4 (FREETOKEN_TP_SPLIT_DENSE)" >&2
  fi
fi

# --hybrid (docs/rdna3/cpu-experts.md): the split measured best on the Threadripper 3970X + PCIe 4.0: for NVFP4 a quarter
# of each step's misses fetched on one card (as `ft bench bw` picks), 40 % on two, where each rank's pool has half the
# cores and the RAM's bandwidth but its own PCIe link; 60 % for EXL3, whose experts cost the CPU more to decode
if [ -n "$hybrid" ]; then
  ft_args+=(--moe-strategy hybrid)
  if [[ "$cfg" == *'"quant_method":"exl3"'* ]]; then
    envs+=(-e FREETOKEN_HYBRID_FETCH_FRACTION=0.6)
    [ "$p_gpus" = 1 ] || echo "note: --hybrid with EXL3 experts on two cards measured even to 2-4 % slower than without (docs/rdna3/cpu-experts.md)" >&2
  elif [ "$p_gpus" = 1 ]; then
    envs+=(-e FREETOKEN_HYBRID_FETCH_FRACTION=0.25)
  else
    envs+=(-e FREETOKEN_HYBRID_FETCH_FRACTION=0.4)
  fi
fi

# --low-ram (docs/rdna3/limits.md#can-it-run-with-64-gb-of-ram): the profile without its RAM tier, the experts loaded
# one file at a time (the parallel loader's peak was killed under a 52 GiB limit), and a container limit that leaves
# RAM_KEEP_LOW GiB to the system unless --memory says otherwise
if [ -n "$low_ram" ]; then
  [ -z "${conf[FREETOKEN_QSA_KV_HOST]:-}" ] || { echo "--low-ram keeps the K/V in VRAM: $(what); fewer --agents or a shorter --ctx (262,144 tokens in all at most)" >&2; exit 2; }
  kept=()
  for ((i = 0; i < ${#envs[@]}; i += 2)); do  # the setting of the RAM tier leaves the command
    # ... and that of the GatedDeltaNet states kept in RAM (2.2 GiB on two cards, 0.8 on one)
    [[ "${envs[i + 1]}" == FREETOKEN_HOST_KV=* || "${envs[i + 1]}" == FREETOKEN_GDN_SNAP_HOST=* ]] ||
      kept+=("${envs[i]}" "${envs[i + 1]}")
  done
  envs=("${kept[@]}" -e FREETOKEN_HOST_KV=0) tier=0
  drop --expert-load; ft_args+=(--expert-load serial)
  if [ -z "$user_memory" ]; then
    cap="$(ram_low_cap)"
    [ "$cap" -lt "${conf[MEMORY]%g}" ] || cap="${conf[MEMORY]%g}"
    memory="${cap}g"
  fi
fi

# --max-ram: the serial loader as with --low-ram (the parallel one took 76 GiB for a server of 61), and the container's
# limit; whether the server fits in it is judged below, before anything starts
if [ -n "$max_ram" ]; then
  [ -z "$user_memory" ] || { echo "--max-ram sets the container's limit: leave --memory out" >&2; exit 2; }
  drop --expert-load; ft_args+=(--expert-load serial)
  memory="${max_ram}g"  # also above the settings' MEMORY: a machine kept for the server gives it more than those leave a desktop
fi

# the RAM this server will lock (ram_locked) against what the machine can spare: a warning, `--check` says what fits
kvpool=0
if [ -n "$in_ram" ]; then kvpool="$(extra_pool)"; kvpool="${kvpool:-$kv}"; fi
locked="$(ram_locked "$p_gpus" "$kind" "$kvpool" "$tier" "$running")"
[ -z "$agents" ] || echo "note: $(what)${locked:+, ~$(gib "$locked") GiB of RAM locked}" >&2
if [ -n "$locked" ]; then
  if [ -n "$agents" ] && [ -z "$user_memory$max_ram$low_ram" ]; then
    # the limit follows the requests asked for: MEMORY is meant for the four of the measured setups
    memory="$(LC_ALL=C awk -v l="$locked" -v g="$RAM_GROWTH" -v m="${memory%g}" -v c="$(ram_low_cap)" 'BEGIN { n = int(l + g + 1); if (n > c) n = c; print (n > m ? n : m) }')g"
  fi
  chk=(rdna3/serve.sh --check --model "$model")  # the check of this very server: its --ctx and K/V pool
  [ -z "$user_ctx" ] || chk+=(--ctx "$user_ctx")
  [ -z "$profile" ] || chk+=("$profile")
  [ -z "$gpus_set" ] || chk+=(--gpus "$gpus")
  [ -z "$agents" ] || chk+=(--agents "$agents")
  [ -z "$low_ram" ] || chk+=(--low-ram)
  [ -z "$max_ram" ] || chk+=(--max-ram "$max_ram")
  [ -z "$(extra_pool)" ] || chk+=(-- --kv-reserve-tokens "$(extra_pool)")
  chk="$(printf '%q ' "${chk[@]}")" chk="${chk% }"
  if ! ram_max_fits "$locked"; then
    echo "--max-ram $max_ram: this server locks ~$(gib "$locked") GiB and grows by ~$RAM_GROWTH in use: fewer --agents, a shorter --ctx" \
         "or a smaller checkpoint ('$chk' shows what fits)" >&2
    exit 2
  fi
  case "$(ram_verdict "$locked")" in
    over) if [ -n "$low_ram" ] && ram_low_fits "$locked"; then
            echo "note: --low-ram: this server will lock ~$(gib "$locked") GiB of this $(ram_total) GiB machine (container limit" \
                 "$memory): keep the machine for it, a light desktop at most" >&2
          else
            echo "warning: this server will lock ~$(gib "$locked") GiB of RAM, more than this $(ram_total) GiB machine can hold" \
                 "beside the system: it may run out of memory; '$chk' shows what fits" >&2
          fi ;;
    tight) echo "note: this server will lock ~$(gib "$locked") GiB of RAM: on this $(ram_total) GiB machine that fits with" \
                "little else running ('$chk')" >&2 ;;
  esac
fi

[ "${#notes[@]}" = 0 ] || printf '%s\n' "${notes[@]}" >&2
[ -z "$picked" ] || echo "GPUs: $picked" >&2
mounts=(-v "$model:/models/m:ro")
if [ -z "$dry" ] && ! "$DOCKER" info >/dev/null 2>&1; then
  echo "cannot reach the Docker daemon: is it running, and is your user in the 'docker' group (log in again after adding it)?" >&2
  exit 2
fi
# rootless or not (a Docker-compatible CLI without SecurityOptions counts as not), for --dry-run too
security="$("$DOCKER" info --format '{{json .SecurityOptions}}' 2>/dev/null || true)"
have_image=""
if image_id="$("$DOCKER" image inspect "$image" --format '{{.Id}}' 2>/dev/null)"; then
  short="${image_id#sha256:}" short="${short:0:12}" have_image=1
elif [ -n "$dry" ]; then
  image_id="$image" short="IMAGE-ID"
  echo "note: no image $image yet; once built, its id replaces the tag and names the kernel-cache volume" >&2
else
  echo "no image $image: build it first (docs/rdna3/getting-started.md), or pick one with --image" >&2; exit 2
fi
video_gid="$(getent group video | cut -d: -f3 || true)" render_gid="$(getent group render | cut -d: -f3 || true)"
[ -n "$video_gid" ] && [ -n "$render_gid" ] ||
  { echo "the 'video' and 'render' groups are missing: they own /dev/kfd and /dev/dri (amdgpu driver)" >&2; exit 2; }
gpu_flags=(--device=/dev/kfd --device=/dev/dri --group-add "$video_gid" --group-add "$render_gid"
           --security-opt seccomp=unconfined)
# compiled kernels: one volume for the images built on the same ROCm base (Dockerfile.rdna3's label), else one per image
kernels="$("$DOCKER" image inspect "$image" --format '{{index .Config.Labels "freetoken.kernel-cache"}}' 2>/dev/null || true)"
[[ "$kernels" =~ ^[a-z0-9][a-z0-9._-]{1,60}$ ]] || kernels="$short"
mounts+=(-v "freetoken-rdna3-kcache-$kernels:/root/.cache/freetoken-rdna3")
# the JIT modules in that volume too (older images build them under ~/.cache/tvm-ffi, lost at each start)
envs+=(-e TVM_FFI_CACHE_DIR=/root/.cache/freetoken-rdna3/tvm-ffi)

# an image built before --default-temperature (an older one picked with --image) would refuse it: passed when known
# (no image yet, under --dry-run: docker would try to pull the tag)
temp_args=(--default-temperature 0.6)
if [ -n "$have_image" ] && ! "$DOCKER" run --rm --entrypoint grep "$image_id" -q -e --default-temperature \
    /opt/FreeToken/python/freetoken/server/args.py >/dev/null 2>&1; then
  temp_args=()
  echo "note: image $image predates --default-temperature: requests without a temperature get the checkpoint's" >&2
fi

# expandable segments (the engine also sets them when PYTORCH_ALLOC_CONF is unset): without them the allocator's
# cache filled the VRAM left free and every 14-16k-token prefill chunk past ~26k of context failed once and retried
# (xtx-xt; none with them, same speed)
# --oom-score-adj: the engine is the host's largest process by far, so when the desktop fills the rest of the RAM the
# kernel's OOM killer took one TP rank and left the other holding its GPU; -999 makes it pick the other processes first.
# Left out with rootless Docker, which cannot lower a score (that takes CAP_SYS_RESOURCE)
oom_args=(--oom-score-adj -999)
[[ "${security:-}" == *rootless* ]] && oom_args=()
cmd=("$DOCKER" run --rm --init --name "$name" --network host --ipc=host "${gpu_flags[@]}"
     --ulimit memlock=-1 --memory "$memory" "${oom_args[@]}"
     -e PYTORCH_ALLOC_CONF=expandable_segments:True -e OMP_WAIT_POLICY=PASSIVE -e "HIP_VISIBLE_DEVICES=$gpus"
     "${envs[@]}" "${mounts[@]}"
     "$image_id" ft serve --model "/models/m${model_file:+/$model_file}" --host "$host" --port "$port" --served-model-name "$served" "${mm_args[@]}"
     --max-seq-len-override "$ctx" --kv-reserve-tokens "$kv" "${temp_args[@]}" "${ft_args[@]}" "${extra[@]}")
if [ "${conf[ENTRY]:-engine}" = pair ]; then
  # A family's own server instead of `ft serve`. ERNIE 5.5 Flash needs it: the engine's multi-GPU is TP-only (no
  # pipeline mode) and the layout that fits the RAM budget is a two-process layer split, one card a process
  # (models/ernie55/pair_server.py; work/ernie55/NOTES-s2-pipelined-pair.md). The profile's SLOTS is the expert pool a
  # card and PARALLEL the session slots; the engine's flags do not apply, so FT_ARGS must be empty and `--` args go to
  # the pair server (e.g. `-- --stats`).
  cmd=("$DOCKER" run --rm --init --name "$name" --network host --ipc=host --shm-size=2g "${gpu_flags[@]}"
       --ulimit memlock=-1 --memory "$memory" "${oom_args[@]}"
       -e PYTORCH_ALLOC_CONF=expandable_segments:True -e OMP_WAIT_POLICY=PASSIVE -e "HIP_VISIBLE_DEVICES=$gpus"
       "${envs[@]}" "${mounts[@]}" --entrypoint python3 "$image_id"
       -m freetoken.models.ernie55.pair_server --model /models/m --host "$host" --port "$port"
       --served-name "$served" --ctx "$ctx" --slots "${conf[SLOTS]:-1800}" --chunk "${conf[CHUNK]:-1024}" \
       --parallel "${conf[PARALLEL]:-2}"
       "${ft_args[@]}" "${extra[@]}")
fi
if [ -n "$dry" ]; then
  echo "# first: $DOCKER rm -f $name  (a container left behind would hold the GPUs and the port)"
  for a in "${cmd[@]}"; do
    if [[ "$a" =~ ^[A-Za-z0-9_./:=,@%+-]+$ ]]; then printf '%s ' "$a"; else printf '%q ' "$a"; fi
  done
  echo
  exit 0
fi
"$DOCKER" rm -f "$name" >/dev/null 2>&1 || true
exec "${cmd[@]}"
