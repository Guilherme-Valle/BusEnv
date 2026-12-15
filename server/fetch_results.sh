#!/usr/bin/env bash
# Traz os resultados do servidor para o Mac (e, opcionalmente, gera a análise completa aqui).
#
# Rode no Mac, na raiz do repositório:
#
#   bash server/fetch_results.sh status                 # progresso da bateria no servidor
#   bash server/fetch_results.sh                        # baixa final_900k_servidor
#   bash server/fetch_results.sh final_900k_servidor --analyze   # baixa e gera tabelas e gráficos
#   bash server/fetch_results.sh OUTRO_RUN_ID --analyze
#   bash server/fetch_results.sh --analyze-only [RUN_ID]          # só refaz a análise local
#
# Baixa só o que a análise e os gráficos usam (config.json, DONE, env_episodes/, progress.csv,
# analysis/ e logs/), não os checkpoints do Ray. Pode rodar com a bateria ainda em andamento:
# a análise só usa as runs terminadas (com DONE). Rodar de novo atualiza a cópia local.
#
# Na 1ª vez pergunta usuário, endereço, porta e pasta do servidor e salva em server/remote.conf
# (fora do git). Para a análise, ative antes o env com pandas/matplotlib:  conda activate marllib

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONF="$ROOT/server/remote.conf"
cd "$ROOT"

RUN_ID="final_900k_servidor"
MODE="fetch"
ANALYZE=0
for arg in "$@"; do
  case "$arg" in
    status) MODE="status" ;;
    --analyze) ANALYZE=1 ;;
    --analyze-only) MODE="analyze" ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "opção desconhecida: $arg" >&2; exit 2 ;;
    *) RUN_ID="$arg" ;;
  esac
done

# ------------------------------------------------------------------ conexão
load_conf() {
  if [[ ! -f "$CONF" ]]; then
    echo "Configuração do servidor (fica só no seu Mac, em server/remote.conf):"
    read -r -p "  usuário no servidor: " R_USER
    read -r -p "  endereço (IP ou alias do ~/.ssh/config): " R_HOST
    read -r -p "  porta SSH [2099]: " R_PORT
    R_PORT="${R_PORT:-2099}"
    read -r -p "  pasta do repositório no servidor [/mnt/ssd1/$R_USER/BusEnv]: " R_DIR
    R_DIR="${R_DIR:-/mnt/ssd1/$R_USER/BusEnv}"
    printf 'R_USER=%q\nR_HOST=%q\nR_PORT=%q\nR_DIR=%q\n' "$R_USER" "$R_HOST" "$R_PORT" "$R_DIR" > "$CONF"
    chmod 600 "$CONF"
    echo "salvo em $CONF"
  fi
  # shellcheck disable=SC1090
  source "$CONF"
  # ControlMaster: abre a conexão (e pede a senha) uma vez só por execução do script
  SSH_OPTS=(-p "$R_PORT" -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-igpr-%r@%h:%p" -o ControlPersist=60)
}

remote() {   # roda um comando no servidor, na pasta do repositório
  if [[ -n "${IGPR_FAKE_REMOTE:-}" ]]; then          # teste local, sem servidor
    (cd "$IGPR_FAKE_REMOTE" && bash -c "$1")
  else
    ssh "${SSH_OPTS[@]}" "$R_USER@$R_HOST" "cd $(printf '%q' "$R_DIR") && $1"
  fi
}

# ------------------------------------------------------------------ análise local
analyze() {
  local run="exp_results/igpr/$RUN_ID"
  [[ -d "$run" ]] || { echo "não encontrei $run; baixe primeiro (sem --analyze-only)" >&2; exit 1; }
  local py="${PYTHON:-python}"
  if ! "$py" -c "import pandas, matplotlib, numpy" 2>/dev/null; then
    echo "o Python atual ($(command -v "$py")) não tem pandas/matplotlib. Rode antes: conda activate marllib" >&2
    exit 1
  fi
  local n_done
  n_done=$(find "$run" -path '*/seed_*/DONE' | wc -l | tr -d ' ')
  echo
  echo "== análise de $run ($n_done runs terminadas)"
  local variants
  variants=$(find "$run" -mindepth 1 -maxdepth 1 -type d -name '*_*' ! -name analysis ! -name logs \
             -exec basename {} \; | sed 's/^[a-z0-9]*_//' | sort -u)
  local four=()
  for v in baseline context reg full; do grep -qx "$v" <<<"$variants" && four+=("$v"); done
  [[ ${#four[@]} -gt 0 ]] || four=(baseline full)

  set -x
  "$py" analysis/analyze_igpr.py "$run"
  "$py" analysis/analyze_igpr.py "$run" --exclude-stuck --out "$run/analysis/sem_presos"
  "$py" analysis/plot_igpr_curves.py "$run" --metric return
  "$py" analysis/plot_igpr_curves.py "$run" --metric score
  "$py" analysis/plot_igpr_curves.py "$run" --metric score --variants "${four[@]}"
  "$py" analysis/plot_igpr_curves.py "$run" --metric score --exclude-stuck --out "$run/analysis/figures/sem_presos"
  "$py" analysis/plot_igpr_curves.py "$run" --metric score --exclude-stuck --variants "${four[@]}" \
        --out "$run/analysis/figures/sem_presos"
  "$py" analysis/plot_igpr_curves.py "$run" --metric score --exclude-stuck --per-algo \
        --out "$run/analysis/figures/individuais"
  "$py" analysis/plot_igpr_curves.py "$run" --metric score --exclude-stuck --per-algo --variants "${four[@]}" \
        --out "$run/analysis/figures/individuais"
  "$py" analysis/plot_slides.py "$run"
  "$py" analysis/plot_slides.py "$run" --metric score
  { set +x; } 2>/dev/null
  echo
  echo "pronto:"
  echo "  tabelas:          $run/analysis/sem_presos/summary.md"
  echo "  gráficos artigo:  $run/analysis/figures/ (sem_presos/, individuais/)"
  echo "  gráficos slides:  $run/analysis/slides/ (score/ = escore normalizado)"
}

# ------------------------------------------------------------------ main
case "$MODE" in
  status)
    load_conf
    remote "python3 server/igpr_server.py status"
    ;;
  analyze)
    analyze
    ;;
  fetch)
    load_conf
    mkdir -p exp_results/igpr
    echo "== baixando exp_results/igpr/$RUN_ID de $R_USER@$R_HOST:$R_DIR"
    remote "test -d exp_results/igpr/$RUN_ID" \
      || { echo "não existe exp_results/igpr/$RUN_ID no servidor (veja: bash server/fetch_results.sh status)" >&2; exit 1; }
    # tar pelo próprio SSH: funciona com qualquer rsync/tar do macOS e baixa só os arquivos úteis
    remote "cd exp_results/igpr && find $RUN_ID -type f \( -name config.json -o -name DONE \
              -o -name progress.csv -o -path '*/env_episodes/*' -o -path '$RUN_ID/analysis/*' \
              -o -path '$RUN_ID/logs/*' \) -print0 | tar czf - --null -T -" \
      | tar xzf - -C exp_results/igpr
    n_done=$(find "exp_results/igpr/$RUN_ID" -path '*/seed_*/DONE' | wc -l | tr -d ' ')
    size=$(du -sh "exp_results/igpr/$RUN_ID" | cut -f1)
    echo "ok: exp_results/igpr/$RUN_ID ($size, $n_done runs terminadas)"
    if [[ "$ANALYZE" == 1 ]]; then analyze; fi
    ;;
esac
