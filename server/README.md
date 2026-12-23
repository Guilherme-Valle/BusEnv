# IGPR no servidor Linux

Um script (`server/igpr_server.py`, só biblioteca padrão do Python) que instala o ambiente
dos experimentos e roda a bateria em segundo plano, resistente a queda do SSH.

## 1ª vez no servidor

```bash
git clone git@github.com:Guilherme-Valle/BusEnv.git
cd BusEnv
git checkout AAMAS/agents-that-adapt-fast

python3 server/igpr_server.py smoke              # instala tudo (~5-15 min na 1ª vez) e testa 1 run curta por algoritmo
python3 server/igpr_server.py resources          # núcleos e memória livres agora, e quem está usando
python3 server/igpr_server.py run --parallel 8   # bateria final em 2º plano: 4 algoritmos × 4 variantes × 8 seeds
```

## Nas próximas vezes

```bash
cd BusEnv && git pull
python3 server/igpr_server.py run --parallel 8   # o setup só é refeito se a receita de instalação mudar
```

## Etapas: o progresso nunca se perde

Cada run é treinada em etapas de 500 mil passos (`--segment-steps`, padrão do `run_igpr_final.py`).
Ao fim de cada etapa o estado completo do treino é salvo em `<run>/<algo>_<variante>/seed_<k>/checkpoint/`
(rede, otimizador, exploração, memória de replay do IDQN, âncora e detector do IGPR, relógio de
regimes do ambiente) e a etapa seguinte é um processo novo que continua dali. Ao carregar, o estado
é conferido com o que foi salvo; se não bater, a etapa para com erro em vez de seguir errada.

- Se o servidor cair ou você der `stop`, `resume` continua cada run da última etapa salva
  (perde no máximo a etapa em andamento, ~1 a 2,5 h).
- Nada é apagado: uma run que não pode continuar (sem etapa salva) é movida para `<run>/_parciais/`.
- As runs mais curtas vão primeiro (IA2C, MAA2C/IPPO, IDQN), então os resultados aparecem cedo.
- Cada etapa só começa com pelo menos 20% da RAM do servidor livre (`--min-free-mem 0.2`) e
  5 GB livres no disco dos resultados (`--min-free-disk-gb 5`); senão espera e avisa no log.
- Os registros internos que a biblioteca de treino cria a cada etapa são apagados ao fim dela.
- `--segment-steps 0` volta ao modo antigo (run inteira num processo).

## Comandos

| Comando | O que faz |
|---|---|
| `setup` | Instala ou confere o ambiente (idempotente) |
| `resources` | Núcleos ociosos, memória e disco livres, uso de CPU por usuário, suas runs ativas |
| `smoke` | Teste rápido: uma run de 6 mil passos de cada algoritmo |
| `run --parallel N [opções]` | Inicia a bateria em 2º plano; aceita as opções do `run_igpr_final.py` |
| `status` | Runs prontas, último progresso, tempo restante estimado e falhas |
| `log` | Acompanha o log ao vivo (Ctrl+C sai só do log; a bateria continua) |
| `stop` | Interrompe a bateria e as runs em andamento |
| `resume [--parallel N]` | Retoma a última bateria (runs prontas são puladas); pode mudar só o paralelismo |
| `shell` | Imprime os `export` para usar o ambiente à mão: `eval "$(python3 server/igpr_server.py shell)"` |

Exemplos de `run`:

```bash
python3 server/igpr_server.py run --parallel 24                          # nº de runs simultâneas
python3 server/igpr_server.py run --run-id final_srv_b --seeds 0 1 2 3   # outra bateria, só 4 seeds
python3 server/igpr_server.py run --algos ia2c maa2c --variants baseline full
python3 server/igpr_server.py run --script run_igpr_validation.py --steps 300000
```

`--parallel` é obrigatório: cada run usa ~1 núcleo e até ~1,5 GB de RAM, então N runs = N núcleos.
As runs rodam com prioridade baixa (`nice 10`) para não disputar CPU com os outros usuários;
`--nice 0` volta à prioridade normal.

## Onde fica cada coisa

- Resultados: `exp_results/igpr/<run-id>/` (padrão `final_900k_servidor`), com análise em `analysis/summary.md` e figuras em `analysis/figures/`.
- Log da bateria: `logs/servidor/<run-id>.log`; logs por run: `exp_results/igpr/<run-id>/logs/`.
- Ambiente e caches ficam na pasta que contém o repositório (ex.: `/mnt/ssd1/<usuario>/`), nunca no `/home`:
  `envs/marllib/` (env conda), `miniconda3/` (só se o servidor não tiver conda), `.cache/` (pip/conda), `.tmp/` (temporários do Ray).
  Outra pasta: `export IGPR_WORKDIR=/outro/lugar`.
- MARLlib: `third_party/MARLlib`, no commit 80e9973.

## Trazer os resultados para o Mac

No Mac, na raiz do repositório (na 1ª vez pergunta usuário, endereço, porta e pasta do servidor
e salva em `server/remote.conf`, que fica fora do git):

```bash
bash server/fetch_results.sh status                  # progresso da bateria, visto do Mac
bash server/fetch_results.sh                         # baixa exp_results/igpr/final_900k_servidor
conda activate marllib
bash server/fetch_results.sh final_900k_servidor --analyze   # baixa e gera tabelas e gráficos aqui
```

Baixa só o que a análise usa (`config.json`, `DONE`, `env_episodes/`, `progress.csv`, `analysis/`,
`logs/`), sem os checkpoints do Ray, que ocupam GBs. Pode rodar com a bateria em andamento: a análise
usa só as runs terminadas, e rodar de novo atualiza a cópia local.

O `--analyze` gera o mesmo conjunto da `final_900k`: `analysis/summary.md`, `analysis/sem_presos/`
(tabelas sem episódios presos), `analysis/figures/` (com `sem_presos/` e `individuais/`) e
`analysis/slides/` (com `score/`).

## Opções do setup

- `--python /caminho/python3.8`: usa esse Python para criar um venv em vez do conda.
- `--env-name NOME`: outro nome para o env (padrão `marllib`, em `envs/NOME`).
- `--torch-cpu`: instala o PyTorch só-CPU (download menor; os experimentos não usam GPU).
- `--force`: refaz a instalação.

Se o servidor não tiver conda, o script instala o Miniconda na pasta de trabalho, sem pedir root.
