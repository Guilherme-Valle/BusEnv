# IGPR — ablação no BusEnv

Tudo o que está aqui fica **do lado dos algoritmos e do treino**. O ambiente
(`src/envs/sunt_env.py`) é usado exatamente como está no commit `fa64447`:
regimes da Tabela 1 e canal de contexto ESCP.

| Arquivo | O que faz |
|---|---|
| `core.py` | Estado do IGPR dentro do modelo: janela de erros do crítico, detector μ+κσ, v̂, ĉ, λ_t, âncora dinâmica e máscara do contexto |
| `policies.py` | Envolve a loss original de IA2C, IPPO, MAA2C e IDQN e soma λ_t·‖θ−θ_ref‖² |
| `dqn_model.py` | Rede Q do IDQN com o estado do IGPR |
| `busenv_adapter.py` | Adaptador de treino: rotas fixas por seed, troca de regime por passos, escala das observações, estados absorventes no MAA2C (crítico centralizado) e log por episódio |
| `callbacks.py` | Métricas por regime no `progress.csv` e no TensorBoard |
| `sunt_bus_igpr.yaml` | Configuração do MARLlib para estas runs (o `src/sunt_bus.yaml` do grupo não é alterado) |
| `route_draws/` | Rotas sorteadas para cada seed, o que garante as mesmas rotas em todas as variantes |

## Como rodar

```bash
# uma run
PYTHONPATH=src:BusEnv/MARLlib python src/pipelines/train_igpr.py --algo ia2c --variant full --seed 0 --local-mode

# bateria completa: 4 algoritmos × 5 variantes × 5 seeds, 900k passos, troca a cada 50k
PARALLEL=4 ./run_igpr_ablation.sh

# níveis de referência (aleatória = 0, melhor regra simples do regime = 1) e análise
python analysis/compute_reference_levels.py --seeds 0 1 2 3 4
python analysis/analyze_igpr.py exp_results/igpr/<RUN_ID>
```

## Orçamento igual

Todas as runs param em `--stop-timesteps` passos do ambiente, e o regime muda a
cada `--switch-every-steps` passos (Normal → Peak → Adverse → ...). Com isso,
todo algoritmo, variante e seed enfrenta os mesmos regimes nos mesmos pontos do
treino. A troca acontece no primeiro reset depois do limite e nunca interrompe
um dia no meio. Para usar o relógio original do ambiente (a cada 50 episódios),
passe `--schedule episodes`.
