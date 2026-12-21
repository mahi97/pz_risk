# JACOB–HERAT benchmark guide

This repository provides a seeded map generator, the JACOB graph encoder, the single-layer HERAT model and an adapter to the current PZ Risk action space. The [January 2022 code](https://github.com/mahi97/pz_risk/tree/37d380aed4b398606580d9d44b8531c3ae94dbbf) is preserved for comparison.

**Checkpoint status.** The model starts with random weights. The historical default `mini_7/100.pt` is missing and the 146 bundled `mini_*` files have a different parameter layout. Use the archive for reference. Its [agent constructor](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/training/dvn7.py#L60-L65) omits the device argument required by [HATGNN](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/training/gnn.py#L92-L96). The exact run configurations behind the figures remain unverified. Describe any new training as an independent reimplementation and report the code revision, training budget and rules you used.

## Export a position

Run from the repository root. For map export alone, Python 3.10+ and NetworkX 3.2+ are sufficient.

```bash
uv run --no-project --with "networkx>=3.2" python -m pz_risk.research.maps --territories 8 --players 3 --edge-p 0.5 --unit-coef 2 --seed 17 > position.json
```

The JSON contains `parameters`, `nodes` (integer `id`, zero-based `player`, `units`, `gid`) and undirected `edges` listed once. This is a starting position for another engine. The environment's static map files use a different format and its reset method would redraw ownership. Save the JSON for cross-language comparisons. For seed-based replay, record Python and NetworkX versions.

### Which map settings should I use?

Table 2 of the [unpublished manuscript](../NIPS2022.pdf) reports these ranges. They leave the sampling law for some parameters unspecified.

| Setting | Territories T | Players P | Unit coefficient c | Edge probability p |
| --- | --- | --- | --- | --- |
| Train | 2–10 | 2 | 2 | 0.4–0.6 |
| Eval(T) | 2–50 | 2 | 2 | 0.4–0.6 |
| Eval(TP) | 2–50 | 2–5 | 2 | 0.4–0.6 |
| Eval(*) | 2–50 | 2–5 | 1–4 | 0.1–0.9 |

The port follows the [evaluation code](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/evaluate5.py#L47-L79), which requires T ≥ 2P. The old loops exclude their upper bounds. Pass each desired T and P explicitly here.

1. [Topology](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/core/board.py#L338-L357). Draw an undirected Erdős–Rényi graph G(T, p), then add the cycle 0, 1, …, T−1, 0. The default p is 0.5 before adding the cycle.
2. [Ownership and units](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/core/board.py#L200-L231). Sample q = floor(T/P) remaining territories without replacement per player. The final player gets all remaining territories. Every territory receives one unit.
3. For each player start with B = floor(cT) − q extra units. Draw an integer uniformly from 1 to min(remaining, floor(B/3)) for each territory until depleted. Give the last territory any remaining units. This sequential procedure differs from the manuscript's binomial description. The generator rejects the historical empty draw range when B is 1 or 2.

The last player receives an extra unit per remainder territory. The example above yields territory counts 2, 2, 4 and unit totals 16, 16, 18. Disclose any balancing changes. Some [training variants](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/train_vA.py#L74-L104) sampled a nominal unit budget from 2T through 3T−1.

## Score a position in another engine

With the repository on your Python path, the encoder and network only require NetworkX and PyTorch. For the full environment run `uv sync --frozen`. Run `uv run --frozen python -m pz_risk.research` for a quick check. The fixture should produce 12 nodes, 64 directed edges and 86,043 parameters.

```python
import torch
from pz_risk.research.maps import generate_map
from pz_risk.research.jacob import encode
from pz_risk.research.herat import HERAT

torch.manual_seed(17)
board = generate_map(8, 3, edge_p=0.5, unit_coef=2, seed=17)
data = encode(board, players=3)
model = HERAT(width=128).eval()
with torch.inference_mode():
    nodes, edges = model(*data.inputs)

values = nodes[data.players]
owned = [t for t in board if board.nodes[t]["player"] == 0]
logits = nodes[[data.territory[t] for t in owned]]
print(owned, logits.softmax(0).tolist())
```

Pass a simple undirected NetworkX graph with integer territory IDs and node attributes `player` and `units`. Include eliminated seats in `players`. Re-encode after each state change. For a model on another device pass the same `device` to `encode`.

- `data.territory[t]` indexes a reinforcement score. `data.players` selects the per-seat values.
- `data.attack[src, dst]` and `data.fortify[src, dst]` index directed edge scores. Restrict candidates to the acting player's legal actions. The archived policy prepends a skip logit of 0.1 in both phases.
- The four feature columns count ownership, units, outgoing attacks and fortifications. The encoder computes counts directly, avoiding temporary per-unit nodes. It retains territory, player and dummy nodes. Edge types are attack, fortify, ownership and dummy links.
- The [archived encoder](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/utils.py#L248-L413), [HATGNN](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/training/gnn.py#L92-L141) and [EHATConv](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/training/ehat_conv.py#L70-L129) are the references for this PyTorch port. Widths 8, 16, 64 and 128 have 603, 1,819, 22,555 and 86,043 parameters respectively.

## Use the current PZ Risk environment

```python
import torch
from pz_risk import make
from pz_risk.research.herat import HERAT
from pz_risk.research.policy import score_actions

torch.manual_seed(17)
env = make("Risk-Normal-2-v0")
env.reset(seed=17)
model = HERAT().eval()
with torch.inference_mode():
    actions, logits, values = score_actions(model, env.unwrapped.board, env.agent_selection)
    index = torch.distributions.Categorical(logits=logits).sample().item()
    env.step(actions[index])
env.close()
```

The adapter follows `Board.valid_actions` order. The example samples a categorical action like the [archived evaluation policy](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/training/dvn7.py#L142-L151). The single-logit move policy picks the first action. Card decisions use fixed logits matching the action IDs for compatibility with the current environment. To train, leave gradients enabled and provide your own rewards or a reward wrapper. The base environment returns zero.

For sequential replay, seed both PyTorch and `env.reset` as above. Each game has a separate board and the reset seed controls combat dice. Placement, cards and random opponents still use process-wide random streams. Use separate processes for simultaneous seeded matches.

The registered four-player world uses the historical remainder rule. Its 42 territories split into 10, 10, 10, 12 with 20, 20, 20, 22 starting units. Rotate seats to account for the difference. The standard two- and six-player worlds retain their original allocation.

## Historical rules and evaluation

The following describes the archived [HERAT](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/evaluate5.py#L58-L126) and [residual](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/evaluate6.py#L68-L121) evaluators. Running the new model adapter keeps the current environment's rules, including stochastic dice and card awards.

| Choice | Archived behavior |
| --- | --- |
| Cards and combat | Card awards are disabled. Both evaluators select [deterministic boards](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/risk_env.py#L74-L78). One attacker stays behind. The [combat code](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/core/board.py#L286-L335) selects the signed survivor count with the highest [table-based score](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/agents/value.py#L8-L56). The separate stochastic path compares up to three attacking dice against two defending dice, highest first, with ties going to the defender. |
| Reinforcement | Initial placement allowance of three. Later turns receive max(3, floor(territories held / 3)) plus group bonuses. The generated map is a single group. Place one unit per action. |
| Fortification | Skip or transfer all but one unit from a source to another territory in the same friendly connected component. The random sampler chooses an amount separately. See [action generation](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/core/board.py#L52-L130). |
| Opponents | Rotate the focal agent through all seats against [phase-specific random opponents](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/agents/sampling.py#L8-L59). They have a 20% chance to stop attacking and a 20% chance to skip fortification. [MCTS](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/evaluate3.py#L83-L117) is a separate focal baseline. |
| Timeouts | At the step cap, `evaluate5.py` returns [territory share](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/wrappers/dense_reward.py#L23-L34) and counts results ≥ 0.5 as wins in its summary. `evaluate6.py` returns zero at the cap. |

Section 5.2 reports ten maps per sampled setting, all starting orders, 1,000 MCTS rollouts per action and ten samples per stochastic value-lookahead action. [Script defaults](https://github.com/mahi97/pz_risk/blob/37d380aed4b398606580d9d44b8531c3ae94dbbf/pz_risk/training/args.py#L55-L114) include five trials per seat and 100 MCTS rollouts. Resetting the archived environment can reuse a topology.

For a new comparison, save independent positions, rotate the focal seat on the same positions for every policy, and report outright wins, timeouts and territory share separately. Document the combat mode, action budget, opponents and any modifications. A direct match against MCTS answers a different question from the archived evaluation.

[GitHub citation and licensing](../README.md#citation)
