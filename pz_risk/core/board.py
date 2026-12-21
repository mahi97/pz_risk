import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
from loguru import logger

from pz_risk.core.card import CARD_FIX_SCORE, Card, CardType
from pz_risk.core.gamestate import GameState
from pz_risk.core.player import Player
from pz_risk.utils import flatten, single_roll

BOARDS = {}
_MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"


class Board:
    def __init__(self, graph: nx.Graph, info, pos=None):
        self.g = graph
        self.pos = pos
        self.dice_rng = None  # Unseeded boards use the default dice stream.
        self.players = []
        self.cards = []
        self.last_attack = (None, None)
        self.state = GameState.StartTurn
        self.info = info
        self.n_grps = info['num_of_groups']
        self.n_cards = self.g.number_of_nodes() + self.info['num_of_wild']

    def valid_actions(self, player):
        """
            :player
            return:
                bool: isDeterministic?
                list: action list
        """
        acts = []
        if self.state == GameState.Reinforce:
            acts = self.player_nodes(player)
        elif self.state == GameState.Card:
            acts = [0, 1] if len(self.players[player].cards) < 5 else [1]
        elif self.state == GameState.Attack:
            edges = self.player_attack_edges(player)
            acts = [(1, (None, None))]
            # assert action[0] <= 1, 'Attack Finished should be 0 or 1: {}'.format(action[0])
            acts += [(0, e) for e in edges]
        elif self.state == GameState.Move:
            u = max(0, self.g.nodes[self.last_attack[1]]['units'] - 3)
            acts = [i for i in range(u+1)]
        elif self.state == GameState.Fortify:
            cc = self.player_connected_components(player)
            acts = [(1, None, None, None)]
            for c in cc:
                for a in c:
                    for b in c:
                        if a != b and self.g.nodes[a]['units'] > 1:
                            acts.append((0, a, b, self.g.nodes[a]['units'] - 1))

        return self.state != GameState.Attack, acts

    def can_fortify(self, player):
        cc = self.player_connected_components(player)
        branches = []
        potential_sources = []
        for c in cc:
            potential_source = [node for node in c if self.g.nodes[node]['units'] >= 2]
            branches.append(len(potential_source) * (len(c) - 1))
            potential_sources.append(potential_source)
        return sum(branches) > 0

    def can_attack(self, player):
        return len(self.player_attack_edges(player))

    def can_card(self, player):
        if self.players[player].num_cards() >= 5:
            return True

        if self.players[player].num_cards() >= 3 and self.state == GameState.StartTurn:
            ct = {t: 0 for t in [CardType.Infantry, CardType.Cavalry, CardType.Artillery]}
            for ctype, clist in self.players[player].cards.items():
                if ctype == CardType.Wild:
                    ct[CardType.Infantry] += len(clist)
                    ct[CardType.Cavalry] += len(clist)
                    ct[CardType.Artillery] += len(clist)
                else:
                    ct[ctype] += len(clist)
            if max(ct.values()) >= 3 or min(ct.values()) == 1:
                return True
        return False

    def calc_units(self, player):
        nodes_controlled = len([i for i in self.g.nodes(data='player') if i[1] == player])
        node_unit = max(3, nodes_controlled // 3)
        group_unit = self.player_group_reward(player)

        return group_unit + node_unit

    def next_state(self, player, state, attack_succeed, attack_finished, game_over):
        next_state = {
            GameState.StartTurn: GameState.Card if self.can_card(player) else GameState.Reinforce,
            GameState.Card: GameState.Reinforce,
            GameState.Reinforce:
                GameState.Reinforce if self.players[player].placement > 0
                else GameState.Attack if self.can_attack(player)
                else GameState.Fortify if self.can_fortify(player)
                else GameState.StartTurn,
            GameState.Attack:
                GameState.EndTurn if game_over
                else GameState.Move if attack_succeed
                else GameState.Fortify if attack_finished and self.can_fortify(player)
                else GameState.StartTurn if attack_finished
                else GameState.Attack if self.can_attack(player)
                else GameState.Fortify if self.can_fortify(player)
                else GameState.StartTurn,
            GameState.Move:
                GameState.Card if self.can_card(player)
                else GameState.Attack if self.can_attack(player)
                else GameState.Fortify if self.can_fortify(player)
                else GameState.StartTurn,
            GameState.Fortify: GameState.StartTurn,
            GameState.EndTurn: GameState.EndTurn
        }
        self.state = next_state[state]

    def player_nodes(self, player):
        return [n[0] for n in self.g.nodes(data=True) if n[1]['player'] == player]

    def player_units(self, player):
        return sum([n[1]['units'] for n in self.g.nodes(data=True) if n[1]['player'] == player])

    def player_group_reward(self, player):
        group = {gid + 1: True for gid in range(self.n_grps)}
        for n in self.g.nodes(data=True):
            if n[1]['player'] != player:
                group[n[1]['gid']] = False
        return sum([self.info['group_reward'][str(k)] for k, v in group.items() if v])

    def DFS(self, node, player, visited):
        gp = lambda x: self.g.nodes[x]['player']
        visited[node] = True
        for a in self.g.adj[node]:
            if gp(a) == player and visited[a] is False:
                self.DFS(a, player, visited)

    def player_connected_components(self, player):
        nodes = self.player_nodes(player)
        visited = {n: False for n in nodes}
        cc = []
        for n in nodes:
            if visited[n] is False:
                self.DFS(n, player, visited)
                cc.append([k for k, v in visited.items() if v and k not in flatten(cc)])
        return cc

    def player_attack_edges(self, player):
        ee = []
        for e in self.g.edges:
            if not self.g.nodes[e[0]]['player'] != self.g.nodes[e[1]]['player']:
                continue
            if player == self.g.nodes[e[0]]['player'] and self.g.nodes[e[0]]['units'] >= 2:
                ee.append(e)
            if player == self.g.nodes[e[1]]['player'] and self.g.nodes[e[1]]['units'] >= 2:
                ee.append((e[1], e[0]))
        return ee

    def reset(self, n_agent, *, allow_remainder=False):
        n_cells = self.g.number_of_nodes()
        n_cell_per_agent = n_cells // n_agent
        n_unit_per_agent = self.info['num_of_unit']
        uneven = n_cells % n_agent != 0
        assert not uneven or (allow_remainder and n_cell_per_agent >= 2)

        remaining_cells = [i for i in self.g.nodes()]
        for i in range(n_agent):
            # For uneven maps follow the archived allocator. The last seat gets
            # the remainder with one additional starting unit per extra territory.
            if uneven and i == n_agent - 1:
                cells = remaining_cells
            else:
                cells = random.sample(remaining_cells, n_cell_per_agent)
            remaining_cells = [c for c in remaining_cells if c not in cells]
            nx.set_node_attributes(self.g, {c: int(1) for c in cells}, 'units')
            nx.set_node_attributes(self.g, {c: i for c in cells}, 'player')
            t = n_unit_per_agent - n_cell_per_agent
            left_unit = t
            for j, cell in enumerate(cells):
                if left_unit <= 0:
                    break
                x = left_unit if j + 1 == len(cells) else random.randint(1, min(left_unit, t // 3))
                left_unit -= x
                nx.set_node_attributes(self.g, {cell: int(x + 1)}, 'units')
        self.state = GameState.Reinforce
        self.last_attack = (None, None)

        # Initial Cards
        self.cards = [Card(i, CardType(np.random.randint(len(CardType) - 1))) for i in self.g.nodes()]
        self.cards += [Card(-1, CardType.Wild) for _ in range(self.info['num_of_wild'])]

        # Initial Player
        self.players = [Player(i, 3) for i in range(n_agent)]

    def apply_best_match(self, player):
        ct = {t: 0 for t in [CardType.Infantry, CardType.Cavalry, CardType.Artillery]}
        cnt = 0
        used = []
        for ctype, clist in self.players[player].cards.items():
            if ctype == CardType.Wild:
                if len(clist) > 0:
                    self.players[player].cards[CardType.Wild].pop(-1)
                    cnt += 1
                    ct[CardType.Infantry] += len(clist)
                    ct[CardType.Cavalry] += len(clist)
                    ct[CardType.Artillery] += len(clist)
            else:
                ct[ctype] += len(clist)
        if min(ct.values()) == 1:
            match_type = CardType.Wild
            for ctype, clist in self.players[player].cards.items():
                if len(clist) >= 1:
                    used.append(clist.pop(-1))
                    cnt += 1
                if cnt == 3:
                    break
        else:
            match_type = CardType.Artillery if ct[CardType.Artillery] >= 3 - cnt \
                else CardType.Cavalry if ct[CardType.Cavalry] >= 3 - cnt \
                else CardType.Infantry
            used += [self.players[player].cards[match_type].pop(-1) for _ in range(3 - cnt) if
                     len(self.players[player].cards[match_type])]
        self.players[player].placement += CARD_FIX_SCORE[match_type]
        for c in used:
            c.owner = -1

    def give_card(self, player):
        self.players[player].deserve_card = False
        remaining_cards = [c for c in self.cards if c.owner == -1]
        card = np.random.choice(remaining_cards)
        self.players[player].cards[card.type].append(card)
        card.owner = player

    def step(self, agent, actions, left=None):
        attack_succeed = False
        attack_finished = False
        if self.state == GameState.StartTurn:
            self.players[agent].placement = self.calc_units(agent)
            self.next_state(agent, self.state, False, False, False)
            return
        elif self.state == GameState.Reinforce:
            self.g.nodes[actions]['units'] += 1
            self.players[agent].placement -= 1
        elif self.state == GameState.Card:
            if actions:
                self.apply_best_match(agent)
        elif self.state == GameState.Attack:
            attack_finished = actions[0]
            if not attack_finished:
                src = actions[1][0]
                trg = actions[1][1]
                src_unit = self.g.nodes[src]['units']
                trg_unit = self.g.nodes[trg]['units']
                if left:
                    src_loss = min(src_unit, src_unit - left)
                    trg_loss = min(trg_unit, trg_unit + left)
                else:
                    src_loss, trg_loss = single_roll(src_unit - 1, trg_unit, generator=self.dice_rng)
                nx.set_node_attributes(self.g, {src: int(src_unit - src_loss)}, 'units')
                nx.set_node_attributes(self.g, {trg: int(trg_unit - trg_loss)}, 'units')

                if self.g.nodes[trg]['units'] == 0:
                    self.g.nodes[trg]['player'] = self.g.nodes[src]['player']
                    self.g.nodes[trg]['units'] = self.g.nodes[src]['units'] - 1
                    self.g.nodes[src]['units'] = 1
                    self.last_attack = (src, trg)
                    attack_succeed = True
                    self.players[agent].deserve_card = True
                    target_p = self.g.nodes[trg]['player']
                    p = self.g.nodes[trg]['player']
                    if len(self.player_nodes(target_p)) == 0:
                        logger.info('Player {} is Killed by Player {}'.format(target_p, p))
                        for ctype, clist in self.players[target_p].cards.items():
                            for c in clist:
                                c.owner = p
                                self.players[p].cards[ctype].append(c)
                            clist.clear()
        elif self.state == GameState.Move:
            self.g.nodes[self.last_attack[0]]['units'] += int(actions)
            self.g.nodes[self.last_attack[1]]['units'] -= int(actions)
        elif self.state == GameState.Fortify:
            if not actions[0]:
                self.g.nodes[actions[1]]['units'] -= int(actions[3])
                self.g.nodes[actions[2]]['units'] += int(actions[3])

        self.next_state(agent, self.state, attack_succeed, attack_finished,
                        len(self.player_nodes(agent)) == len(self.g.nodes()))
        if self.state == GameState.StartTurn and self.players[agent].deserve_card:
            self.give_card(agent)


def register_map(name, filepath):
    global BOARDS
    path = Path(filepath)
    with path.open() as handle:
        m = json.load(handle)
    g = nx.Graph()
    g.add_nodes_from([(cell['id'], cell) for cell in m['cells']])
    g.add_edges_from([e for e in m['edges']])
    assert min([d[1] for d in g.degree()]) > 0

    BOARDS[name] = Board(g, m['info'])


def _register_builtin_maps():
    for name in ("world", "4node", "6node", "8node"):
        register_map(name, _MAPS_DIR / f"{name}.json")


_register_builtin_maps()
