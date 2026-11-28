"""Exact preparation and goal-dependent feedback control on a finite body."""

from dataclasses import dataclass

from .diagnosis import Experiment, rank_graph, reachable_beliefs
from .evidence import EvidenceError, check_replay
from .task_formation import by_belief, reference_beliefs


@dataclass(frozen=True)
class SequenceTask:
    probes: Experiment
    commands: tuple[str, ...]
    transitions: dict[str, tuple[tuple[int, str], ...]]
    goals: dict[str, frozenset[str]]

    def __post_init__(self):
        states = self.probes.transitions.keys()
        if not states or not self.probes.initial or not self.probes.initial <= states or states != self.probes.labels.keys():
            raise ValueError("invalid initial or labeled state domain")
        if not self.goals or any(type(goal) is not str or not targets <= states for goal, targets in self.goals.items()):
            raise ValueError("each named goal must use the declared state domain")
        for names, moves in ((self.probes.actions, self.probes.transitions), (self.commands, self.transitions)):
            if len(set(names)) != len(names) or any(type(name) is not str for name in names) or moves.keys() != states:
                raise ValueError("each stage needs a distinct action menu and a row per state")
            for row in moves.values():
                if len(row) != len(names) or any(type(symbol) is not int or dest not in states for symbol, dest in row):
                    raise ValueError("actions must have a labeled transition at each state")

    def control(self, blind):
        transitions = ({state: tuple((0, dest) for _, dest in row) for state, row in self.transitions.items()}
                       if blind else self.transitions)
        return Experiment(self.commands, self.probes.initial, self.probes.labels, transitions)

    def requested(self, goals):
        selected = tuple(self.goals) if goals is None else tuple(goals)
        if not selected or len(set(selected)) != len(selected) or any(goal not in self.goals for goal in selected):
            raise ValueError("request distinct declared goals")
        return selected


def certificate_rows(graph, actions, ranks, selected):
    rows = []
    for belief in sorted(graph, key=sorted):
        rank = ranks.get(belief)
        move, trap = None, None
        if rank is None:
            trap = {name: next(signal for signal, after in branches.items() if after not in ranks)
                    for name, branches in zip(actions, graph[belief])}
        elif rank:
            move = actions[selected[belief]]
        rows.append({"belief": sorted(belief), "rank": rank, "move": move, "trap": trap})
    return rows


def ready_costs(probes, controls):
    costs = {}
    for belief in probes:
        values = [rank.get(belief) for rank in controls.values()]
        if None not in values:
            costs[belief] = max(values)
    return costs


def budget_frontier(tiers):
    frontier = []
    for tier in tiers:
        probes = tier["initial_probes"]
        if probes is not None and (not frontier or probes < frontier[-1][0]):
            frontier.append([probes, tier["commands"]])
    return frontier


def synthesize_sequence(task, *, blind=False, goals=None):
    goals = task.requested(goals)
    probes = reachable_beliefs(task.probes)
    experiment = task.control(blind)
    deployment = reachable_beliefs(experiment, roots=probes)
    controls = {}
    ranks_by_goal = {}
    for goal in goals:
        ranks, selected = rank_graph(deployment, task.goals[goal].issuperset)
        controls[goal] = certificate_rows(deployment, task.commands, ranks, selected)
        ranks_by_goal[goal] = ranks

    costs = ready_costs(probes, ranks_by_goal)
    tiers = []
    for budget in sorted({0, *costs.values()}):
        ranks, selected = rank_graph(probes, lambda belief: belief in costs and costs[belief] <= budget)
        tiers.append({"commands": budget, "initial_probes": ranks.get(task.probes.initial),
                      "states": certificate_rows(probes, task.probes.actions, ranks, selected)})
    return {"goals": list(goals), "blind": blind, "control": controls, "preparation": tiers,
            "frontier": budget_frontier(tiers)}


def verify_ranks(graph, rows, terminal):
    """Validate minimality and failure from local equations without running synthesis."""
    entries = by_belief({"states": rows})
    check_replay(len(entries), len(rows), "uniquely named beliefs")
    check_replay(entries.keys() == graph.keys(), True, "all and only reachable beliefs")
    ranks = {}
    for belief, row in entries.items():
        check_replay(row["belief"], sorted(belief), "canonical belief")
        rank = row["rank"]
        if rank is not None and (type(rank) is not int or rank < 0):
            raise EvidenceError("invalid reachability rank")
        ranks[belief] = rank
    for belief, row in entries.items():
        rank = ranks[belief]
        check_replay(rank == 0, terminal(belief), "exact terminal predicate")
        if rank == 0:
            check_replay((row["move"], row["trap"]), (None, None), "stop at zero rank")
        elif rank is None:
            check_replay(row["move"], None, "losing row has no winning move")
            if type(row["trap"]) is not dict:
                raise EvidenceError("losing row needs a trap witness")
            check_replay(row["trap"].keys() == graph[belief].keys(), True, "defeating signal for every move")
            for move, signal in row["trap"].items():
                branches = graph[belief][move]
                check_replay(type(signal) is int and signal in branches, True, "defeating signal is possible")
                check_replay(ranks[branches[signal]], None, "losing set is closed under adversarial responses")
        else:
            check_replay(row["trap"], None, "winning row has no trap witness")
            cost = {}
            for move, branches in graph[belief].items():
                successor_ranks = [ranks[after] for after in branches.values()]
                if None not in successor_ranks:
                    cost[move] = 1 + max(successor_ranks)
            if not cost:
                raise EvidenceError("finite positive rank needs a winning move")
            check_replay(rank, min(cost.values()), "minimal worst-case rank")
            check_replay(cost.get(row["move"]), rank, "chosen move attains that bound")
    return ranks


def verify_sequence(task, certificate, *, blind=False, goals=None):
    goals = task.requested(goals)
    check_replay(certificate["goals"], list(goals), "declared late goals")
    check_replay(certificate["blind"], blind, "declared feedback interface")
    check_replay(set(certificate["control"]), set(goals), "control certificate covers every goal")
    probes = reference_beliefs(task.probes, (task.probes.initial,))
    transitions = reference_beliefs(task.control(blind), probes)
    ranks = {goal: verify_ranks(transitions, certificate["control"][goal], task.goals[goal].issuperset)
             for goal in goals}
    required = {0}
    for belief in probes:
        costs = [ranks[goal][belief] for goal in goals]
        if all(cost is not None for cost in costs):
            required.add(max(costs))
    tiers = certificate["preparation"]
    check_replay([tier["commands"] for tier in tiers], sorted(required), "all readiness change points")
    for tier in tiers:
        budget = tier["commands"]
        ready = {belief for belief in probes if all(ranks[goal][belief] is not None and ranks[goal][belief] <= budget
                                                   for goal in goals)}
        values = verify_ranks(probes, tier["states"], ready.__contains__)
        check_replay(tier["initial_probes"], values[task.probes.initial], "initial preparation bound")
    feasible = [(tier["initial_probes"], tier["commands"]) for tier in tiers if tier["initial_probes"] is not None]
    frontier = [[p, c] for p, c in feasible if not any(
        q <= p and d <= c and (q, d) != (p, c) for q, d in feasible
    )]
    check_replay(certificate["frontier"], frontier, "exact nondominated budget frontier")


def follow(experiment, rows, initial, interact):
    policy = by_belief({"states": rows})
    belief = initial
    trace = []
    if policy[belief]["rank"] is None:
        raise ValueError("no guaranteed policy from this belief")
    while policy[belief]["rank"]:
        move = policy[belief]["move"]
        observation = interact(move)
        branches = experiment.observe(belief, experiment.actions.index(move))
        after = branches.get(observation)
        before_rank = policy[belief]["rank"]
        if after is None or policy[after]["rank"] is None or policy[after]["rank"] >= before_rank:
            raise EvidenceError("runtime feedback departed from the verified ranking")
        trace.append([move, observation, sorted(after)])
        belief = after
    return belief, trace


def prepare(task, certificate, command_budget, probe):
    """Freeze a belief sufficient for any declared late goal at the stated command budget."""
    if type(command_budget) is not int or command_budget < 0:
        raise ValueError("command budget must be nonnegative")
    tier = next(tier for tier in reversed(certificate["preparation"]) if tier["commands"] <= command_budget)
    return follow(task.probes, tier["states"], task.probes.initial, probe)


def act(task, certificate, frozen, goal, command):
    """Follow the goal-conditioned policy using the feedback permitted by the interface."""
    blind = certificate["blind"]

    def observe(move):
        actual = command(move)
        return 0 if blind else actual

    return follow(task.control(blind), certificate["control"][goal], frozen, observe)
