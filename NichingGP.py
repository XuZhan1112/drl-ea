import operator
import random
from deap import base, creator, tools, gp
import math
import pickle
import time
import os
import csv
from datetime import datetime
import multiprocessing
import numpy as np
from D3QN import D3QN
from simulation import create_random_dataset, evaluate_gp_rule, record_decision_situations


class CustomPrimitiveSet(gp.PrimitiveSet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._custom_terminal_ratio = 0.1

    @property
    def terminalRatio(self):
        total = float(self.terms_count + self.prims_count)
        if total == 0:
            return 0
        return self._custom_terminal_ratio

    @terminalRatio.setter
    def terminalRatio(self, value):
        self._custom_terminal_ratio = value


def protected_divide(x, y):
    return x / y if y != 0 else 1


pset = CustomPrimitiveSet("MAIN", 14)
pset.addPrimitive(operator.add, 2)
pset.addPrimitive(operator.sub, 2)
pset.addPrimitive(operator.mul, 2)
pset.addPrimitive(protected_divide, 2)
pset.addPrimitive(max, 2)
pset.addPrimitive(min, 2)

pset.renameArguments(
    ARG0='QLEN',
    ARG1='QWL',
    ARG2='UT',
    ARG3='DT',
    ARG4='PT',
    ARG5='TQT',
    ARG6='WWT',
    ARG7='TWT',
    ARG8='TDD',
    ARG9='SLK',
    ARG10='RTC',
    ARG11='RTW',
    ARG12='TWL',
    ARG13='EDTR'
)
pset.terminalRatio = 0.1

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin, pc=None)

toolbox = base.Toolbox()


def create_individual():
    expr1 = gp.genHalfAndHalf(pset, min_=2, max_=6)
    tree1 = gp.PrimitiveTree(expr1)
    ind = creator.Individual(tree1)
    return ind


toolbox.register("individual", create_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=2, max_=6)


def mate(ind1, ind2):
    gp.cxOnePoint(ind1, ind2)
    return ind1, ind2


def mutate(ind):
    gp.mutUniform(ind, expr=toolbox.expr, pset=pset)
    return ind,


def distance(pc1, pc2):
    return np.linalg.norm(np.array(pc1) - np.array(pc2))


def min_swaps_to_sort(a, b):
    index_map = {value: idx for idx, value in enumerate(b)}
    visited = [False] * len(a)
    swaps = 0
    for i in range(len(a)):
        if visited[i] or a[i] == b[i]:
            continue
        cycle_size = 0
        x = i
        while not visited[x]:
            visited[x] = True
            x = index_map[a[x]]
            cycle_size += 1
        if cycle_size > 1:
            swaps += (cycle_size - 1)
    return swaps


def cal_PC(reference_rule, selected_rule, decision_situations):
    ds = decision_situations
    pc = []

    reference_rule = gp.compile(reference_rule, pset=pset)
    selected_rule = gp.compile(selected_rule, pset=pset)

    for record in ds:
        score_ref = []
        score_sel = []
        for T in record.terminals:
            s1 = reference_rule(*T)
            score_ref.append(s1)
            s2 = selected_rule(*T)
            score_sel.append(s2)

        sorted_indices = np.argsort(score_ref)[::-1]
        rank_ref = np.zeros_like(sorted_indices)
        rank_ref[sorted_indices] = np.arange(1, len(score_ref) + 1)

        sorted_indices = np.argsort(score_sel)[::-1]
        rank_sel = np.zeros_like(sorted_indices)
        rank_sel[sorted_indices] = np.arange(1, len(score_sel) + 1)

        swaps = min_swaps_to_sort(rank_ref, rank_sel)
        pc.append(swaps)
    return pc


def cal_PC2(reference_rule, selected_rule, decision_situations):
    ds = decision_situations
    pc = []

    reference_rule = gp.compile(reference_rule, pset=pset)
    selected_rule = gp.compile(selected_rule, pset=pset)

    for record in ds:
        score_ref = []
        score_sel = []
        for T in record.terminals:
            s1 = reference_rule(*T)
            score_ref.append(s1)
            s2 = selected_rule(*T)
            score_sel.append(s2)

        max_sel_index = score_sel.index(max(score_sel))

        sorted_ref = sorted(enumerate(score_ref), key=lambda x: x[1], reverse=True)

        rank_map = {}
        rank = 1
        for i, (orig_index, score) in enumerate(sorted_ref):
            if score not in rank_map:
                rank_map[score] = rank
            rank += 1

        rank_in_ref = rank_map[score_ref[max_sel_index]]
        pc.append(rank_in_ref)
    return pc


def CustomVarAnd(population, toolbox, cxpb, mutpb):
    offspring = [toolbox.clone(ind) for ind in population]

    for i in range(1, len(offspring), 2):
        if random.random() < cxpb:
            offspring[i - 1], offspring[i] = toolbox.mate(offspring[i - 1], offspring[i])
            del offspring[i - 1].fitness.values, offspring[i].fitness.values
            offspring[i - 1].pc = None
            offspring[i].pc = None

    for i in range(len(offspring)):
        if random.random() < mutpb:
            offspring[i], = toolbox.mutate(offspring[i])
            del offspring[i].fitness.values
            offspring[i].pc = None
    return offspring


def eaSimpleWithNichingAndElitismAndClearing(
    population, toolbox, cxpb, mutpb, ngen,
    elite_size, nich_size, capacity, sigma,
    env_list, decision_situations, agent_R,
    stats=None, halloffame=None, verbose=__debug__
):
    parent_dir = os.path.dirname("<path>")
    current_time = datetime.now().strftime("%Y%m%d_%H%M")
    folder_path = os.path.join(parent_dir, f'exp_{current_time}')
    os.makedirs(folder_path, exist_ok=True)
    csv_file = os.path.join(folder_path, 'best_individuals.csv')
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Generation', 'Niching1', 'fit1', 'Niching2', 'fit2',
                         'Niching3', 'fit3', 'Niching4', 'fit4'])

    def get_env_pair_by_gen(gen):
        group_idx = ((gen - 1) // 2) * 2
        idx = group_idx % len(env_list)
        return env_list[idx:idx + 2]

    for gen in range(1, ngen + 1):
        print(f"--- Generation {gen} ---")

        current_envs = get_env_pair_by_gen(gen)
        fitnesses = toolbox.map(toolbox.evaluate, [(ind, current_envs, agent_R) for ind in population])
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit

        population.sort(key=lambda ind: ind.fitness.values[0])

        remaining_ds = [d for d in decision_situations if d.task_num >= 5]
        ds = random.sample(remaining_ds, 20) if len(remaining_ds) >= 20 else random.choices(
            remaining_ds, k=20)
        best_ind = tools.selBest(population, 1)[0]
        for indi in population:
            indi.pc = cal_PC2(best_ind, indi, ds)

        for i in range(len(population)):
            if population[i].fitness.values[0] == float('inf'):
                continue
            size = 1
            for j in range(i + 1, len(population)):
                if distance(population[i].pc, population[j].pc) <= sigma:
                    if size == capacity:
                        population[j].fitness.values = (float('inf'),)
                    else:
                        size += 1

        best_four_individuals = tools.selBest(population, 4)

        with open(csv_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            row = [gen]
            for ind in best_four_individuals:
                row.append(str(ind))
                row.append(ind.fitness.values[0])
            writer.writerow(row)

        with open(os.path.join(folder_path, f'best_inds_gen_{gen}.pkl'), 'wb') as f:
            pickle.dump(best_four_individuals, f)

        fitness_values = [best_four_individuals[i].fitness.values[0] for i in range(4)]
        print(f"Gen {gen} fitness: {', '.join(map(str, fitness_values))}")

        elite_individuals = tools.selBest(population, elite_size)
        offspring = toolbox.select(population, len(population) - len(elite_individuals))
        offspring = CustomVarAnd(offspring, toolbox, cxpb, mutpb)
        population = elite_individuals + offspring


toolbox.register("select", tools.selTournament, tournsize=4)
toolbox.register("mate", mate)
toolbox.register("mutate", mutate)
toolbox.decorate("mutate", gp.staticLimit(key=lambda ind: ind.height, max_value=8))
toolbox.decorate("mate", gp.staticLimit(key=lambda ind: ind.height, max_value=8))
toolbox.register("compile", gp.compile, pset=pset)


def evaluate_tree(individual, env_list, agent_R):
    func1 = gp.compile(expr=individual, pset=pset)
    fitness = 0
    for env in env_list[:2]:
        tardiness = evaluate_gp_rule(agent_R, env, func1)
        fitness += tardiness
    return (fitness,)


def evaluate_wrapper(args):
    ind, env_list, agent_R = args
    return evaluate_tree(ind, env_list, agent_R)


toolbox.register("evaluate", evaluate_wrapper)


def main():
    pool = multiprocessing.Pool(processes=8)
    toolbox.register("map", pool.map)

    POP_SIZE = 200
    CX_RATE = 0.8
    MUT_RATE = 0.15
    N_GEN = 50

    InsConfigs = None  # Load from config

    env_list = []
    for _ in range(110):
        env = create_random_dataset(
            InsConfigs.numMobileDevices, InsConfigs.numEdgeServers,
            InsConfigs.numCenterServers, InsConfigs.numWorkflows,
            InsConfigs.lambdaRate, InsConfigs.datasetScale
        )
        env_list.append(env)

    decision_situations = record_decision_situations(
        env_list[0], routing_mode="EFT", sequencing_mode="FCFS"
    )

    agent_R = D3QN(
        alpha=0.0003, state_dim=5 * 41, action_dim=41,
        fc1_dim=256, fc2_dim=256, ckpt_dir="",
        gamma=0.99, tau=0.005, epsilon=1.0, eps_end=0.1, eps_dec=2e-4,
        max_size=1000000, batch_size=256
    )
    agent_R.load_models(245)

    population = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(10)

    eaSimpleWithNichingAndElitismAndClearing(
        population, toolbox,
        cxpb=CX_RATE, mutpb=MUT_RATE, ngen=N_GEN,
        elite_size=10, sigma=0, capacity=1, nich_size=4,
        env_list=env_list, decision_situations=decision_situations,
        agent_R=agent_R,
        stats=None, halloffame=hof, verbose=True
    )

    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
