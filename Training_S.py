import os
import time
import operator
import pickle
from datetime import datetime
from deap import gp

from D3QN import D3QN
from Configs import InstanceConfigs, SequencingAgentConfigs, RoutingAgentConfigs
from utils import create_directory
from simulation import create_random_dataset, run_sequencing_episode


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
    ARG0='QLEN', ARG1='QWL', ARG2='UT', ARG3='DT',
    ARG4='PT', ARG5='TQT', ARG6='WWT', ARG7='TWT',
    ARG8='TDD', ARG9='SLK', ARG10='RTC', ARG11='RTW',
    ARG12='TWL', ARG13='EDTR'
)
pset.terminalRatio = 0.1


def main(InsConfigs, RAConfigs, SAConfigs, gp_dir):
    current_time = datetime.now().strftime("%m%d_%H%M")
    folder_name = (
        f"SA{current_time}{InsConfigs.datasetScale}"
        f"D{InsConfigs.numMobileDevices}E{InsConfigs.numEdgeServers}"
        f"C{InsConfigs.numCenterServers}W{InsConfigs.numWorkflows}"
        f"L{InsConfigs.lambdaRate}/"
    )
    model_dir = os.path.join("", folder_name)
    model_dir = os.path.join(model_dir, "SequencingAgent/")
    create_directory(model_dir, sub_dirs=['Q_eval', 'Q_target'])

    with open(gp_dir, "rb") as f:
        best_individuals = pickle.load(f)
    nich1 = gp.compile(best_individuals[0], pset=pset)
    nich2 = gp.compile(best_individuals[1], pset=pset)
    nich3 = gp.compile(best_individuals[2], pset=pset)
    nich4 = gp.compile(best_individuals[3], pset=pset)
    gp_rules = [nich1, nich2, nich3, nich4]

    InsConfigs.print_params()
    InsConfigs.save_configs(model_dir)
    SAConfigs.print_params()
    SAConfigs.save_configs(model_dir)

    routing_state_dim = 5 * (InsConfigs.numEdgeServers + InsConfigs.numCenterServers + 1)
    routing_action_dim = InsConfigs.numEdgeServers + InsConfigs.numCenterServers + 1

    agent_R = D3QN(
        alpha=RAConfigs.alpha,
        state_dim=routing_state_dim,
        action_dim=routing_action_dim,
        fc1_dim=RAConfigs.fc1_dim,
        fc2_dim=RAConfigs.fc2_dim,
        ckpt_dir="",
        gamma=RAConfigs.gamma, tau=RAConfigs.tau,
        epsilon=RAConfigs.epsilon, eps_end=RAConfigs.eps_end,
        eps_dec=RAConfigs.eps_dec,
        max_size=RAConfigs.max_size, batch_size=RAConfigs.batch_size
    )
    agent_R.load_models(85)

    agent_S = D3QN(
        alpha=SAConfigs.alpha,
        state_dim=16,
        action_dim=4,
        fc1_dim=SAConfigs.fc1_dim,
        fc2_dim=SAConfigs.fc2_dim,
        ckpt_dir=model_dir,
        gamma=SAConfigs.gamma, tau=SAConfigs.tau,
        epsilon=SAConfigs.epsilon, eps_end=SAConfigs.eps_end,
        eps_dec=SAConfigs.eps_dec,
        max_size=SAConfigs.max_size, batch_size=SAConfigs.batch_size
    )

    for episode in range(SAConfigs.max_episodes):
        env = create_random_dataset(
            InsConfigs.numMobileDevices, InsConfigs.numEdgeServers,
            InsConfigs.numCenterServers, InsConfigs.numWorkflows,
            InsConfigs.lambdaRate, InsConfigs.datasetScale
        )

        run_sequencing_episode(env, agent_R, agent_S, gp_rules)

        for i in range(SAConfigs.training_per_episode):
            agent_S.learn()

        print('EP:{} Epsilon:{}'.format(episode + 1, agent_S.epsilon))

        if (episode + 1) % SAConfigs.save_freq == 0:
            agent_S.save_models(episode + 1)


if __name__ == '__main__':
    start_time = time.time()

    InsConfigs = InstanceConfigs(
        numMobileDevices=1,
        numEdgeServers=5,
        numCenterServers=2,
        numWorkflows=10,
        lambdaRate=0.1,
        datasetScale="middle",
    )

    RAConfigs = RoutingAgentConfigs(
        max_episodes=400, alpha=0.0003, gamma=0.99, tau=0.005,
        epsilon=1.0, eps_end=0.2, eps_dec=2e-4,
        max_size=1000000, batch_size=256,
        fc1_dim=256, fc2_dim=256,
        save_freq=1, training_per_episode=10,
        ckpt_dir='./checkpoints/D3QN/',
    )

    SAConfigs = SequencingAgentConfigs(
        max_episodes=200, alpha=0.0003, gamma=0.99, tau=0.005,
        epsilon=1, eps_end=0.1, eps_dec=5e-3,
        max_size=1000000, batch_size=256,
        fc1_dim=256, fc2_dim=256,
        save_freq=1, training_per_episode=1,
        ckpt_dir='./checkpoints/D3QN/',
    )

    gp_dir = ""

    main(InsConfigs, RAConfigs, SAConfigs, gp_dir)

    end_time = time.time()
    print(f"Elapsed: {end_time - start_time:.2f}s")
