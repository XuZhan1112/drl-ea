import os
import time
from datetime import datetime
from D3QN import D3QN
from Configs import InstanceConfigs, RoutingAgentConfigs
from utils import create_directory
from simulation import create_random_dataset, run_routing_episode


def main(InsConfigs, RAConfigs):
    current_time = datetime.now().strftime("%m%d_%H%M")
    folder_name = (
        f"RA{current_time}{InsConfigs.datasetScale}"
        f"D{InsConfigs.numMobileDevices}E{InsConfigs.numEdgeServers}"
        f"C{InsConfigs.numCenterServers}W{InsConfigs.numWorkflows}"
        f"L{InsConfigs.lambdaRate}/"
    )
    model_dir = os.path.join(RAConfigs.ckpt_dir, folder_name)
    model_dir = os.path.join(model_dir, "RoutingAgent/")
    create_directory(model_dir, sub_dirs=['Q_eval', 'Q_target'])

    InsConfigs.print_params()
    InsConfigs.save_configs(model_dir)
    RAConfigs.print_params()
    RAConfigs.save_configs(model_dir)

    state_dim = 5 * (InsConfigs.numEdgeServers + InsConfigs.numCenterServers + 1)
    action_dim = InsConfigs.numEdgeServers + InsConfigs.numCenterServers + 1

    agent_R = D3QN(
        alpha=RAConfigs.alpha,
        state_dim=state_dim,
        action_dim=action_dim,
        fc1_dim=RAConfigs.fc1_dim,
        fc2_dim=RAConfigs.fc2_dim,
        ckpt_dir=model_dir,
        gamma=RAConfigs.gamma,
        tau=RAConfigs.tau,
        epsilon=RAConfigs.epsilon,
        eps_end=RAConfigs.eps_end,
        eps_dec=RAConfigs.eps_dec,
        max_size=RAConfigs.max_size,
        batch_size=RAConfigs.batch_size
    )

    eval_env = create_random_dataset(
        InsConfigs.numMobileDevices, InsConfigs.numEdgeServers,
        InsConfigs.numCenterServers, InsConfigs.numWorkflows,
        InsConfigs.lambdaRate, InsConfigs.datasetScale
    )

    for episode in range(RAConfigs.max_episodes):
        env = create_random_dataset(
            InsConfigs.numMobileDevices, InsConfigs.numEdgeServers,
            InsConfigs.numCenterServers, InsConfigs.numWorkflows,
            InsConfigs.lambdaRate, InsConfigs.datasetScale
        )

        run_routing_episode(env, agent_R)

        for i in range(RAConfigs.training_per_episode):
            agent_R.learn()

        print('EP:{} Epsilon:{}'.format(episode + 1, agent_R.epsilon))

        if (episode + 1) % RAConfigs.save_freq == 0:
            agent_R.save_models(episode + 1)


if __name__ == '__main__':
    start_time = time.time()

    InsConfigs = InstanceConfigs(
        numMobileDevices=2,
        numEdgeServers=5,
        numCenterServers=2,
        numWorkflows=10,
        lambdaRate=0.1,
        datasetScale="small",
    )

    RAConfigs = RoutingAgentConfigs(
        max_episodes=400,
        alpha=0.0003,
        gamma=0.99,
        tau=0.005,
        epsilon=1.0,
        eps_end=0.2,
        eps_dec=2e-4,
        max_size=1000000,
        batch_size=256,
        fc1_dim=256,
        fc2_dim=256,
        save_freq=1,
        training_per_episode=10,
        ckpt_dir='./checkpoints/D3QN/',
    )

    main(InsConfigs, RAConfigs)

    end_time = time.time()
    print(f"Elapsed: {end_time - start_time:.2f}s")
