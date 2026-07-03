import os
import pickle


class InstanceConfigs:
    def __init__(self,
                 numMobileDevices=3,
                 numEdgeServers=20,
                 numCenterServers=20,
                 numWorkflows=20,
                 lambdaRate=0.01,
                 datasetScale="small"):
        self.numMobileDevices = numMobileDevices
        self.numEdgeServers = numEdgeServers
        self.numCenterServers = numCenterServers
        self.numWorkflows = numWorkflows
        self.lambdaRate = lambdaRate
        self.datasetScale = datasetScale

    def print_params(self):
        print("========Instance Configs========")
        print(f"MobileDevices: {self.numMobileDevices}")
        print(f"EdgeServers: {self.numEdgeServers}")
        print(f"CenterServers: {self.numCenterServers}")
        print(f"Workflows: {self.numWorkflows}")
        print(f"LambdaRate: {self.lambdaRate}")
        print(f"DatasetScale: {self.datasetScale}")

    def save_configs(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, 'instance_configs.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)


class RoutingAgentConfigs:
    def __init__(self,
                 max_episodes=1000,
                 alpha=0.0003,
                 gamma=0.99,
                 tau=0.005,
                 epsilon=1.0,
                 eps_end=0.1,
                 eps_dec=2e-4,
                 max_size=1000000,
                 batch_size=256,
                 fc1_dim=256,
                 fc2_dim=256,
                 save_freq=50,
                 training_per_episode=10,
                 ckpt_dir='./checkpoints/D3QN/'):
        self.max_episodes = max_episodes
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.epsilon = epsilon
        self.eps_end = eps_end
        self.eps_dec = eps_dec
        self.max_size = max_size
        self.batch_size = batch_size
        self.fc1_dim = fc1_dim
        self.fc2_dim = fc2_dim
        self.save_freq = save_freq
        self.training_per_episode = training_per_episode
        self.ckpt_dir = ckpt_dir

    def print_params(self):
        print("========RoutingAgent Configs========")
        print(f"max_episodes: {self.max_episodes}")
        print(f"alpha: {self.alpha}")
        print(f"gamma: {self.gamma}")
        print(f"tau: {self.tau}")
        print(f"epsilon: {self.epsilon}")
        print(f"eps_end: {self.eps_end}")
        print(f"eps_dec: {self.eps_dec}")
        print(f"max_size: {self.max_size}")
        print(f"batch_size: {self.batch_size}")
        print(f"fc1_dim: {self.fc1_dim}")
        print(f"fc2_dim: {self.fc2_dim}")
        print(f"save_freq: {self.save_freq}")
        print(f"training_per_episode: {self.training_per_episode}")
        print(f"ckpt_dir: {self.ckpt_dir}")

    def save_configs(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, 'routing_agent_configs.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)


class SequencingAgentConfigs:
    def __init__(self,
                 max_episodes=1000,
                 alpha=0.0003,
                 gamma=0.99,
                 tau=0.005,
                 epsilon=1.0,
                 eps_end=0.1,
                 eps_dec=2e-4,
                 max_size=1000000,
                 batch_size=256,
                 fc1_dim=256,
                 fc2_dim=256,
                 save_freq=50,
                 training_per_episode=10,
                 ckpt_dir='./checkpoints/D3QN/'):
        self.max_episodes = max_episodes
        self.alpha = alpha
        self.gamma = gamma
        self.tau = tau
        self.epsilon = epsilon
        self.eps_end = eps_end
        self.eps_dec = eps_dec
        self.max_size = max_size
        self.batch_size = batch_size
        self.fc1_dim = fc1_dim
        self.fc2_dim = fc2_dim
        self.save_freq = save_freq
        self.training_per_episode = training_per_episode
        self.ckpt_dir = ckpt_dir

    def print_params(self):
        print("========SequencingAgent Configs========")
        print(f"max_episodes: {self.max_episodes}")
        print(f"alpha: {self.alpha}")
        print(f"gamma: {self.gamma}")
        print(f"tau: {self.tau}")
        print(f"epsilon: {self.epsilon}")
        print(f"eps_end: {self.eps_end}")
        print(f"eps_dec: {self.eps_dec}")
        print(f"max_size: {self.max_size}")
        print(f"batch_size: {self.batch_size}")
        print(f"fc1_dim: {self.fc1_dim}")
        print(f"fc2_dim: {self.fc2_dim}")
        print(f"save_freq: {self.save_freq}")
        print(f"training_per_episode: {self.training_per_episode}")
        print(f"ckpt_dir: {self.ckpt_dir}")

    def save_configs(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, 'sequencing_agent_configs.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(self, f)
