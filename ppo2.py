import os
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from torch.distributions.categorical import Categorical

class PPOMemory:
    def __init__(self, batch_size):
        self.states = []  # st
        self.probs = []  # 动作概率(更新参数时需要)
        self.vals = []  # 状态价值
        self.actions = []  # at
        self.rewards = []  # rt
        self.batch_size = batch_size      # batch的大小

    def sample(self):     # 采样训练数据的函数,打乱memory数据，取出n个batch
        batch_step = np.arange(0, len(self.states), self.batch_size)  # 可将训练数据拆分为若干个batch
        indices = np.arange(len(self.states), dtype=np.int64)
        np.random.shuffle(indices)   # 随机打乱indices的第一个维度
        batches = [indices[i:i+self.batch_size] for i in batch_step]  #生成了一个随机打乱的列表，其中的元素长度为batch_step
        # 列表转化为数组：
        return np.array(self.states), np.array(self.actions), np.array(self.probs), \
           np.array(self.vals), np.array(self.rewards), batches  # batches为指针

    #def push(self, state, action, probs, vals, reward, done):   # 储存样本函数
    def push(self, state, action, probs, vals, reward):  # 储存样本函数
        self.states.append(state)
        self.actions.append(action)
        self.probs.append(probs)   # 概率分布
        self.vals.append(vals)    # 评论家的输出
        self.rewards.append(reward)

    def clear(self):    # 重置函数
        self.states = []
        self.probs = []
        self.actions = []
        self.rewards = []
        self.vals = []

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Actor, self).__init__()

        self.actor = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),  # 先经过输入层，
                nn.ReLU(),                         # 再进行一次非线性运算（relu）
                nn.Linear(hidden_dim, hidden_dim), # 再经过隐藏层
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim), # 输出层
                nn.Softmax(dim=-1)   # 对某一维度的行进行softmax运算，和为1，即输出各动作的概率
        )

    def forward(self, state):     # 网络运算函数，state为输入
        dist = self.actor(state)
        dist = Categorical(dist)   # 按照传入的dist中给定的概率，在相应的位置处进行取样，并返回取样位置的整数索引
        return dist  # 输出为动作策略/at的概率分布

class Critic(nn.Module):
    def __init__(self, state_dim,hidden_dim=256):
        super(Critic, self).__init__()
        self.critic = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)   # 输出层唯一
        )
    def forward(self, state):
        value = self.critic(state)
        return value        # 输出优势函数中的baseline

class PPO:
    def __init__(self, state_dim, action_dim, cfg):
        self.gamma = cfg.gamma    # 折扣因子
        self.continuous = cfg.continuous   # 动作是否连续
        self.policy_clip = cfg.policy_clip   # 裁剪参数
        self.n_epochs = cfg.n_epochs    # 收集参数使用的次数
        self.gae_lambda = cfg.gae_lambda  # 0.95？
        self.device = cfg.device
        self.actor = Actor(state_dim, action_dim, cfg.hidden_dim).to(self.device)
        self.critic = Critic(state_dim, cfg.hidden_dim).to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.memory = PPOMemory(cfg.batch_size)  # 收集的样本数

    def choose_action(self, state):
        state = np.array([state]) # 先转成数组再转tensor更高效
        state = torch.tensor(state, dtype=torch.float).to(self.device)
        dist = self.actor(state)  # 动作策略
        value = self.critic(state)  # 优势函数中的baseline
        action = dist.sample()   # ！！是Categorical对象的sample()方法，对dist分布进行采样后，输出整数位置索引即具体动作
        probs = torch.squeeze(dist.log_prob(action)).item()
        if self.continuous:
            action = torch.tanh(action)
        else:
            action = torch.squeeze(action).item()  # 压缩action维度
        value = torch.squeeze(value).item()
        return action, probs, value

    def update(self):
        for _ in range(self.n_epochs):
            # state_arr, action_arr, old_prob_arr, vals_arr, reward_arr, dones_arr, batches = self.memory.sample()
            state_arr, action_arr, old_prob_arr, vals_arr, reward_arr, batches = self.memory.sample()  # batches为乱序的batch指针组合，其余为全体样本
            values = vals_arr[:]
            ### compute advantage ###  # 广义优势估计GAE,gae_lambda=1时退化
            advantage = np.zeros(len(reward_arr), dtype=np.float32)
            for t in range(len(reward_arr)-1):
                discount = 1
                a_t = 0
                for k in range(t, len(reward_arr)-1):
                    a_t += discount * (reward_arr[k] + self.gamma * values[k + 1] - values[k])
                    discount *= self.gamma*self.gae_lambda
                advantage[t] = a_t
            advantage = torch.tensor(advantage).to(self.device)
            ### SGD ###
            values = torch.tensor(values).to(self.device)
            for batch in batches:
                states = torch.tensor(state_arr[batch], dtype=torch.float).to(self.device)
                old_probs = torch.tensor(old_prob_arr[batch]).to(self.device)
                actions = torch.tensor(action_arr[batch]).to(self.device)
                dist = self.actor(states)
                critic_value = np.squeeze(self.critic(states)).to(torch.float64)
                new_probs = dist.log_prob(actions)
                prob_ratio = new_probs.exp() / old_probs.exp()
                weighted_probs = advantage[batch] * prob_ratio
                weighted_clipped_probs = torch.clamp(prob_ratio, 1-self.policy_clip,
                        1+self.policy_clip)*advantage[batch]
                actor_loss = -torch.min(weighted_probs, weighted_clipped_probs).mean()
                returns = advantage[batch] + values[batch]  # Q=A+V
                critic_loss = nn.MSELoss()(returns, critic_value)
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()
        self.memory.clear()
    def save(self,path):
        actor_checkpoint = os.path.join(path, 'ppo_actor.pt')
        critic_checkpoint= os.path.join(path, 'ppo_critic.pt')
        torch.save(self.actor.state_dict(), actor_checkpoint)
        torch.save(self.critic.state_dict(), critic_checkpoint)
    def load(self,path):
        actor_checkpoint = os.path.join(path, 'ppo_actor.pt')
        critic_checkpoint= os.path.join(path, 'ppo_critic.pt')
        self.actor.load_state_dict(torch.load(actor_checkpoint))
        self.critic.load_state_dict(torch.load(critic_checkpoint))


