###重复记录
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from DQN import DQN as dqn_class
from ppo2 import PPO as ppo_class
import torch
import pickle

# 设置matplotlib的字体为支持中文的字体
matplotlib.rcParams['font.family'] = 'SimHei'  # 'SimHei' 是黑体
plt.rcParams['axes.unicode_minus'] = False  # 修复负号问题
matplotlib.rcParams['font.size'] = 14
class Config:  # 参数设置
    def __init__(self) -> None:
        ################################## 环境超参数 ###################################
        self.algo_name = "PPO"  # 算法名称
        self.env_name = 'Linearsweep'  # 环境名称
        self.continuous = False  # 环境是否为连续动作
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 检测GPU
        self.seed = 0  # 随机种子，置0则不设置随机种子
        # self.train_eps = 200 # 训练的回合数   ~~~~~
        # self.test_eps = 20 # 测试的回合数    ~~~~~
        self.end_time = 5000  # 训练时长
        self.state_dim = 64  # 状态维度
        self.action_dim = 64  # 动作维度
        ################################################################################

        ################################## 算法超参数 ####################################
        self.batch_size = 20  # batch中用于训练的样本数量
        self.gamma = 0.1  # 强化学习中的折扣因子
        self.n_epochs = 6  # 每批次样本更新Actor的次数
        self.actor_lr = 0.001  # actor的学习率
        self.critic_lr = 0.001  # critic的学习率
        self.gae_lambda = 0.95  #
        self.policy_clip = 0.2
        self.hidden_dim = 256
        self.init = 'default'  #
        self.update_fre = 20  # 每update_fre步更新1次Actor
        self.num_repeat = 1  # 重复次数
        ################################################################################

class ComEnv():  #reset,step(a),count
    def __init__(self):
        self.state = 0  # 当前时隙/轮次
        self.Jamming = []  # 干扰样式
        self.channel_num = 64  # 通信信道数量
        self.jamming_num = 32  # 干扰机同时干扰数量
        self.T = 100  # 干扰周期
        self.duration = 1000  # 干扰样式持续时间
        self.episode = 10000  # 完整训练轮次
        self.cost = 0.05  # 信道切换代价
        self.action_old = -1 # 上一时隙动作选择
        self.Reward = 0  # 累计吞吐量
        self.switch = -1  # 信道切换次数

    def reset(self):  # 初始化完整干扰样式和噪声
        self.state = 0  # 时隙同步
        Jamming_total = []
        for j in range(8):
            jamming = []
            Jamming = []
            for i in range(self.T):  # 生成一个周期干扰样式
                jam_random = np.zeros(self.channel_num, dtype=int)  # 创建一个n个1其余为0的数组
                jam_random[:self.jamming_num] = 1
                np.random.shuffle(jam_random)  # 将数组打乱以确保1和0的随机分布
                jamming.append(jam_random)  # 记录当前时隙干扰
            for i in range(self.duration):  # 生成一个完整干扰
                Jamming.append(jamming[i % self.T])
            Jamming_total.append(Jamming)  # 1*8干扰矩阵，便于重复调用
        self.Jamming = np.concatenate(
            (Jamming_total[0], Jamming_total[0], Jamming_total[0], Jamming_total[0], Jamming_total[0], Jamming_total[0],
             Jamming_total[6], Jamming_total[7], Jamming_total[2], Jamming_total[3]), axis=0)  # 完整变化干扰
        return np.zeros((1, self.channel_num))  # 返回初始干扰状态及初始噪声强度

    def check(self):  # 查看初始化完整干扰样式和噪声
        return self.Jamming  # 尺寸为(10000*64)

    def count(self):
        return self.Reward/self.state, self.switch

    def count_ave_jam(self):
        A = np.array(self.Jamming).reshape(-1,self.channel_num)
        k = 0
        for i in range(len(A)):
            for j in range(self.channel_num):
                if A[i,j] >= 1:
                    k += 1
        print(k/len(self.Jamming))
        pass

    def repeat(self):
        self.state = 0
        self.Reward = 0
        self.switch = 0

    def step(self, action):  # 智能体交互
        reward_total = []
        for i in range(self.channel_num):
            if i == self.action_old or self.action_old == -1:  #判断信道是否切换
                switch = 0
            else:
                switch = 1
            if self.Jamming[self.state,i] == 1 :  # 计算奖励r，区别于是否受扰和切换信道
                reward = -1 - self.cost * switch
            else:
                reward = 1 - self.cost * switch
            reward_total.append(reward)
        if action != self.action_old and self.action_old != -1:
            self.switch += 1
        if reward_total[action] > 0:
            self.Reward += 1
        self.state = self.state + 1  # 状态完全由环境决定
        self.action_old = action  # 更新动作记录，以对比下一时隙信道是否切换
        return self.Jamming[self.state-1].reshape((1, self.channel_num)), reward_total

class QAgent:
    def __init__(self,channel_num, N0):
        self.channel_num = channel_num
        self.actions = list(range(channel_num))  # 动作维度
        self.Memory = []  # 记忆模块[J,Jamming,Q]
        self.Jamming = []  # 当前干扰记录
        self.Jamming_temp = []  # 干扰变化初始记录
        self.Q = - N0  # 初始Q表
        self.eta = 0.1  # 学习率
        self.gamma = 0.7  # 未来学习率
        self.done = 0  # 当前周期Q表是否初始化完毕
        self.xi = 1  # 初始温度
        self.v = 0.01  # 温度更新速度
        self.vt = 0  # 温度迭代次数
        self.xi_final = 0.1  # 温度阈值
        self.N0 = N0 * 0.5  # 信道质量
        self.T = 1000  # 当前干扰周期
        self.t0 = 5  # 周期确认余度
        self.l = 0  # 当前判断位置
        self.cost = 0.1  # 信道切换代价
        self.loc = -1  # 干扰样式记录位置
        self.d = 10  # 感知误差余度
        self.sss = 0

    def get_action(self, s):  # 探索或利用，s为数字
        xi = self.xi * np.exp(-self.v * self.vt)
        exp_Q = np.exp(self.Q[s] / xi)  # Q[s]为1*n矩阵
        policy = exp_Q / np.sum(exp_Q, axis=0, keepdims=True)
        action = np.random.choice(self.actions, p=policy)
        if self.done == 1 and xi > self.xi_final:
            self.vt += 1
        #action = np.argmax(self.Q[s])  # 选择最大值
        return action  # action是一个数字

    def learn(self, s, a, r, jam):  # 更新Q，s为时刻t
        if self.sss < 2000:
            # 更新Q和Jamming
            if self.done == 1:  # 已完成检测，Jam固定
                if s == self.T-1:
                    for i in range(self.channel_num):
                        self.Q[s, i] = self.Q[s, i] + self.eta * (r[i] - self.Q[s, i])
                else:
                    for i in range(self.channel_num):
                        self.Q[s%self.T, i] = self.Q[s%self.T, i] + self.eta * (r[i] + self.gamma * self.Q[s%self.T+1, i] - self.Q[s%self.T, i])  #
                self.sss += 1
            elif s == 0:  # 初始化
                self.Jamming = jam
                self.Q -= jam
                self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)
                for i in range(self.channel_num):
                    self.Q[s, i] = self.Q[s, i] + self.eta * (r[i] - self.Q[s, i])
            else:  # 学习干扰样式
                self.Jamming = np.concatenate((self.Jamming, jam), axis=0).reshape(-1, self.channel_num)  #记录干扰样式
                self.Q[s:s+1,:] -= jam
                self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)  #更新Q表
                for i in range(self.channel_num):
                    self.Q[s, i] = self.Q[s, i] + self.eta * (r[i] - self.Q[s, i])

    def T_confirm(self, s, jam):  # 周期性判别
        if len(self.Jamming) == 1:
            return self.T
        if self.done == 0:  # 未确认周期
            if np.count_nonzero(np.bitwise_xor(np.squeeze(jam), self.Jamming[0 + self.l])) < self.d+1:  # 出现周期情况
                self.l += 1  # 记录
            else:
                self.l = 0  # 重置
            if len(self.Jamming) > 100+self.t0:
                print('误判！',len(self.Jamming))
            if self.l == self.t0:  # 发现周期
                self.ready()  # 模型初始化
                self.l = 0  # 重置指针
            if len(self.Jamming) == 2*self.t0 and self.Memory != []:  #查询是否为已知干扰
                self.call()  #查询调用
                #self.vt += 230
                self.l = 0
        else:  # 已确认周期，判断是否退出
            if np.count_nonzero(np.bitwise_xor(np.squeeze(jam), self.Jamming[s])) < self.d+1:  # 满足周期性
                self.l = 0
            else:  # 不满足周期
                self.Jamming_temp.append(jam)  #记录t0个干扰
                self.l += 1
            if self.l == self.t0:  # 达到判别余度，记录当前经验，转入探索阶段
                self.record()  # 记录当前干扰
                self.Jamming_temp = np.array(self.Jamming_temp)
                self.Jamming = self.Jamming_temp.reshape(-1, self.channel_num)  # 重置干扰样式
                self.Jamming_temp = []  # 重置
                self.Q = -self.Jamming - self.N0  #重置Q表
                self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)
                self.l = 0
                self.T = 1000
                self.done = 0
                self.vt = 0
        return self.T  # 返回当前周期，计算s

    def check(self):
        # print('check:')
        # print(self.Jamming.shape)
        # print(self.Q.shape)
        print(len(self.Memory))

    def ready(self):  # 完整周期记录，定T，计算count，初始化Q，设置闭锁，锁定JAM
        self.done = 1  # 周期完整
        self.Jamming = self.Jamming[:-self.t0]  # 确认干扰样式
        self.Q = self.Q[:-self.t0-1]  #确认Q表
        self.T = len(self.Jamming)  # 确认周期
        for i in range(self.T):  # 闭锁不良状态-动作对
            for j in range(self.channel_num):
                if self.Q[i][j] <= -1:
                    self.Q[i][j] *= 50
        Q_switch = (self.T * np.ones((1, self.channel_num))-sum(self.Jamming)) / self.T * self.cost  # 预期信道切换代价
        self.Q = self.Q + Q_switch * 10  # 最终初始化Q
        print('ready',self.Q.shape)

    def record(self):  # Q-N0,记录Jamming,Q,J,重置Jamming,Q
        J = np.zeros(len(self.Jamming))  # 干扰对比序列
        for i in range(len(self.Jamming)):
            for j in range(self.channel_num):
                if self.Jamming[i,j] == 1:
                    J[i] += j
        if self.loc == -1:  # 存储或覆盖
            self.Memory.append([J, self.Jamming, self.Q])  #存储
        else:
            self.Memory[self.loc] = [J, self.Jamming, self.Q]  # 覆盖
        #print('record')
        pass

    def call(self):  # 检测相似度，Q+N0,重排列
        # J = np.zeros(self.t0*2).reshape(1,-1)  # 干扰对比序列
        # for i in range(len(self.Jamming)):
        #     for j in range(self.channel_num):
        #         if self.Jamming[i][j] == 1:
        #             J[:,i] += j
        found = False
        loc = -10
        p = 0
        for j in range(len(self.Memory)-1):  # 对比查询
            for i in range(len(self.Memory[j][0]) - len(self.Jamming) + 1):
                if np.count_nonzero(np.bitwise_xor(np.array(self.Memory[j][1][i]), self.Jamming[p])) < self.d + 1:
                    p += 1
                else:
                    p = 0
                if p == 2*self.t0:
                    found = True
                    loc = j
                    break
            if found:
                break
        if loc != -10:  #如果找到
            print('找到')
            self.loc = loc
            self.done = 1
            self.Jamming = np.array(self.Memory[loc][1]).reshape(-1,self.channel_num)  #设置干扰
            self.Q = np.array(self.Memory[loc][2]).reshape(-1,self.channel_num)  #设置Q
            self.T = len(self.Jamming)
        #print('call')
        pass

class BaseAgent:
    def __init__(self,channel_num, N0):
        self.channel_num = channel_num
        self.actions = list(range(channel_num))  # 动作维度
        self.Memory = []  # 记忆模块[J,Jamming,Q]
        self.Jamming = []  # 当前干扰记录
        self.Jamming_temp = []  # 干扰变化初始记录
        self.Q = - N0  # 初始Q表
        self.eta = 0.1  # 学习率
        self.gamma = 0.7  # 未来学习率
        self.done = 0  # 当前周期Q表是否初始化完毕
        self.xi = 1  # 初始温度
        self.v = 0.01  # 温度更新速度
        self.vt = 0  # 温度迭代次数
        self.xi_final = 0.1  # 温度阈值
        self.N0 = N0 * 0.5  # 信道质量
        self.T = 1000  # 当前干扰周期
        self.t0 = 5  # 周期确认余度
        self.l = 0  # 当前判断位置
        self.cost = 0.1  # 信道切换代价
        self.loc = -1  # 干扰样式记录位置
        self.d = 10  # 感知误差余度
        self.sss = 0

    def get_action(self, s):  # 探索或利用，s为数字
        xi = self.xi * np.exp(-self.v * self.vt)
        exp_Q = np.exp(self.Q[s] / xi)  # Q[s]为1*n矩阵
        policy = exp_Q / np.sum(exp_Q, axis=0, keepdims=True)
        action = np.random.choice(self.actions, p=policy)
        if self.done == 1 and xi > self.xi_final:
            self.vt += 1
        return action  # action是一个数字

    def learn(self, s, a, r, jam):  # 更新Q，s为时刻t
        # 更新Q和Jamming
        if self.sss < 2000:
            if self.done == 1:  # 已完成检测，Jam固定
                if s == self.T-1:
                    for i in range(self.channel_num):
                        self.Q[s, i] = self.Q[s, i] + self.eta * (r[i] - self.Q[s, i])
                else:
                    for i in range(self.channel_num):
                        self.Q[s%self.T, i] = self.Q[s%self.T, i] + self.eta * (r[i] + self.gamma * self.Q[s%self.T+1, i] - self.Q[s%self.T, i])
            elif s == 0:  # 初始化
                self.Jamming = jam
                self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)
                for i in range(self.channel_num):
                    self.Q[s, i] = self.Q[s, i] + self.eta * (r[i] - self.Q[s, i])
            else:  # 学习干扰样式
                self.Jamming = np.concatenate((self.Jamming, jam), axis=0).reshape(-1, self.channel_num)  #记录干扰样式
                self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)  #更新Q表
                for i in range(self.channel_num):
                    self.Q[s, i] = self.Q[s, i] + self.eta * (r[i] - self.Q[s, i])
                self.sss += 1

    def T_confirm(self, s, jam):  # 周期性判别，算法2
        if len(self.Jamming) == 1:
            return self.T
        if self.done == 0:  # 未确认周期
            if np.count_nonzero(np.bitwise_xor(np.squeeze(jam), self.Jamming[0 + self.l])) < self.d+1:  # 出现周期情况
                self.l += 1  # 记录
            else:
                self.l = 0  # 重置
            if self.l == self.t0:  # 发现周期
                self.ready()  # 模型初始化
                self.l = 0  # 重置指针
        else:  # 已确认周期，判断是否退出
            if np.count_nonzero(np.bitwise_xor(np.squeeze(jam), self.Jamming[s])) < self.d+1:  # 满足周期性
                self.l = 0
            else:  # 不满足周期
                self.Jamming_temp.append(jam)  #记录t0个干扰
                self.l += 1
            if self.l == self.t0:  # 达到判别余度，记录当前经验，转入探索阶段
                self.Jamming_temp = np.array(self.Jamming_temp)
                self.Jamming = self.Jamming_temp.reshape(-1, self.channel_num)  # 重置干扰样式
                self.Jamming_temp = []  # 重置
                self.Q = - self.N0  #重置Q表
                for i in range(self.t0):
                    self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)
                self.l = 0
                self.T = 1000
                self.done = 0
                self.vt = 0
        return self.T  # 返回当前周期，计算s

    def ready(self):  # 完整周期记录，定T，计算count，初始化Q，设置闭锁，锁定JAM
        self.done = 1  # 周期完整
        self.Jamming = self.Jamming[:-self.t0]  # 确认干扰样式
        self.Q = self.Q[:-self.t0-1]  #确认Q表
        self.T = len(self.Jamming)  # 确认周期

class BaseAgent_simple:
    def __init__(self,channel_num, N0):
        self.channel_num = channel_num
        self.actions = list(range(channel_num))  # 动作维度
        self.Memory = []  # 记忆模块[J,Jamming,Q]
        self.Jamming = []  # 当前干扰记录
        self.Jamming_temp = []  # 干扰变化初始记录
        self.Q = - N0  # 初始Q表
        self.eta = 0.1  # 学习率
        self.gamma = 0.7  # 未来学习率
        self.done = 0  # 当前周期Q表是否初始化完毕
        self.xi = 1  # 初始温度
        self.v = 0.01  # 温度更新速度
        self.vt = 0  # 温度迭代次数
        self.xi_final = 0.1  # 温度阈值
        self.N0 = N0 * 0.5  # 信道质量
        self.T = 1000  # 当前干扰周期
        self.t0 = 5  # 周期确认余度
        self.l = 0  # 当前判断位置
        self.cost = 0.1  # 信道切换代价
        self.loc = -1  # 干扰样式记录位置
        self.d = 10  # 感知误差余度

    def get_action(self, s):  # 探索或利用，s为数字
        xi = self.xi * np.exp(-self.v * self.vt)
        exp_Q = np.exp(self.Q[s] / xi)  # Q[s]为1*n矩阵
        policy = exp_Q / np.sum(exp_Q, axis=0, keepdims=True)
        action = np.random.choice(self.actions, p=policy)
        if self.done == 1 and xi > self.xi_final:
            self.vt += 1
        return action  # action是一个数字

    def learn(self, s, a, r, jam):  # 更新Q，s为时刻t
        # 更新Q和Jamming
        if self.done == 1:  # 已完成检测，Jam固定
            if s == self.T-1:
                r = r[a]
                self.Q[s, a] = self.Q[s, a] + self.eta * (r - self.Q[s, a])
            else:
                r = r[a]
                self.Q[s%self.T, a] = self.Q[s%self.T, a] + self.eta * (r + self.gamma * self.Q[s%self.T+1, a] - self.Q[s%self.T, a])
        elif s == 0:  # 初始化
            self.Jamming = jam
            self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)
            r = r[a]
            self.Q[s, a] = self.Q[s, a] + self.eta * (r - self.Q[s, a])
        else:  # 学习干扰样式
            self.Jamming = np.concatenate((self.Jamming, jam), axis=0).reshape(-1, self.channel_num)  #记录干扰样式
            self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)  #更新Q表
            r = r[a]
            self.Q[s, a] = self.Q[s, a] + self.eta * (r - self.Q[s, a])

    def T_confirm(self, s, jam):  # 周期性判别，算法2
        if len(self.Jamming) == 1:
            return self.T
        if self.done == 0:  # 未确认周期
            if np.count_nonzero(np.bitwise_xor(np.squeeze(jam), self.Jamming[0 + self.l])) < self.d+1:  # 出现周期情况
                self.l += 1  # 记录
            else:
                self.l = 0  # 重置
            if self.l == self.t0:  # 发现周期
                self.ready()  # 模型初始化
                self.l = 0  # 重置指针
        else:  # 已确认周期，判断是否退出
            if np.count_nonzero(np.bitwise_xor(np.squeeze(jam), self.Jamming[s])) < self.d+1:   # 满足周期性
                self.l = 0
            else:  # 不满足周期
                self.Jamming_temp.append(jam)  #记录t0个干扰
                self.l += 1
            if self.l == self.t0:  # 达到判别余度，记录当前经验，转入探索阶段
                self.Jamming_temp = np.array(self.Jamming_temp)
                self.Jamming = self.Jamming_temp.reshape(-1, self.channel_num)  # 重置干扰样式
                self.Jamming_temp = []  # 重置
                self.Q = - self.N0  #重置Q表
                for i in range(self.t0):
                    self.Q = np.concatenate((self.Q, -self.N0), axis=0).reshape(-1, self.channel_num)
                self.l = 0
                self.T = 1000
                self.done = 0
                self.vt = 0
        return self.T  # 返回当前周期，计算s

    def ready(self):  # 完整周期记录，定T，计算count，初始化Q，设置闭锁，锁定JAM
        self.done = 1  # 周期完整
        self.Jamming = self.Jamming[:-self.t0]  # 确认干扰样式
        self.Q = self.Q[:-self.t0-1]  #确认Q表
        self.T = len(self.Jamming)  # 确认周期

#画图：归一化吞吐量
def plot_ave_Reward(ave_Reward_1, ave_Reward_2, ave_Reward_3,ave_Reward_4,ave_Reward_5,k):
    # 生成数据
    k = int(k/100)
    x = np.arange(1, k + 1)  # 生成20个从0到9800的等间距数据点
    y1 = ave_Reward_1[:len(x)]
    y2 = ave_Reward_2[:len(x)]
    y3 = ave_Reward_3[:len(x)]
    y4 = ave_Reward_4[:len(x)]
    y5 = ave_Reward_5[:len(x)]
    target = 0.95  #有效指标
    #找点
    x1_scatter = 0
    x2_scatter = 0
    x3_scatter = 0
    x4_scatter = 0
    x5_scatter  = 0
    for i in range(len(x)):
        if y1[i] > target:
            y1_scatter = y1[i]
            x1_scatter = int(x[i])
            break
    for i in range(len(x)):
        if y2[i] > target:
            y2_scatter = y2[i]
            x2_scatter = int(x[i])
            break
    for i in range(len(x)):
        if y3[i] > target:
            y3_scatter = y3[i]
            x3_scatter = int(x[i])
            break
    for i in range(len(x)):
        if y4[i] > target:
            y4_scatter = y4[i]
            x4_scatter = int(x[i])
            break
    for i in range(len(x)):
        if y5[i] > target:
            y5_scatter = y5[i]
            x5_scatter = int(x[i])
            break
    # 绘制曲线图
    plt.figure(figsize=(10, 6))  # 设置图形大小
    plt.plot(x, y1, label='AJKERL', color='blue', linestyle='-', linewidth=3)  # 绘制第一条曲线
    plt.plot(x, y2, label='Mlt-Q', color='green', linestyle='-', linewidth=2)  # 绘制第二条曲线
    plt.plot(x, y3, label='QL', color='red', linestyle='-', linewidth=2)  # 绘制第三条曲线
    plt.plot(x, y4, label='DQN', color='yellow', linestyle='-', linewidth=2)  # 绘制第三条曲线
    plt.plot(x, y5, label='PPO', color='orange', linestyle='-', linewidth=2)  # 绘制第三条曲线
    #plt.scatter(x, y1, color='blue', marker='*', s=16)  # 在每个数据点上添加星号
    # 设置坐标轴范围
    plt.xlim(1,k)  # 设置x轴的范围从0到10
    plt.ylim(0.2,1.1)  # 设置y轴的范围从-1.5到1.5
    # # 加粗特定点（使用较大的点和不同的颜色）
    # plt.scatter(x1_scatter, y1_scatter, color='blue', s=100, zorder=5)  # s 是点的大小，zorder 确保点在最上层
    # plt.scatter(x2_scatter, y2_scatter, color='green', s=100, zorder=5)
    #plt.scatter(x4_scatter, y4_scatter, color='orange', s=100, zorder=5)
    # 标注点的坐标
    if x1_scatter != 0:
        plt.annotate(f'({x1_scatter:.2f}, {y1_scatter:.2f})',  # 标注文本
                     xy=(x1_scatter, y1_scatter),  # 要标注的点的坐标
                     xytext=(x1_scatter -0.5, y1_scatter +0.06),  # 标注文本的位置
                     fontsize=12, color='blue')  # 文本样式
    if x2_scatter != 0:
        plt.annotate(f'({x2_scatter:.2f}, {y2_scatter:.2f})',  # 标注文本
                     xy=(x2_scatter, y2_scatter),  # 要标注的点的坐标
                     xytext=(x2_scatter - 0.8, y2_scatter - 0.04),  # 标注文本的位置
                     fontsize=12, color='green')  # 文本样式
    if x3_scatter != 0:
        plt.annotate(f'({x3_scatter:.2f}, {y3_scatter:.2f})',  # 标注文本
                     xy=(x3_scatter, y3_scatter),  # 要标注的点的坐标
                     xytext=(x3_scatter + 0.5, y3_scatter + 0.06),  # 标注文本的位置
                     fontsize=12, color='red')  # 文本样式
    if x4_scatter != 0:
        plt.annotate(f'({x4_scatter:.2f}, {y4_scatter:.2f})',  # 标注文本
                     xy=(x4_scatter, y4_scatter),  # 要标注的点的坐标
                     xytext=(x4_scatter + 0.5, y4_scatter - 0.04),  # 标注文本的位置
                     fontsize=12, color='yellow')  # 文本样式
    if x5_scatter != 0:
        plt.annotate(f'({x5_scatter:.2f}, {y5_scatter:.2f})',  # 标注文本
                     xy=(x5_scatter, y5_scatter),  # 要标注的点的坐标
                     xytext=(x5_scatter + 0.5, y5_scatter - 0.04),  # 标注文本的位置
                     fontsize=12, color='orange')  # 文本样式
    # # 绘制一条基准线
    # plt.axhline(y=target, color='black', linestyle='--')
    # 添加标题和轴标签
    #plt.title('归一化吞吐量变化情况-10时隙为1轮', fontsize=16)  # 设置标题和字体大小
    plt.xlabel('Jamming Period', fontsize=14)  # 设置x轴标签和字体大小
    plt.ylabel('Normalized Throughput', fontsize=14)  # 设置y轴标签和字体大小
    # # 获取当前 y 轴的刻度
    # current_ticks = plt.gca().get_yticks()
    # # 添加自定义刻度（确保 y=0.9 被显示）
    # new_ticks = np.append(current_ticks, target)
    # new_ticks = np.sort(new_ticks)  # 排序以保持顺序
    # # 设置新的 y 轴刻度
    # plt.gca().set_yticks(new_ticks)
    # # 设置 y 轴刻度标签的格式（可选）
    # plt.gca().set_yticklabels([f"{tick:.1f}" if tick != 0.9 else f"{tick:.1f} " for tick in new_ticks])
    # 添加网格
    plt.grid(True)  # 显示网格
    # 添加图例
    plt.legend(loc='best')
    #保存图片
    plt.savefig('ave_Reward.png')
    # 显示图形
    plt.show()

#画图：平均奖励值
def plot_Reward(ave_Reward_1, ave_Reward_2, ave_Reward_3,ave_Reward_4,ave_Reward_5,k):
    # 生成数据
    k = int(k/100)
    x = np.arange(1, k + 1)  # 生成20个从0到9800的等间距数据点
    y1 = ave_Reward_1[:len(x)]
    y2 = ave_Reward_2[:len(x)]
    y3 = ave_Reward_3[:len(x)]
    y4 = ave_Reward_4[:len(x)]
    y5 = ave_Reward_5[:len(x)]
    # 绘制曲线图
    plt.figure(figsize=(10, 6))  # 设置图形大小
    plt.plot(x, y1, label='AJKERL', color='blue', linestyle='-', linewidth=3)  # 绘制第一条曲线
    plt.plot(x, y2, label='Mlt-Q', color='green', linestyle='-', linewidth=2)  # 绘制第二条曲线
    plt.plot(x, y3, label='QL', color='red', linestyle='-', linewidth=2)  # 绘制第三条曲线
    plt.plot(x, y4, label='DQN', color='yellow', linestyle='-', linewidth=2)  # 绘制第三条曲线
    plt.plot(x, y5, label='PPO', color='orange', linestyle='-', linewidth=2)  # 绘制第三条曲线
    #plt.scatter(x, y, color='blue', marker='*', s=16)  # 在每个数据点上添加星号
    # 设置坐标轴范围
    plt.xlim(1,k)  # 设置x轴的范围从0到10
    plt.ylim(-0.2, 1)  # 设置y轴的范围从-1.5到1.5
    # 添加标题和轴标签
    #plt.title('总奖励值', fontsize=16)  # 设置标题和字体大小
    plt.xlabel('Jamming Period', fontsize=14)  # 设置x轴标签和字体大小
    plt.ylabel('Average Reward', fontsize=14)  # 设置y轴标签和字体大小
    # 添加网格
    plt.grid(True)  # 显示网格
    # 添加图例
    plt.legend(loc='right')
    #保存图片
    plt.savefig('Reward.png')
    # 显示图形
    plt.show()

# 平均切换次数
def plot_ave_switch(ave_switch_1, ave_switch_2, ave_switch_3, ave_switch_4, ave_switch_5,k):
    # 生成数据
    k = int(k/100)
    x = np.arange(1, k + 1)  # 生成20个从0到9800的等间距数据点
    y1 = ave_switch_1[:len(x)]
    y2 = ave_switch_2[:len(x)]
    y3 = ave_switch_3[:len(x)]
    y4 = ave_switch_4[:len(x)]
    y5 = ave_switch_5[:len(x)]
    # 绘制曲线图
    plt.figure(figsize=(10, 6))  # 设置图形大小
    plt.plot(x, y1, label='AJKERL', color='blue', linestyle='-', linewidth=2)  # 绘制第一条曲线
    plt.plot(x, y2, label='Mlt-Q', color='green', linestyle='-', linewidth=2)  # 绘制第二条曲线
    plt.plot(x, y3, label='QL', color='red', linestyle='-', linewidth=2)  # 绘制第三条曲线
    plt.plot(x, y4, label='DQN', color='yellow', linestyle='-', linewidth=2)  # 绘制第二条曲线
    plt.plot(x, y5, label='PPO', color='orange', linestyle='-', linewidth=2)  # 绘制第三条曲线
    #plt.scatter(x, y, color='blue', marker='*', s=16)  # 在每个数据点上添加星号
    # 设置坐标轴范围
    plt.xlim(1, k)  # 设置x轴的范围从0到10
    plt.ylim(0, 100)  # 设置y轴的范围从-1.5到1.5
    # 添加标题和轴标签
    #plt.title('平均信道切换次数变化情况', fontsize=16)  # 设置标题和字体大小
    plt.xlabel('Jamming Period', fontsize=14)  # 设置x轴标签和字体大小
    plt.ylabel('Number of Channel Switching', fontsize=14)  # 设置y轴标签和字体大小
    # 添加网格
    plt.grid(True)  # 显示网格
    # 添加图例
    plt.legend(loc='best')
    #保存图片
    plt.savefig('ave_switch.png')
    # 显示图形
    plt.show()

#画图：吞吐量
def plot_rate(rate_1,rate_2,rate_3,k):
    # 生成数据
    x = np.linspace(0, int(k/10), int(k/10))  # 生成20个从0到9800的等间距数据点
    y1 = rate_1[:len(x)]  # 计算对应的正弦
    y2 = rate_2[:len(x)]  # 计算对应的正弦
    y3 = rate_3[:len(x)]  # 计算对应的正弦
    # 绘制曲线图
    plt.figure(figsize=(10, 6))  # 设置图形大小
    plt.plot(x, y1, label='KERL', color='blue', linestyle='-', linewidth=2)  # 绘制曲线
    plt.plot(x, y2, label='Mlt-Q', color='green', linestyle='-', linewidth=2)  # 绘制曲线
    plt.plot(x, y3, label='QL', color='red', linestyle='-', linewidth=2)  # 绘制曲线
    #plt.scatter(x, y, color='blue', marker='*', s=16)  # 在每个数据点上添加星号
    # 设置坐标轴范围
    plt.xlim(0, int(k/10))  # 设置x轴的范围从0到10
    plt.ylim(0, 1.0)  # 设置y轴的范围从-1.5到1.5
    # 添加标题和轴标签
    plt.title('总体通信成功率', fontsize=16)  # 设置标题和字体大小
    plt.xlabel('通信轮次', fontsize=14)  # 设置x轴标签和字体大小
    plt.ylabel('通信成功率', fontsize=14)  # 设置y轴标签和字体大小
    # 添加网格
    plt.grid(True)  # 显示网格
    # 添加图例
    plt.legend()
    #保存图片
    plt.savefig('rate.png')
    # 显示图形
    plt.show()

#画图：信道切换次数
def plot_switch_num(switch_num1,switch_num2,switch_num3,k):
    # 生成数据
    x = np.linspace(0, int(k/10), int(k/10))  # 生成20个从0到9800的等间距数据点
    y1 = switch_num1[:len(x)]  # 计算对应的正弦
    y2 = switch_num2[:len(x)]  # 计算对应的正弦
    y3 = switch_num3[:len(x)]  # 计算对应的正弦
    # 绘制曲线图
    plt.figure(figsize=(10, 6))  # 设置图形大小
    plt.plot(x, y1, label='KERL', color='blue', linestyle='-', linewidth=2)  # 绘制曲线
    plt.plot(x, y2, label='Mlt-Q', color='green', linestyle='-', linewidth=2)  # 绘制曲线
    plt.plot(x, y3, label='QL', color='red', linestyle='-', linewidth=2)  # 绘制曲线
    #plt.scatter(x, y, color='blue', marker='*', s=16)  # 在每个数据点上添加星号
    # 设置坐标轴范围
    plt.xlim(0, int(k/10))  # 设置x轴的范围从0到10
    plt.ylim(0, int(k/10))  # 设置y轴的范围从-1.5到1.5
    # 添加标题和轴标签
    plt.title('信道切换次数', fontsize=16)  # 设置标题和字体大小
    plt.xlabel('通信轮次', fontsize=14)  # 设置x轴标签和字体大小
    plt.ylabel('次数', fontsize=14)  # 设置y轴标签和字体大小
    # 添加网格
    plt.grid(True)  # 显示网格
    # 添加图例
    plt.legend()
    #保存图片
    plt.savefig('switch_num.png')
    # 显示图形
    plt.show()

#画图：时隙情况
def draw_grid_chart(Jamming,actions, name='Rectangle.png', figsize=(25.6, 20)):
    # 获取矩阵的行数和列数
    n1_rows, n1_cols = Jamming.shape
    n2 = len(actions)
    # 创建一个新的图形和子图
    fig, ax = plt.subplots(figsize=figsize)
    # 遍历矩阵中的每个元素
    for i in range(n1_rows):
        for j in range(n1_cols):
            # 根据矩阵中的值设置颜色
            if Jamming[i, j] < 1:
                color = 'white'
            elif Jamming[i, j] >= 1:
                color = 'red'
            # 绘制矩形
            ax.add_patch(plt.Rectangle((i, j), 1, 1, fill=True, color=color))
    for i in range(n2):
        if Jamming[i,actions[i]] >= 1:
            ax.add_patch(plt.Rectangle((i,actions[i]), 1, 1, fill=True, color='black'))
        else:
            ax.add_patch(plt.Rectangle((i,actions[i]), 1, 1, fill=True, color='blue'))
    # 设置x轴和y轴的标签
    ax.set_xlabel('Time Slot')
    ax.set_ylabel('Channel Index')
    # 添加网格
    plt.grid(True)  # 显示网格
    # 设置x轴和y轴的刻度
    ax.set_xticks(np.arange(n1_rows))
    ax.set_yticks(np.arange(n1_cols))
    #保存图片
    plt.savefig(name)
    # 显示图形
    plt.show()

def agent_config(cfg):
    agent = ppo_class(cfg.state_dim, cfg.action_dim, cfg)  # 创建智能体
    if cfg.seed != 0: # 设置随机种子
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
    return agent

cfg = Config()
episode = 1
k = 6000  #通信时长
rate_error = 0.02  # 感知错误率
num_channel = 64  # 信道数
AVE_Reward_1 = [0 for _ in range(int(k/100))]  # 归一化吞吐量统计结果
AVE_Reward_2 = [0 for _ in range(int(k/100))]
AVE_Reward_3 = [0 for _ in range(int(k/100))]
AVE_Reward_4 = [0 for _ in range(int(k/100))]
AVE_Reward_5 = [0 for _ in range(int(k/100))]
AVE_switch_num_1 = [0 for _ in range(int(k/100))]  # 信道平均切换次数统计结果
AVE_switch_num_2 = [0 for _ in range(int(k/100))]
AVE_switch_num_3 = [0 for _ in range(int(k/100))]
AVE_switch_num_4 = [0 for _ in range(int(k/100))]
AVE_switch_num_5 = [0 for _ in range(int(k/100))]
TOTAL_reward_1 = [0 for _ in range(int(k/100))]
TOTAL_reward_2 = [0 for _ in range(int(k/100))]
TOTAL_reward_3 = [0 for _ in range(int(k/100))]
TOTAL_reward_4 = [0 for _ in range(int(k/100))]
TOTAL_reward_5 = [0 for _ in range(int(k/100))]
TOTAL_rate_1 = 0  # 总通信成功率
TOTAL_rate_2 = 0
TOTAL_rate_3 = 0
TOTAL_rate_4 = 0
TOTAL_rate_5 = 0
env = ComEnv()
N0 = env.reset()  # 初始化环境，获得N0以初始化agent
for i in range(episode):
    env.repeat()
    agent = QAgent(num_channel, N0)  # 嵌入
    Base = BaseAgent(num_channel, N0)  # 多步
    Base_s = BaseAgent_simple(num_channel, N0)  # 单步
    DQN = dqn_class()  # DQN
    PPO = agent_config(cfg)
    env.repeat()
    s = 0  # 指针
    actions = []  # 动作轨迹
    Jamming = []  # 干扰轨迹
    Reward = 0  # 通信成功数
    reward = 0  # 奖励值
    total_reward1 = []  # 总奖励值变化
    ave_Reward_1 = []  # 归一化吞吐量
    rate_1 = 0  # 通信成功率
    num_swi1 = 0  # 信道切换次数
    # switch_num1 = []  # 信道切换次数总值
    ave_switch_num1 = []  # 信道切换次数均值
    for epoch in range(k):
        a = agent.get_action(s)
        actions.append(a)
        jam_real, r = env.step(a)
        Jamming.append(jam_real)
        E = np.random.binomial(1, rate_error, size=(1, num_channel))  # 感知误差
        jam = np.bitwise_xor(jam_real, E)  # 接收机感知干扰
        # 修正奖励值
        for iii in range(num_channel):
            if iii != a:
                if jam[0,iii] == 1 and r[iii] > 0:
                    r[iii] -= 1
                if jam[0,iii] == 0 and r[iii] < 0.5:
                    r[iii] += 1
        agent.learn(s, a, r, jam)
        T = agent.T_confirm(s, jam)
        #switch_num1.append(env.count()[1])
        #  归一化吞吐量计算
        reward += r[a]
        if r[a] > 0:
            Reward += 1
            rate_1 += 1
        if epoch % 100 == 99:
            ave_Reward_1.append(Reward/100)
            Reward = 0
        if epoch % 100 == 99:
            num_swi1 = env.count()[1] - num_swi1
            ave_switch_num1.append(num_swi1)
            num_swi1 = env.count()[1]
            total_reward1.append(reward/100)
            reward = 0
        s += 1
        s = s % T
    TOTAL_rate_1 += rate_1
    TOTAL_reward_1 = np.add(TOTAL_reward_1, total_reward1).tolist()
    AVE_Reward_1 = np.add(AVE_Reward_1, ave_Reward_1).tolist()
    AVE_switch_num_1 = np.add(AVE_switch_num_1, ave_switch_num1).tolist()
    #draw_grid_chart(np.array(Jamming[200:300]).reshape(-1,64),np.array(actions[200:300]),name='ready.png')
    s = 0
    env.repeat()
    actions = []  # 动作轨迹
    Jamming = []  # 干扰轨迹
    Reward = 0
    reward = 0  # 奖励值
    total_reward2 = []  # 总奖励值变化
    ave_Reward_2 = []  # 归一化吞吐量
    rate_2 = 0  # 通信成功率
    num_swi2 = 0
    #switch_num2 = []
    ave_switch_num2 = []
    for epoch in range(k):
        a = Base.get_action(s)
        actions.append(a)
        jam_real, r = env.step(a)
        Jamming.append(jam_real)
        E = np.random.binomial(1, rate_error, size=(1, num_channel))  # 感知误差
        jam = np.bitwise_xor(jam_real, E)  # 接收机感知干扰
        # 修正奖励值
        for iii in range(num_channel):
            if iii != a:
                if jam[0,iii] == 1 and r[iii] > 0:
                    r[iii] -= 1
                if jam[0,iii] == 0 and r[iii] < 0.5:
                    r[iii] += 1
        Base.learn(s, a, r, jam)
        T = Base.T_confirm(s, jam)
        #switch_num2.append(env.count()[1])
        #  归一化吞吐量计算
        reward += r[a]
        if r[a] > 0:
            Reward += 1
            rate_2 += 1
        if epoch % 100 == 99:
            ave_Reward_2.append(Reward/100)
            Reward = 0
        if epoch % 100 == 99:
            num_swi2 = env.count()[1] - num_swi2
            ave_switch_num2.append(num_swi2)
            num_swi2 = env.count()[1]
            total_reward2.append(reward/100)
            reward = 0
        s += 1
        s = s % T
    TOTAL_rate_2 += rate_2
    TOTAL_reward_2 = np.add(TOTAL_reward_2, total_reward2).tolist()
    AVE_Reward_2 = np.add(AVE_Reward_2, ave_Reward_2).tolist()
    AVE_switch_num_2 = np.add(AVE_switch_num_2, ave_switch_num2).tolist()
    s = 0
    env.repeat()
    actions = []  # 动作轨迹
    Jamming = []  # 干扰轨迹
    Reward = 0
    reward = 0  # 奖励值
    total_reward3 = []  # 总奖励值变化
    ave_Reward_3 = []  # 归一化吞吐量
    rate_3 = 0  # 通信成功率
    num_swi3 = 0
    #switch_num3 = []
    ave_switch_num3 = []
    for epoch in range(k):
        a = Base_s.get_action(s)
        actions.append(a)
        jam_real, r = env.step(a)
        Jamming.append(jam_real)
        E = np.random.binomial(1, rate_error, size=(1, num_channel))  # 感知误差
        jam = np.bitwise_xor(jam_real, E)  # 接收机感知干扰
        # 修正奖励值
        for iii in range(num_channel):
            if iii != a:
                if jam[0,iii] == 1 and r[iii] > 0:
                    r[iii] -= 1
                if jam[0,iii] == 0 and r[iii] < 0.5:
                    r[iii] += 1
        Base_s.learn(s, a, r, jam)
        T = Base_s.T_confirm(s, jam)
        #switch_num3.append(env.count()[1])
        #  归一化吞吐量计算
        reward += r[a]
        if r[a] > 0:
            Reward += 1
            rate_3 += 1
        if epoch % 100 == 99:
            ave_Reward_3.append(Reward / 100)
            Reward = 0
        if epoch % 100 == 99:
            num_swi3 = env.count()[1] - num_swi3
            ave_switch_num3.append(num_swi3)
            num_swi3 = env.count()[1]
            total_reward3.append(reward / 100)
            reward = 0
        s += 1
        s = s % T
    TOTAL_rate_3 += rate_3
    TOTAL_reward_3 = np.add(TOTAL_reward_3, total_reward3).tolist()
    AVE_Reward_3 = np.add(AVE_Reward_3, ave_Reward_3).tolist()
    AVE_switch_num_3 = np.add(AVE_switch_num_3, ave_switch_num3).tolist()
    s = 0
    env.repeat()
    actions = []  # 动作轨迹
    Jamming = []  # 干扰轨迹
    Reward = 0
    reward = 0  # 奖励值
    total_reward4 = []  # 总奖励值变化
    ave_Reward_4 = []  # 归一化吞吐量
    rate_4 = 0  # 通信成功率
    num_swi4 = 0
    # switch_num2 = []
    ave_switch_num4 = []
    for epoch in range(k):
        state = env.Jamming[s]
        a = DQN.choose_action(state)
        actions.append(a)
        jam_real, r = env.step(a)
        Jamming.append(jam_real)
        E = np.random.binomial(1, rate_error, size=(1, num_channel))  # 感知误差
        jam = np.bitwise_xor(jam_real, E)  # 接收机感知干扰
        jam = jam.squeeze()
        DQN.store_transition(state, a, r[a], env.Jamming[(s + 1) % 100])
        DQN.learn()
        T = 100
        # switch_num2.append(env.count()[1])
        #  归一化吞吐量计算
        reward += r[a]
        if r[a] > 0:
            Reward += 1
            rate_4 += 1
        if epoch % 100 == 99:
            ave_Reward_4.append(Reward / 100)
            Reward = 0
        if epoch % 100 == 99:
            num_swi4 = env.count()[1] - num_swi4
            ave_switch_num4.append(num_swi4)
            num_swi4 = env.count()[1]
            total_reward4.append(reward / 100)
            reward = 0
        s += 1
        s = s % T
    TOTAL_rate_4 += rate_4
    TOTAL_reward_4 = np.add(TOTAL_reward_4, total_reward4).tolist()
    AVE_Reward_4 = np.add(AVE_Reward_4, ave_Reward_4).tolist()
    AVE_switch_num_4 = np.add(AVE_switch_num_4, ave_switch_num4).tolist()
    s = 0
    env.repeat()
    actions = []  # 动作轨迹
    Jamming = []  # 干扰轨迹
    Reward = 0
    reward = 0  # 奖励值
    total_reward5 = []  # 总奖励值变化
    ave_Reward_5 = []  # 归一化吞吐量
    rate_5 = 0  # 通信成功率
    num_swi5 = 0
    # switch_num2 = []
    ave_switch_num5 = []
    for epoch in range(k):
        state = env.Jamming[s]
        a, prob, val = PPO.choose_action(state)
        actions.append(a)
        jam_real, r = env.step(a)
        Jamming.append(jam_real)
        E = np.random.binomial(1, rate_error, size=(1, num_channel))  # 感知误差
        jam = np.bitwise_xor(jam_real, E)  # 接收机感知干扰
        # 修正奖励值
        for iii in range(num_channel):
            if iii != a:
                if jam[0, iii] == 1 and r[iii] > 0:
                    r[iii] -= 1
                if jam[0, iii] == 0 and r[iii] < 0.5:
                    r[iii] += 1
        jam = jam.squeeze()
        PPO.memory.push(state, a, prob, val, r[a])
        if s%10 == 0:
            PPO.update()
        T = 100
        # switch_num2.append(env.count()[1])
        #  归一化吞吐量计算
        reward += r[a]
        if r[a] > 0:
            Reward += 1
            rate_5 += 1
        if epoch % 100 == 99:
            ave_Reward_5.append(Reward / 100)
            Reward = 0
        if epoch % 100 == 99:
            num_swi5 = env.count()[1] - num_swi5
            ave_switch_num5.append(num_swi5)
            num_swi5 = env.count()[1]
            total_reward5.append(reward / 100)
            reward = 0
        s += 1
        s = s % T
    TOTAL_rate_5 += rate_5
    TOTAL_reward_5 = np.add(TOTAL_reward_5, total_reward5).tolist()
    AVE_Reward_5 = np.add(AVE_Reward_5, ave_Reward_5).tolist()
    AVE_switch_num_5 = np.add(AVE_switch_num_5, ave_switch_num5).tolist()

AVE_Reward_1 = [x / episode for x in AVE_Reward_1]
AVE_Reward_2 = [x / episode for x in AVE_Reward_2]
AVE_Reward_3 = [x / episode  for x in AVE_Reward_3]
AVE_Reward_4 = [x / episode  for x in AVE_Reward_4]
AVE_Reward_5 = [x / episode  for x in AVE_Reward_5]
AVE_switch_num_1 = [x / episode for x in AVE_switch_num_1]
AVE_switch_num_2 = [x / episode for x in AVE_switch_num_2]
AVE_switch_num_3 = [x / episode for x in AVE_switch_num_3]
AVE_switch_num_4 = [x / episode for x in AVE_switch_num_4]
AVE_switch_num_5 = [x / episode for x in AVE_switch_num_5]
TOTAL_reward_1 = [x / episode for x in TOTAL_reward_1]
TOTAL_reward_2 = [x / episode for x in TOTAL_reward_2]
TOTAL_reward_3 = [x / episode for x in TOTAL_reward_3]
TOTAL_reward_4 = [x / episode for x in TOTAL_reward_4]
TOTAL_reward_5 = [x / episode for x in TOTAL_reward_5]
plot_ave_Reward(AVE_Reward_1,AVE_Reward_2,AVE_Reward_3,AVE_Reward_4,AVE_Reward_5,k)
plot_ave_switch(AVE_switch_num_1,AVE_switch_num_2,AVE_switch_num_3,AVE_switch_num_4,AVE_switch_num_5,k)
plot_Reward(TOTAL_reward_1,TOTAL_reward_2,TOTAL_reward_3,TOTAL_reward_4,TOTAL_reward_5,k)
print(TOTAL_rate_1/episode,TOTAL_rate_2/episode,TOTAL_rate_3/episode,TOTAL_rate_4/episode,TOTAL_rate_5/episode)  # 总吞吐量
print(sum(TOTAL_reward_1),sum(TOTAL_reward_2),sum(TOTAL_reward_3),sum(TOTAL_reward_4),sum(TOTAL_reward_5))  # # 总奖励值
#plot_switch_num(switch_num1,switch_num2,switch_num3,k)
#draw_grid_chart(np.array(Jamming[1100:1200]).reshape(-1,64),np.array(actions[1100:1200]),name='ready.png')
#draw_grid_chart(np.array(Jamming[1200:1300]).reshape(-1,64),np.array(actions[1200:1300]),name='ready1.png')

with open('AVE_Reward_1', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
     pickle.dump(AVE_Reward_1, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_Reward_2', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_Reward_2, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_Reward_3', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_Reward_3, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_Reward_4', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_Reward_4, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_Reward_5', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_Reward_5, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_switch_num_1', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_switch_num_1, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_switch_num_2', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_switch_num_2, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_switch_num_3', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_switch_num_3, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_switch_num_4', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_switch_num_4, f)  # 使用 pickle.dump 将列表保存到文件
with open('AVE_switch_num_5', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(AVE_switch_num_5, f)  # 使用 pickle.dump 将列表保存到文件
with open('TOTAL_reward_1', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(TOTAL_reward_1, f)  # 使用 pickle.dump 将列表保存到文件
with open('TOTAL_reward_2', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(TOTAL_reward_2, f)  # 使用 pickle.dump 将列表保存到文件
with open('TOTAL_reward_3', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(TOTAL_reward_3, f)  # 使用 pickle.dump 将列表保存到文件
with open('TOTAL_reward_4', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(TOTAL_reward_4, f)  # 使用 pickle.dump 将列表保存到文件
with open('TOTAL_reward_5', 'wb') as f:  # 打开文件，'wb' 表示以二进制写入模式
    pickle.dump(TOTAL_reward_5, f)  # 使用 pickle.dump 将列表保存到文件