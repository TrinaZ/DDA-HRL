import sys
import argparse
import os
import logging
from datetime import datetime
from scheduler import GeneSchedulingEnv, DHRLAgent


def setup_logger():
    """配置日志系统"""
    logger = logging.getLogger('gene_scheduler')
    logger.setLevel(logging.INFO)

    # 创建文件处理器
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"scheduler_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器到日志器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='基因变异检测软件在线调度系统')

    # 环境参数
    parser.add_argument('--max_samples', type=int, default=1000,
                        help='最大同时处理的样本数量')
    parser.add_argument('--max_resources', type=int, default=100,
                        help='可用计算资源总量（CPU核心数）')
    parser.add_argument('--sample_arrival_rate', type=float, default=0.5,
                        help='样本到达率（每分钟）')
    parser.add_argument('--priority_levels', type=int, default=3,
                        help='样本优先级级别数量')

    # 算法参数
    parser.add_argument('--subgoal_freq', type=int, default=10,
                        help='高层策略决策间隔（分钟）')
    parser.add_argument('--n_graph_node', type=int, default=50,
                        help='调度图中节点数量')
    parser.add_argument('--cutoff', type=float, default=20,
                        help='资源分配阈值')
    parser.add_argument('--gradual_pen', type=float, default=3.0,
                        help='渐进惩罚系数')
    parser.add_argument('--use_fgs', action='store_true',
                        help='启用基于前沿的目标偏移技术')

    # 训练参数
    parser.add_argument('--n_epochs', type=int, default=500,
                        help='训练周期数')
    parser.add_argument('--n_cycles', type=int, default=24,
                        help='每个周期的模拟小时数')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='训练批次大小')
    parser.add_argument('--lr_actor', type=float, default=0.0001,
                        help='行动者网络学习率')
    parser.add_argument('--lr_critic', type=float, default=0.001,
                        help='评论家网络学习率')

    # 系统参数
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--log_level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='日志级别')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='结果输出目录')
    parser.add_argument('--save_interval', type=int, default=50,
                        help='模型保存间隔（周期数）')
    parser.add_argument('--eval_interval', type=int, default=10,
                        help='评估间隔（周期数）')

    return parser.parse_args()


def main():
    # 解析参数
    args = parse_arguments()

    # 配置日志
    logger = setup_logger()
    logger.info("启动基因变异检测调度系统")
    logger.info(f"参数配置: {vars(args)}")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        # 创建调度环境
        logger.info("创建基因调度环境...")
        env = GeneSchedulingEnv(
            max_samples=args.max_samples,
            max_resources=args.max_resources,
            sample_arrival_rate=args.sample_arrival_rate,
            priority_levels=args.priority_levels
        )

        # 创建DHRL智能体
        logger.info("初始化DHRL调度智能体...")
        agent = DHRLAgent(
            state_dim=env.state_dim,
            high_action_dim=env.high_action_dim,
            low_action_dim=env.low_action_dim,
            subgoal_freq=args.subgoal_freq,
            n_graph_node=args.n_graph_node,
            cutoff=args.cutoff,
            gradual_pen=args.gradual_pen,
            use_fgs=args.use_fgs,
            lr_actor=args.lr_actor,
            lr_critic=args.lr_critic,
            batch_size=args.batch_size
        )

        # 训练循环
        logger.info("开始训练调度策略...")
        best_reward = -float('inf')

        for epoch in range(1, args.n_epochs + 1):
            epoch_reward = 0

            # 每个周期模拟一天的工作
            for cycle in range(args.n_cycles):
                state = env.reset()
                done = False
                cycle_reward = 0

                while not done:
                    # 高层策略决策
                    if env.current_step % args.subgoal_freq == 0:
                        subgoal = agent.high_level_act(state)

                    # 低层策略执行
                    action = agent.low_level_act(state, subgoal)

                    # 执行动作，获取环境反馈
                    next_state, reward, done, _ = env.step(action)
                    cycle_reward += reward

                    # 存储经验
                    agent.store_experience(state, action, reward, next_state, done)

                    # 更新状态
                    state = next_state

                # 更新智能体
                if len(agent.replay_buffer) > agent.batch_size:
                    agent.update()

                epoch_reward += cycle_reward

            # 记录周期性能
            avg_epoch_reward = epoch_reward / args.n_cycles
            logger.info(f"周期 {epoch}/{args.n_epochs} - 平均奖励: {avg_epoch_reward:.2f}")

            # 定期评估
            if epoch % args.eval_interval == 0:
                eval_reward = evaluate(agent, env, logger)
                logger.info(f"评估结果 - 周期 {epoch}: 平均奖励 {eval_reward:.2f}")

                # 保存最佳模型
                if eval_reward > best_reward:
                    best_reward = eval_reward
                    agent.save(os.path.join(args.output_dir, f"best_model_epoch_{epoch}.pth"))
                    logger.info(f"保存最佳模型: 奖励 {best_reward:.2f}")

            # 定期保存
            if epoch % args.save_interval == 0:
                agent.save(os.path.join(args.output_dir, f"model_epoch_{epoch}.pth"))

    except Exception as e:
        logger.error(f"系统运行出错: {str(e)}")
        sys.exit(1)

    logger.info("调度系统训练完成")


def evaluate(agent, env, logger):
    """评估当前策略性能"""
    total_reward = 0
    num_eval_episodes = 10

    for _ in range(num_eval_episodes):
        state = env.reset()
        done = False
        episode_reward = 0

        while not done:
            # 高层策略决策
            if env.current_step % agent.subgoal_freq == 0:
                subgoal = agent.high_level_act(state, eval_mode=True)

            # 低层策略执行
            action = agent.low_level_act(state, subgoal, eval_mode=True)

            # 执行动作
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward
            state = next_state

        total_reward += episode_reward

    avg_reward = total_reward / num_eval_episodes
    return avg_reward


if __name__ == '__main__':
    main()