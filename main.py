# main.py - 社交网络信任机制模型改进与模拟实验主入口
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import time
import os

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

from network import generate_network, simulate_transactions
from algorithms import eigentrust, peertrust, tidaltrust, adaptive_trust, adaptive_trust_ablation

np.random.seed(42)

N_NODES = 80
N_ROUNDS = 20
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_NAMES = ['EigenTrust', 'PeerTrust', 'TidalTrust', 'AdaptiveTrust']
COLORS = ['#3366CC', '#E63326', '#4CB84C', '#CC66E6']


def run_experiment(adj, node_types, n_rounds):
    """运行一组实验，返回结果字典"""
    n = adj.shape[0]

    # 模拟多轮交易
    cum_fb = np.zeros((n, n))
    cum_tx = np.zeros((n, n))
    fb_hist, tx_hist = [], []

    for r in range(n_rounds):
        fb, tc = simulate_transactions(adj, node_types, n_rounds, r)
        fb_hist.append(fb)
        tx_hist.append(tc)
        old_total = cum_tx.copy()
        cum_tx += tc
        mask = cum_tx > 0
        cum_fb[mask] = (cum_fb[mask] * old_total[mask] + fb[mask] * tc[mask]) / cum_tx[mask]

    # 运行四种算法
    results = {}
    ground_truth = (node_types == 0).astype(float)

    for name, func, args in [
        ('eigen',    eigentrust,     (cum_fb, cum_tx, adj, 5)),
        ('peer',     peertrust,      (cum_fb, cum_tx, adj, node_types)),
        ('tidal',    tidaltrust,     (cum_fb, cum_tx, adj)),
        ('adaptive', adaptive_trust, (fb_hist, tx_hist, adj, node_types)),
    ]:
        t0 = time.perf_counter()
        trust, iters = func(*args)
        elapsed = (time.perf_counter() - t0) * 1000
        mae = np.mean(np.abs(trust - ground_truth))
        acc = np.mean((trust > 0.5) == ground_truth)
        results[name] = {'trust': trust, 'time': elapsed, 'iter': iters, 'mae': mae, 'acc': acc}
        print(f"  {name:12s}: {elapsed:8.2f}ms, iter={iters:3d}, MAE={mae:.4f}, Acc={acc*100:.1f}%")

    results['ground_truth'] = ground_truth
    results['node_types'] = node_types
    return results


def plot_all(res_norm, res_atk, res_onoff, save_dir):
    """绘制全部对比图表"""
    keys = ['eigen', 'peer', 'tidal', 'adaptive']
    scenarios = ['正常场景', '恶意攻击(30%)', 'On-Off攻击']

    # ---- 图1: 执行时间 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    times = [res_norm[k]['time'] for k in keys]
    plot_times = [max(t, 0.01) for t in times]
    bars = ax.bar(ALGO_NAMES, plot_times, color=COLORS, width=0.6)
    for b, t in zip(bars, times):
        ax.text(b.get_x() + b.get_width()/2, max(t, 0.01) * 1.12, f'{t:.2f}ms',
                ha='center', fontsize=11, fontweight='bold')
    ax.set_ylabel('执行时间 (ms)', fontsize=13)
    ax.set_yscale('log')
    ax.set_title('算法效率对比 - 执行时间（对数坐标）', fontsize=15, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig1_efficiency.png'), dpi=150)
    print('已保存: fig1_efficiency.png')

    # ---- 图2: MAE 对比 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(3)
    w = 0.18
    for i, (k, name, c) in enumerate(zip(keys, ALGO_NAMES, COLORS)):
        vals = [res_norm[k]['mae'], res_atk[k]['mae'], res_onoff[k]['mae']]
        ax.bar(x + i*w, vals, w, label=name, color=c)
    ax.set_xticks(x + 1.5*w)
    ax.set_xticklabels(scenarios, fontsize=12)
    ax.set_ylabel('MAE (越低越好)', fontsize=13)
    ax.set_title('信任评估效果对比 - MAE', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig2_mae_comparison.png'), dpi=150)
    print('已保存: fig2_mae_comparison.png')

    # ---- 图3: 准确率对比 ----
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (k, name, c) in enumerate(zip(keys, ALGO_NAMES, COLORS)):
        vals = [res_norm[k]['acc']*100, res_atk[k]['acc']*100, res_onoff[k]['acc']*100]
        ax.bar(x + i*w, vals, w, label=name, color=c)
    ax.set_xticks(x + 1.5*w)
    ax.set_xticklabels(scenarios, fontsize=12)
    ax.set_ylabel('准确率 (%)', fontsize=13)
    ax.set_title('分类准确率对比', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='lower left')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig3_accuracy_comparison.png'), dpi=150)
    print('已保存: fig3_accuracy_comparison.png')

    # ---- 图5: 信任值分布散点图 ----
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    honest = np.where(res_norm['node_types'] == 0)[0]
    malicious = np.where(res_norm['node_types'] != 0)[0]
    for idx, (k, name) in enumerate(zip(keys, ALGO_NAMES)):
        ax = axes[idx // 2][idx % 2]
        t = res_norm[k]['trust']
        ax.scatter(honest, t[honest], s=30, c='#339933', alpha=0.7, label='诚实节点')
        ax.scatter(malicious, t[malicious], s=30, c='#CC3333', alpha=0.7, label='恶意节点')
        ax.axhline(0.5, ls='--', color='gray', lw=1.2)
        ax.set_title(name, fontsize=13, fontweight='bold')
        ax.set_xlabel('节点编号')
        ax.set_ylabel('信任值')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle('各算法信任值分布（正常场景）', fontsize=15, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig5_trust_distribution.png'), dpi=150)
    print('已保存: fig5_trust_distribution.png')

    # ---- 图6: 箱线图 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    h_data = [res_norm[k]['trust'][honest] for k in keys]
    m_data = [res_norm[k]['trust'][malicious] for k in keys]
    ax1.boxplot(h_data, tick_labels=ALGO_NAMES)
    ax1.set_title('诚实节点信任值分布', fontsize=13, fontweight='bold')
    ax1.set_ylabel('信任值')
    ax1.grid(alpha=0.3)
    ax2.boxplot(m_data, tick_labels=ALGO_NAMES)
    ax2.set_title('恶意节点信任值分布', fontsize=13, fontweight='bold')
    ax2.set_ylabel('信任值')
    ax2.grid(alpha=0.3)
    fig.suptitle('信任值箱线图对比', fontsize=15, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig6_boxplot.png'), dpi=150)
    print('已保存: fig6_boxplot.png')

    plt.close('all')


def run_ablation_experiment(save_dir):
    """运行 AdaptiveTrust 消融实验并生成图表。"""
    print('\n========== AdaptiveTrust 消融实验（On-Off 场景） ==========')
    adj, node_types = generate_network(N_NODES, 4, 16, 4)
    n = adj.shape[0]
    fb_hist, tx_hist = [], []
    for r in range(N_ROUNDS):
        fb, tc = simulate_transactions(adj, node_types, N_ROUNDS, r)
        fb_hist.append(fb)
        tx_hist.append(tc)

    ground_truth = (node_types == 0).astype(float)
    variants = [
        ('AT-Time',    True,  False, False),
        ('AT-Filter',  False, True,  False),
        ('AT-Penalty', False, False, True),
        ('AT-Full',    True,  True,  True),
    ]
    results = {}
    for name, use_time, use_filter, use_penalty in variants:
        t0 = time.perf_counter()
        trust, iters = adaptive_trust_ablation(
            fb_hist, tx_hist, adj, node_types,
            use_time_decay=use_time, use_filter=use_filter, use_penalty=use_penalty
        )
        elapsed = (time.perf_counter() - t0) * 1000
        mae = np.mean(np.abs(trust - ground_truth))
        acc = np.mean((trust > 0.5) == ground_truth)
        results[name] = {'trust': trust, 'time': elapsed, 'iter': iters, 'mae': mae, 'acc': acc}
        print(f"  {name:12s}: {elapsed:8.2f}ms, iter={iters:3d}, MAE={mae:.4f}, Acc={acc*100:.1f}%")

    fig, ax1 = plt.subplots(figsize=(9, 5))
    names = list(results.keys())
    x = np.arange(len(names))
    mae_vals = [results[k]['mae'] for k in names]
    acc_vals = [results[k]['acc'] * 100 for k in names]
    bars = ax1.bar(x - 0.18, mae_vals, 0.36, color='#CC66E6', label='MAE')
    ax1.set_ylabel('MAE (越低越好)', fontsize=12, color='#7A2DA3')
    ax1.tick_params(axis='y', labelcolor='#7A2DA3')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=11)
    for b, v in zip(bars, mae_vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.01, f'{v:.4f}', ha='center', fontsize=9)

    ax2 = ax1.twinx()
    line = ax2.plot(x + 0.18, acc_vals, 'o-', color='#3366CC', lw=2, label='准确率')
    ax2.set_ylabel('准确率 (%)', fontsize=12, color='#3366CC')
    ax2.tick_params(axis='y', labelcolor='#3366CC')
    ax2.set_ylim(0, 105)
    for xi, v in zip(x, acc_vals):
        ax2.text(xi + 0.18, v + 2, f'{v:.1f}%', ha='center', fontsize=9, color='#3366CC')

    ax1.set_title('AdaptiveTrust 消融实验（On-Off 场景）', fontsize=15, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'fig7_ablation.png'), dpi=150)
    plt.close(fig)
    print('已保存: fig7_ablation.png')
    return results


if __name__ == '__main__':
    print('=' * 50)
    print('  社交网络信任机制模型改进与模拟实验')
    print('=' * 50)

    # 场景1: 正常
    print('\n【场景1】正常场景 - 10% 恶意节点')
    adj1, t1 = generate_network(N_NODES, 4, 2, 2)
    res_normal = run_experiment(adj1, t1, N_ROUNDS)

    # 场景2: 30%恶意
    print('\n【场景2】恶意攻击场景 - 30% 恶意节点')
    adj2, t2 = generate_network(N_NODES, 12, 4, 8)
    res_attack = run_experiment(adj2, t2, N_ROUNDS)

    # 场景3: On-Off
    print('\n【场景3】On-Off 攻击场景')
    adj3, t3 = generate_network(N_NODES, 4, 16, 4)
    res_onoff = run_experiment(adj3, t3, N_ROUNDS)

    # 绘制图表
    print('\n========== 生成对比图表 ==========')
    plot_all(res_normal, res_attack, res_onoff, SAVE_DIR)

    # 图4: 恶意节点比例递增实验
    print('\n========== 恶意节点比例递增实验 ==========')
    ratios = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    acc_results = {k: [] for k in ['eigen', 'peer', 'tidal', 'adaptive']}

    for ratio in ratios:
        print(f'  恶意节点比例: {ratio*100:.0f}%')
        nm = round(N_NODES * ratio * 0.5)
        no = round(N_NODES * ratio * 0.25)
        nc = round(N_NODES * ratio * 0.25)
        adj_r, types_r = generate_network(N_NODES, nm, no, nc)
        res = run_experiment(adj_r, types_r, N_ROUNDS)
        for k in acc_results:
            acc_results[k].append(res[k]['acc'] * 100)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    markers = ['o', 's', '^', 'D']
    for k, name, c, mk in zip(['eigen', 'peer', 'tidal', 'adaptive'], ALGO_NAMES, COLORS, markers):
        ax.plot([r*100 for r in ratios], acc_results[k], f'-{mk}', lw=2, ms=7, color=c, label=name)
    ax.set_xlabel('恶意节点比例 (%)', fontsize=13)
    ax.set_ylabel('分类准确率 (%)', fontsize=13)
    ax.set_title('抗攻击性能 - 恶意节点比例递增实验', fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='lower left')
    ax.set_ylim(30, 105)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR, 'fig4_robustness.png'), dpi=150)
    print('已保存: fig4_robustness.png')
    plt.close('all')

    run_ablation_experiment(SAVE_DIR)

    print('\n' + '=' * 50)
    print('  实验完成！图表已保存至:', SAVE_DIR)
    print('=' * 50)
