# network.py - 社交网络生成与交易模拟
import numpy as np

def generate_network(n_nodes, n_malicious, n_onoff, n_collusion, m0=5, m=3):
    """
    使用 BA 模型生成无标度社交网络
    返回: adj_matrix (邻接矩阵), node_types (0=诚实,1=恶意,2=OnOff,3=共谋)
    """
    adj = np.zeros((n_nodes, n_nodes), dtype=int)

    # 初始完全连通子图
    for i in range(m0):
        for j in range(i+1, m0):
            adj[i, j] = adj[j, i] = 1

    # BA 偏好连接
    for new_node in range(m0, n_nodes):
        degrees = adj[:new_node, :new_node].sum(axis=1).astype(float)
        total = degrees.sum()
        probs = degrees / total if total > 0 else np.ones(new_node) / new_node

        targets = np.random.choice(new_node, size=min(m, new_node), replace=False, p=probs)
        for t in targets:
            adj[new_node, t] = adj[t, new_node] = 1

    # 分配节点类型
    node_types = np.zeros(n_nodes, dtype=int)
    candidates = np.random.permutation(np.arange(m0, n_nodes))
    idx = 0
    for count, ntype in [(n_malicious, 1), (n_onoff, 2), (n_collusion, 3)]:
        for _ in range(count):
            if idx < len(candidates):
                node_types[candidates[idx]] = ntype
                idx += 1

    print(f"网络生成: {n_nodes}节点, {adj.sum()//2}边 | "
          f"诚实:{(node_types==0).sum()} 恶意:{(node_types==1).sum()} "
          f"OnOff:{(node_types==2).sum()} 共谋:{(node_types==3).sum()}")
    return adj, node_types


def simulate_transactions(adj, node_types, n_rounds, current_round):
    """模拟一轮交易，返回反馈矩阵和交易次数矩阵"""
    n = len(node_types)
    feedback = np.zeros((n, n))
    tx_count = np.zeros((n, n))
    collusion_set = set(np.where(node_types == 3)[0])

    for i in range(n):
        neighbors = np.where(adj[i] == 1)[0]
        if len(neighbors) == 0:
            continue
        k = min(len(neighbors), max(1, np.random.randint(1, max(2, len(neighbors)//2 + 1))))
        selected = np.random.choice(neighbors, size=k, replace=False)

        for j in selected:
            tx_count[i, j] += 1
            quality = _service_quality(j, node_types, current_round)
            fb = _feedback(i, j, quality, node_types, collusion_set)
            # 增量平均
            if tx_count[i, j] == 1:
                feedback[i, j] = fb
            else:
                old = tx_count[i, j] - 1
                feedback[i, j] = (feedback[i, j] * old + fb) / tx_count[i, j]

    return feedback, tx_count


def _service_quality(node, node_types, current_round):
    """根据节点类型返回服务质量"""
    t = node_types[node]
    if t == 0:
        return 0.8 + 0.2 * np.random.rand()
    elif t == 1:
        return 0.0 + 0.2 * np.random.rand()
    elif t == 2:  # On-Off
        cycle = 5
        if (current_round // cycle) % 2 == 0:
            return 0.8 + 0.2 * np.random.rand()
        else:
            return 0.0 + 0.2 * np.random.rand()
    else:  # 共谋
        return 0.0 + 0.2 * np.random.rand()


def _feedback(evaluator, target, quality, node_types, collusion_set):
    """根据评价者类型生成反馈"""
    t = node_types[evaluator]
    if t == 0:
        fb = quality + 0.05 * np.random.randn()
    elif t in (1, 2):
        fb = 0.1 * np.random.rand() if node_types[target] == 0 else 0.8 + 0.2 * np.random.rand()
    elif t == 3:
        if target in collusion_set:
            fb = 0.9 + 0.1 * np.random.rand()
        elif node_types[target] == 0:
            fb = 0.1 * np.random.rand()
        else:
            fb = quality + 0.05 * np.random.randn()
    else:
        fb = quality
    return np.clip(fb, 0, 1)
