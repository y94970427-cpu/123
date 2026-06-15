# algorithms.py - 四种信任算法实现
import numpy as np
from collections import deque


def eigentrust(feedback, tx_count, adj, n_pretrusted=5):
    """EigenTrust 全局信任算法"""
    n = feedback.shape[0]
    epsilon, max_iter, a = 1e-6, 100, 0.5

    s = feedback * tx_count
    s_pos = np.maximum(s, 0)

    # 行归一化
    c = np.zeros((n, n))
    for i in range(n):
        row_sum = s_pos[i].sum()
        if row_sum > 0:
            c[i] = s_pos[i] / row_sum
        else:
            c[i, :n_pretrusted] = 1.0 / n_pretrusted

    # 预信任向量
    p = np.zeros(n)
    p[:n_pretrusted] = 1.0 / n_pretrusted

    # 幂迭代
    t = p.copy()
    iters = 0
    for it in range(1, max_iter + 1):
        t_new = (1 - a) * (c.T @ t) + a * p
        t_sum = t_new.sum()
        if t_sum > 0:
            t_new /= t_sum
        if np.abs(t_new - t).sum() < epsilon:
            iters = it
            t = t_new
            break
        t = t_new
    else:
        iters = max_iter

    # 将概率向量映射到 [0,1] 范围（min-max缩放）
    t_min, t_max = t.min(), t.max()
    if t_max > t_min:
        t = (t - t_min) / (t_max - t_min)
    else:
        t = np.full(n, 0.5)

    return t, iters


def peertrust(feedback, tx_count, adj, node_types):
    """PeerTrust 反馈加权信任算法"""
    n = feedback.shape[0]
    max_iter, epsilon = 50, 1e-6
    trust = np.full(n, 0.5)

    for it in range(1, max_iter + 1):
        old = trust.copy()
        for i in range(n):
            evaluators = np.where(tx_count[:, i] > 0)[0]
            if len(evaluators) == 0:
                continue

            scores = feedback[evaluators, i]
            cr = old[evaluators]
            tf = np.log(1 + tx_count[evaluators, i])

            w = cr * tf
            w_sum = w.sum()
            fb_trust = (scores * w).sum() / w_sum if w_sum > 0 else 0.5

            total_tx = tx_count[:, i].sum()
            community = 1 - np.exp(-total_tx / 10)

            trust[i] = np.clip(0.8 * fb_trust + 0.2 * community, 0, 1)

        if np.abs(trust - old).sum() < epsilon:
            return trust, it

    return trust, max_iter


def tidaltrust(feedback, tx_count, adj):
    """TidalTrust 局部路径信任算法"""
    n = feedback.shape[0]
    max_depth = 4

    # 直接信任矩阵
    direct = np.zeros((n, n))
    for i in range(n):
        for j in np.where(tx_count[i] > 0)[0]:
            direct[i, j] = feedback[i, j]

    trust = np.zeros(n)
    for target in range(n):
        t_sum, t_weight = 0.0, 0
        for source in range(n):
            if source == target:
                continue
            pt = _bfs_trust(source, target, direct, adj, max_depth)
            if pt > 0:
                t_sum += pt
                t_weight += 1
        trust[target] = t_sum / t_weight if t_weight > 0 else 0.5

    return np.clip(trust, 0, 1), max_depth


def _bfs_trust(source, target, direct, adj, max_depth):
    """BFS 路径信任传递"""
    if direct[source, target] > 0:
        return direct[source, target]

    n = adj.shape[0]
    visited = set([source])
    current = [(source, 1.0)]

    for _ in range(max_depth):
        nxt = []
        for node, node_trust in current:
            for nb in np.where(adj[node] == 1)[0]:
                if nb in visited:
                    continue
                prop = node_trust * (direct[node, nb] if direct[node, nb] > 0 else 0.5)
                if nb == target:
                    return prop
                nxt.append((nb, prop))
                visited.add(nb)
        if not nxt:
            break
        current = nxt
    return 0.0


def adaptive_trust(feedback_history, tx_history, adj, node_types):
    """自适应信任模型（改进算法）: 时间衰减 + 动态惩罚 + 相似度过滤"""
    return adaptive_trust_ablation(
        feedback_history, tx_history, adj, node_types,
        use_time_decay=True, use_filter=True, use_penalty=True
    )


def adaptive_trust_ablation(feedback_history, tx_history, adj, node_types,
                            use_time_decay=True, use_filter=True, use_penalty=True):
    """AdaptiveTrust 消融版本，可分别关闭时间衰减、异常过滤和动态惩罚。"""
    n = adj.shape[0]
    n_rounds = len(feedback_history)
    lam, penalty_base, sim_thresh = 0.3, 2.0, 0.3
    max_iter, epsilon = 50, 1e-6

    # 1. 时间加权反馈
    w_fb = np.zeros((n, n))
    w_cnt = np.zeros((n, n))
    for r in range(n_rounds):
        tw = np.exp(-lam * (n_rounds - 1 - r)) if use_time_decay else 1.0
        w_fb += feedback_history[r] * tx_history[r] * tw
        w_cnt += tx_history[r] * tw

    avg_fb = np.divide(w_fb, w_cnt, out=np.zeros_like(w_fb), where=w_cnt > 0)

    # 2. 相似度过滤
    filtered = avg_fb.copy()
    if use_filter:
        for j in range(n):
            evals = np.where(w_cnt[:, j] > 0)[0]
            if len(evals) < 2:
                continue
            med = np.median(avg_fb[evals, j])
            for i in evals:
                dev = abs(avg_fb[i, j] - med)
                if dev > sim_thresh:
                    disc = np.exp(-dev / sim_thresh)
                    filtered[i, j] = med * (1 - disc) + avg_fb[i, j] * disc

    # 3. 差评率
    bad_ratio = np.zeros(n)
    for j in range(n):
        evals = np.where(w_cnt[:, j] > 0)[0]
        if len(evals) > 0:
            bad_ratio[j] = (filtered[evals, j] < 0.4).sum() / len(evals)

    # 4. 迭代计算信任
    trust = np.full(n, 0.5)
    for it in range(1, max_iter + 1):
        old = trust.copy()
        for i in range(n):
            evals = np.where(w_cnt[:, i] > 0)[0]
            if len(evals) == 0:
                continue

            scores = filtered[evals, i]
            cr = old[evals]
            tf = np.log(1 + w_cnt[evals, i])
            w = cr * tf
            w_sum = w.sum()
            base = (scores * w).sum() / w_sum if w_sum > 0 else 0.5

            # 动态惩罚
            if use_penalty and bad_ratio[i] > 0.3:
                base *= penalty_base ** (-bad_ratio[i] * 3)

            trust[i] = np.clip(base, 0, 1)

        if np.abs(trust - old).sum() < epsilon:
            return trust, it

    return trust, max_iter
