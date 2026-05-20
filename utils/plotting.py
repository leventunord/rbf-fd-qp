import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.colors import LogNorm

plt.rcParams['font.size'] = 20

def export_legend(ax, filename='temp'):
    """
    从指定的 axis 中提取图例并单独保存
    """
    # 获取原图的句柄和标签
    handles, labels = ax.get_legend_handles_labels()
    
    # 创建一个新的画布专门给图例
    # figsize 可以根据需要调整，但 bbox_inches='tight' 会自动裁剪
    fig_leg = plt.figure(figsize=(8, 0.5)) 
    
    # 在新画布上创建图例
    # ncol=len(labels) 确保横排
    legend = fig_leg.legend(handles, labels, loc='center', ncol=len(labels), frameon=True)
    
    # 隐藏新画布的所有坐标轴
    plt.axis('off')
    
    # 关键：使用 bbox_inches='tight' 只保存有内容的区域（即图例本身）
    if filename is not None:
        fig_leg.savefig(f'../static/{filename}.pdf', dpi=300, bbox_inches='tight')

    plt.close(fig_leg)

def plot_convergence(N_vals, err_stat_list, log_normal=False, title=None, ref_list=None, filename=None, y_label='IE', semilogx=False):
    N_vals = np.array(N_vals)

    fig, ax = plt.subplots(figsize=(9, 9))

    for stat in err_stat_list:
        if log_normal:
            log_mean = stat['mean']
            log_std = stat['std']

            if semilogx:
                line, = plt.semilogx(N_vals, 10 ** log_mean, marker='o', **stat['plot_kwargs'])
            else:
                line, = plt.loglog(N_vals, 10 ** log_mean, marker='o', **stat['plot_kwargs'])
            
            color = line.get_color()
            
            plt.fill_between(
                N_vals, 
                10 ** (log_mean - log_std), 
                10 ** (log_mean + log_std), 
                color=color, 
                alpha=0.2,
                edgecolor=None
            )

        else:
            mean = stat['mean']

            if semilogx:
                line, = plt.semilogx(N_vals, mean, marker='o', **stat['plot_kwargs'])
            else:
                line, = plt.loglog(N_vals, mean, marker='o', **stat['plot_kwargs'])
            
            color = line.get_color()

            if 'std' in stat:
                std = stat['std']

                up = mean + std
                down = mean - std
            else:
                up = stat['up']
                down = stat['down']

            plt.fill_between(
                N_vals, 
                down, 
                up,
                color=color, 
                alpha=0.2,
                edgecolor=None
            )

    # ax.set_xscale('log')
    # ax.set_yscale('log')

    def plot_ref_line(anchor, slope, label):
        N0, E0 = anchor
        C = E0 / (N0 ** slope)
        ref_line = C * (N_vals ** slope)

        ax.plot(N_vals, ref_line, 'k--', linewidth=0.5,)

        ax.annotate(
            label, 
            xy=anchor,
            xytext=(50, -5),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=20,
        )

    if ref_list is not None:
        for ref in ref_list:
            plot_ref_line(*ref)

    ax.set_xticks(N_vals)
    ax.set_xticklabels(N_vals)
    ax.minorticks_off()

    ax.set_xlabel(r'$N$')
    if y_label is not None:
        ax.set_ylabel(y_label)

    ax.legend()
    ax.grid(True)

    if title is not None:
        plt.title(title)

    if filename is not None:
        fig.savefig(f'{filename}.pdf', dpi=300, bbox_inches='tight')

    plt.show()

import numpy as np
import matplotlib.pyplot as plt

def plot_all_runs_convergence(N_vals, data, method_labels=None, title=None, ref_list=None, filename=None, y_label='Error'):
    """
    通用收敛性折线图绘制函数
    
    参数:
    N_vals: 形状为 (N,) 的数组或列表
    data: 形状为 (N, n_experiments, n_methods) 的 numpy 数组
    method_labels: 包含不同方法名称的列表，例如 ['Method A', 'Method B']
    """
    N_vals = np.array(N_vals)
    data = np.array(data)
    
    # 动态获取数据维度：N个网格点/样本数，实验次数，方法数
    N_len, n_exp, n_methods = data.shape

    fig, ax = plt.subplots(figsize=(9, 9))
    
    # 获取 matplotlib 默认的颜色循环
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for m in range(n_methods):
        color = colors[m % len(colors)]
        label = method_labels[m] if method_labels is not None else f'Method {m+1}'

        # 1. 绘制所有单次实验的折线 (使用较低的透明度 alpha=0.3)
        for i in range(n_exp):
            ax.loglog(N_vals, data[:, i, m], marker='o', color=color, alpha=0.3, 
                      linewidth=1.0, markersize=4)
        
        # 2. 绘制该方法的均值线 (加粗并添加图例，方便直观对比)
        # 如果你只想要单独的线，不需要均值线，可以删除下面这两行，并将上面 loop 里的第一条线加上 label=label
        mean_vals = np.mean(data[:, :, m], axis=1)
        ax.loglog(N_vals, mean_vals, marker='s', color=color, alpha=1.0, 
                  linewidth=2.5, label=f"{label} (Mean)")

    ax.set_xscale('log')
    ax.set_yscale('log')

    # 参考线绘制逻辑 (保持你的原风格)
    def plot_ref_line(anchor, slope, label):
        N0, E0 = anchor
        C = E0 / (N0 ** slope)
        ref_line = C * (N_vals ** slope)

        ax.plot(N_vals, ref_line, 'k--', linewidth=1.5)

        ax.annotate(
            label, 
            xy=anchor,
            xytext=(50, -5),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=16,
        )

    if ref_list is not None:
        for ref in ref_list:
            plot_ref_line(*ref)

    # 坐标轴与刻度设置
    ax.set_xticks(N_vals)
    ax.set_xticklabels(N_vals)
    ax.minorticks_off()

    ax.set_xlabel(r'$N$', fontsize=14)
    if y_label is not None:
        ax.set_ylabel(y_label, fontsize=14)

    ax.legend(fontsize=12)
    ax.grid(True, which="both", ls="--", alpha=0.5)

    if title is not None:
        plt.title(title, fontsize=16)

    if filename is not None:
        fig.savefig(f'{filename}.pdf', dpi=300, bbox_inches='tight')

    plt.show()

def plot_point_cloud(points, id_list, filename=None):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    for ids in id_list:
        ax.scatter(points[ids, 0], points[ids, 1], points[ids, 2], s=10)
    
    ax.set_aspect('equal')
    
    if filename is not None:
            fig.savefig(f'./static/{filename}.pdf', dpi=300, bbox_inches='tight')

    plt.show()

def plot_manifold(points, color_vals, filename=None, figsize=(9, 9), shrink=0.8, look_at=(30, -60), color_log=False, v_max=None, v_min=None):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    if v_min is not None:
        vmin_val = np.percentile(color_vals, v_min) 

    if v_max is not None:
        vmax_val = np.percentile(color_vals, v_max)

    if v_min is not None and v_max is not None:
        sc = ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color_vals, vmin=vmin_val, 
        vmax=vmax_val, s=10, cmap='coolwarm', rasterized=True)
    else:
        sc = ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color_vals, s=10, cmap='coolwarm', rasterized=True)

    cbar = plt.colorbar(sc, ax=ax, shrink=shrink, pad=0.1)

    if color_log:
        formatter = ticker.ScalarFormatter(useMathText=True) # 使用数学字体 (10^{-5} 而不是 1e-5)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0)) # 强制对所有数值使用科学计数法指数
        
        cbar.ax.yaxis.set_major_formatter(formatter)

    ax.set_xlabel(r'$x^1$', labelpad=20)
    ax.set_ylabel(r'$x^2$', labelpad=20)
    ax.set_zlabel(r'$x^3$', labelpad=10)

    ax.set_aspect('equal')

    elev, azim = look_at
    ax.view_init(elev=elev, azim=azim)

    if filename is not None:
            fig.savefig(f'../static/{filename}.pdf', dpi=300, bbox_inches='tight')

    plt.show()

def plot_weights(weights, filename=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    
    ids = np.arange(len(weights))
    bars = ax.bar(ids, weights)
    bars[0].set_color('red')

    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    
    ax.set_xlabel(r'$k$-nearest neighbor')
    ax.set_ylabel(r'coefficient $v_k$')

    ax.set_xticks(np.arange(0, len(weights), 10))
    plt.tight_layout()

    if filename is not None:
        fig.savefig(f'../static2/{filename}.pdf', dpi=300, bbox_inches='tight')

    plt.show()

def plot_error_distribution(params, error_vals, color_log=False, filename=None):
    fig, ax = plt.subplots(figsize=(12, 9))

    vmin_val = np.percentile(error_vals, 0)  
    vmax_val = np.percentile(error_vals, 99.5)  
    
    sc = ax.scatter(
        params[:, 0], params[:, 1], c=error_vals,
        vmin=vmin_val,
        vmax=vmax_val,
        s=100,
        cmap='coolwarm', 
        # norm=LogNorm(),
        marker='o',
        edgecolors='none',
        alpha=0.8
    )

    cbar = plt.colorbar(sc, ax=ax)
    # cbar.set_label('Forward Error', rotation=270, labelpad=20)
    if color_log:
        formatter = ticker.ScalarFormatter(useMathText=True) # 使用数学字体 (10^{-5} 而不是 1e-5)
        formatter.set_scientific(True)
        formatter.set_powerlimits((0, 0)) # 强制对所有数值使用科学计数法指数
        
        cbar.ax.yaxis.set_major_formatter(formatter)

    ax.set_xlim(0.0, 2*np.pi)
    ax.set_ylim(0.0, np.pi)

    ax.set_yticks([0, np.pi/2, np.pi])
    ax.set_yticklabels([r'$0$', r'$\pi/2$', r'$\pi$'])
    ax.set_xticks([0, np.pi/2, np.pi, 3 * np.pi/2, 2*np.pi])
    ax.set_xticklabels([r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
    
    ax.set_xlabel(r'$\psi^1$')
    ax.set_ylabel(r'$\psi^2$', rotation=0)
    ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    # ax.set_aspect('equal')

    ax.minorticks_off()

    if filename is not None:
        fig.savefig(f'../static/{filename}.pdf', dpi=300, bbox_inches='tight')
    plt.show()

def plot_bad_points(params, pos_idx, ill_idx, filename=None):
    fig, ax = plt.subplots(figsize=(8, 6))

    pos_points = params[pos_idx]
    ill_points = params[ill_idx]
    
    ax.scatter(
        params[:, 0], params[:, 1],
        s=20,
        c='green',
        marker='o',
        edgecolors='none',
        alpha=0.1,
        label=r'$w_1 < 0 $ and $\gamma \geq 3$'
    )

    ax.scatter(pos_points[:, 0], pos_points[:, 1], label=r'$w_1 \geq 0$',
               c='red', marker='x', s=120, alpha=1.0, zorder=5)
    

    ax.scatter(ill_points[:, 0], ill_points[:, 1], label=r'$\gamma < 3$',
               edgecolors='blue', marker='o', s=60, alpha=0.9, facecolors='none',
              zorder=5)
    
    ax.set_xlim(0.0, 2*np.pi)
    ax.set_ylim(0.0 - 0.1, np.pi + 0.1)

    ax.set_xlabel(r'$\psi^1$')
    ax.set_ylabel(r'$\psi^2$', rotation=0)

    ax.set_yticks([0, np.pi/2, np.pi])
    ax.set_yticklabels([r'$0$', r'$\pi/2$', r'$\pi$'])
    ax.set_xticks([0, np.pi/2, np.pi, 3 * np.pi/2, 2*np.pi])
    ax.set_xticklabels([r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])

    # # 在原有代码中添加/修改
    # handles, labels = ax.get_legend_handles_labels()
    # # ncol=3 表示将图例分三列显示，即一横排
    # leg = ax.legend(handles, labels, loc='upper center', ncol=3, frameon=False)

    # export_legend(ax)

    ax.grid(True, linestyle='--', alpha=0.3, color='gray')
    plt.tight_layout()
    if filename is not None:
        fig.savefig(f'../static/{filename}.pdf', dpi=300, bbox_inches='tight')

def plot_k_vals(k_vals):
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(k_vals, marker='o', ms=3, linestyle='--', label='Trend', alpha=0.5)
    plt.show()