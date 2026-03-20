import matplotlib.pyplot as plt
import numpy as np

# 数据准备
models = ['Normal', 'U-Net', 'U-Net++', 'U2-Net', 'Ours']
#metrics = ['IoU', 'Dice', 'AUC']
metrics = ['Accuracy', 'Recall', 'Precision']

# data = [
#     [0.712527,0.724677,0.763048,0.771114,0.811754],  # IoU
#     [0.777499,0.799904,0.827066,0.833502,0.857279],  # Dice
#     [0.819717,0.900422,0.903437,0.903371,0.904693]   # AUC
# ]

data = [
    [0.861299, 0.727252, 0.765709, 0.772377, 0.817351],  # Accuracy
    [0.74029, 0.901317, 0.90469, 0.907182, 0.901962],    # Recall
    [0.893011, 0.89971, 0.902359, 0.902476, 0.90459]     # Precision
]

# 可视化参数设置
plt.rcParams.update({'font.size': 14})  # 全局字体大小
fig, ax = plt.subplots(figsize=(14, 8))  # 增大画布尺寸

# 尺寸参数
total_width = 0.85          # 总宽度
single_width = total_width / len(models)
x = np.arange(len(metrics))
colors = plt.cm.tab10(np.linspace(0, 1, len(models)))  # 更鲜明的色系

# 增强版柱状图绘制
for i, model in enumerate(models):
    model_values = [data[metric_idx][i] for metric_idx in range(len(metrics))]
    x_offset = x - (total_width/2) + i*single_width
    
    bars = ax.bar(x_offset, 
                 model_values, 
                 width=single_width*0.9,  # 略微缩窄柱子
                 label=model,
                 color=colors[i],
                 edgecolor='black',
                 linewidth=1.2,
                 alpha=0.95)

    # 优化数据标签
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', 
                    va='bottom',
                    fontsize=14,  # 增大数据标签
                    color='black',
                    weight='normal')

# 坐标轴美化
#ax.set_xlabel('Metrics', fontsize=16, labelpad=15)  # 增大标签
#ax.set_ylabel('Score', fontsize=16, labelpad=15)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=20)
ax.set_ylim(0.6, 0.95)  # 优化y轴范围

# 刻度标签调整
ax.tick_params(axis='both', 
               which='major', 
               labelsize=13,
               length=6,
               width=1.2)

# 增强图例
legend = ax.legend(title='Models',
                 loc='upper left',
                 bbox_to_anchor=(0.2, 1),  # 向右微调
                 frameon=True,
                 shadow=True,
                 edgecolor='gray',
                 title_fontsize='14',  # 图例标题
                 fontsize=14,          # 图例文本
                 facecolor='#f8f8f8')

# 添加辅助线
ax.grid(axis='y', 
        linestyle=':', 
        alpha=0.4,
        linewidth=1.2)

# 优化边框
for spine in ax.spines.values():
    spine.set_linewidth(1.5)

# 调整布局
plt.tight_layout(pad=3.0)  # 增加边距
plt.show()