# 可解释性概念漂移系统

## 项目结构

```text
code/
├── README.md
├── requirements.txt
│
├── 核心模块
│   ├── data.py                                              # 数据读取与样本组织
│   ├── models.py                                            # 模型结构定义
│   ├── losses.py                                            # HCL选择器训练损失
│   ├── train.py                                             # 训练流程与更新逻辑
│   ├── sample_selectors.py                                  # 主动学习选样策略
│   ├── shap_utils.py                                        # SHAP 解释相关工具
│   ├── track.py                                             # 指标跟踪与结果统计
│   ├── analyze.py                                           # 实验结果分析
│   ├── experiment_common.py                                 # 实验公共配置与复用函数
│   └── utils.py                                             # 通用工具函数
│
├── 实验入口脚本
│   ├── SPADA_完整.py                                        # 完整方法主实验
│   ├── SPADA_消融SHAP.py                                    # SHAP 模块消融实验
│   ├── SPADA_消融Surr.py                                    # Surrogate 模块消融实验
│   ├── SPADA_消融种子1+2.py                                 # 约束1+约束2消融实验
│   ├── SPADA_消融约束1.py                                   # 约束1消融实验
│   ├── SPADA_消融约束2.py                                   # 约束2消融实验
│   ├── SPADA_asm_entropy.py                                 # 不对等 Entropy 设置实验
│   └── SPADA_asm_HCL.py                                     # 不对等 HCL 设置实验
│
├── 批处理脚本（scripts/）
│   ├── ours.sh                                              # 完整方法批量运行
│   ├── 消融 SHAP.sh                                         # SHAP 消融批量运行
│   ├── 消融 Surrogate.sh                                    # Surrogate 消融批量运行
│   ├── 消融种子1+2.sh                                       # 约束1+约束2消融批量运行
│   ├── 消融约束1.sh                                         # 约束1消融批量运行
│   ├── 消融约束2.sh                                         # 约束2消融批量运行
│   ├── ASM entropy.sh                                       # 不对等 Entropy 批量运行
│   └── ASM HCL.sh                                           # 不对等 HCL 批量运行
│
└── 实验输出
    └── result/
        └── shap_adversarial_results_{dataset}_{model}_{strategy}_{mode}_{K}bits_{timestamp}/
            ├── models/                                      # 每月模型检查点
            ├── logs/                                        # 训练日志
            ├── reports/                                     # 误分类生命周期统计结果
            ├── data/
            │   ├── perf_adv_vs_clean.csv                    # ADV vs CLEAN性能对比
            │   ├── perf_adv_vs_clean_family.csv             # ADV vs CLEAN家族统计
            │   ├── shap_adversarial_{YYYY-MM}.csv           # 每月SHAP排名变化结果
            │   └── ...
            ├── cum_track_adv/                               # ADV 累积误分类生命周期统计结果
            └── cum_track_clean/                             # CLEAN 累积误分类生命周期统计结果
```

### 命名说明

- 数据集目录：`gen_apigraph_drebin`、`gen_androzoo_drebin`、`BODMAS`
- 策略目录：`entropy`、`ep_al_ratio`、`bald`、`uncertainty`、`cade`、`coreset`、`pseudo_loss`

## 可视化产出说明

### Figure1_多种方法对比
![示例图](可视化/Figure1_多种方法对比/output/APIGraph_F1.pdf)

数据文件
- `可视化/Figure1_多种方法对比/data/apigraph.csv`
- `可视化/Figure1_多种方法对比/data/androzoo.csv`
- `可视化/Figure1_多种方法对比/data/bodmas.csv`

可视化脚本
- `stack_apigraph.py`
- `stack_androzoo.py`
- `stack_bodmas.py`

---

### Figure2_标签预算
![示例图](可视化/Figure2_标签预算/output/APIGraph_budget_by_metric.pdf)

数据文件
- `可视化/Figure2_标签预算/data/label_budget.csv`

可视化脚本
- `stack_budget.py`

---

### Figure3_扰动比特数
![示例图](可视化/Figure3_扰动比特数/output/APIGraph_bits_by_metric.pdf)

数据文件
- `可视化/Figure3_扰动比特数/data/bits_budget.csv`

可视化脚本
- `stack_bits.py`

---

### Figure4_不对齐模型
![示例图](可视化/Figure4_不对齐模型/output/APIGraph_asym_by_metric.pdf)

数据文件
- `可视化/Figure4_不对齐模型/data/asymmetric_strategy.csv`

可视化脚本
- `stack_asymmetric.py`
