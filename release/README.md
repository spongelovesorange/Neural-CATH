Neural-CATH — Clean Release

项目：Neural-CATH（蛋白质结构分层离散表征学习）

本发布仅包含核心脚本与实验总结，已有意排除大型模型权重与原始数据文件（例如 `data/`、`models/`、`checkpoints/`、`pdb_data/`、`.npy` 等）。

目的
- 提供可复现的代码核心与实验说明，便于推送到 GitHub 并记录实验结果（当前多次实验未完全成功，先存档）。

包含内容（简要）
- 项目核心脚本（训练、数据预处理、数据抓取与扩增脚本）位于仓库根目录。
- 配置文件：`configs/config.yaml`。
- 工具文件：`utils/`。
- 本 README 与打包脚本 `create_release.sh`（用于生成不含大文件的 tarball）。

实验总结（摘要）
1. 项目概述与核心目标
Neural-CATH 旨在构建一个能够将蛋白质三维几何结构转化为“分层离散代码”的自编码器框架，其核心目标是弥合蛋白质连续几何空间与离散生物语义（如 CATH 分类体系）之间的鸿沟。

科学价值：通过残差量化（RQ）机制，将全局拓扑折叠模式（C/A 层级）与局部构象细节（T/H 层级）进行解耦表征。

技术路线：采用 SE(3) 等变图神经网络（EGNN/GCPNet）作为编码器，结合有限标量量化（FSQ）实现结构“符号化”，并利用强大的解码器重建结构。

2. 核心架构实现
- 数据引擎：实现从 PDB 自动筛选、下载并预处理为 CA 原子坐标矩阵的流水线，支持坐标中心化与尺度缩放（0.1x）。
- 编码与量化：等变模型提取几何特征，通过 FSQ 将连续向量挤压到离散网格上。
- 几何解码头：6D 旋转与平移表示，使用 Gram-Schmidt 构建正交矩阵以保证骨架刚性。
- 1D-CNN 结构修复器：用于断链修复。

3. 实验进程与关键发现
阶段一（样本：56）：出现 SVD/Kabsch 反向传播 NaN，加入 jitter 与回退机制解决；统一坐标尺度为 0.1x。
阶段二（课程学习）：两阶段训练（Bond Loss warmup → 加入 Distance/Aligned MSE），显著提升稳定性。
阶段三（样本：828）：自动扩增数据后训练稳定，但陷入“均值球体陷阱”，RMSD 停滞在 15–19 Å，FSQ 出现码本坍塌。

4. 关键洞察
- 均值陷阱（Mean Globule Trap）：模型可能将所有样本映射为同一 token，导致平均球体输出。
- 离散化挑战：FSQ 活跃性与样本量/损失设计密切相关。
- 几何约束平衡：过强的 Bond Loss 会限制探索能力；6D 表示与损失截断对数值稳定性关键。

使用与复现建议
- 本发布不包含数据与模型权重。请先准备或下载数据到 `data/`，并确保 `configs/config.yaml` 中路径正确。
- 如果要生成用于推送的精简包，请在仓库根目录运行 `./create_release.sh`（见下）。

打包示例（在仓库根目录运行）

```bash
chmod +x create_release.sh
./create_release.sh
# 会生成 neural-cath-clean.tar.gz
```

将代码推送到 GitHub（示例）

```bash
# 在一个新的空仓库目录下解压并初始化 git
tar xzf neural-cath-clean.tar.gz -C /tmp/neural-cath-clean
cd /tmp/neural-cath-clean
git init
git add .
git commit -m "Neural-CATH clean release (no data/models)"
# 添加你的远程并推送
git remote add origin git@github.com:youruser/yourrepo.git
git branch -M main
git push -u origin main
```

备注
- 我已把大型数据与模型文件排除，保留了核心代码与实验总结以供归档与共享。如需我继续帮助把仓库直接推送到你的 GitHub（创建 remote 并推送），请授权提供远程仓库地址或在本机完成授权后告知。

-- End of release README
