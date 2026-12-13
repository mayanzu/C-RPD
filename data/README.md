# 公开数据集与 Trace 说明

`crpd` 支持原生加载以下 3 组公开真实数据集（下载至 `data/raw/` 即可自动读取并记录溯源元数据 `get_trace_provenance()`）；若本地未放置 CSV 文件，会自动回退至高保真合成生成器。

## 一键复现下载

```powershell
python scripts/download_datasets.py
```

## 已接入开源数据集清单（`data/raw/`）

1. **EUA Melbourne CBD Dataset**（真实基站与边缘用户地理坐标）
   - 本地文件：
     - `data/raw/eua_sites_melbcbd.csv`（125 座 Melbourne CBD Optus 基站坐标）
     - `data/raw/eua_users_melbcbd.csv`（816 个 Melbourne CBD 边缘用户坐标）
   - 官方来源：<https://github.com/swinedge/eua-dataset> (`PhuLai/eua-dataset`)
   - 对应实验：**E3**（`topology_source="eua_csv"`，等比例缩放到工业园区多小区覆盖尺度，保留真实基站/用户空间聚类）

2. **Alibaba Cluster Trace GPU v2023**（真实非平稳突发任务到达时间戳）
   - 本地文件：`data/raw/alibaba_gpu_v2023_pods.csv`（`openb_pod_list_cpu050.csv`，约 7,440 条真实 Pod 到达记录）
   - 官方来源：<https://github.com/alibaba/clusterdata> (`cluster-trace-gpu-v2023`)
   - 对应实验：**E3**（`arrival_source="alibaba_csv"`，截取连续活跃时间窗并保留真实突发到达序列）

3. **BUPT Shanghai Mobile Edge Computing Dataset**（真实城域移动基站接入轨迹）
   - 本地文件：`data/raw/bupt_shanghai_20150802.csv`（`BY_USER_20_XJL_20150802.csv`，约 1,944 条真实基站请求轨迹）
   - 官方来源：<https://github.com/BuptMecMigration/Edge-Computing-Dataset>
   - 对应实验：**E4**（`arrival_source="shanghai_csv"`, `topology_source="shanghai_csv"`，保留真实基站繁忙度偏斜与请求突发分布）

4. **MobileNetV3-Small / Large (1.0) 分裂推理表**
   - 来源：Howard et al., *ICCV 2019*（内置逐层 MACs、中间激活比特数与 Top-1 精度曲线；若安装有 `torchvision`，亦可调用 `traces.profile_torchvision_mobilenetv3()`）。
