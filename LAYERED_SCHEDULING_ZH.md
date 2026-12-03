# CAV–UAM 分层调度接口

## 控制权与冲突处置

- 上层 `service`：只在即将进行首程匹配、存在可行直达车客对时出现。`KEEP` 不是等一等：立即把下一次首程匹配交给原 UAM 流程；`DIRECT(pid,cid)` 原子占用真实乘客和空闲车。两种选择都不在提交动作时推进物理时间。
- 下层 `passenger`：选站是 UAM 首程预案，不占飞机、机场队列或接驳车辆。上层可改派尚未上首程车的人；被选中的直达乘客清除旧预案，不加入候机队列，不再触发选站。以前真实发生的选站动作和训练历史不回写。已经承诺首程接驳或已进入航空流程的乘客不能改派。
- 下层 `aircraft`：仍只管真实可执行的调机动作。上层不发飞机指令。直达把乘客移出计划首程负荷，后续调机看到更新后的状态；已经预约或已起飞的飞机不撤单、不回滚。
- 下层 `cav`：首程、末程仍是不同物理车池，但由同一角色处理，观测含首/末程和匹配方向。直达车在途中占用始发区车辆，不算目的区可用车；送达后原地转入目的区车池，再按末程规则/策略派单。本轮不要求为了凑比例强制调车。
- 一次只允许一个挂起决策；下层之后读取最新候选，不会先把车匹配掉再交给上层。下标必须合法，令牌不能重复使用或跨回合复用。没有候选时不伪造一次 `KEEP`，固定策略动作也不会进入学习 Actor 的样本。

已有 200/40 km/h 和单座旧环境保持原训练入口与限制。分层接口可通过 `--config-contract frozen` 读取指定方向的 `cfg`/`config` JSON，不替用户改变拓扑、机队、速度或充电开关。要做主城三站/副城两站，早峰、晚峰分别传入各自的冻结配置和同方向需求轨迹，分别训练；不能把旧走廊 checkpoint 直接读进改变了角色/观测后的头。该入口没有自动串周、也不修改在线服务器实验。

## 开关

| 开关 | 含义 |
|---|---|
| `--layered` | 显式启用新接口；不加则保留旧调用路径。 |
| `--passenger-control`、`--aircraft-control`、`--cav-control` | 分别在 `learned / rule / analytic` 中选择。下层默认两学习 Actor：选站/调机，CAV 用规则。 |
| `--service-control off/rule/analytic/learned` | 上层关闭、按预计个人时间、按个人时间加车队供需启发式、或学习。上层开启不自动要求学习。 |
| `--modes vehicle_selects_passenger passenger_selects_vehicle` | 首程的调度方向。车选客：固定当前空车，选择任意已出现且合法待接的乘客。客选车：固定当前待接乘客，在可用车辆中选车。 |
| `--last-match same` | 默认末程沿用首程；也可显式选另一方向。 |
| `--vehicle-top-k 8` | 仅客选车时限制为当前空驶 ETA 最近的 8 辆。`0` 为全部。车选客不使用此截断。仅当首末程都是客选车时可进一步缩短滚动缓存的候选槽位。 |
| `--direct-cap 32` | 直达车客对从当前可行全集按预计个人节约排序后，最多保留 32 对（外加正常 UAM）。记录省略数；对比方法必须同一上限。 |
| `--cav-prior .15` | 学习 CAV 做路程评分残差，初始近似倾向空驶加载客时间较少的车客对；`0` 关闭。最终好坏需对照规则与解析，不预设正结果。 |
| `--methods HAPPO MAPPO ACAC ACAC_EVENT` | 四个训练入口使用同一套物理和候选接口。HAPPO/MAPPO 调真实 HARL 更新；ACAC 使用角色历史与分钟价值锚；ACAC_EVENT 对真实动作间隔分配累计人时和折扣。 |

CAV 和上层采用对候选共享参数的打分器，没有绑定车辆 ID 的输出神经元。缓存有掩码和容量，网络只评估真实候选；回合内候选可变长，训练和回放保存同一槽位与合法掩码。不想学习某段时直接切 `rule` 或 `analytic`；Python 调用也可传 `LayeredEnv(..., callbacks={"cav": solver})`，`solver(ControlView)` 返回合法下标，不直接操作环境。

事件版入口是本环境的事件信用迁移，不冒称已经复现旧实验 80.93。现有材料未把该数值唯一对应到方法标签、压力和接口；后续用完整同协议记录核对。用户改变角色、候选方向或容量时应开新的输出目录；同一矩阵内部断点/归一化及 checkpoint 仍按既有协议校验，不能混用。

## Windows CMD 示例

```cmd
cd /d "C:\Users\w\Documents\Codex\2026-08-05\re\workspace\projects\cav-uam-joint"
conda activate uam5070
```

两学习 Actor，地面用解析，全部走 UAM：

```cmd
python -B -u train_cav_uam.py --layered --methods HAPPO MAPPO ACAC ACAC_EVENT --harl-dir "C:\Users\w\Documents\Codex\2026-08-05\re\workspace\projects\uam-harl-author-20261106" --output outputs\two_agents_v1 --cav-control analytic --service-control off --modes vehicle_selects_passenger passenger_selects_vehicle --vehicle-top-k 8
```

三学习 Actor + 上层学习（或把 `--service-control learned` 改为 `analytic`，只训下层）：

```cmd
python -B -u train_cav_uam.py --layered --methods HAPPO MAPPO ACAC ACAC_EVENT --harl-dir "C:\Users\w\Documents\Codex\2026-08-05\re\workspace\projects\uam-harl-author-20261106" --output outputs\three_plus_service_v1 --cav-control learned --service-control learned --modes vehicle_selects_passenger passenger_selects_vehicle --vehicle-top-k 8
```

全部规则/解析，不训练：

```cmd
python -B layered_cav_uam.py --passenger-control rule --aircraft-control analytic --cav-control analytic --service-control analytic --modes vehicle_selects_passenger passenger_selects_vehicle --vehicle-top-k 8
```

在已有冻结五/六机场方向上重新训练时给上述训练命令增加 `--config-contract frozen --config 该方向的PROTOCOL.json --trace 该方向的DEMAND_BANK.json`。需求包的 `train` 用于训练、`final_*` 用于评估，不再临时另造方向数据。也支持显式 CSV。初始车队用 `--cav-fleet` / `--last-cav-fleet` 和 `--cav-initial 机场=数量` / `--last-cav-initial 机场=数量` 明确记录。目录、环境源、控制开关和权重应保持可追溯。

## 按需上传与运行：五机场早峰示例

下面只是交付命令，不会在保存代码时启动实验。早峰沿既有定义为 `reverse`（副城→主城），34+26 是本示例显式指定的起始配比，不是接口的物理常量。两侧都使用 CAV，启动两种匹配方向和四种方法；要缩小只改命令的 `--methods`/`--modes`/`--seeds`。以下均在 Windows CMD 执行，服务器使用独立项目目录。

1. 上传：建目录与上传在同一段命令中完成。

```cmd
cd /d "C:\Users\w\Documents\Codex\2026-08-05\re\workspace\projects\cav-uam-joint"
ssh uam-server "mkdir -p /home/SY/corridor_dispatch_v2/workspace/projects/cav_uam_layered_e2" && scp -r train_cav_uam.py cav_uam_env.py layered_cav_uam.py candidate_policy.py test_layered_cav_uam.py LAYERED_SCHEDULING_ZH.md legacy data uam-server:/home/SY/corridor_dispatch_v2/workspace/projects/cav_uam_layered_e2/
```

2. 正式运行（需要时执行）：先输出共享主机资源；没有 GPU 训练位置则退出，不增加第三条 GPU 训练。本命令使用排队确认后的同一 Linux Conda 环境，不跑 smoke。

```cmd
ssh uam-server "R=/home/SY/corridor_dispatch_v2; A=$R/workspace/artifacts; S=$R/workspace/projects/cav_uam_layered_e2; D=$A/E2_FIVE_AIRPORT_DISPATCH_32M/reverse; O=$A/E2_FIVE_CAV_LAYERED_AM_3PLUS1_V1; Y=/home/SY/wyw/conda/envs/uam_server/bin/python; test -s $S/train_cav_uam.py && test -s $D/PROTOCOL.json && test -s $D/DEMAND_BANK.json || exit 1; top -b -n 1 | head -n 6; nvidia-smi -i 0 || exit 1; df -h $A; P=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits) || exit 1; N=$(echo \"$P\" | grep -c '[0-9]'); test $N -lt 2 || { echo GPU训练位已占满_本命令未启动; exit 1; }; mkdir -p $O/logs || exit 1; L=$(mktemp $O/logs/train_XXXXXXXX.log) || exit 1; cd $S || exit 1; nohup env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $Y -B -u $S/train_cav_uam.py --layered --methods HAPPO MAPPO ACAC ACAC_EVENT --modes vehicle_selects_passenger passenger_selects_vehicle --service-control learned --cav-control learned --vehicle-top-k 8 --config-contract frozen --config $D/PROTOCOL.json --trace $D/DEMAND_BANK.json --cav-fleet 34 --last-cav-fleet 26 --cav-initial V0=17 --cav-initial V1=17 --last-cav-initial V2=13 --last-cav-initial V4=4 --last-cav-initial V5=9 --harl-dir $R --device cuda --output $O --allow-trusted-checkpoints >$L 2>&1 </dev/null & echo PID=$! LOG=$L"
```

换成两学习角色时，把第二步的 `--service-control learned --cav-control learned` 改成 `--service-control off --cav-control analytic`，并把输出名换成 `E2_FIVE_CAV_LAYERED_AM_2AGENT_V1`。切晚峰时使用相应 `forward` 协议和需求包，同时交换两侧初始车队的配置。未取得实际学习曲线之前，不比较新旧版本的 ATT。

查真实训练日志：

```cmd
ssh uam-server "O=/home/SY/corridor_dispatch_v2/workspace/artifacts/E2_FIVE_CAV_LAYERED_AM_3PLUS1_V1; L=$(ls -t $O/logs/train_*.log 2>/dev/null | head -n 1); if test -n \"$L\"; then tail -n 20 \"$L\"; fi; find $O/cells -name STATUS.json -type f 2>/dev/null | wc -l"
```

3. 完成后打包数据。此包保留配置、需求银行、日志、评估与完成标记，不复制模型权重；训练目录中的权重原样保留。

```cmd
ssh uam-server "A=/home/SY/corridor_dispatch_v2/workspace/artifacts; O=E2_FIVE_CAV_LAYERED_AM_3PLUS1_V1; cd $A && test -s $O/RUN_COMPLETE.json && tar --exclude='*.pt' --exclude='*.pending' -czf $A/${O}_DATAONLY.tar.gz $O"
```

4. 拉回本地项目的归档目录。

```cmd
cd /d "E:\Study Files\github\UAM-predict\UAGMC-main\experiment_archives"
scp uam-server:/home/SY/corridor_dispatch_v2/workspace/artifacts/E2_FIVE_CAV_LAYERED_AM_3PLUS1_V1_DATAONLY.tar.gz .
```

5. 本地结果包：`E:\Study Files\github\UAM-predict\UAGMC-main\experiment_archives\E2_FIVE_CAV_LAYERED_AM_3PLUS1_V1_DATAONLY.tar.gz`。
