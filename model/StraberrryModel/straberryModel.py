# 依赖库导入（需提前安装：pip install numpy pandas matplotlib openpyxl）
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple


class StrawberryGrowthSimulator:
    """
    加入温度胁迫的草莓生长模拟器
    核心新增：基于日最高温（T_max）、日最低温（T_min）的温度胁迫修正（有效积温+光利用效率）
    """

    def __init__(self, sim_params: Optional[Dict] = None):
        """
        初始化模拟器：默认参数为论文典型值，新增温度胁迫阈值参数

        :param sim_params: 模拟参数字典，新增键：
            - t_low_stress: float  低温胁迫阈值（℃，默认5.0，＜此值为低温胁迫）
            - t_high_stress: float  高温胁迫阈值（℃，默认32.0，＞此值为高温胁迫）
            - lue_high_stress_coef: float  高温胁迫下LUE衰减系数（默认0.05，每超1℃降5%）
            - lue_low_stress_coef: float  低温胁迫下LUE衰减系数（默认0.1，每低1℃降10%）
        """
        # 默认参数（含温度胁迫参数）
        self.default_params = {
            # 基础模拟参数
            "sim_days": 144,  # 模拟天数（默认140）
            "k": 0.7,  # 光消光系数（0.6-0.8）
            "LUE_default": 3.2,  # 无胁迫时光利用效率（g/MJ，2.5-4.0）
            "DMC": 0.12,  # 果实干物质含量（0.08-0.15）
            "Pd": 10,  # 种植密度（株/m²，8-12）
            "C": 220.0,  # 叶片生长积温阈值（℃）
            "k_rfg": 0.045,  # 果实簇生长参数
            "max_p": 10,  # 单株最大叶片数
            "max_q": 5,  # 单株最大花序数
            "flowering_days": [35, 50, 65, 80, 95],  # 花序开花日
            # 温度胁迫参数（新增）
            "t_low_stress": 5.0,  # 低温胁迫阈值（℃）
            "t_high_stress": 32.0,  # 高温胁迫阈值（℃）
            "lue_high_stress_coef": 0.05,  # 高温LUE衰减系数（每超1℃降5%）
            "lue_low_stress_coef": 0.1,  # 低温LUE衰减系数（每低1℃降10%）
            "afn_high_stress_coef": 0.95  # 高温下干物质分配比例衰减系数（每超1℃降5%）
        }
        # 合并用户参数（覆盖默认值）
        self.params = {**self.default_params, **(sim_params if sim_params else {})}
        # 校验核心参数合法性
        self._validate_params()

        # 初始化变量
        self.env_data: Dict[str, List[float]] = {}  # 环境数据（新增T_max、T_min）
        self.sim_result: pd.DataFrame = pd.DataFrame()  # 模拟结果

    def _validate_params(self) -> None:
        """校验核心参数（含温度胁迫参数）"""
        p = self.params
        # 基础参数校验
        if not (0.6 <= p["k"] <= 0.8):
            raise ValueError(f"光消光系数k需在0.6-0.8之间，当前={p['k']}")
        if not (2.5 <= p["LUE_default"] <= 4.0):
            raise ValueError(f"无胁迫LUE需在2.5-4.0 g/MJ之间，当前={p['LUE_default']}")
        # 温度胁迫参数校验
        if p["t_low_stress"] >= p["t_high_stress"]:
            raise ValueError(f"低温胁迫阈值（{p['t_low_stress']}℃）需＜高温胁迫阈值（{p['t_high_stress']}℃）")
        if not (0 < p["lue_high_stress_coef"] < 0.2):
            raise ValueError(f"高温LUE衰减系数需在0-0.2之间，当前={p['lue_high_stress_coef']}")
        # 模拟天数与开花日
        if p["sim_days"] < 30:
            raise ValueError("模拟天数建议≥30天（需覆盖草莓生长周期）")
        for day in p["flowering_days"]:
            if day < 1 or day > p["sim_days"]:
                raise ValueError(f"开花日{day}需在1-{p['sim_days']}天内")

    def generate_env_data(self, seed: int = 42,
                          sr_range: Tuple[float, float] = (12.0, 25.0),
                          temp_range: Tuple[float, float] = (5.0, 22.0),
                          temp_diff_range: Tuple[float, float] = (5.0, 10.0),  # 昼夜温差范围
                          lai_range: Tuple[float, float] = (0.5, 3.2)) -> None:
        """
        生成环境数据（新增日最高温T_max、日最低温T_min）

        :param temp_diff_range: 昼夜温差范围（℃，T_max - T_min）
        """
        np.random.seed(seed)
        sim_days = self.params["sim_days"]
        days = np.arange(1, sim_days + 1)

        # 1. 太阳辐射（含波动）
        sr_base = (sr_range[0] + sr_range[1]) / 2 + 3.0 * np.sin(days / sim_days * 2 * np.pi)
        sr_noise = np.random.normal(0, 1.5, sim_days)
        Sr_list = [max(sr_range[0], min(round(sr_base[i] + sr_noise[i], 1), sr_range[1]))
                   for i in range(sim_days)]

        # 2. 温度数据（新增T_avg、T_max、T_min，含昼夜温差）
        T_avg_list = []
        T_max_list = []
        T_min_list = []
        for _ in range(sim_days):
            # 生成日平均温
            t_avg = np.random.uniform(temp_range[0], temp_range[1])
            # 生成昼夜温差（在指定范围内）
            t_diff = np.random.uniform(temp_diff_range[0], temp_diff_range[1])
            # 计算T_max和T_min（确保T_min≥0℃，避免极端不合理值）
            t_min = max(0.0, round(t_avg - t_diff / 2, 1))
            t_max = round(t_avg + t_diff / 2, 1)
            # 修正：确保T_min < T_avg < T_max
            t_avg = round((t_min + t_max) / 2, 1)
            # 加入列表
            T_avg_list.append(t_avg)
            T_max_list.append(t_max)
            T_min_list.append(t_min)

        # 3. 叶面积指数（LAI）
        lai_base = lai_range[1] * (1 - np.exp(-(days - 1) / 30))
        lai_noise = np.random.normal(0, 0.1, sim_days)
        LAI_list = [max(lai_range[0], min(round(lai_base[i] + lai_noise[i], 2), lai_range[1]))
                    for i in range(sim_days)]

        # 存储环境数据（新增T_max_list、T_min_list）
        self.env_data = {
            "Sr_list": Sr_list,
            "T_avg_list": T_avg_list,
            "T_max_list": T_max_list,
            "T_min_list": T_min_list,
            "LAI_list": LAI_list
        }
        print(f"已生成{sim_days}天环境数据（含T_max、T_min，支持温度胁迫计算）")

    def _calc_temp_stress_coef(self, T_max: float, T_min: float) -> Tuple[float, float]:
        """
        计算温度胁迫系数（新增核心方法）
        :return: lue_stress_coef（LUE胁迫系数）、afn_stress_coef（AFn胁迫系数）
        """
        p = self.params
        lue_coef = 1.0  # 初始无胁迫（系数=1）
        afn_coef = 1.0

        # 1. 高温胁迫修正（T_max > 高温阈值）
        if T_max > p["t_high_stress"]:
            high_excess = T_max - p["t_high_stress"]  # 超高温度数
            # LUE衰减：每超1℃，系数降（lue_high_stress_coef×100）%，最低降至0.5
            lue_coef = max(0.5, 1.0 - p["lue_high_stress_coef"] * high_excess)
            # AFn衰减：每超1℃，系数降（(1-afn_high_stress_coef)×100）%，最低降至0.8
            afn_coef = max(0.8, 1.0 - (1 - p["afn_high_stress_coef"]) * high_excess)

        # 2. 低温胁迫修正（T_min < 低温阈值）
        if T_min < p["t_low_stress"]:
            low_deficit = p["t_low_stress"] - T_min  # 低温度数
            # LUE衰减：每低1℃，系数降（lue_low_stress_coef×100）%，最低降至0.4
            lue_coef = max(0.4, lue_coef - p["lue_low_stress_coef"] * low_deficit)

        return round(lue_coef, 3), round(afn_coef, 3)

    def _calc_effective_gdd(self, T_min: float, T_max: float, T_base: float = 5.0) -> float:
        """
        计算单日有效积温（新增：替代原日平均温阈值法，更精准）
        逻辑：基于T_min和T_max模拟逐小时温度，仅累加≥T_base（5℃）的小时温度之和
        """
        # 模拟单日24小时温度（正弦曲线：T_min→T_max→T_min）
        hours = np.arange(24)
        t_hour = T_min + (T_max - T_min) * np.sin(np.pi * (hours - 6) / 12)  # 6点最低温，18点最高温
        # 计算有效小时温度（≥T_base）
        effective_t_hour = [max(t, 0.0) if t >= T_base else 0.0 for t in t_hour]
        # 单日有效积温（小时温度之和，单位：℃·h，转换为日积温时除以24？不，模型原积温为日平均温累加，此处统一为“日有效积温（℃）”）
        daily_gdd = sum(effective_t_hour) / 24  # 除以24，将“℃·h”转换为“℃”（与原模型积温单位一致）
        return round(daily_gdd, 1)

    def _calc_parn(self, Sr: float) -> float:
        """论文公式(1)：光合有效辐射 PARn = Sr × 0.5"""
        return Sr * 0.5

    def _calc_intercepted_light(self, PARn: float, LAI: float) -> float:
        """论文公式(2)：光截获量 In = PARn × (1 - exp(-k×LAI))"""
        return PARn * (1 - np.exp(-self.params["k"] * LAI))

    def _calc_cumulative_gdd(self, day_idx: int, flower_day: Optional[int] = None) -> float:
        """
        计算累积有效积温（新增：基于单日有效积温累加，替代原日平均温累加）
        :param flower_day: 花序开花日（None则计算移栽后总积温）
        """
        p = self.params
        T_min_list = self.env_data["T_min_list"]
        T_max_list = self.env_data["T_max_list"]

        # 确定计算起始索引
        start_idx = 0 if flower_day is None else (flower_day - 1)
        end_idx = day_idx

        # 累加单日有效积温
        cumulative_gdd = 0.0
        for idx in range(start_idx, end_idx + 1):
            daily_gdd = self._calc_effective_gdd(
                T_min=T_min_list[idx],
                T_max=T_max_list[idx],
                T_base=p["t_low_stress"]
            )
            cumulative_gdd += daily_gdd

        return round(cumulative_gdd, 1)

    def _calc_leaf_growth(self, cumulative_gdd: float, p: int, RLGp_prev: float) -> Tuple[float, float]:
        """论文公式(6)(7)：叶片生长（积温替换为有效积温）"""
        C = self.params["C"]
        RLGpn = 1 - 1 / (1 + np.exp(p * (C - cumulative_gdd)))
        ARLGpn = max(RLGpn - RLGp_prev, 0.0)
        return RLGpn, ARLGpn

    def _calc_inflorescence_growth(self, flower_gdd: float, RFGq_prev: float) -> Tuple[float, float]:
        """论文公式(9)(10)：果实簇生长（积温替换为开花后有效积温）"""
        k_rfg = self.params["k_rfg"]
        RFGqn = 1 / (1 + 4019 * np.exp(-k_rfg * flower_gdd))
        ARFGqn = 25 * max(RFGqn - RFGq_prev, 0.0)
        return RFGqn, ARFGqn

    def _calc_sink_strength(self, ARFGqn_list: List[float]) -> Tuple[float, float]:
        """论文公式(11)(12)：库强计算"""
        sum_arfg = sum(ARFGqn_list) + 1e-8
        GSn = 0.24 * sum_arfg
        VSn = 13 * (0.07 * sum_arfg)
        return GSn, VSn

    def _calc_dry_matter_distribution(self, ADMn: float, GSn: float, VSn: float,
                                      ARFGqn_list: List[float], DFq_prev_list: List[float],
                                      afn_stress_coef: float) -> Tuple[float, List[float], List[float]]:
        """论文公式(13)(14)(15)：干物质分配（新增AFn温度胁迫修正）"""
        sum_arfg = sum(ARFGqn_list) + 1e-8
        # 基础分配比例 × 温度胁迫系数（高温降低向果实分配）
        AFn_base = GSn / (VSn + GSn + 1e-8)
        AFn = AFn_base * afn_stress_coef  # 新增胁迫修正

        DMFqn_list = [ADMn * AFn * (arfg / sum_arfg) for arfg in ARFGqn_list]
        DFqn_list = [df_prev + dmf for df_prev, dmf in zip(DFq_prev_list, DMFqn_list)]
        return round(AFn, 3), DMFqn_list, DFqn_list

    def _calc_fresh_weight_yield(self, DFqn_list: List[float]) -> Tuple[List[float], float, float]:
        """论文公式(16)(17)(18)：果实鲜重与单位面积产量"""
        DMC = self.params["DMC"]
        Pd = self.params["Pd"]
        FFqn_list = [df / DMC for df in DFqn_list]
        Fn = sum(FFqn_list)
        Yn = (Fn * Pd) / 1000
        return FFqn_list, round(Fn, 2), round(Yn, 3)

    def run_simulation(self) -> None:
        """执行草莓生长模拟（含温度胁迫修正）"""
        if not self.env_data:
            raise ValueError("请先调用generate_env_data()生成环境数据")

        # 提取参数与环境数据（新增T_max、T_min）
        p = self.params
        sim_days = p["sim_days"]
        Sr_list = self.env_data["Sr_list"]
        T_max_list = self.env_data["T_max_list"]
        T_min_list = self.env_data["T_min_list"]
        LAI_list = self.env_data["LAI_list"]
        max_p = p["max_p"]
        max_q = p["max_q"]
        flowering_days = p["flowering_days"]

        # 补全开花日
        full_flowering_days = flowering_days + [sim_days + 1] * (max_q - len(flowering_days))

        # 初始化状态变量
        TDM_prev = 0.0  # 总干物质（g/m²）
        RLGp_prev = [0.0 for _ in range(max_p)]  # 叶片相对生长量
        RFGq_prev = [0.0 for _ in range(max_q)]  # 果实簇相对生长量
        DFq_prev = [0.0 for _ in range(max_q)]  # 果实簇干重（g/簇）

        # 存储每日结果
        daily_results = []

        # 逐天模拟（核心：加入温度胁迫计算）
        for day_idx in range(sim_days):
            current_day = day_idx + 1
            # 当日环境数据
            Sr = Sr_list[day_idx]
            T_max = T_max_list[day_idx]
            T_min = T_min_list[day_idx]
            LAI = LAI_list[day_idx]

            # --------------------------
            # 1. 计算温度胁迫系数（新增核心步骤）
            # --------------------------

            lue_stress_coef, afn_stress_coef = self._calc_temp_stress_coef(T_max, T_min)
            # 修正后实际LUE（无胁迫LUE × 胁迫系数）
            LUE_actual = p["LUE_default"] * lue_stress_coef

            # --------------------------
            # 2. 环境输入与光截获
            # --------------------------
            PARn = self._calc_parn(Sr)
            In = self._calc_intercepted_light(PARn, LAI)

            # --------------------------
            # 3. 干物质生产（LUE含胁迫修正）
            # --------------------------
            ADMn = In * LUE_actual  # 新增：用修正后LUE计算
            TDMn = TDM_prev + ADMn
            TDM_prev = TDMn

            # --------------------------
            # 4. 有效积温与生长计算（新增：有效积温替代原积温）
            # --------------------------
            # 4.1 移栽后累积有效积温（CTn替换为有效积温）
            cumulative_gdd = self._calc_cumulative_gdd(day_idx)

            # 4.2 叶片生长（积温替换为有效积温）
            RLGp_current = []
            ARLGp_current = []
            for leaf_idx in range(1, max_p + 1):
                rlg, arlg = self._calc_leaf_growth(cumulative_gdd, leaf_idx, RLGp_prev[leaf_idx - 1])
                RLGp_current.append(rlg)
                ARLGp_current.append(arlg)
            RLGp_prev = RLGp_current

            # 4.3 果实簇生长（开花后有效积温）
            TFan_current = []
            RFGq_current = []
            ARFGq_current = []
            for q_idx in range(max_q):
                flower_day = full_flowering_days[q_idx]
                if current_day >= flower_day:
                    # 开花后累积有效积温
                    flower_gdd = self._calc_cumulative_gdd(day_idx, flower_day)
                else:
                    flower_gdd = 0.0
                # 果实簇生长量
                rfg, arfg = self._calc_inflorescence_growth(flower_gdd, RFGq_prev[q_idx])
                TFan_current.append(flower_gdd)
                RFGq_current.append(rfg)
                ARFGq_current.append(arfg)
            RFGq_prev = RFGq_current

            # 4.4 库强计算
            GSn, VSn = self._calc_sink_strength(ARFGq_current)

            # --------------------------
            # 5. 干物质分配（AFn含胁迫修正）
            # --------------------------
            AFn, DMFq_current, DFq_current = self._calc_dry_matter_distribution(
                ADMn, GSn, VSn, ARFGq_current, DFq_prev, afn_stress_coef  # 传入AFn胁迫系数
            )
            DFq_prev = DFq_current

            # --------------------------
            # 6. 产量计算
            # --------------------------
            FFq_current, Fn, Yn = self._calc_fresh_weight_yield(DFq_current)

            # --------------------------
            # 保存当日结果（新增胁迫相关指标）
            # --------------------------
            daily_res = {
                "移栽后天数": current_day,
                # 环境与胁迫指标（新增T_max、T_min、胁迫系数）
                "太阳辐射Sr(MJ/m²)": Sr,
                "日平均温T_avg(℃)": round((T_min + T_max) / 2, 1),
                "日最高温T_max(℃)": T_max,
                "日最低温T_min(℃)": T_min,
                "LUE胁迫系数": lue_stress_coef,
                "AFn胁迫系数": afn_stress_coef,
                "实际LUE(g/MJ)": round(LUE_actual, 2),
                # 光截获与干物质
                "光合有效辐射PARn(MJ/m²)": round(PARn, 2),
                "截获辐射In(MJ/m²)": round(In, 2),
                "日干物质增量ADMn(g/m²)": round(ADMn, 2),
                "总干物质累积TDMn(g/m²)": round(TDMn, 2),
                # 有效积温与生长
                "移栽后累积有效积温(℃)": cumulative_gdd,
                "生殖库强GSn(g/果实簇)": round(GSn, 3),
                "营养库强VSn(g/组织)": round(VSn, 3),
                "干物质分配比例AFn": AFn,
                # 产量
                "单株鲜重Fn(g/株)": Fn,
                "单位面积产量Yn(kg/m²)": Yn
            }
            # 补充各花序细节
            for q_idx in range(max_q):
                daily_res[f"花序{q_idx + 1}_开花后有效积温(℃)"] = TFan_current[q_idx]
                daily_res[f"花序{q_idx + 1}_果实干重(g/簇)"] = round(DFq_current[q_idx], 2)

            daily_results.append(daily_res)

        # 转换为DataFrame
        self.sim_result = pd.DataFrame(daily_results)
        print(f"草莓生长模拟完成（共{sim_days}天，含温度胁迫修正）")

    def plot_temp_stress(self, save_path: str = "strawberry_temp_stress.png") -> None:
        """
        绘制温度胁迫可视化图（新增）：展示T_max/T_min、胁迫系数、实际LUE的关联
        """
        if not self.env_data or self.sim_result.empty:
            raise ValueError("请先调用generate_env_data()和run_simulation()")

        df = self.sim_result
        days = df["移栽后天数"]
        p = self.params

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建三Y轴图
        fig, ax1 = plt.subplots(figsize=(14, 8))

        # 1. 温度曲线（左Y轴1：℃）
        color1 = "#E74C3C"  # T_max
        color2 = "#3498DB"  # T_min
        ax1.set_xlabel("移栽后天数（天）", fontsize=12)
        ax1.set_ylabel("温度（℃）", color=color1, fontsize=12)
        line1 = ax1.plot(days, df["日最高温T_max(℃)"], color=color1, linewidth=2.0,
                         marker=".", markersize=3, label="日最高温")
        line2 = ax1.plot(days, df["日最低温T_min(℃)"], color=color2, linewidth=2.0,
                         marker="x", markersize=2, label="日最低温")
        # 标注温度胁迫阈值线
        ax1.axhline(y=p["t_high_stress"], color=color1, linestyle="--", alpha=0.7,
                    label=f"高温胁迫阈值（{p['t_high_stress']}℃）")
        ax1.axhline(y=p["t_low_stress"], color=color2, linestyle="--", alpha=0.7,
                    label=f"低温胁迫阈值（{p['t_low_stress']}℃）")
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, alpha=0.3, linestyle="--")

        # 2. 胁迫系数（右Y轴1：0-1）
        ax2 = ax1.twinx()
        color3 = "#F39C12"  # LUE胁迫系数
        color4 = "#9B59B6"  # AFn胁迫系数
        ax2.set_ylabel("温度胁迫系数（0-1）", color=color3, fontsize=12)
        line3 = ax2.plot(days, df["LUE胁迫系数"], color=color3, linewidth=1.8,
                         marker="s", markersize=2, label="LUE胁迫系数")
        line4 = ax2.plot(days, df["AFn胁迫系数"], color=color4, linewidth=1.8,
                         marker="^", markersize=2, label="AFn胁迫系数")
        ax2.tick_params(axis='y', labelcolor=color3)

        # 3. 实际LUE（右Y轴2：g/MJ）
        ax3 = ax1.twinx()
        ax3.spines['right'].set_position(('outward', 60))  # 偏移右Y轴，避免重叠
        color5 = "#27AE60"
        ax3.set_ylabel("实际LUE（g/MJ）", color=color5, fontsize=12)
        line5 = ax3.plot(days, df["实际LUE(g/MJ)"], color=color5, linewidth=1.8,
                         linestyle="-.", marker="o", markersize=2, label="实际LUE")
        ax3.tick_params(axis='y', labelcolor=color5)

        # 4. 合并图例
        lines = line1 + line2 + line3 + line4 + line5
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="upper left", fontsize=9, ncol=2)

        # 5. 标题与保存
        plt.title(f"草莓生长模拟温度胁迫分析图（共{self.params['sim_days']}天）",
                  fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"温度胁迫分析图已保存至：{save_path}")

    def plot_growth_result(self, save_path: str = "strawberry_growth_result_with_stress.png") -> None:
        """绘制生长与产量结果图（含胁迫影响标注）"""
        if self.sim_result.empty:
            raise ValueError("请先调用run_simulation()执行模拟")

        df = self.sim_result
        days = df["移栽后天数"]
        flowering_days = self.params["flowering_days"]
        t_high = self.params["t_high_stress"]
        t_low = self.params["t_low_stress"]

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建子图
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)

        # 子图1：单位面积产量+温度胁迫标注
        color1 = "#E74C3C"
        ax1.plot(days, df["单位面积产量Yn(kg/m²)"], color=color1, linewidth=2.0,
                 marker=".", markersize=3, label="单位面积产量")
        # 标注温度胁迫时段（T_max>高温阈值 或 T_min<低温阈值）
        stress_days = df[(df["日最高温T_max(℃)"] > t_high) | (df["日最低温T_min(℃)"] < t_low)]["移栽后天数"]
        for day in stress_days:
            ax1.axvspan(day - 0.5, day + 0.5, alpha=0.2, color="gray",
                        label="温度胁迫时段" if day == stress_days.iloc[0] else "")
        # 标注关键产量节点
        first_yield_day = df[df["单位面积产量Yn(kg/m²)"] > 0.01]["移栽后天数"].min()
        max_yield = df["单位面积产量Yn(kg/m²)"].max()
        max_yield_day = df[df["单位面积产量Yn(kg/m²)"] == max_yield]["移栽后天数"].iloc[0]
        ax1.annotate(f"首次产量：第{first_yield_day}天",
                     xy=(first_yield_day, df.iloc[first_yield_day - 1]["单位面积产量Yn(kg/m²)"]),
                     xytext=(first_yield_day + 5, 0.5), arrowprops=dict(arrowstyle="->", color="#95A5A6"),
                     fontsize=9, color="#2C3E50")
        ax1.annotate(f"最高产量：{max_yield:.3f} kg/m²\n第{max_yield_day}天",
                     xy=(max_yield_day, max_yield), xytext=(max_yield_day + 5, max_yield + 0.2),
                     arrowprops=dict(arrowstyle="->", color="#2980B9"),
                     fontsize=9, color="#2C3E50")
        # 开花日标注
        for day in flowering_days:
            ax1.axvline(x=day, color="#95A5A6", linestyle=":", linewidth=1.2, alpha=0.6)
        ax1.set_ylabel("单位面积产量（kg·FW/m²）", color=color1, fontsize=12)
        ax1.set_title("草莓单位面积产量变化（含温度胁迫时段标注）", fontsize=13, fontweight="bold")
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)

        # 子图2：总干物质+实际LUE
        ax2_twin = ax2.twinx()
        # 总干物质（左Y轴）
        color2 = "#27AE60"
        line2 = ax2.plot(days, df["总干物质累积TDMn(g/m²)"], color=color2, linewidth=2.0,
                         marker=".", markersize=3, label="总干物质累积")
        # 实际LUE（右Y轴，反映胁迫影响）
        color3 = "#F39C12"
        line3 = ax2_twin.plot(days, df["实际LUE(g/MJ)"], color=color3, linewidth=1.8,
                              linestyle="-.", marker="s", markersize=2, label="实际LUE（含胁迫）")
        # 标注胁迫时段
        for day in stress_days:
            ax2.axvspan(day - 0.5, day + 0.5, alpha=0.2, color="gray",
                        label="温度胁迫时段" if day == stress_days.iloc[0] else "")
        # 开花日标注
        for day in flowering_days:
            ax2.axvline(x=day, color="#95A5A6", linestyle=":", linewidth=1.2, alpha=0.6)
            ax2.text(day + 1, df["总干物质累积TDMn(g/m²)"].max() * 0.8, f"开花日{day}",
                     rotation=90, color="#95A5A6", fontsize=8)
        # 轴标签与图例
        ax2.set_xlabel("移栽后天数（天）", fontsize=12)
        ax2.set_ylabel("总干物质累积（g/m²）", color=color2, fontsize=12)
        ax2_twin.set_ylabel("实际LUE（g/MJ）", color=color3, fontsize=12)
        ax2.tick_params(axis='y', labelcolor=color2)
        ax2_twin.tick_params(axis='y', labelcolor=color3)
        ax2.set_title("草莓总干物质累积与实际LUE变化（含温度胁迫时段标注）", fontsize=13, fontweight="bold")
        lines = line2 + line3
        labels = [l.get_label() for l in lines]
        ax2.legend(lines, labels, fontsize=10, loc="upper left")
        ax2.grid(True, alpha=0.3)

        # 保存图像
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"生长结果图（含胁迫）已保存至：{save_path}")

    def print_key_stats(self) -> None:
        """打印模拟关键统计结果（含温度胁迫统计）"""
        if self.sim_result.empty:
            raise ValueError("请先调用run_simulation()执行模拟")

        df = self.sim_result
        sim_days = self.params["sim_days"]
        t_high = self.params["t_high_stress"]
        t_low = self.params["t_low_stress"]

        # 基础产量与生长统计
        first_yield_day = df[df["单位面积产量Yn(kg/m²)"] > 0.01]["移栽后天数"].min()
        max_yield = df["单位面积产量Yn(kg/m²)"].max()
        max_yield_day = df[df["单位面积产量Yn(kg/m²)"] == max_yield]["移栽后天数"].iloc[0]
        final_yield = df.iloc[-1]["单位面积产量Yn(kg/m²)"]
        final_tdm = df.iloc[-1]["总干物质累积TDMn(g/m²)"]

        # 温度胁迫统计（新增）
        high_stress_days = len(df[df["日最高温T_max(℃)"] > t_high])
        low_stress_days = len(df[df["日最低温T_min(℃)"] < t_low])
        total_stress_days = len(df[(df["日最高温T_max(℃)"] > t_high) | (df["日最低温T_min(℃)"] < t_low)])
        avg_lue_stress = df["LUE胁迫系数"].mean()
        avg_afn_stress = df["AFn胁迫系数"].mean()

        # 打印结果
        print("=" * 80)
        print(f"草莓生长模拟关键统计结果（共{sim_days}天，含温度胁迫）")
        print("=" * 80)
        print("【产量与生长统计】")
        print(f"1. 首次出现产量天数：第{first_yield_day}天")
        print(f"2. 最高单位面积产量：{max_yield:.3f} kg/m²（第{max_yield_day}天）")
        print(f"3. 模拟期末单位面积产量：{final_yield:.3f} kg/m²")
        print(f"4. 模拟期末总干物质累积：{final_tdm:.2f} g/m²")
        print("\n【温度胁迫统计】")
        print(f"5. 高温胁迫天数（T_max＞{t_high}℃）：{high_stress_days}天（占比{high_stress_days / sim_days * 100:.1f}%）")
        print(f"6. 低温胁迫天数（T_min＜{t_low}℃）：{low_stress_days}天（占比{low_stress_days / sim_days * 100:.1f}%）")
        print(f"7. 总温度胁迫天数：{total_stress_days}天（占比{total_stress_days / sim_days * 100:.1f}%）")
        print(f"8. 平均LUE胁迫系数：{avg_lue_stress:.3f}（系数越低，胁迫越强）")
        print(f"9. 平均AFn胁迫系数：{avg_afn_stress:.3f}（系数越低，向果实分配越少）")
        print("=" * 80)

    def save_result_to_excel(self, save_path: str = "strawberry_simulation_with_stress.xlsx") -> None:
        """保存模拟结果到Excel（含胁迫指标）"""
        if self.sim_result.empty:
            raise ValueError("请先调用run_simulation()执行模拟")

        self.sim_result.to_excel(save_path, index=False, engine="openpyxl")
        print(f"模拟结果（含温度胁迫）已保存至Excel：{save_path}")

