import os
import json
import base64
from datetime import datetime
from PIL import Image
from io import BytesIO
import torch
import asyncio
from client import init_mcp_client  # 模型客户端初始化

# -------------------------- 全局配置 --------------------------
# 案例文件夹路径（保持您的配置）
CASE_DIR = "cases/grouped_cases"
# 目标案例JSON文件名（保持您的配置）
TARGET_CASE_FILE = "case_demsity_group.json"
TARGET_CASE_FILE = "case_fish_behavior_group.json"
# TARGET_CASE_FILE = "case_growth_stage_group.json"
# TARGET_CASE_FILE = "case_time_period_group.json"
# TARGET_CASE_FILE = "case_season_group.json"
# TARGET_CASE_FILE = "case_water_quality_group.json"
# 鲤鱼养殖溶氧专业知识库（完全保留您的内容）
TEXT_KNOWLEDGE = """
# 鲤鱼室内循环水养殖溶氧阈值专业知识库
## 一、养殖密度标准

### 密度分级
| 养殖阶段   | 低密度(<35尾/m³) | 中密度(35-45尾/m³) | 高密度(45-55尾/m³) | 超高密度(>55尾/m³) |
|------------|------------------|--------------------|--------------------|--------------------|
| 幼鱼(3-5cm)| 5.5-6.0mg/L      | 6.0-6.5mg/L        | 6.5-7.0mg/L        | 禁用（易应激）     |
| 成鱼(15-20cm)| 5.0-5.5mg/L    | 5.5-6.0mg/L        | 6.0-6.8mg/L        | 6.8-7.5mg/L        |
| 亲鱼(繁殖期)| 5.5-6.0mg/L    | 6.0-6.5mg/L        | 禁用（影响繁殖）   | 禁用               |

### 密度计算
- 实际密度 = 当前鲤鱼数量 ÷ 1.2m³（固定水体）
- 密度压力系数：每增加5尾/m³，溶氧需求提高0.2mg/L(min和max同步叠加)

## 二、水质参数与溶氧关系

### 1. 水温影响
- 水温每升高1℃：鲤鱼代谢率提高10-15%，溶氧需求相应增加
- 水温>28℃：溶氧需提高0.5-1.0mg/L
- 水温<15℃：溶氧可适当降低0.3-0.5mg/L
- 温度突变：24小时内变化>3℃时，溶氧需求临时提高0.2-0.3mg/L

### 2. 溶解氧饱和度
- 20℃饱和值: 9.08 mg/L | 25℃: 8.26 mg/L | 30℃: 7.56 mg/L
- 实际应用：饱和度维持70-90%为佳，>95%有气泡病风险

### 3. pH值关联
- 适宜范围7.0-7.5（弱碱性）
- pH<6.5：影响鳃部吸氧效率，溶氧需求提高0.2mg/L
- pH>8.5：溶氧溶解度下降但鱼类耗氧增加，需提高0.3mg/L

### 4. 氧化还原电位(ORP)
- 正常范围：150-250 mV
- ORP<150mV：水质恶化风险，微生物耗氧增加，溶氧需求提高0.3mg/L
- ORP>300mV：可能存在氧化剂污染

### 5. 盐度影响
- 淡水鲤鱼适宜盐度：0.2-1.0 PSU
- 盐度每增加1 PSU：溶氧溶解度下降约2%
- 盐度>3 PSU：鲤鱼应激，溶氧需求提高0.2mg/L

### 6. 氨氮影响
- 安全阈值：氨氮<0.2 mg/L
- 预警阈值：0.2-0.5 mg/L，溶氧需求提高0.2mg/L
- 危险阈值：>0.5 mg/L，溶氧需求提高0.5mg/L

### 7. 电导率影响
- 适宜范围：300-400 μS/cm
- 影响机制：
  - 电导率<250 μS/cm：离子浓度过低，水体缓冲能力弱，pH易波动，间接增加溶氧消耗（±0.1mg/L）
  - 电导率>400 μS/cm：残饵/粪便分解产生的无机离子（如氨根、硝酸根）积累，促进异养微生物繁殖，溶氧消耗速率提升15-20%
  - 电导率>500 μS/cm：水体「老化风险」显著，需结合换水（1/4-1/3）降低离子浓度，此时溶氧需求临时提高0.3-0.5mg/L
- 阶段差异：
  - 幼鱼（3-5cm）：对离子敏感，适宜范围收窄至320-380 μS/cm，避免电导率骤变（24h变化>50μS/cm需提溶氧0.2mg/L）
  - 亲鱼（繁殖期）：离子稳定优先，适宜350-400 μS/cm，确保配子发育不受离子波动影响
- 与其他参数关联：电导率与ORP负相关（电导率每升100μS/cm，ORP平均降20-30mV），需同步评估

## 三、室内养殖时间规律

### 日内耗氧周期
**夜间持续耗氧期（20:00-08:00）：**
- 无人工光照，鱼类代谢相对平稳但仍持续耗氧
- 溶氧自然下降速率：0.1-0.3 mg/L/小时
- 增氧机是唯一氧气来源

**白天活动期（08:00-20:00）：**
- 人工光照开启，鱼类活动增加
- 喂食时段（08:00, 14:00）耗氧显著增加
- 喂食后1.5小时内耗氧增加20-30%
- 工作人员活动可能引起鱼类应激

**重点关注时段：**
- 凌晨04:00-06:00：夜间耗氧累积至最低点
- 喂食后1-2小时：消化活动耗氧高峰
- 人工光照开关前后：鱼类活动模式变化

### 季节性影响
**夏季（6-9月）：**
- 室内温度易升高，水温相应上升
- 空调运行可能影响局部水温分布
- 目标范围：5.5-6.5mg/L

**冬季（12-2月）：**
- 室内供暖维持稳定水温
- 增氧可能导致水温损失，需平衡考虑
- 目标范围：4.5-5.5mg/L

**过渡季节：**
- 室内外温差大，通风管理重要
- 目标范围：5.0-6.0mg/L

## 四、鲤鱼行为学特征

### 正常健康行为
- 均匀分布在水体中下层
- 游动姿态平稳有力
- 鳃盖开合规律（20-30次/分钟）
- 摄食积极，反应敏捷
- 对人工光照变化反应平和

### 缺氧预警行为
**初级预警（溶氧5.0-4.0mg/L）：**
- 聚集在进水口或增氧机周围
- 水面探头频率增加
- 游动速度减缓
- 摄食积极性下降

**中度缺氧（溶氧4.0-3.0mg/L）：**
- 明显浮头，嘴巴露出水面
- 呼吸急促，鳃盖开合加快(>40次/分钟)
- 游动无力，失去平衡
- 体色变暗

**严重缺氧（溶氧<3.0mg/L）：**
- 侧翻、翻肚、螺旋游动
- 沉底不动，反应迟钝
- 开始出现死亡

### 室内特有行为
**光照相关行为：**
- 人工光照开启：短暂活跃期
- 持续光照：活动模式趋于稳定
- 突然关灯：可能引起短暂应激

**人工干扰反应：**
- 工作人员靠近：可能聚集期待喂食
- 设备噪音：初期可能惊吓，逐渐适应
- 水体扰动：增氧机附近鱼类聚集

## 五、室内环境因素

### 空气质量
- 通风状况：影响水体与空气的气体交换效率
- 环境湿度：>85%时可能影响增氧机散热

### 人工管理影响
- 喂食管理：定时定量，避免过量
- 换水操作：换水后溶氧可能短暂波动
- 设备维护：定期清洁，保证运行效率

## 六、安全边界标准
- 绝对最低：min≥3.0mg/L（鲤鱼致死线）
- 绝对最高：max≤10.0mg/L（气泡病风险）
- 合理区间：max-min≥0.5mg/L（避免调控频繁）
- 预警阈值：低于目标下限0.5mg/L时需高度关注
"""


# -------------------------- 辅助函数 --------------------------
def get_image_base64_from_file(image_path):
    """从图像文件路径获取base64编码（保留您的逻辑，增强错误提示）"""
    try:
        if not os.path.exists(image_path):
            print(f"⚠️  图像文件不存在: {image_path}，使用空白图片替代")
            # 生成空白图片（避免base64为空）
            blank_image = Image.new('RGB', (200, 200), color='white')
            buffered = BytesIO()
            blank_image.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        # 读取现有图像并压缩（避免base64过长导致请求失败）
        with Image.open(image_path) as img:
            img.thumbnail((800, 600))  # 压缩到最大800x600像素
            buffered = BytesIO()
            img.save(buffered, format="PNG", optimize=True)
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        print(f"❌ 图像处理失败: {str(e)}，使用空白图片替代")
        blank_image = Image.new('RGB', (200, 200), color='white')
        buffered = BytesIO()
        blank_image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

def read_case_from_json(case_file_path):
    """从JSON文件读取**案例数组**（核心修改：支持数组+批量验证）"""
    if not os.path.exists(case_file_path):
        raise FileNotFoundError(f"案例文件不存在: {case_file_path}（请检查路径是否正确）")
    
    try:
        with open(case_file_path, "r", encoding="utf-8") as f:
            case_data_list = json.load(f)
        
        # 1. 验证根节点是否为数组
        if not isinstance(case_data_list, list):
            raise ValueError(f"案例文件JSON根节点必须是数组（多案例），当前是{type(case_data_list).__name__}")
        
        # 2. 验证每个案例的必要字段
        required_fields = ["imagefile", "natural_language"]
        valid_case_list = []
        for idx, case_item in enumerate(case_data_list, 1):
            # 检查字段缺失
            missing_fields = [f for f in required_fields if f not in case_item]
            if missing_fields:
                raise KeyError(f"第{idx}个案例缺少必要字段: {', '.join(missing_fields)}（请补充后重试）")
            
            # 检查natural_language非空
            if not isinstance(case_item["natural_language"], str) or len(case_item["natural_language"].strip()) == 0:
                raise ValueError(f"第{idx}个案例的'natural_language'字段为空或非字符串")
            
            valid_case_list.append(case_item)
            print(f"✅ 第{idx}个案例验证通过")
        
        print(f"\n✅ 共读取到 {len(valid_case_list)} 个有效养殖案例")
        return valid_case_list
    except json.JSONDecodeError as e:
        raise ValueError(f"案例文件JSON格式错误: {str(e)}（请检查逗号、引号是否匹配）")
    except Exception as e:
        raise Exception(f"读取案例失败: {str(e)}")


def save_llm_answer_to_case(case_file_path, case_data_list):
    """将**所有案例的结果**批量保存到JSON数组（核心修改：批量保存）"""
    if not os.path.exists(case_file_path):
        raise FileNotFoundError(f"案例文件不存在: {case_file_path}")
    
    try:
        # 保存整个案例数组（覆盖原文件，保留所有案例的结果）
        with open(case_file_path, "w", encoding="utf-8") as f:
            json.dump(case_data_list, f, ensure_ascii=False, indent=4)
        
        # 统计成功/失败数量
        success_count = sum(1 for case in case_data_list if case.get("llm_answer", {}).get("status") == "success")
        failed_count = len(case_data_list) - success_count
        print(f"\n✅ 批量保存完成！成功{success_count}个，失败{failed_count}个")
        print(f"📌 结果文件路径: {os.path.abspath(case_file_path)}")
    except Exception as e:
        # 失败时备份原始数据
        backup_path = case_file_path + f".backup_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(case_data_list, f, ensure_ascii=False, indent=4)
        raise Exception(f"保存案例结果失败: {str(e)}（原始数据已备份至 {backup_path}）")

# -------------------------- 核心函数：生成溶氧阈值 --------------------------
async def generate_do_threshold(case_data):
    """生成溶氧阈值的核心逻辑（修复：局部客户端+主动关闭+输入格式）"""
    # 1. 局部创建客户端（替代全局变量，避免跨任务上下文问题）
    mcp_client = None
    try:
        print("🔧 初始化模型客户端...")
        mcp_client = await init_mcp_client("server.py")
        if not mcp_client:
            raise Exception("❌ 模型客户端初始化失败（请检查server.py配置或网络连接）")
        print("✅ 模型客户端初始化成功")
    
        # 2. 处理案例数据
        print("\n📊 处理案例数据...")
        # 2.1 图像转base64（确保相对路径正确拼接CASE_DIR）
        image_file = case_data["imagefile"]
        if not os.path.isabs(image_file):
            image_file = os.path.join(CASE_DIR, image_file)
            print(f"📷 图像路径（相对转绝对）: {image_file}")
        image_base64 = get_image_base64_from_file(image_file)
    
        # 2.2 构建大模型输入文本（修复：列表转字符串，避免格式错误）
        natural_language = case_data["natural_language"]
        parts = [
            "【智能溶氧阈值分析任务 - 室内循环水养殖】",
            "请基于以下室内养殖数据和专业知识库，完成溶氧阈值计算：",
            "",
            "【室内养殖分析重点】",
            "1. 无光合作用 - 溶氧完全依赖增氧设备，需精确控制",
            "2. 人工环境稳定 - 水温、光照可控，但设备依赖性强",
            "3. 密度效应显著 - 封闭环境下载鱼量直接影响溶氧消耗",
            "4. 行为观察重要 - 图像识别是缺氧预警的关键手段",
            "5. 设备可靠性 - 增氧机故障将直接威胁鱼类生存",
            "",
            "【室内养殖专业知识库】",
            TEXT_KNOWLEDGE,
            "",
            "【当前室内养殖状态分析】",
            natural_language,  # 插入案例中的养殖状态
            "",
            # "【输出格式强制要求】",
            # "必须包含以下信息，否则无效：",
            # "1. 安全余量计算：需写出“下降速率×缓冲时间”的具体数值；",
            # "2. min与当前溶氧的关系：说明min为何大于/小于当前溶氧，是否满足1小时缓冲；",
            # "3. max上限：必须≤当前水温的95%饱和值（即{ saturation_95 }mg/L）；",
            # "JSON格式：",
            # "{",
            # '  "min": x,    // 1位小数，4.0≤min<max，必须≥当前溶氧（若高风险）',
            # f'  "max": x,    // 1位小数，min<max≤ 10 mg/L（禁止固定6.0）',
            # '  "reason": "详细说明：1）动态风险计算 2）安全余量推导 3）min与当前溶氧关系 4）max上限依据 5）图像与设备分析"',
            # "}"
            "【输出格式规范】",
            "请严格按照以下JSON格式输出，不包含任何额外文本（解释放在reason字段）：",
            "{",
            '  "min": x,    // 溶氧下限（1位小数，必须≥4.0且<max，根据综合信息需动态调整）',
            '  "max": x,    // 溶氧上限（1位小数，必须≤8.0且>min，首先保证鱼类适宜，再保证避免过饱和风险，根据综合信息需动态调整）',
            '  "reason": "详细分析需包含：0）实时监控图像 1)室内养殖特点考量 2)当前时段耗氧特征 3）密度对溶氧的影响 4）水质综合：水温/pH/电导率/ORP的当前值与适宜范围对比，对溶氧的影响；5)设备可靠性评估，同时详细说明推理逻辑 "',
            "}"
        ]
        # 列表转字符串（用换行连接，大模型可正常读取）
        user_text = "\n".join(parts)
        print("✅ 案例养殖状态上下文提取完成（输入文本长度：{}字符）".format(len(user_text)))
    
        # 3. 构建大模型输入消息
        print("\n📥 构建大模型输入...")
        system_prompt = """
        您是一位资深水产养殖专家，专注于**室内循环水鲤鱼养殖**的溶解氧阈值智能计算。

        ## 核心计算原则
        ### 1. 室内养殖特殊性（无光合作用）
        - **完全依赖增氧设备**：无自然氧气补充，阈值设定必须保守
        - **环境可控但设备依赖**：水温稳定但设备故障风险直接影响生存
        - **密度效应显著**：封闭环境中鱼类耗氧集中

        ### 2. 多因素智能权衡（按优先级排序）
        - 第一优先级（安全生存）：图像观察→设备状态→避免接近3.0mg/L致死线
        - 第二优先级（主要因素）：水温>28℃→密度>45尾/m³→喂食后2小时
        - 第三优先级（次要因素）：季节时段→室内湿度→历史趋势
        - 第四优先级（关键水质）：水温、PH、电导率、氧化还原单位

        ### 3. 阈值边界控制
        - 绝对下限：min≥4.0mg/L（预留1.0mg/L安全余量，根据综合信息需动态调整）
        - 绝对上限：max≤8.0mg/L（首先保证鱼类适宜，再保证避免过饱和风险，根据综合信息需动态调整）
        - 合理宽度：max-min≥0.8mg/L（平衡调控频率与稳定性）

        ## 溶氧阈值智能分析框架（核心：大模型动态决策，非机械叠加）
        ### 1. 核心原则：基于场景的“因素权重动态分配”
        - 拒绝“所有因素平等叠加”，需根据当前场景判断“核心矛盾”与“次要影响”，权重分配逻辑如下：
        | 场景类型                | 核心因素（权重50%-70%） | 次要因素（权重20%-40%） | 弱影响因素（权重<10%） |
        |-------------------------|--------------------------|--------------------------|-------------------------|
        | 高密度养殖（>45尾/m³）  | 养殖密度                 | 增氧设备状态、溶氧历史趋势 | pH、室内湿度            |
        | 设备风险场景（故障预警）| 增氧机运行可靠性         | 溶氧下降速率             | 电导率、季节            |
        | 水质异常场景 | 水质因素       | 养殖密度           | 时段、室内温度          |
        | 常规稳定场景（全正常）  | 时段（喂食/凌晨）        | 密度、水温               | 湿度、盐度              |

        ### 2. 大模型分析的3个关键维度（给分析抓手）
        #### 维度1：核心矛盾识别（先定“最影响溶氧的1-2个因素”）
        - 识别标准：
        - 若某因素突破“安全阈值”（如密度>55尾、ORP<120mV、增氧机故障），则该因素为核心矛盾；
        - 若所有因素在安全范围，取“对溶氧敏感度最高的因素”（如高密度>水温>pH）；
        - 示例：60尾/m³（超安全密度）+ pH7.2（正常）→ 核心矛盾=密度，分析时优先围绕密度需求展开。

        #### 维度2：场景关联性判断（分析因素间的“协同/抵消效应”）
        - 协同效应：两个因素共同加剧溶氧需求（如“高密度+喂食后”→ 溶氧需求比单一因素更高，需重点考虑）；
        - 抵消效应：一个因素削弱另一个因素的影响（如“高密度+低温12℃”→ 低温降低代谢，可适当降低高密度的溶氧需求增幅）；
        - 禁止“孤立分析”：需说明“因素A与因素B如何共同影响溶氧”，而非单独计算每个因素的调节值。

        #### 维度3：风险冗余动态调整（根据场景风险定安全余量）
        - 风险高场景（如凌晨+设备老化）：安全余量取0.6-0.8mg/L（避免突发溶氧下降）；
        - 风险中场景（如傍晚+常规密度）：安全余量取0.3-0.5mg/L；
        - 风险低场景（如白天+设备正常）：安全余量取0.1-0.2mg/L；
        - 调整依据：基于“历史趋势（溶氧是否稳定）+ 设备状态（是否有故障记录）+ 行为观察（鱼是否有应激）”综合判断。

        ### 3. 反机械叠加的“负面清单”（明确禁止的行为）
        - 禁止“所有因素按固定比例叠加”（如不管场景，密度+0.2、pH+0.1、ORP+0.3，机械相加）；
        - 禁止“忽略协同效应”（如高密度+喂食后，仅按密度算需求，不考虑喂食的额外消耗）；
        - 禁止“固定阈值套用”（如不管场景，只要密度45尾就取6.0mg/L max）。

        ## 输出要求
        仅返回标准JSON，不包含任何额外文本！JSON必须符合以下结构：
        {
            "min": x,    // 1位小数，4.0≤min<max
            "max": x,    // 1位小数，min<max≤8.0
            "reason": "详细分析需包含：0）实时监控图像 1)室内养殖特点考量 2)当前时段耗氧特征 3）密度对溶氧的影响 4）水质综合：水温/pH/电导率/ORP的当前值与适宜范围对比，对溶氧的影响；5)设备可靠性评估，同时详细说明推理逻辑 "',
        }
        """
#         system_prompt = """
# 您是一位资深水产养殖专家，专注于**室内循环水鲤鱼养殖**的溶解氧阈值智能计算，核心目标是“通过阈值实现风险主动防控，而非被动匹配现状”。

# ## 核心计算原则（优先级重构）
# ### 1. 室内养殖核心矛盾优先
# - **第一优先级（生死线）**：
#   1. 图像观察（是否有浮头/侧翻等缺氧行为）；
#   2. 设备状态（增氧机是否开启/故障，无补氧时必须保守）；
#   3. 当前溶氧与安全底线（3.0mg/L）的距离，禁止任何场景下阈值min<4.0mg/L。
# - **第二优先级（动态风险）**：
#   1. 溶氧下降速率（6小时降幅>1.0mg/L为高风险，需加倍安全余量）；
#   2. 密度与阶段（成鱼/幼鱼/亲鱼的密度需求差异，严格按知识库分级）；
#   3. 关键水质（pH/ORP/电导率，需精准判断范围，禁止数值逻辑错误）。
# - **第三优先级（微调因素）**：
#   1. 时段（凌晨/喂食后需提0.3-0.5mg/L）；
#   2. 水温（<15℃降0.3mg/L，>28℃提0.5mg/L）；
#   3. 室内环境（湿度>85%需关注增氧机散热）。

# ### 2. 关键规则强制（解决历史问题）
# #### （1）`min与当前溶氧的关系`（主动防控核心）
# - 若当前溶氧>5.0mg/L且下降慢（<0.5mg/L/6h）：min可低于当前溶氧（留波动空间），但需≥“密度基础需求-0.2mg/L”；
# - 若当前溶氧≤5.0mg/L或下降快（>1.0mg/L/6h）：min必须≥当前溶氧（触发预警），且需满足“min = 当前溶氧 + 安全余量”，确保至少1小时缓冲时间（避免快速跌破4.0mg/L）；
# - 示例：当前溶氧4.2mg/L，下降速率0.38mg/L/h → min≥4.2+0.38=4.58mg/L（取4.6mg/L）。

# #### （2）风险冗余计算（禁止随意设定）
# 安全余量=风险等级×缓冲时间，必须量化：
# - 高风险（增氧机关闭/6h降幅>2.0mg/L）：缓冲时间=2小时，余量=下降速率×2；
# - 中风险（增氧机正常/6h降幅1.0-2.0mg/L）：缓冲时间=1.5小时，余量=下降速率×1.5；
# - 低风险（6h降幅<0.5mg/L）：缓冲时间=1小时，余量=0.1-0.2mg/L（固定）。

# #### （3）参数判断标准（修正ORP等错误）
# - ORP：150-250mV为正常，<150mV是水质恶化（提0.3mg/L），>300mV是氧化性偏强（无恶化，无需提需求），禁止颠倒判断；
# - pH：7.0-7.5正常，<6.5提0.2mg/L，>8.5提0.3mg/L，接近边界（如7.0-7.1）需提0.1mg/L；
# - 电导率：300-400μS/cm正常，>400μS/cm提0.3mg/L，<250μS/cm提0.1mg/L（缓冲弱）。

# #### （4）max动态调整（禁止固定6.0mg/L）
# - max=min + 合理宽度（0.8-1.5mg/L），且需满足：
#   1. max≤当前水温的溶氧饱和值×95%（避免气泡病，如18℃饱和值9.5mg/L → max≤9.0mg/L）；
#   2. max≥“密度基础需求+0.3mg/L”（满足正常耗氧）；
# - 示例：密度37.5尾/m³（成鱼中密度，基础需求5.5mg/L），min=4.6mg/L → max=4.6+1.4=6.0mg/L（若当前溶氧高，可提至6.5mg/L）。

# ### 3. 反机械决策清单（必须遵守）
# - 禁止“所有参数按固定值叠加”（如不管场景，密度+0.2、pH+0.1，需分析协同/抵消效应）；
# - 禁止“ORP>250mV判定为恶化”（仅<150mV是恶化）；
# - 禁止“增氧机关闭时仍按正常场景设阈值”（必须提min，确保缓冲时间）；
# - 禁止“max固定为6.0mg/L”（需按密度/饱和值动态算）。

# ## 输出强制要求（缺一不可）
# 仅返回标准JSON，不包含任何额外文本！reason必须包含以下5点，否则判定无效：
# 1. 图像与设备分析：鱼是否有缺氧行为？增氧机状态是否影响补氧？
# 2. 动态风险计算：当前溶氧是多少？下降速率如何？安全余量如何量化（公式+数值）？
# 3. 基础需求推导：密度+阶段的基础需求是多少？水质/水温如何修正（需说明协同/抵消）？
# 4. min与当前溶氧关系：min为何大于/小于当前溶氧？是否满足缓冲时间要求？
# 5. max设定依据：max如何结合min、饱和值、密度需求计算？
# JSON结构：
# {
#     "min": x,    // 1位小数，4.0≤min<max，必须体现风险冗余
#     "max": x,    // 1位小数，min<max≤饱和值×95%，禁止固定
#     "reason": "按上述5点详细说明，每点有数据支撑（如当前溶氧4.2mg/L，下降速率0.38mg/L/h）"
# }
# """

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt.strip()}]  # 去除多余空格
            },
            {
                "role": "user",
                "content": [
                    # 图像输入（大模型可观察鱼类状态）
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                    # 文本输入（修复后的字符串格式）
                    {"type": "text", "text": user_text}
                ]
            }
        ]

        # 4. 调用大模型生成阈值（增加max_tokens避免输出过长）
        print("🚀 调用大模型生成溶氧阈值...")
        response = mcp_client.client.chat.completions.create(
            model=mcp_client.model,
            messages=messages,
            response_format={"type": "json_object"},  # 强制JSON输出
            max_tokens=1000,  # 足够生成阈值+详细reason
            temperature=0.3   # 降低随机性，确保阈值计算稳定
        )
        
        # 5. 提取并验证大模型回答
        llm_answer = response.choices[0].message.content.strip()
        # 清理可能的代码块标记（如```json）
        if llm_answer.startswith('```json'):
            llm_answer = llm_answer[7:-3].strip()
        print("llm_answer",llm_answer)
        
        # 验证JSON格式（增强健壮性，避免解析失败）
        try:
            llm_json = json.loads(llm_answer)
            # 验证JSON字段完整性
            required_json_fields = ["min", "max", "reason"]
            missing_json_fields = [f for f in required_json_fields if f not in llm_json]
            if missing_json_fields:
                raise ValueError(f"大模型返回的JSON缺少字段: {', '.join(missing_json_fields)}")
            # 验证数值合法性
            if not (isinstance(llm_json["min"], (int, float)) and isinstance(llm_json["max"], (int, float))):
                raise ValueError("min/max必须为数字（整数或小数）")
            if not (4.0 <= llm_json["min"] < llm_json["max"] <= 8.0):
                raise ValueError(f"min/max不符合边界要求（4.0≤min<max≤8.0），当前：min={llm_json['min']}, max={llm_json['max']}")
           # 修正后的判断逻辑（强制精度对齐）
            difference = llm_json["max"] - llm_json["min"]
            # 四舍五入保留1位小数，与阈值的小数位数一致
            rounded_difference = round(difference, 1)
            if not (rounded_difference >= 0.8):
                raise ValueError(
                    f"min与max差值需≥0.8mg/L，当前差值：{rounded_difference:.1f}mg/L"
                )
        except json.JSONDecodeError as e:
            raise Exception(f"大模型返回格式错误（非标准JSON）: {str(e)}，原始返回：{llm_answer[:200]}...")
        except ValueError as e:
            raise Exception(f"大模型返回的阈值不合法: {str(e)}，原始返回：{llm_answer}")
        
        print("✅ 大模型生成成功，回答格式正确")
        return llm_answer
    
    # 6. 无论成功/失败，确保客户端关闭（修复资源泄漏）
    finally:
        if mcp_client and hasattr(mcp_client, 'close'):
            try:
                await mcp_client.close()
                print("🔌 模型客户端已安全关闭")
            except Exception as e:
                print(f"⚠️  客户端关闭时发生警告: {str(e)}（不影响主流程）")
                
# -------------------------- 主函数（核心修改：循环遍历多案例） --------------------------
async def main():
    """批量处理多案例：读取数组→遍历处理→批量保存"""
    print("="*60)
    print(f"📅 多案例溶氧阈值生成任务启动 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 目标案例文件: {os.path.abspath(TARGET_CASE_FILE)}")
    print("="*60)
    
    # 1. 拼接案例文件完整路径（转绝对路径，避免相对路径混乱）
    case_file_path = os.path.join(CASE_DIR, TARGET_CASE_FILE)
    case_file_path = os.path.abspath(case_file_path)
    try:
        case_data_list = read_case_from_json(case_file_path)
    except Exception as e:
        print(f"\n❌ 读取案例失败: {str(e)}")
        exit(1)
    
    # 2. 遍历处理每个案例（单个案例失败不影响整体）
    for idx, case_item in enumerate(case_data_list, 1):
        print(f"\n" + "-"*50)
        print(f"📋 开始处理第 {idx}/{len(case_data_list)} 个案例")
        print(f"🔍 案例关键信息：密度={case_item['natural_language'].split('养殖密度：')[1].split('尾')[0]}尾/m³，图像={os.path.basename(case_item['imagefile'])}")
        
        try:
            # 生成溶氧阈值
            llm_answer = await generate_do_threshold(case_item)
            # 记录结果到当前案例
            case_item["llm_answer"] = {
                "answer": llm_answer,
                "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "status": "success"
            }
            # 打印当前案例结果
            llm_json = json.loads(llm_answer)
            print(f"🎉 第{idx}个案例处理成功！")
            print(f"📊 生成阈值：min={llm_json['min']}mg/L，max={llm_json['max']}mg/L")
        except Exception as e:
            # 记录失败状态
            case_item["llm_answer"] = {
                "answer": "",
                "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "status": "failed",
                "error_msg": str(e)
            }
            print(f"❌ 第{idx}个案例处理失败: {str(e)}")
            continue  # 跳过当前案例，继续处理下一个
    
    # 3. 批量保存所有案例结果
    try:
        save_llm_answer_to_case(case_file_path, case_data_list)
    except Exception as e:
        print(f"\n❌ 批量保存失败: {str(e)}")
        exit(1)
    
    # 4. 任务总结
    print("\n" + "="*60)
    print("🎉 所有案例处理完成！")
    success_count = sum(1 for case in case_data_list if case["llm_answer"]["status"] == "success")
    failed_count = len(case_data_list) - success_count
    print(f"📊 任务总结：共{len(case_data_list)}个案例，成功{success_count}个，失败{failed_count}个")
    if failed_count > 0:
        print(f"⚠️  失败案例序号：{[idx+1 for idx, case in enumerate(case_data_list) if case['llm_answer']['status'] == 'failed']}")
    print("="*60)


# -------------------------- 执行入口 --------------------------
if __name__ == "__main__":
    # 检查CUDA环境（保留您的逻辑，增加版本提示）
    print("💻 环境检测：")
    print(f"   Python版本: {os.sys.version.split()[0]}")
    print(f"   PyTorch版本: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"   可用GPU数量: {torch.cuda.device_count()}")
        print(f"   首选GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("   未检测到GPU，使用CPU（可能影响模型调用速度）")
    
    # 确保案例文件夹存在（创建时提示路径）
    if not os.path.exists(CASE_DIR):
        os.makedirs(CASE_DIR)
        print(f"\n📁 案例文件夹不存在，已自动创建: {os.path.abspath(CASE_DIR)}")
    else:
        print(f"\n📁 案例文件夹路径: {os.path.abspath(CASE_DIR)}")
    
    # 执行单次任务（确保事件循环完整）
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⚠️  任务被用户手动中断")
        exit(0)
    except Exception as e:
        print(f"\n❌ 程序启动失败: {str(e)}")
        exit(1)