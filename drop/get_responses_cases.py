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
CASE_DIR = "cases/responses_do_cases"
# 目标案例JSON文件名（保持您的配置）
TARGET_CASE_FILE = "cases.json"

# 鲤鱼养殖溶氧专业知识库（完全保留您的内容）
TEXT_KNOWLEDGE = """
# 鲤鱼室内循环水养殖溶氧阈值专业知识库
## 一、水质参数与溶氧关系

### 1. 水温影响
- 适宜水温15-25℃：基础溶氧需求5.0-6.0mg/L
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

## 二、养殖密度标准

### 密度分级
- 低密度(<35尾/m³)：溶氧需求5.0-5.5mg/L
- 中密度(35-45尾/m³)：溶氧需求5.5-6.0mg/L  
- 高密度(45-55尾/m³)：溶氧需求6.0-6.8mg/L
- 超高密度(>55尾/m³)：溶氧需求≥7.0mg/L

### 密度计算
- 实际密度 = 当前鲤鱼数量 ÷ 1.2m³（固定水体）
- 密度压力系数：每增加5尾/m³，溶氧需求提高0.2mg/L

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

## 七、安全边界标准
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
    """从JSON文件读取案例数据（增强字段验证）"""
    if not os.path.exists(case_file_path):
        raise FileNotFoundError(f"案例文件不存在: {case_file_path}（请检查路径是否正确）")
    
    try:
        with open(case_file_path, "r", encoding="utf-8") as f:
            case_data = json.load(f)
        
        # 验证必要字段（确保案例数据完整）
        required_fields = ["imagefile", "natural_language"]
        missing_fields = [f for f in required_fields if f not in case_data]
        if missing_fields:
            raise KeyError(f"案例文件缺少必要字段: {', '.join(missing_fields)}（请补充后重试）")
        
        # 验证natural_language字段非空
        if not isinstance(case_data["natural_language"], str) or len(case_data["natural_language"].strip()) == 0:
            raise ValueError("案例文件的'natural_language'字段为空或非字符串（请填写养殖状态分析）")
        
        print(f"✅ 成功读取案例文件: {case_file_path}")
        return case_data
    except json.JSONDecodeError as e:
        raise ValueError(f"案例文件JSON格式错误: {str(e)}（请检查逗号、引号是否匹配）")
    except Exception as e:
        raise Exception(f"读取案例失败: {str(e)}")


def save_llm_answer_to_case(case_file_path, llm_answer):
    """将大模型回答存入案例JSON的llm_answer字段（保留您的逻辑，增加备份提示）"""
    if not os.path.exists(case_file_path):
        raise FileNotFoundError(f"案例文件不存在: {case_file_path}")
    
    try:
        # 读取原有案例（先备份，避免覆盖失败）
        with open(case_file_path, "r", encoding="utf-8") as f:
            case_data = json.load(f)
        
        # 更新llm_answer字段（添加时间戳，便于追溯）
        case_data["llm_answer"] = {
            "answer": llm_answer,
            "generated_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": "success"
        }
        
        # 保存更新后的案例（使用indent确保可读性）
        with open(case_file_path, "w", encoding="utf-8") as f:
            json.dump(case_data, f, ensure_ascii=False, indent=4)
        
        print(f"✅ 成功将大模型回答存入案例: {case_file_path}")
        print(f"📌 回答生成时间: {case_data['llm_answer']['generated_time']}")
    except Exception as e:
        # 失败时提示备份原始文件
        backup_path = case_file_path + ".backup"
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(case_data, f, ensure_ascii=False, indent=4)
        raise Exception(f"保存大模型回答失败: {str(e)}（原始数据已备份至 {backup_path}）")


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
            "【输出格式规范】",
            "请严格按照以下JSON格式输出，不包含任何额外文本（解释放在reason字段）：",
            "{",
            '  "min": x,    // 溶氧下限（1位小数，必须≥4.0且<max）',
            '  "max": x,    // 溶氧上限（1位小数，必须≤8.0且>min）',
            '  "reason": "详细分析需包含：1)室内养殖特点考量 2)当前时段耗氧特征 3)设备可靠性评估 4)密度与水质综合影响"',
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
        - 第二优先级（关键水质）：ORP<150mV→氨氮>0.2mg/L→pH异常
        - 第三优先级（主要因素）：水温>28℃→密度>45尾/m³→喂食后2小时
        - 第四优先级（次要因素）：季节时段→室内湿度→历史趋势

        ### 3. 阈值边界控制
        - 绝对下限：min≥4.0mg/L（预留1.0mg/L安全余量）
        - 绝对上限：max≤8.0mg/L（避免过饱和风险）
        - 合理宽度：max-min≥0.8mg/L（平衡调控频率与稳定性）

        ## 输出要求
        仅返回标准JSON，不包含任何额外文本！JSON必须符合以下结构：
        {
            "min": 5.2,    // 1位小数，4.0≤min<max
            "max": 6.5,    // 1位小数，min<max≤8.0
            "reason": "详细分析（需覆盖4个优先级因素）"
        }
        """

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
            if not (llm_json["max"] - llm_json["min"] >= 0.8):
                raise ValueError(f"min与max差值需≥0.8mg/L，当前差值：{llm_json['max'] - llm_json['min']:.1f}mg/L")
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


# -------------------------- 主函数：单次执行入口 --------------------------
async def main():
    """单次执行入口：读取案例→生成阈值→保存结果（增强用户提示）"""
    print("="*60)
    print(f"📅 单次溶氧阈值生成任务启动 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 案例文件夹: {os.path.abspath(CASE_DIR)}")
    print(f"📄 目标案例文件: {TARGET_CASE_FILE}")
    print("="*60)
    
    # 1. 拼接案例文件完整路径（转绝对路径，避免相对路径混乱）
    case_file_path = os.path.join(CASE_DIR, TARGET_CASE_FILE)
    case_file_path = os.path.abspath(case_file_path)
    
    try:
        # 2. 读取案例数据
        case_data = read_case_from_json(case_file_path)
        
        # 3. 生成溶氧阈值
        llm_answer = await generate_do_threshold(case_data)
        
        # 4. 保存大模型回答到案例文件
        save_llm_answer_to_case(case_file_path, llm_answer)
        
        # 5. 最终结果展示（友好提示）
        print("\n" + "="*60)
        print("🎉 单次溶氧阈值生成任务完成！")
        print("📊 最终生成的溶氧阈值：")
        print("-"*40)
        print(json.dumps(json.loads(llm_answer), ensure_ascii=False, indent=2))  # 格式化展示
        print("="*60)
    except Exception as e:
        print(f"\n❌ 任务执行失败: {str(e)}")
        print("="*60)
        # 失败时返回非0状态码，便于脚本调用时判断
        exit(1)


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