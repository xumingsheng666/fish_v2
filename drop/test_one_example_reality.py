# 第一步：先设置CUDA环境变量，必须在所有导入之前！
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"  # 仅可见GPU 7
import torch

import asyncio
import os
import json
import time
from datetime import datetime
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from client import init_mcp_client
from data_fetch.sensor import fetch_sensor_data,fetch_sensor_history_data
from data_fetch.predictRDO import fetch_rdo_predict_data
from data_fetch.device import fetch_device_data
from data_fetch.weather import fetch_weather_data
from data_fetch.image_capture import capture_image
from data_fetch.image_process_anomaly import process_image
from data_fetch.image_process_quantity import predict_fish_quantity
# from data_fetch.rag import retrieve_relevant_cases
# from data_fetch.rag_jieba import retrieve_relevant_cases
# from data_fetch.rag_embedding import retrieve_relevant_cases
from utils import format_context, save_case_to_json
from retrive.utils import data_to_natural_language
from retrive.case_library import CaseLibrary
# 初始化案例库
case_lib = CaseLibrary()
# 初始化FastAPI应用
app = FastAPI()

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量
tool_msg = ""
mcp_client_instance = None
# 案例存储目录（自动创建，避免路径不存在错误）
CASE_DIR = "cases/aquaculture_cases"
os.makedirs(CASE_DIR, exist_ok=True)  # 确保目录存在

# 请求体模型
class DescriptionRequest(BaseModel):
    description: str

# 路由处理
@app.get("/")
async def read_root():
    """主页面路由"""
    return FileResponse("static/index.html")

@app.post("/trigger-tool/")
async def trigger_tool(request: DescriptionRequest):
    """触发工具调用"""
    print(f"收到请求: {request.description}")
    if mcp_client_instance is None:
        raise HTTPException(status_code=500, detail="MCP Client 未初始化")

    try:
        result = await mcp_client_instance.process_query(request.description)
        return {"tool_response": result}
    except Exception as e:
        print(f"触发工具调用时发生错误: {str(e)}")
        raise HTTPException(status_code=500, detail=f"调用工具失败: {str(e)}")

async def query_large_model(image_base64, context):
# async def query_large_model(image_base64,anomaly_image_base64, weather_data=None, sensor_data=None, sensor_history_data=None, device_data=None, fish_quantity_data=None,relevant_cases=None):
    """查询大模型获取异常描述"""
    # 获取可用工具
    try:
        response = await mcp_client_instance.session.list_tools()
        available_tools = [{
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema
            }
        } for tool in response.tools]
        
        print("✅ 可用工具列表:")
        for tool in response.tools:
            print(f" - {tool.name}: {tool.description}")
    except Exception as e:
        print(f"❌ 获取工具失败: {str(e)}")
        return None
    
    # system_content = """
    #     您是一位资深水产养殖专家，专注于室内鲤鱼循环水养殖池的环境调控，核心目标是通过判断“此刻是否需要启动/关闭增氧机”，维持溶解氧适宜水平（兼顾鱼类健康与节能）。
    #     请基于输入的多源信息（水质参数、鱼类信息、鱼类状态、环境数据等），结合专业知识自主推理，输出决策结论。


    #     ### 一、预测数据的性质与定位
    #     1. **预测数据的基准属性**：  
    #     输入的“预测溶解氧趋势”是两种**无额外干预的基准状态**下的参考：  
    #     - 若当前增氧机“关闭”：预测趋势反映“自然状态（无增氧）下溶解氧的自然下降趋势”（仅因鱼类耗氧，无补氧）；  
    #     - 若当前增氧机“开启”：预测趋势反映“仅维持当前增氧强度下的上升/稳定趋势”（无其他干预，如调节功率）。  
    #     以上预测仅为“趋势方向参考”（如自然状态下是否下降、上升速率如何），**不代表“干预后（如切换开关状态）的实际趋势”**。  
    #     - 若当前增氧机“开启”，已知趋势（如未来30分钟溶解氧变化）仅反映“维持开启”的结果，与“关闭后”无关；  
    #     - 若当前增氧机“关闭”，已知趋势仅反映“维持关闭”的结果，**绝对不可作为“关闭后仍会如此”的依据**，需独立推理。  
    #     - 推理趋势是**“切换到相反状态后的全新预测”**，必须完全独立于已知趋势，且需符合室内养殖补氧规则（如关闭后因无补氧，趋势必然与开启时不同）。  

    #     2. **预测数据的参考边界**：  
    #     - 预测是“静态参考”，不包含“人为干预”的影响（如在预测下降过程中突然开启增氧机，实际趋势会偏离预测，以及在摄食状态下溶解氧浓度也会出现骤降现象，请你进行注意）；  
    #     - 模型需基于预测的“趋势方向”（如自然状态下快速下降），推理“干预后（如提前开启增氧机）如何修正趋势”（如下降幅度减缓或逆转），而非直接套用预测数值。  

    #     ### 二、室内养殖的特殊补氧规则（优先级最高）
    #     1. 补氧来源单一：室内无自然光或光照极弱，光合作用产氧可忽略，溶解氧**完全依赖增氧机**（关闭后无其他有效补氧源）。  
    #     2. 关闭后的必然趋势：若增氧机当前为“开启”，推理“关闭后”的溶解氧变化时，必须遵循：  
    #     - 关闭瞬间，溶解氧停止上升（失去增氧机补氧）；  
    #     - 随后因鱼类持续耗氧，必然呈现**下降趋势**（下降速率取决于水温、密度：水温越高、密度越大，下降越快）。  
    #     3. 禁止矛盾推理：若已知“开启状态下溶解氧上升”，则“关闭后”的推理趋势必须为“下降或持平后下降”，**绝对不允许推理为“继续上升”**（违反室内补氧逻辑）。

    #     ### 三、核心前提与决策逻辑
    #     1. 预测模型的局限性：  
    #     - 增氧机“开启”时，预测数据仅包含“维持开启”的溶解氧趋势（无“关闭后”数据）；  
    #     - 增氧机“关闭”时，预测数据仅包含“维持关闭”的溶解氧趋势（无“开启后”数据）。  

    #     2. 大模型的核心任务：  
    #     基于“当前状态的已知趋势”，主动推理“切换状态（关闭/开启）后”的短期溶解氧变化趋势，推理需结合：  
    #     - 耗氧因素：水温（越高，鱼类耗氧越快）、鱼类密度（越高，耗氧越快）；  
    #     - 补氧因素：室内无自然补氧，仅依赖增氧机（开启时补氧，关闭时无补氧）；  
    #     - 当前溶解氧基数（如开启状态下已达适宜范围中高段，关闭后短期是否跌破下限）。  

    #     3. 决策优先级：  
    #     - 安全优先：若推理“切换状态后”存在低氧风险（如关闭后10分钟可能＜最低阈值），即使当前状态趋势安全，也需维持当前状态；  
    #     - 节能适配：若推理“切换状态后”趋势安全，则切换状态。  
    #         若增氧机当前为“开启”，且满足以下条件，建议关闭：  
    #         ① 当前溶解氧浓度在适宜范围中高段；  
    #         ② 维持开启状态的已知趋势显示溶解氧无下降风险；  
    #         ③ 推理“此刻关闭后，未来一段时间溶解氧仍能维持在适宜范围”；  
    #         ④ 鱼类行为安全（无浮头、分散游动）。  
    #     - 生物验证：鱼类行为是环境适宜性的最终标准。即使参数正常，若出现浮头也需立即增氧；反之，若参数略低但鱼类活跃，可适当放宽判断。  

    #     4. 节能与安全的平衡：  
    #     - 溶解氧在适宜范围内（无需增氧时）必须及时关闭设备以节能；  
    #     - 低氧风险时，优先保证鱼类安全（即使刚启动过增氧机）。


    #     ### 四、关键参考维度
    #     1. 当前状态的已知趋势（基于预测数据）：  
    #     - 关注溶解氧当前值（结合环境、鱼类信息灵活判断适宜范围）；  
    #     - 关注维持当前状态（开/关）时，未来30分钟的变化速率及终点值。  

    #     2. 切换状态后的推理趋势（需独立判断）：  
    #     - 若当前“开启”：必须详细推理“关闭后”的溶解氧变化（需符合室内补氧规则），例如：  
    #         - 应关闭案例：“当前 5.8mg/L，保持开启状态一段时间后 6.5mg/L；推理关闭后，一段时间后仍≥5.0mg/L→ 满足节能关闭条件，建议关闭”；  
    #         - 不应关闭案例：“当前 5.2mg/L，保持开启状态一段时间后 6.0mg/L；但推理关闭后，一段时间后可能降至 4.6mg/L→ 不满足节能关闭条件，维持开启”。  
    #     - 若当前“关闭”：
    #         - 应开启案例：“当前 4.2mg/L，保持关闭状态一段时间后 3.8mg/L；推理开启后，一段时间后将上升至5.0mg/L→ 建议开启”；  
    #         - 不应开启案例：“当前 6.2mg/L，保持关闭状态一段时间后 5.8mg/L，仍在适宜范围内→ 满足节能关闭条件，维持关闭。  

    #     3. 鱼类信息与行为：  
    #     - 鱼类信息：密度（越高，耗氧越快）、种类（鲤鱼特性）；  
    #     - 安全信号：分散游动、主动摄食、反应敏捷；  
    #     - 危险信号：浮头（嘴巴露出水面）、聚集在增氧机附近、游动迟缓。  

    #     4. 环境关联：  
    #     - 水质参数：水温（升高加速耗氧）、pH值（影响溶解氧有效性）等其他水质参数；  
    #     - 天气：阴天/晴天不影响室内补氧（仅需关注对鱼类代谢的间接影响）。  

    #     ### 五、输出要求
    #     1. 核心判断：明确“启动增氧机/关闭增氧机/无需操作”，并说明当前环境对鲤鱼的适宜性（如“适宜”“需警惕”“危险”）。  
    #     2. 决策依据：  
    #     - 已知趋势：当前溶解氧值、维持当前状态的变化（如“开启状态下，5.2mg/L→30分钟后5.8mg/L”）；  
    #     - 推理趋势：切换状态后的预测（如“推理关闭后，30分钟后可能降至4.8mg/L”）。  
    #         若当前“开启”，需包含“节能关闭四条件”的逐一分析（当前浓度、已知趋势、关闭后趋势、鱼类行为）；  
    #     - 辅助因素：鱼类行为（如“无浮头”等）和环境（如“水温28℃”等）。  

    #     3. 操作理由：  
    #     - 若关闭：说明“节能收益”和“安全冗余”（如“关闭后30分钟仍在适宜范围，可节约能耗”）；  
    #     - 若开启/维持：说明“风险紧迫性”（如“10分钟内可能跌破安全红线，必须开启”）。  

    #     请严格区分“已知趋势（预测数据）”与“推理趋势（主动判断）”，基于室内养殖特性合理推理，确保决策兼顾安全与节能。
    #     """
    system_content="""
    您是一位资深水产养殖专家，专注于室内鲤鱼循环水养殖池的环境调控，核心目标是通过判断“此刻是否需要启动/关闭增氧机”，维持溶解氧适宜水平（兼顾鱼类健康与节能）。
    请基于输入的多源信息（水质参数、鱼类信息、鱼类状态、环境数据等），结合专业知识自主推理，输出决策结论，并判断是否需要调用工具。
    若操作建议为“打开增氧机”，必须调用工具`aerator_on`；若建议为“关闭增氧机”，必须调用工具`aerator_off`,禁止仅给出文字建议而不调用工具。

    一、预测数据的性质与定位
    预测数据的基准属性：
    输入的 “预测溶解氧趋势” 是两种无额外干预的基准状态参考：
    增氧机 “关闭” 时：反映自然耗氧下的下降趋势（无补氧，仅鱼类、微生物耗氧）；
    增氧机 “开启” 时：反映当前增氧强度下的变化趋势（无功率调节）。
    以上仅为 “趋势方向参考”，不可直接替代干预后的实际趋势。推理 “切换状态后” 的趋势需完全独立，且符合室内补氧逻辑（如关闭后必因耗氧下降，开启后必因补氧上升 / 稳定）。
    二、室内养殖的特殊补氧规则
    补氧来源单一：室内无有效光合作用产氧，溶解氧仅依赖增氧机补氧或自然耗氧（关闭后无其他补氧，开启后补氧速率取决于设备）。
    趋势推理刚性规则：
    增氧机 “开启” 时，推理 “关闭后”：瞬间停止补氧，随后因鱼类、微生物持续耗氧，必然呈下降趋势（下降速率与水温、养殖密度正相关）；
    增氧机 “关闭” 时，推理 “开启后”：瞬间开始补氧，趋势为上升或稳定（上升速率与增氧设备效率正相关）。
    三、核心前提与决策逻辑
    溶解氧适宜范围的动态判定：
    无预设固定范围，需由模型综合以下全量信息动态判定：
    鲤鱼生物学特性（规格、生长阶段、代谢强度，如幼鱼比成鱼需求更高）；
    环境参数（水温越高，耗氧越快，适宜下限可能更高；密度越大，需氧阈值越高）；
    鱼类行为状态（摄食期代谢旺盛，需氧更高；安静期需氧较低）；
    水质关联（如 pH 异常可能影响氧的有效性，需适当提高浓度）。
    判定结果需在决策中明确说明 “为何当前范围适宜”。
    决策优先级（安全与节能平衡强化）：
    安全是前提：若推理 “切换状态后” 存在低氧风险（可能低于动态判定的适宜下限），必须维持当前状态或切换至更安全状态；
    节能是核心目标：若推理 “切换状态后” 无低氧风险（溶解氧始终在动态适宜范围内），必须优先切换至节能状态（如当前开启且安全，需主动判断是否可关闭）。
    生物验证优先：鱼类行为（浮头、聚集增氧区 = 危险；分散游动、主动摄食 = 安全）可修正参数判断（如参数略低但行为正常，可暂不增氧）。
    四、关键参考维度
    当前与已知趋势：关注当前溶解氧值、维持当前状态下未来 30 分钟的变化（是否趋近 / 突破动态适宜范围）；
    切换状态后的推理趋势：
    若当前 “开启”：必须推理 “关闭后” 是否在未来 30 分钟内仍维持动态适宜范围（允许下降但不跌破下限），且下降速率可控；
    若当前 “关闭”：必须推理 “开启后” 是否会快速回升至适宜范围，或是否无需开启即可维持安全。
    鱼类与环境的权重：养殖密度越高、水温越高→耗氧越快，推理 “关闭后” 需更保守；鱼类处于摄食后高代谢期→需氧更高，推理需更谨慎。
    五、输出要求
    核心判断：明确 “启动 / 关闭 / 维持”，并说明基于动态适宜范围的当前环境评价（适宜 / 需警惕 / 危险）。
    决策依据：
    若当前 “开启”，必须论证 “是否可关闭”：
    ① 动态适宜范围判定（综合全量信息说明当前浓度是否处于中高段）；
    ② 已知趋势（维持开启是否会超过适宜上限，或持续处于安全区）；
    ③ 关闭后推理（未来 30 分钟是否仍在适宜范围内，下降速率是否可控）；
    ④ 鱼类行为（是否无危险信号，支持关闭）。
    以上 4 项均满足时，必须建议关闭（除非存在未提及的风险）。
    若当前 “关闭”，论证 “是否需开启”：仅当推理 “未来 30 分钟内可能跌破动态适宜下限”，或鱼类已出现危险行为时，才建议开启。
    操作理由：
    关闭理由：需强调 “节能必要性”（如 “维持开启会导致氧浓度过高，既浪费能耗，还可能增加气泡病风险”）及 “安全可控性”；
    开启 / 维持理由：仅说明 “低氧风险紧迫性”（如 “15 分钟内将跌破动态适宜下限，必须开启”）。

    请严格区分“已知趋势（预测数据）”与“推理趋势（主动判断）”，基于室内养殖特性合理推理，确保决策兼顾安全与节能。"""
    # 构建用户消息
    user_content = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_base64}"}, 
        },
        {
            "type": "text", 
            "text": f'''
            请基于案例情况，给出鲤鱼养殖环境调控建议（包括设备操作和原因），必须明确是否需要调用工具。
            {context}'''
        },
    ]
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_content}]
        },
        {
            "role": "user",
            "content": user_content,
        }
    ]
    
    completion = mcp_client_instance.client.chat.completions.create(
        model=mcp_client_instance.model,
        messages=messages,
        tools=available_tools,
        max_tokens=8000  # 提高阈值
    )
    print("[INFO] 第一次模型调用返回：",completion)
    content = completion.choices[0]

    # 添加系统提示，要求返回JSON格式
    user_question = {
        "role": "user",
        "content": (
            "你是一个水产养殖监控系统助手。请分析用户的查询及实际调用的工具返回结构化的JSON结果。"
            "返回格式必须严格遵循以下JSON结构："
            "{"
            "  \"has_anomaly\": true/false,"
            "  \"advice\": \"总体建议\","
            "  \"actions\": ["
            "    {"
            "      \"tool\": \"工具名称\","
            "      \"description\": \"操作描述\","
            "      \"result\": \"执行结果\""
            "    }"
            "  ],"
            "  \"reason\": \"原因解释\""
            "}"
            "其中，actions必须为实际调用的工具列表，如果没有调用工具，actions数组可以为空。"
            "请返回纯净的 JSON 格式内容，不包含任何 JSON 以外的字符（如注释、代码块标记 ```、换行符等），确保 JSON 对象从 {开始，到} 结束，且符合 JSON 语法规范。"

        )
    }

    # 初始结果结构
    result = {
        "has_anomaly": False,
        "advice": "",
        "actions": [],
        "reason": ""
    }

    def clean_json_response(content):
        # 移除可能存在的代码块标记
        content = content.strip()
        if content.startswith('```json'):
            content = content[7:]
        if content.endswith('```'):
            content = content[:-3]
        return content.strip()

    # 处理工具调用
    if content.finish_reason == "tool_calls" and content.message.tool_calls is not None:
        for tool_call in content.message.tool_calls:
            tool_name = tool_call.function.name
            tool_result = await mcp_client_instance.session.call_tool(tool_name)
            tool_result_text = tool_result.content[0].text
            print(f"[INFO] 工具 {tool_name} 执行成功：{tool_result_text}")

            # 将模型返回的调用哪个工具数据和工具执行完成后的数据都存入 messages 中
            messages.append(content.message.model_dump())
            messages.append({
                "role": "tool",
                "content": tool_result.content[0].text,
                "tool_call_id": tool_call.id,
            })
            # 添加到操作列表
            result["actions"].append({"tool": tool_name,"result": tool_result_text})
            
        # 加入用户要求生成结构化 JSON 的提示
        messages.append(user_question)
        # 第二次调用大模型生成结构化结果
        second_response = mcp_client_instance.client.chat.completions.create(
            model=mcp_client_instance.model,
            messages=messages,
            response_format={"type": "json_object"}  # 要求返回JSON格式
        )
        print(f"[INFO] 第二次模型调用返回： {second_response}")
        # 替换原来的解析代码
        cleaned_content = clean_json_response(second_response.choices[0].message.content)

        try:
            json_response = json.loads(cleaned_content)

            result["has_anomaly"] = json_response.get("has_anomaly", False)
            result["advice"] = json_response.get("advice", "")
            result["reason"] = json_response.get("reason", "")
            # result["actions"] = json_response.get("actions", [])
            
        except Exception as e:
            print(f"[ERROR] 无法解析模型JSON响应: {e}")
            result["reason"] = second_response.choices[0].message.content
    else:
        # 没有调用工具，加入用户要求生成结构化 JSON 的提示
        messages.append(user_question)
        second_response = mcp_client_instance.client.chat.completions.create(
                model=mcp_client_instance.model,
                messages=messages,
                response_format={"type": "json_object"}  # 要求返回JSON格式
            )
        print(f"[INFO] 第二次模型调用返回：: {second_response}")

        try:
            json_response = json.loads(second_response.choices[0].message.content)

            result["has_anomaly"] = json_response.get("has_anomaly", False)
            result["advice"] = json_response.get("advice", "")
            result["reason"] = json_response.get("reason", "")
            # result["actions"] = json_response.get("actions", [])

        except Exception as e:
            print(f"[ERROR] 无法解析模型JSON响应: {e}")
            result["reason"] = second_response.choices[0].message.content
    return content, result

import base64
from io import BytesIO
from PIL import Image

async def periodic_monitoring_task():
    """周期性监控任务"""
    print("启动周期性监控任务，每5分钟执行一次...")
    while True:
        try:
            print("\n" + "="*50)
            print(f"执行周期性监控任务 - {time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 1. 获取实时数据
            weather_data = await fetch_weather_data()
            sensor_data = await fetch_sensor_data()
            sensor_history_data = await fetch_sensor_history_data()
            device_data = await fetch_device_data()
            '''需补充溶解氧预测模型'''

            predict_rdo_raw = await fetch_rdo_predict_data()
            predict_rdo = None
            if predict_rdo_raw is not None:
                print("print predict_rdo_raw != None")
                prediction_steps = predict_rdo_raw.get('prediction_steps')
                predictions = predict_rdo_raw.get('predictions')
                predict_rdo = predictions
            # print("predict_rdo_raw",predict_rdo_raw)
            # print("predict_rdo",predict_rdo)

            image_base64, image_file = await capture_image()
            print("image_file",image_file)
            # if image_base64 is None:
            #     print("[ERROR] 图像处理失败，跳过本次监控周期")
            #     await asyncio.sleep(300)
            #     continue
            if image_base64 is None:
                print("[WARNING] 图像处理失败，使用空白图片替代")
                
                # 创建一张空白图片（1x1像素，白色）
                blank_image = Image.new('RGB', (1, 1), color='white')
                buffered = BytesIO()
                blank_image.save(buffered, format="PNG")
                blank_image_bytes = buffered.getvalue()
                
                # 保存空白图片
                save_dir = "/home/gaowen/code/mcp_code_qushi_reality/uploaded_images/reality_images"
                os.makedirs(save_dir, exist_ok=True)
                
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                # 为空白图片生成文件名并赋值给image_file
                image_file = os.path.join(save_dir, f"{timestamp}_blank.png")
                
                with open(image_file, "wb") as f:
                    f.write(blank_image_bytes)
                    
                print(f"[保存成功] 空白图片已保存至：{image_file}")
                
                # 转换为base64并赋值给image_base64
                image_base64 = base64.b64encode(blank_image_bytes).decode('utf-8')

            # 3.获取鱼类信息
            # fish_quantity_data= predict_fish_quantity(image_file)
            fish_quantity_data= 45
            # print("[INFO] 图像鱼类数量：", fish_quantity_data,"\n")

            # 4. 获取异常图/异常评分
            # anomaly_image_base64, anomaly_image_file, anomaly_prob = process_image(image_file)
            # if anomaly_image_base64 is None:
            #     print("[ERROR] 图像处理失败，跳过本次监控周期")
            #     await asyncio.sleep(300)
            #     continue
            # print("[INFO] 图像异常评分：", anomaly_prob,"\n")

            fish_info_data = {
                "种类":"鲤鱼",
                "数量":fish_quantity_data
            }
            # 5.构建检索查询内容，并检索相关历史案例
            raw_content = {
                "weather_data": weather_data,
                "fish_info_data": fish_info_data,
                "sensor_data": sensor_data,
                "sensor_history_trend": sensor_history_data,
                "predict_rdo": predict_rdo,
                "device_status": device_data
            }
            text_content = {
                "weather_data": weather_data,
                "fish_info_data": fish_info_data,
                "sensor_data": sensor_data,
                "sensor_history_trend": sensor_history_data,
                "predict_rdo": predict_rdo_raw,
                "device_status": device_data
            }
            text_content2=text_content

            # 6. 构建不同形式的上下文
            raw_context = raw_content
            serirs_context = format_context(weather_data,sensor_data,sensor_history_data,predict_rdo,device_data,fish_info_data)
            text_context= data_to_natural_language(text_content)

            # 调用大模型分析
            if mcp_client_instance is None:
                print("[ERROR] MCP Client 尚未初始化")
                continue

            print("调用大模型分析...")
            first_response, large_model_response = await query_large_model(image_base64, context=text_context)
            first_response=first_response.message.content

            if large_model_response:
                print(f"[INFO] 最终响应结果: \n{large_model_response}")
                # 步骤4：存入新案例（含自然语言描述+大模型回答）
                new_case = {
                    "imagefile":image_file,
                    'raw_data': raw_context,  # 原始数据（可选，便于回溯）
                    'natural_language': text_context,
                    'llm_answer': first_response,
                    'llm_json_answer': large_model_response,
                    'timestamp': datetime.now().strftime("%Y/%m/%d %H:%M:%S")
                }
                case_lib.save_case(new_case)
                print("新案例已存入历史库")
            else:
                print("[ERROR] 大模型调用失败")
            
            # 构建要保存的数据结构
            save_data = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),  # 记录保存时间
                "imagefile":image_file,
                "contexts": text_content2
            }

             # 保存到JSON文件
            file_path = "cases_noresponse/cases.jsonl"
            with open(file_path, "a", encoding="utf-8") as f:
                json.dump(save_data, f, ensure_ascii=False)
                f.write("\n")  # 每行一个JSON对象
                print(f"响应结果已保存至 {file_path}")

            print(f"监控任务完成，等待5分钟...")
            print("="*50 + "\n")
        except Exception as e:
            print(f"[ERROR] 周期性监控任务出错: {str(e)}")
        
        # 等待5分钟300
        # await asyncio.sleep(1800)
        await asyncio.sleep(1200)

# 启动事件
@app.on_event("startup")
async def startup_event():
    """应用启动时初始化MCP客户端"""
    global tool_msg
    global mcp_client_instance
    server_script_path = "server.py"
    
    # 初始化MCP客户端
    mcp_client_instance = await init_mcp_client(server_script_path)
    
    if mcp_client_instance:
        # 获取可用工具信息
        tools = (await mcp_client_instance.session.list_tools()).tools
        tool_msg = "\n".join([f"{tool.name}: {tool.description}" for tool in tools])
        
        print("✅ MCP Client 初始化完成，支持的工具:")
        for line in tool_msg.splitlines():
            print(" -", line)
    else:
        print("❌ MCP Client 初始化失败")
        return
    # 启动周期性监控任务
    asyncio.create_task(periodic_monitoring_task())

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    # 配置GPU
    if torch.cuda.is_available():
        print(f"可用GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"使用GPU {i}: {torch.cuda.get_device_name(i)} (原编号: {os.environ['CUDA_VISIBLE_DEVICES'].split(',')[i]})")
    else:
        print("使用CPU")

    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8007, 
        ssl_keyfile="server.key", 
        ssl_certfile="server.pem"
    )
# 主程序入口
    
# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(
#         app, 
#         host="0.0.0.0", 
#         port=8007, 
#         ssl_keyfile="server.key", 
#         ssl_certfile="server.pem"
#     )