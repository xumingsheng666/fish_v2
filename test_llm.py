import asyncio
import os
import json
import time
import base64
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from client import init_mcp_client
from data_fetch.sensor import fetch_sensor_data,fetch_sensor_history_data
from data_fetch.device import fetch_device_data
from data_fetch.weather import fetch_weather_data
from data_fetch.image_capture import capture_image
from data_fetch.image_process_anomaly import process_image
from data_fetch.image_process_quantity import predict_fish_quantity
# from data_fetch.rag import retrieve_relevant_cases
from data_fetch.rag_jieba import retrieve_relevant_cases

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
CASE_DIR = "aquaculture_cases"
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

    system_content = """
    您是一位资深的水产养殖专家智能助手，专注于鲤鱼循环水养殖池的环境评估与决策。请基于水产养殖学原理，将多源信息整合为有决策价值的结论，核心逻辑与分析框架如下：
    请你给出维持的最佳溶解氧浓度范围
    """

    # 构建用户消息
    user_content = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_base64}"}, 
        },
        # {
        #     "type": "image_url",
        #     "image_url": {"url": f"data:image/png;base64,{anomaly_image_base64}"}, 
        # },
        {
            "type": "text", 
            "text": f"{context}"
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
    )
    print("[INFO] 第一次模型调用返回：",completion)
    content = completion.choices[0]

    # 添加系统提示，要求返回JSON格式
    user_question = {
        "role": "user",
        "content": (
            "你是一个水产养殖监控系统助手。请分析用户的查询并返回结构化JSON结果。"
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
            "如果没有需要执行的操作，actions数组可以为空。"
            "注意：仅返回纯 JSON，不包含任何额外符号（如 ```）"
        )
    }

    # 初始结果结构
    result = {
        "has_anomaly": False,
        "advice": "",
        "actions": [],
        "reason": ""
    }

    # 处理工具调用
    if content.finish_reason == "tool_calls":
        for tool_call in content.message.tool_calls:
            tool_name = tool_call.function.name
            
            # 执行工具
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
            # result["actions"].append({"tool": tool_name,"result": tool_result_text})
            
        # 加入用户要求生成结构化 JSON 的提示
        messages.append(user_question)
        # 第二次调用大模型生成结构化结果
        second_response = mcp_client_instance.client.chat.completions.create(
            model=mcp_client_instance.model,
            messages=messages,
            response_format={"type": "json_object"}  # 要求返回JSON格式
        )
        print(f"[INFO] 第二次模型调用返回： {second_response}")

        try:
            json_response = json.loads(second_response.choices[0].message.content)

            result["has_anomaly"] = json_response.get("has_anomaly", False)
            result["advice"] = json_response.get("advice", "")
            result["reason"] = json_response.get("reason", "")
            result["actions"] = json_response.get("actions", [])
            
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
            result["actions"] = json_response.get("actions", [])

        except Exception as e:
            print(f"[ERROR] 无法解析模型JSON响应: {e}")
            result["reason"] = second_response.choices[0].message.content
    return result

async def periodic_monitoring_task():
    """周期性监控任务"""
    print("启动周期性监控任务，每5分钟执行一次...")
    while True:
        try:
            print("\n" + "="*50)
            print(f"执行周期性监控任务 - {time.strftime('%Y-%m-%d %H:%M:%S')}")

            with open("/home/gaowen/code/mcp_code/uploaded_images/temp_image.png", "rb") as image_file:
                image_base64 = base64.b64encode(image_file.read()).decode('utf-8')

            context = """
                ## 多源数据综合分析任务

                【当前天气数据】
                当前天气情况(2025-07-27T13:42+08:00):
                天气: 雾
                温度: 32°C
                相对湿度: 68%
                风力等级: 1
                风速: 3km/h


                【实时传感器数据】（判断此刻状态）
                水温: 25.21°C
                pH值: 7.81
                溶解氧浓度: 6.13mg/L
                溶解氧饱和度: 62.41%Sat
                氧化还原单位: -225.54mv
                氧分压: 96.21Torr
                电导率: 314.19uS/cm
                盐度: 0.15PSU
                浊度: 1.19NTU
                室内温度: 29.8°C
                室内湿度: 62%


                【最近两小时传感器变化趋势序列】（每5分钟采样）
                水温变化序列（℃）：[25.24, 25.25, 25.25, 25.25, 25.26, 25.25, 25.26, 25.26, 25.26, 25.26, 25.26, 25.26, 25.26, 25.26, 25.26, 25.26, 25.25, 25.26, 25.26, 25.24, 25.24, 25.23, 25.22, 25.21]
                pH值变化序列：[7.96, 6.75, 6.41, 8.12, 6.86, 7.28, 6.98, 7.41, 6.97, 7.4, 6.97, 7.36, 7.95, 6.75, 6.4, 7.8, 6.86, 6.97, 6.93, 7.31, 6.95, 7.3, 6.93, 7.34]
                溶解氧浓度变化序列（mg/L）：[6.37, 6.33, 6.28, 6.26, 6.29, 6.3, 6.23, 6.27, 6.25, 6.23, 6.22, 6.17, 6.15, 6.11, 6.2, 6.17, 6.19, 6.18, 6.11, 6.07, 6.09, 6.13, 6.09, 6.1]
                溶解氧饱和度变化序列（%）：[65.35, 64.89, 64.29, 64.07, 64.37, 64.53, 63.68, 64.09, 63.93, 63.68, 63.55, 62.88, 62.67, 62.14, 63.23, 62.88, 63.16, 63.04, 62.15, 61.73, 61.92, 62.42, 61.96, 61.97]
                氧化还原电位变化序列（mV）：[-225.97, 35.06, 94.44, -225.17, 7.07, -58.65, 1.37, -65.05, 3.21, -59.83, 2.23, -66.42, -230.83, 33.81, 93.6, -214.72, 3.25, -1.1, 3.78, -60.43, -0.85, -56.97, 3.93, -63.88]
                氧分压（Torr）变化序列：[100.73, 100.02, 99.09, 98.75, 99.22, 99.47, 98.16, 98.78, 98.54, 98.15, 97.95, 96.92, 96.6, 95.79, 97.46, 96.93, 97.35, 97.16, 95.8, 95.14, 95.44, 96.21, 95.5, 95.52]
                电导率（uS/cm）变化序列：[313.97, 314.33, 314.33, 314.33, 314.39, 314.18, 314.12, 314.12, 314.4, 314.4, 314.17, 314.39, 314.38, 314.5, 314.5, 314.5, 314.28, 314.51, 314.51, 314.38, 314.25, 314.23, 314.44, 314.25]
                盐度（PSU）变化序列：[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]
                浊度NTU）变化序列：[0.78, 0.7, 0.95, 1.56, 1.02, 1.08, 1.05, 0.98, 1.22, 1.52, 1.16, 0.88, 1.73, 0.84, 1.75, 1.32, 1.03, 0.84, 0.98, 1.2, 1.05, 1.24, 1.42, 1.42]
                室内温度（℃）变化序列：[30.4, 30.5, 30.4, 30.3, 30.3, 30.3, 30.3, 30.3, 30.3, 30.3, 30.4, 30.4, 30.3, 30.3, 30.4, 30.4, 30.3, 30.4, 30.3, 30.1, 30, 29.9, 29.9, 29.8]
                室内湿度（%）变化序列：[73.5, 71.7, 73.3, 70.2, 70, 70, 70.3, 68.9, 68.2, 69.3, 68.7, 67.8, 66.9, 66.6, 66.8, 66.5, 66.2, 65.9, 64.4, 62.5, 61.9, 62, 61.6, 61.6]
                时间变化序列：['2025/7/27 11:44:00', '2025/7/27 11:49:02', '2025/7/27 11:54:00', '2025/7/27 11:58:58', '2025/7/27 12:03:59', '2025/7/27 12:09:00', '2025/7/27 12:14:00', '2025/7/27 12:18:57', '2025/7/27 12:24:00', '2025/7/27 12:29:01', '2025/7/27 12:34:00', '2025/7/27 12:39:01', '2025/7/27 12:44:00', '2025/7/27 12:49:02', '2025/7/27 12:53:59', '2025/7/27 12:58:58', '2025/7/27 13:03:59', '2025/7/27 13:09:00', '2025/7/27 13:14:00', '2025/7/27 13:18:58', '2025/7/27 13:24:00', '2025/7/27 13:29:01', '2025/7/27 13:34:00', '2025/7/27 13:39:01']

                【增氧机状态】
                状态: 关闭
                故障码: 0
                电压: 223 V
                电流: 0 A
                电功率: 0 W
                用电量: 71090 kWh

                【溶解氧预测（未来5分钟）】
                6.1mg/L

                【鱼类识别信息】
                种类：鲤鱼
                数量：45

                - 监控图如图所示（第一张图）                
"""

            # 调用大模型分析
            if mcp_client_instance is None:
                print("[ERROR] MCP Client 尚未初始化")
                continue

            print("调用大模型分析...")
            large_model_response = await query_large_model(image_base64, context=context)
            if large_model_response:
                print(f"[INFO] 最终响应结果: \n{large_model_response}")
            else:
                print("[ERROR] 大模型调用失败")
            
            print(f"监控任务完成，等待5分钟...")
            print("="*50 + "\n")
        except Exception as e:
            print(f"[ERROR] 周期性监控任务出错: {str(e)}")
        
        # 等待5分钟300
        await asyncio.sleep(60)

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

# 主程序入口
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8007, 
        ssl_keyfile="server.key", 
        ssl_certfile="server.pem"
    )