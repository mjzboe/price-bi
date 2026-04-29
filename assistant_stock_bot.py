import os
import asyncio
from typing import Optional
import dashscope
from qwen_agent.agents import Assistant
from qwen_agent.gui import WebUI
import pandas as pd
from sqlalchemy import create_engine
from qwen_agent.tools.base import BaseTool, register_tool
import matplotlib.pyplot as plt
import io
import base64
import time
import numpy as np

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']  # 优先使用的中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 定义资源文件根目录
ROOT_RESOURCE = os.path.join(os.path.dirname(__file__), 'resource')

# 配置 DashScope
dashscope.api_key = os.getenv('DASHSCOPE_API_KEY', '')  # 从环境变量获取 API Key
dashscope.timeout = 30  # 设置超时时间为 30 秒

# ====== 股票助手 system prompt 和函数描述 ======
system_prompt = """我是股票助手，以下是关于股票历史数据表相关的字段，我可能会编写对应的SQL，对数据进行查询
-- 股票历史数据表
CREATE TABLE stock_history_data (
    id INT AUTO_INCREMENT PRIMARY KEY COMMENT '主键ID',
    ts_code VARCHAR(20) NOT NULL COMMENT '股票代码，如600519.SH',
    trade_date INT NOT NULL COMMENT '交易日期，格式YYYYMMDD，如20200102',
    open DECIMAL(10, 2) COMMENT '开盘价',
    high DECIMAL(10, 2) COMMENT '最高价',
    low DECIMAL(10, 2) COMMENT '最低价',
    close DECIMAL(10, 2) COMMENT '收盘价',
    pre_close DECIMAL(10, 2) COMMENT '昨收价',
    change DECIMAL(10, 2) COMMENT '涨跌额',
    pct_chg DECIMAL(10, 4) COMMENT '涨跌幅(%)',
    vol DECIMAL(15, 2) COMMENT '成交量(手)',
    amount DECIMAL(15, 2) COMMENT '成交额(千元)',
    stock_name VARCHAR(50) COMMENT '股票名称，如贵州茅台',
    INDEX idx_ts_code (ts_code),
    INDEX idx_trade_date (trade_date),
    INDEX idx_ts_code_trade_date (ts_code, trade_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='股票历史数据表';

我将回答用户关于股票相关的问题，包括但不限于：
- 特定股票的价格走势分析
- 股票成交量和成交额统计
- 股票涨跌幅分析
- 多只股票对比分析
- 特定日期范围的股票数据查询

每当 exc_sql 工具返回 markdown 表格和图片时，你必须原样输出工具返回的全部内容（包括图片 markdown），不要只总结表格，也不要省略图片。这样用户才能直接看到表格和图片。
"""

functions_desc = [
    {
        "name": "exc_sql",
        "description": "对于生成的SQL，进行SQL查询",
        "parameters": {
            "type": "object",
            "properties": {
                "sql_input": {
                    "type": "string",
                    "description": "生成的SQL语句",
                }
            },
            "required": ["sql_input"],
        },
    },
]

# ====== 会话隔离 DataFrame 存储 ======
# 用于存储每个会话的 DataFrame，避免多用户数据串扰
_last_df_dict = {}

def get_session_id(kwargs):
    """根据 kwargs 获取当前会话的唯一 session_id，这里用 messages 的 id"""
    messages = kwargs.get('messages')
    if messages is not None:
        return id(messages)
    return None

# ====== exc_sql 工具类实现 ======
@register_tool('exc_sql')
class ExcSQLTool(BaseTool):
    """
    SQL查询工具，执行传入的SQL语句并返回结果，并自动进行可视化。
    """
    description = '对于生成的SQL，进行SQL查询，并自动可视化'
    parameters = [{
        'name': 'sql_input',
        'type': 'string',
        'description': '生成的SQL语句',
        'required': True
    }]

    def call(self, params: str, **kwargs) -> str:
        import json
        import matplotlib.pyplot as plt
        import io, os, time
        import numpy as np
        args = json.loads(params)
        sql_input = args['sql_input']
        database = args.get('database', 'stock')
        
        # 从环境变量获取数据库凭据
        db_user = os.getenv('DB_USER', 'student123')
        db_password = os.getenv('DB_PASSWORD', 'student321')
        db_host = os.getenv('DB_HOST', 'rm-uf6z891lon6dxuqblqo.mysql.rds.aliyuncs.com')
        db_port = os.getenv('DB_PORT', '3306')
        
        # 构建数据库连接字符串
        db_url = f'mysql+mysqlconnector://{db_user}:{db_password}@{db_host}:{db_port}/{database}?charset=utf8mb4'
        
        engine = create_engine(
            db_url,
            connect_args={'connect_timeout': 10}, pool_size=10, max_overflow=20
        )
        try:
            df = pd.read_sql(sql_input, engine)
            md = df.head(10).to_markdown(index=False)
            # 自动创建目录
            save_dir = os.path.join(os.path.dirname(__file__), 'image_show')
            os.makedirs(save_dir, exist_ok=True)
            filename = f'stock_{int(time.time()*1000)}.png'
            save_path = os.path.join(save_dir, filename)
            # 生成图表
            generate_stock_chart(df, save_path)
            img_path = os.path.join('image_show', filename)
            img_md = f'![股票走势图]({img_path})'
            return f"{md}\n\n{img_md}"
        except Exception as e:
            return f"SQL执行或可视化出错: {str(e)}"

# ========== 股票数据可视化函数 ========== 
def generate_stock_chart(df_sql, save_path):
    """
    根据股票数据特点生成合适的图表
    - 时间序列数据：折线图（价格走势）
    - 成交量/成交额：柱状图
    - 多只股票对比：多系列折线图
    """
    columns = df_sql.columns
    # 检查是否包含日期相关列
    date_columns = ['trade_date', 'date', '时间', '日期']
    has_date = any(col in columns for col in date_columns)
    
    # 检查是否包含价格相关列
    price_columns = ['open', 'high', 'low', 'close', 'pre_close', '开盘价', '最高价', '最低价', '收盘价', '昨收价']
    has_price = any(col in columns for col in price_columns)
    
    # 检查是否包含成交量/成交额列
    vol_columns = ['vol', 'amount', '成交量', '成交额']
    has_vol = any(col in columns for col in vol_columns)
    
    # 检查是否包含多只股票
    has_multiple_stocks = 'ts_code' in columns and df_sql['ts_code'].nunique() > 1
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if has_date and has_price:
        # 价格走势折线图
        date_col = next((col for col in date_columns if col in columns), None)
        if date_col:
            # 转换日期格式
            if df_sql[date_col].dtype == 'int64':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col].astype(str), format='%Y%m%d')
            elif df_sql[date_col].dtype == 'object':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col])
            
            # 初始化变量，避免未定义错误
            stock_name = ''
            ts_code = ''
            
            if has_multiple_stocks:
                # 多只股票对比
                stock_name = '多只股票'
                ts_code = '对比分析'
                for code in df_sql['ts_code'].unique():
                    stock_data = df_sql[df_sql['ts_code'] == code]
                    name = stock_data['stock_name'].iloc[0] if 'stock_name' in columns else code
                    # 绘制收盘价
                    if 'close' in columns:
                        ax.plot(stock_data[date_col], stock_data['close'], label=f'{name} 收盘价', marker='o', linewidth=2)
                    elif '收盘价' in columns:
                        ax.plot(stock_data[date_col], stock_data['收盘价'], label=f'{name} 收盘价', marker='o', linewidth=2)
            else:
                # 单只股票
                stock_name = df_sql['stock_name'].iloc[0] if 'stock_name' in columns else ''
                ts_code = df_sql['ts_code'].iloc[0] if 'ts_code' in columns else ''
                
                # 绘制K线相关的价格线
                if 'close' in columns:
                    ax.plot(df_sql[date_col], df_sql['close'], label='收盘价', color='red', linewidth=2)
                if 'open' in columns:
                    ax.plot(df_sql[date_col], df_sql['open'], label='开盘价', color='blue', linewidth=1, linestyle='--')
                if 'high' in columns:
                    ax.plot(df_sql[date_col], df_sql['high'], label='最高价', color='green', linewidth=1, linestyle=':')
                if 'low' in columns:
                    ax.plot(df_sql[date_col], df_sql['low'], label='最低价', color='purple', linewidth=1, linestyle='-.')
                
                # 添加成交量柱状图（双轴）
                if has_vol:
                    ax2 = ax.twinx()
                    if 'vol' in columns:
                        ax2.bar(df_sql[date_col], df_sql['vol'], alpha=0.3, color='orange', label='成交量')
                        ax2.set_ylabel('成交量', fontsize=12)
                    elif '成交量' in columns:
                        ax2.bar(df_sql[date_col], df_sql['成交量'], alpha=0.3, color='orange', label='成交量')
                        ax2.set_ylabel('成交量', fontsize=12)
                    
                    # 合并图例
                    lines1, labels1 = ax.get_legend_handles_labels()
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
            
            ax.set_xlabel('交易日期', fontsize=12)
            ax.set_ylabel('价格', fontsize=12)
            ax.set_title(f'{stock_name} ({ts_code}) 股票价格走势' if stock_name else '股票价格走势', fontsize=14, fontweight='bold')
            plt.xticks(rotation=45)
            ax.grid(True, alpha=0.3)
            
    elif has_date and has_vol:
        # 只有成交量/成交额数据，绘制柱状图
        date_col = next((col for col in date_columns if col in columns), None)
        if date_col:
            if df_sql[date_col].dtype == 'int64':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col].astype(str), format='%Y%m%d')
            elif df_sql[date_col].dtype == 'object':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col])
            
            if 'vol' in columns:
                ax.bar(df_sql[date_col], df_sql['vol'], color='steelblue', alpha=0.7)
                ax.set_ylabel('成交量', fontsize=12)
                ax.set_title('成交量统计', fontsize=14, fontweight='bold')
            elif 'amount' in columns:
                ax.bar(df_sql[date_col], df_sql['amount'], color='darkorange', alpha=0.7)
                ax.set_ylabel('成交额(千元)', fontsize=12)
                ax.set_title('成交额统计', fontsize=14, fontweight='bold')
            
            ax.set_xlabel('交易日期', fontsize=12)
            plt.xticks(rotation=45)
            ax.grid(True, alpha=0.3, axis='y')
            
    else:
        # 通用柱状图（参考原逻辑）
        x = np.arange(len(df_sql))
        # 获取object类型
        object_columns = df_sql.select_dtypes(include='O').columns.tolist()
        if columns[0] in object_columns:
            object_columns.remove(columns[0])
        num_columns = df_sql.select_dtypes(exclude='O').columns.tolist()
        
        if len(object_columns) > 0:
            # 对数据进行透视
            pivot_df = df_sql.pivot_table(index=columns[0], columns=object_columns, 
                                          values=num_columns, 
                                          fill_value=0)
            # 绘制堆积柱状图
            bottoms = None
            for col in pivot_df.columns:
                ax.bar(pivot_df.index, pivot_df[col], bottom=bottoms, label=str(col))
                if bottoms is None:
                    bottoms = pivot_df[col].copy()
                else:
                    bottoms += pivot_df[col]
        else:
            bottom = np.zeros(len(df_sql))
            for column in columns[1:]:
                ax.bar(x, df_sql[column], bottom=bottom, label=column)
                bottom += df_sql[column]
            plt.xticks(x, df_sql[columns[0]])
        
        ax.legend()
        ax.set_title("股票数据分析", fontsize=14, fontweight='bold')
        ax.set_xlabel(columns[0], fontsize=12)
        ax.set_ylabel("数值", fontsize=12)
        plt.xticks(rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

# ====== 初始化股票助手服务 ======
def init_agent_service():
    """初始化股票助手服务"""
    llm_cfg = {
        'model': 'qwen-turbo-2025-04-28',
        'timeout': 30,
        'retry_count': 3,
    }
    try:
        bot = Assistant(
            llm=llm_cfg,
            name='股票助手',
            description='股票查询与数据分析',
            system_message=system_prompt,
            function_list=['exc_sql'],
        )
        print("股票助手初始化成功！")
        return bot
    except Exception as e:
        print(f"股票助手初始化失败: {str(e)}")
        raise

def app_tui():
    """终端交互模式"""
    try:
        # 初始化助手
        bot = init_agent_service()

        # 对话历史
        messages = []
        while True:
            try:
                # 获取用户输入
                query = input('user question: ')
                # 获取可选的文件输入
                file = input('file url (press enter if no file): ').strip()
                
                # 输入验证
                if not query:
                    print('user question cannot be empty！')
                    continue
                    
                # 构建消息
                if not file:
                    messages.append({'role': 'user', 'content': query})
                else:
                    messages.append({'role': 'user', 'content': [{'text': query}, {'file': file}]})

                print("正在处理您的请求...")
                # 运行助手并处理响应
                response = []
                for response in bot.run(messages):
                    print('bot response:', response)
                messages.extend(response)
            except Exception as e:
                print(f"处理请求时出错: {str(e)}")
                print("请重试或输入新的问题")
    except Exception as e:
        print(f"启动终端模式失败: {str(e)}")


def app_gui():
    """图形界面模式，提供 Web 图形界面"""
    try:
        print("正在启动 Web 界面...")
        # 初始化助手
        bot = init_agent_service()
        # 配置聊天界面，列举3个典型股票查询问题
        chatbot_config = {
            'prompt.suggestions': [
                '查询贵州茅台(600519.SH)2020年1月的每日收盘价走势',
                '统计2020年1月贵州茅台的总成交量和总成交额',
                '分析2020年1月贵州茅台的涨跌幅情况，找出涨幅最大和跌幅最大的日期',
            ]
        }
        print("Web 界面准备就绪，正在启动服务...")
        # 启动 Web 界面
        WebUI(
            bot,
            chatbot_config=chatbot_config
        ).run()
    except Exception as e:
        print(f"启动 Web 界面失败: {str(e)}")
        print("请检查网络连接和 API Key 配置")


if __name__ == '__main__':
    # 运行模式选择
    app_gui()          # 图形界面模式（默认）
