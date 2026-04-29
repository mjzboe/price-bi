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

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

ROOT_RESOURCE = os.path.join(os.path.dirname(__file__), 'resource')

dashscope.api_key = os.getenv('DASHSCOPE_API_KEY', '')
dashscope.timeout = 30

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

_last_df_dict = {}

def get_session_id(kwargs):
    messages = kwargs.get('messages')
    if messages is not None:
        return id(messages)
    return None

def select_x_ticks(df, max_ticks=10):
    """
    根据数据量选择横坐标标签的显示策略
    - 数据量 <= max_ticks: 显示所有标签
    - 数据量 > max_ticks: 均匀选取 max_ticks 个点
    """
    n = len(df)
    if n <= max_ticks:
        return np.arange(n), df.index.tolist()
    
    step = max(1, n // max_ticks)
    indices = list(range(0, n, step))
    
    if indices[-1] != n - 1:
        indices.append(n - 1)
    
    tick_labels = []
    for i in indices:
        if isinstance(df.index, pd.RangeIndex):
            tick_labels.append(i)
        else:
            tick_labels.append(df.index[i] if i < len(df) else df.index[-1])
    
    return indices, tick_labels

def select_data_points(df, max_points=30):
    """
    对数据点进行采样，当数据量较大时减少绘制点的数量
    保留全部数据用于绘制，但减少 marker 的显示
    """
    n = len(df)
    if n <= max_points:
        return df, None
    
    step = max(1, n // max_points)
    sample_indices = list(range(0, n, step))
    
    if sample_indices[-1] != n - 1:
        sample_indices.append(n - 1)
    
    return df, sample_indices

@register_tool('exc_sql')
class ExcSQLTool(BaseTool):
    """
    SQL查询工具，执行传入的SQL语句并返回结果，并自动进行可视化。
    根据数据量智能选择图表类型：数据量较大时自动采用折线图。
    """
    description = '对于生成的SQL，进行SQL查询，并自动可视化（数据量大时自动使用折线图）'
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
        
        db_user = os.getenv('DB_USER', 'student123')
        db_password = os.getenv('DB_PASSWORD', 'student321')
        db_host = os.getenv('DB_HOST', 'rm-uf6z891lon6dxuqblqo.mysql.rds.aliyuncs.com')
        db_port = os.getenv('DB_PORT', '3306')
        
        db_url = f'mysql+mysqlconnector://{db_user}:{db_password}@{db_host}:{db_port}/{database}?charset=utf8mb4'
        
        engine = create_engine(
            db_url,
            connect_args={'connect_timeout': 10}, pool_size=10, max_overflow=20
        )
        try:
            df = pd.read_sql(sql_input, engine)
            md = df.head(10).to_markdown(index=False)
            save_dir = os.path.join(os.path.dirname(__file__), 'image_show')
            os.makedirs(save_dir, exist_ok=True)
            filename = f'stock_{int(time.time()*1000)}.png'
            save_path = os.path.join(save_dir, filename)
            generate_stock_chart(df, save_path)
            img_path = os.path.join('image_show', filename)
            img_md = f'![股票走势图]({img_path})'
            return f"{md}\n\n{img_md}"
        except Exception as e:
            return f"SQL执行或可视化出错: {str(e)}"

def generate_stock_chart(df_sql, save_path):
    """
    根据股票数据特点和数据量生成合适的图表
    - 时间序列数据：折线图（价格走势）
    - 成交量/成交额：数据量小时用柱状图，数据量大时用折线图
    - 多只股票对比：多系列折线图
    - 通用数据：数据量小时用柱状图，数据量大时用折线图
    """
    columns = df_sql.columns
    data_length = len(df_sql)
    
    BAR_TO_LINE_THRESHOLD = 20
    MAX_X_TICKS = 10
    MAX_DATA_POINTS = 30
    
    date_columns = ['trade_date', 'date', '时间', '日期']
    has_date = any(col in columns for col in date_columns)
    
    price_columns = ['open', 'high', 'low', 'close', 'pre_close', '开盘价', '最高价', '最低价', '收盘价', '昨收价']
    has_price = any(col in columns for col in price_columns)
    
    vol_columns = ['vol', 'amount', '成交量', '成交额']
    has_vol = any(col in columns for col in vol_columns)
    
    has_multiple_stocks = 'ts_code' in columns and df_sql['ts_code'].nunique() > 1
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if has_date and has_price:
        date_col = next((col for col in date_columns if col in columns), None)
        if date_col:
            if df_sql[date_col].dtype == 'int64':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col].astype(str), format='%Y%m%d')
            elif df_sql[date_col].dtype == 'object':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col])
            
            df_sampled, sample_indices = select_data_points(df_sql, MAX_DATA_POINTS)
            
            stock_name = ''
            ts_code = ''
            
            if has_multiple_stocks:
                stock_name = '多只股票'
                ts_code = '对比分析'
                for code in df_sql['ts_code'].unique():
                    stock_data = df_sql[df_sql['ts_code'] == code]
                    name = stock_data['stock_name'].iloc[0] if 'stock_name' in columns else code
                    
                    if 'close' in columns:
                        line, = ax.plot(stock_data[date_col], stock_data['close'], label=f'{name} 收盘价', linewidth=2)
                        if sample_indices is not None:
                            sample_dates = stock_data[date_col].iloc[sample_indices]
                            sample_closes = stock_data['close'].iloc[sample_indices]
                            ax.scatter(sample_dates, sample_closes, color=line.get_color(), marker='o', s=30)
                    elif '收盘价' in columns:
                        line, = ax.plot(stock_data[date_col], stock_data['收盘价'], label=f'{name} 收盘价', linewidth=2)
                        if sample_indices is not None:
                            sample_dates = stock_data[date_col].iloc[sample_indices]
                            sample_closes = stock_data['收盘价'].iloc[sample_indices]
                            ax.scatter(sample_dates, sample_closes, color=line.get_color(), marker='o', s=30)
            else:
                stock_name = df_sql['stock_name'].iloc[0] if 'stock_name' in columns else ''
                ts_code = df_sql['ts_code'].iloc[0] if 'ts_code' in columns else ''
                
                plot_configs = [
                    ('close', '收盘价', 'red', '-'),
                    ('open', '开盘价', 'blue', '--'),
                    ('high', '最高价', 'green', ':'),
                    ('low', '最低价', 'purple', '-.')
                ]
                
                for col_name, label, color, linestyle in plot_configs:
                    if col_name in columns:
                        line, = ax.plot(df_sql[date_col], df_sql[col_name], label=label, 
                                        color=color, linewidth=2 if col_name == 'close' else 1, 
                                        linestyle=linestyle)
                        if sample_indices is not None and col_name == 'close':
                            sample_dates = df_sql[date_col].iloc[sample_indices]
                            sample_values = df_sql[col_name].iloc[sample_indices]
                            ax.scatter(sample_dates, sample_values, color=color, marker='o', s=30)
                
                if has_vol:
                    ax2 = ax.twinx()
                    if 'vol' in columns:
                        if data_length > BAR_TO_LINE_THRESHOLD:
                            ax2.plot(df_sql[date_col], df_sql['vol'], color='orange', alpha=0.6, label='成交量', linewidth=1)
                        else:
                            ax2.bar(df_sql[date_col], df_sql['vol'], alpha=0.3, color='orange', label='成交量')
                        ax2.set_ylabel('成交量', fontsize=12)
                    elif '成交量' in columns:
                        if data_length > BAR_TO_LINE_THRESHOLD:
                            ax2.plot(df_sql[date_col], df_sql['成交量'], color='orange', alpha=0.6, label='成交量', linewidth=1)
                        else:
                            ax2.bar(df_sql[date_col], df_sql['成交量'], alpha=0.3, color='orange', label='成交量')
                        ax2.set_ylabel('成交量', fontsize=12)
                    
                    lines1, labels1 = ax.get_legend_handles_labels()
                    lines2, labels2 = ax2.get_legend_handles_labels()
                    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
            
            ax.set_xlabel('交易日期', fontsize=12)
            ax.set_ylabel('价格', fontsize=12)
            ax.set_title(f'{stock_name} ({ts_code}) 股票价格走势' if stock_name else '股票价格走势', fontsize=14, fontweight='bold')
            
            if data_length > MAX_X_TICKS:
                if has_date and date_col:
                    tick_indices, tick_labels = select_x_ticks(df_sql.set_index(date_col), MAX_X_TICKS)
                    ax.set_xticks([df_sql[date_col].iloc[i] for i in tick_indices])
                    ax.set_xticklabels([str(df_sql[date_col].iloc[i].strftime('%Y-%m-%d')) for i in tick_indices], rotation=45)
            else:
                plt.xticks(rotation=45)
            
            ax.grid(True, alpha=0.3)
            
    elif has_date and has_vol:
        date_col = next((col for col in date_columns if col in columns), None)
        if date_col:
            if df_sql[date_col].dtype == 'int64':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col].astype(str), format='%Y%m%d')
            elif df_sql[date_col].dtype == 'object':
                df_sql[date_col] = pd.to_datetime(df_sql[date_col])
            
            use_line_chart = data_length > BAR_TO_LINE_THRESHOLD
            
            if 'vol' in columns:
                if use_line_chart:
                    ax.plot(df_sql[date_col], df_sql['vol'], color='steelblue', linewidth=2, marker='o' if data_length <= MAX_DATA_POINTS else '', label='成交量')
                    ax.set_title('成交量统计 (折线图)', fontsize=14, fontweight='bold')
                else:
                    ax.bar(df_sql[date_col], df_sql['vol'], color='steelblue', alpha=0.7, label='成交量')
                    ax.set_title('成交量统计 (柱状图)', fontsize=14, fontweight='bold')
                ax.set_ylabel('成交量', fontsize=12)
            elif 'amount' in columns:
                if use_line_chart:
                    ax.plot(df_sql[date_col], df_sql['amount'], color='darkorange', linewidth=2, marker='o' if data_length <= MAX_DATA_POINTS else '', label='成交额')
                    ax.set_title('成交额统计 (折线图)', fontsize=14, fontweight='bold')
                else:
                    ax.bar(df_sql[date_col], df_sql['amount'], color='darkorange', alpha=0.7, label='成交额')
                    ax.set_title('成交额统计 (柱状图)', fontsize=14, fontweight='bold')
                ax.set_ylabel('成交额(千元)', fontsize=12)
            
            ax.set_xlabel('交易日期', fontsize=12)
            
            if data_length > MAX_X_TICKS:
                tick_indices, tick_labels = select_x_ticks(df_sql.set_index(date_col), MAX_X_TICKS)
                ax.set_xticks([df_sql[date_col].iloc[i] for i in tick_indices])
                ax.set_xticklabels([str(df_sql[date_col].iloc[i].strftime('%Y-%m-%d')) for i in tick_indices], rotation=45)
            else:
                plt.xticks(rotation=45)
            
            ax.grid(True, alpha=0.3, axis='y')
            
    else:
        object_columns = df_sql.select_dtypes(include='O').columns.tolist()
        if len(columns) > 0 and columns[0] in object_columns:
            object_columns.remove(columns[0])
        num_columns = df_sql.select_dtypes(exclude='O').columns.tolist()
        
        use_line_chart = data_length > BAR_TO_LINE_THRESHOLD
        
        if len(object_columns) > 0:
            pivot_df = df_sql.pivot_table(index=columns[0], columns=object_columns, 
                                          values=num_columns, 
                                          fill_value=0)
            
            if use_line_chart:
                for col in pivot_df.columns:
                    ax.plot(pivot_df.index.astype(str), pivot_df[col], label=str(col), marker='o' if data_length <= MAX_DATA_POINTS else '', linewidth=2)
                ax.set_title('股票数据分析 (折线图)', fontsize=14, fontweight='bold')
            else:
                bottoms = None
                for col in pivot_df.columns:
                    ax.bar(pivot_df.index.astype(str), pivot_df[col], bottom=bottoms, label=str(col))
                    if bottoms is None:
                        bottoms = pivot_df[col].copy()
                    else:
                        bottoms += pivot_df[col]
                ax.set_title('股票数据分析 (柱状图)', fontsize=14, fontweight='bold')
        else:
            x = np.arange(len(df_sql))
            if use_line_chart:
                for column in columns[1:]:
                    ax.plot(x, df_sql[column], label=column, marker='o' if data_length <= MAX_DATA_POINTS else '', linewidth=2)
                ax.set_title('股票数据分析 (折线图)', fontsize=14, fontweight='bold')
            else:
                bottom = np.zeros(len(df_sql))
                for column in columns[1:]:
                    ax.bar(x, df_sql[column], bottom=bottom, label=column)
                    bottom += df_sql[column]
                ax.set_title('股票数据分析 (柱状图)', fontsize=14, fontweight='bold')
            plt.xticks(x, df_sql[columns[0]].astype(str) if len(columns) > 0 else [])
        
        ax.legend()
        ax.set_xlabel(columns[0] if len(columns) > 0 else '', fontsize=12)
        ax.set_ylabel("数值", fontsize=12)
        
        if data_length > MAX_X_TICKS:
            tick_indices, tick_labels = select_x_ticks(df_sql, MAX_X_TICKS)
            if len(columns) > 0:
                ax.set_xticks(tick_indices)
                ax.set_xticklabels([str(df_sql[columns[0]].iloc[i]) for i in tick_indices], rotation=45)
        else:
            plt.xticks(rotation=45)
        
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def init_agent_service():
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
    try:
        bot = init_agent_service()
        messages = []
        while True:
            try:
                query = input('user question: ')
                file = input('file url (press enter if no file): ').strip()
                
                if not query:
                    print('user question cannot be empty！')
                    continue
                    
                if not file:
                    messages.append({'role': 'user', 'content': query})
                else:
                    messages.append({'role': 'user', 'content': [{'text': query}, {'file': file}]})

                print("正在处理您的请求...")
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
    try:
        print("正在启动 Web 界面...")
        bot = init_agent_service()
        chatbot_config = {
            'prompt.suggestions': [
                '查询贵州茅台(600519.SH)2020年1月的每日收盘价走势',
                '统计2020年1月贵州茅台的总成交量和总成交额',
                '分析2020年1月贵州茅台的涨跌幅情况，找出涨幅最大和跌幅最大的日期',
            ]
        }
        print("Web 界面准备就绪，正在启动服务...")
        WebUI(
            bot,
            chatbot_config=chatbot_config
        ).run()
    except Exception as e:
        print(f"启动 Web 界面失败: {str(e)}")
        print("请检查网络连接和 API Key 配置")


if __name__ == '__main__':
    app_gui()
