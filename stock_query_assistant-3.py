import os
import dashscope
from qwen_agent.agents import Assistant
from qwen_agent.gui import WebUI
import pandas as pd
from sqlalchemy import create_engine
from qwen_agent.tools.base import BaseTool, register_tool
import matplotlib.pyplot as plt
import time
import numpy as np
from datetime import datetime, timedelta
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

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
- 使用ARIMA模型预测未来N天的股票价格

可用工具：
1. exc_sql: 执行SQL查询并可视化结果
2. arima_stock: 使用ARIMA(5,1,5)模型预测股票未来N天的收盘价
   - 参数：ts_code (必填，股票代码如600519.SH)，n (必填，预测天数)
   - 功能：获取该股票截止到今天前一年的历史数据，使用ARIMA(5,1,5)建模，预测未来n天收盘价

每当 exc_sql 或 arima_stock 工具返回 markdown 表格和图片时，你必须原样输出工具返回的全部内容（包括图片 markdown），不要只总结表格，也不要省略图片。这样用户才能直接看到表格和图片。
"""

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
        import os
        import time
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
        finally:
            engine.dispose()

@register_tool('arima_stock')
class ArimaStockTool(BaseTool):
    """
    ARIMA股票价格预测工具，使用ARIMA(5,1,5)模型预测股票未来N天的收盘价。
    获取该股票截止到今天前一年的历史数据，进行建模和预测。
    """
    description = '使用ARIMA(5,1,5)模型预测股票未来N天的收盘价。参数：ts_code(股票代码，必填，如600519.SH)，n(预测天数，必填)'
    parameters = [{
        'name': 'ts_code',
        'type': 'string',
        'description': '股票代码，如600519.SH',
        'required': True
    }, {
        'name': 'n',
        'type': 'integer',
        'description': '预测的天数',
        'required': True
    }]

    def call(self, params: str, **kwargs) -> str:
        import json
        import os
        import time
        args = json.loads(params)
        ts_code = args['ts_code']
        n = args['n']
        
        if not ts_code:
            return "错误：股票代码(ts_code)为必填参数"
        if n <= 0:
            return "错误：预测天数(n)必须大于0"
        
        today = datetime.now()
        one_year_ago = today - timedelta(days=365)
        today_int = int(today.strftime('%Y%m%d'))
        one_year_ago_int = int(one_year_ago.strftime('%Y%m%d'))
        
        db_user = os.getenv('DB_USER', 'student123')
        db_password = os.getenv('DB_PASSWORD', 'student321')
        db_host = os.getenv('DB_HOST', 'rm-uf6z891lon6dxuqblqo.mysql.rds.aliyuncs.com')
        db_port = os.getenv('DB_PORT', '3306')
        database = 'stock'
        
        db_url = f'mysql+mysqlconnector://{db_user}:{db_password}@{db_host}:{db_port}/{database}?charset=utf8mb4'
        
        engine = create_engine(
            db_url,
            connect_args={'connect_timeout': 10}, pool_size=10, max_overflow=20
        )
        
        try:
            sql = """
            SELECT trade_date, close, stock_name, ts_code
            FROM stock_history_data
            WHERE ts_code = :ts_code
            AND trade_date >= :start_date
            AND trade_date <= :end_date
            ORDER BY trade_date ASC
            """
            
            df = pd.read_sql(sql, engine, params={
                'ts_code': ts_code,
                'start_date': one_year_ago_int,
                'end_date': today_int
            })
            
            if len(df) == 0:
                return f"错误：未找到股票代码 {ts_code} 在过去一年的数据"
            
            if len(df) < 30:
                return f"警告：股票代码 {ts_code} 的历史数据量不足({len(df)}天)，可能影响预测准确性"
            
            stock_name = df['stock_name'].iloc[0] if 'stock_name' in df.columns else ts_code
            
            df['trade_date'] = pd.to_datetime(df['trade_date'].astype(str), format='%Y%m%d')
            df = df.set_index('trade_date')
            df = df.sort_index()
            
            close_prices = df['close'].astype(float)
            
            model = ARIMA(close_prices, order=(5, 1, 5))
            model_fit = model.fit()
            
            forecast = model_fit.get_forecast(steps=n)
            forecast_values = forecast.predicted_mean
            forecast_conf_int = forecast.conf_int()
            
            last_date = df.index[-1]
            forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=n, freq='B')
            
            forecast_df = pd.DataFrame({
                '预测日期': forecast_dates.strftime('%Y-%m-%d'),
                '预测收盘价': forecast_values.values.round(2),
                '下限(95%)': forecast_conf_int.iloc[:, 0].values.round(2),
                '上限(95%)': forecast_conf_int.iloc[:, 1].values.round(2)
            })
            
            save_dir = os.path.join(os.path.dirname(__file__), 'image_show')
            os.makedirs(save_dir, exist_ok=True)
            filename = f'arima_forecast_{int(time.time()*1000)}.png'
            save_path = os.path.join(save_dir, filename)
            
            generate_arima_chart(df, forecast_df, forecast_dates, stock_name, ts_code, save_path)
            
            md_result = f"## {stock_name} ({ts_code}) 股票价格预测结果\n\n"
            md_result += f"**历史数据范围**：{df.index[0].strftime('%Y-%m-%d')} 至 {df.index[-1].strftime('%Y-%m-%d')} ({len(df)}天)\n\n"
            md_result += f"**预测天数**：{n}天\n\n"
            md_result += f"**预测模型**：ARIMA(5,1,5)\n\n"
            md_result += "### 预测明细\n\n"
            md_result += forecast_df.to_markdown(index=False)
            md_result += "\n\n"
            
            img_path = os.path.join('image_show', filename)
            img_md = f'![ARIMA预测走势图]({img_path})'
            md_result += img_md
            
            return md_result
            
        except Exception as e:
            return f"ARIMA预测出错: {str(e)}"
        finally:
            engine.dispose()

def generate_arima_chart(df_hist, df_forecast, forecast_dates, stock_name, ts_code, save_path):
    """
    生成ARIMA预测结果的可视化图表
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    hist_dates = df_hist.index
    hist_prices = df_hist['close'].astype(float)
    
    ax.plot(hist_dates, hist_prices, label='历史收盘价', color='blue', linewidth=1.5)
    
    last_hist_price = hist_prices.iloc[-1]
    last_hist_date = hist_dates[-1]
    
    forecast_prices = df_forecast['预测收盘价'].values
    lower_bound = df_forecast['下限(95%)'].values
    upper_bound = df_forecast['上限(95%)'].values
    
    all_forecast_dates = [last_hist_date] + list(forecast_dates)
    all_forecast_prices = [last_hist_price] + list(forecast_prices)
    all_lower = [last_hist_price] + list(lower_bound)
    all_upper = [last_hist_price] + list(upper_bound)
    
    ax.plot(all_forecast_dates, all_forecast_prices, label='预测收盘价', color='red', linewidth=2, marker='o', markersize=4)
    ax.fill_between(all_forecast_dates, all_lower, all_upper, color='pink', alpha=0.3, label='95%置信区间')
    
    ax.axvline(x=last_hist_date, color='gray', linestyle='--', alpha=0.7)
    ax.text(last_hist_date, ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05, 
            '预测起始点', rotation=90, va='bottom', ha='right', color='gray', fontsize=10)
    
    ax.set_xlabel('日期', fontsize=12)
    ax.set_ylabel('收盘价', fontsize=12)
    ax.set_title(f'{stock_name} ({ts_code}) ARIMA(5,1,5) 价格预测', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    total_dates = len(hist_dates) + len(forecast_dates)
    if total_dates > 20:
        all_dates = list(hist_dates) + list(forecast_dates)
        step = max(1, total_dates // 15)
        tick_indices = list(range(0, total_dates, step))
        if tick_indices[-1] != total_dates - 1:
            tick_indices.append(total_dates - 1)
        
        ax.set_xticks([all_dates[i] for i in tick_indices])
        ax.set_xticklabels([all_dates[i].strftime('%Y-%m-%d') for i in tick_indices], rotation=45, ha='right')
    else:
        plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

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
            function_list=['exc_sql', 'arima_stock'],
        )
        print("股票助手初始化成功！已支持ARIMA价格预测功能。")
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
                '使用ARIMA预测贵州茅台(600519.SH)未来5天的收盘价',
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
