import tushare as ts
import pandas as pd
import os
import argparse
import time
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


def get_env_or_default(key: str, default: str) -> str:
    value = os.getenv(key)
    return value if value is not None and value.strip() else default


def parse_args():
    parser = argparse.ArgumentParser(description='获取股票历史数据并保存到Excel')
    parser.add_argument('--start-date', '-s', type=str, help='开始日期，格式：YYYYMMDD')
    parser.add_argument('--end-date', '-e', type=str, help='结束日期，格式：YYYYMMDD')
    parser.add_argument('--token', '-t', type=str, help='Tushare Token')
    parser.add_argument('--output', '-o', type=str, default='stock_prices.xlsx', help='输出文件名')
    return parser.parse_args()


def main():
    args = parse_args()

    token = args.token or get_env_or_default('TUSHARE_TOKEN', '')
    if not token:
        print("错误：未找到 Tushare Token。请通过以下方式之一配置：")
        print("  1. 在 .env 文件中设置 TUSHARE_TOKEN=your_token")
        print("  2. 使用命令行参数 --token your_token")
        print("  3. 设置环境变量 TUSHARE_TOKEN")
        exit(1)

    ts.set_token(token)
    pro = ts.pro_api()

    stocks = {
        '600519.SH': '贵州茅台',
        '000858.SZ': '五粮液',
        '601211.SH': '国泰君安',
        '688981.SH': '中芯国际'
    }

    default_start = get_env_or_default('START_DATE', '20200101')
    start_date = args.start_date or default_start

    default_end = datetime.now().strftime('%Y%m%d')
    end_date = args.end_date or get_env_or_default('END_DATE', default_end)

    output_file = args.output

    print(f"配置信息：")
    print(f"  开始日期: {start_date}")
    print(f"  结束日期: {end_date}")
    print(f"  输出文件: {output_file}")
    print(f"  股票数量: {len(stocks)} 只")
    print("-" * 50)

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        for ts_code, name in stocks.items():
            print(f"正在获取 {name} ({ts_code}) 的数据...")
            df = None
            for attempt in range(3):
                try:
                    df = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
                    break
                except Exception as e:
                    if attempt < 2:
                        wait_time = 2 * (attempt + 1)
                        print(f"  第 {attempt + 1} 次获取失败: {e}，等待 {wait_time} 秒后重试...")
                        time.sleep(wait_time)
                    else:
                        print(f"  获取 {name} 数据时失败，已重试 3 次: {e}")

            if df is not None and not df.empty:
                df = df.sort_values('trade_date').reset_index(drop=True)
                df['股票名称'] = name
                df.to_excel(writer, sheet_name=name, index=False)
                print(f"成功获取 {name} 的数据，共 {len(df)} 条记录")
            elif df is None:
                print(f"未获取到 {name} 的数据（网络错误）")
            else:
                print(f"未获取到 {name} 的数据")

    print(f"\n数据获取完成，已保存到 {output_file}")


if __name__ == '__main__':
    main()
