import tushare as ts
import pandas as pd
from datetime import datetime

# 设置Tushare token
ts.set_token('9b247b86ef2b8557118780c866fba85da9bc6747721a577354e5e68b')
pro = ts.pro_api()

# 股票列表：股票代码和股票名称
stocks = {
    '600519.SH': '贵州茅台',
    '000858.SZ': '五粮液',
    '601211.SH': '国泰君安',
    '688981.SH': '中芯国际'
}

# 日期范围
start_date = '20200101'
end_date = datetime.now().strftime('%Y%m%d')

# 创建一个ExcelWriter对象
with pd.ExcelWriter('stock_prices.xlsx', engine='openpyxl') as writer:
    for ts_code, name in stocks.items():
        print(f"正在获取 {name} ({ts_code}) 的数据...")
        try:
            # 获取日线数据
            df = pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
            
            if df is not None and not df.empty:
                # 按日期升序排序
                df = df.sort_values('trade_date').reset_index(drop=True)
                
                # 添加股票名称列
                df['股票名称'] = name
                
                # 将数据写入不同的工作表
                df.to_excel(writer, sheet_name=name, index=False)
                print(f"成功获取 {name} 的数据，共 {len(df)} 条记录")
            else:
                print(f"未获取到 {name} 的数据")
        except Exception as e:
            print(f"获取 {name} 数据时出错: {e}")

print("\n数据获取完成，已保存到 stock_prices.xlsx")
