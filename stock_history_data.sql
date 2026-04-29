-- 股票历史数据表
-- 用于存储股票每日交易数据
CREATE TABLE IF NOT EXISTS stock_history_data (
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
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    INDEX idx_ts_code (ts_code),
    INDEX idx_trade_date (trade_date),
    INDEX idx_ts_code_trade_date (ts_code, trade_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='股票历史数据表';

-- 插入示例数据（对应Excel前5行）
INSERT INTO stock_history_data (ts_code, trade_date, open, high, low, close, pre_close, change, pct_chg, vol, amount, stock_name)
VALUES 
('600519.SH', 20200102, 1128.00, 1145.00, 1115.00, 1130.00, 1110.00, 20.00, 1.8018, 148099.16, 16696840.00, '贵州茅台'),
('600519.SH', 20200103, 1117.00, 1125.00, 1100.00, 1110.00, 1130.00, -20.00, -1.7699, 130318.78, 14266380.00, '贵州茅台'),
('600519.SH', 20200106, 1070.86, 1080.00, 1060.00, 1075.00, 1110.00, -35.00, -3.1532, 63414.78, 6853918.00, '贵州茅台'),
('600519.SH', 20200107, 1077.50, 1085.00, 1070.00, 1080.00, 1075.00, 5.00, 0.4651, 47853.59, 5220697.00, '贵州茅台'),
('600519.SH', 20200108, 1085.05, 1090.00, 1080.00, 1085.00, 1080.00, 5.00, 0.4630, 25008.25, 2720372.00, '贵州茅台');
