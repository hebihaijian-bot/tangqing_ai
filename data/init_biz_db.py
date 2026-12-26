"""初始化 PostgreSQL 连锁饮品运营仿真业务库（12家门店 · 30天经营流水 · 库存预警 · 工单表）。

用法：
    python data/init_biz_db.py
"""

from __future__ import annotations

import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings

DDL_SQL = """
DROP TABLE IF EXISTS work_orders CASCADE;
DROP TABLE IF EXISTS store_inventory CASCADE;
DROP TABLE IF EXISTS daily_sales CASCADE;
DROP TABLE IF EXISTS stores CASCADE;

CREATE TABLE stores (
    store_id VARCHAR(16) PRIMARY KEY,
    store_name VARCHAR(64) NOT NULL,
    region_id VARCHAR(16) NOT NULL,
    region_name VARCHAR(32) NOT NULL,
    city VARCHAR(32) NOT NULL,
    store_tier VARCHAR(32) NOT NULL,
    open_date DATE NOT NULL,
    manager_name VARCHAR(32) NOT NULL
);

CREATE TABLE daily_sales (
    id SERIAL PRIMARY KEY,
    store_id VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    biz_date DATE NOT NULL,
    order_count INTEGER NOT NULL,
    cup_count INTEGER NOT NULL,
    revenue NUMERIC(12, 2) NOT NULL,
    avg_ticket NUMERIC(8, 2) NOT NULL,
    refund_count INTEGER NOT NULL DEFAULT 0,
    top_sku VARCHAR(64) NOT NULL,
    UNIQUE (store_id, biz_date)
);

CREATE TABLE store_inventory (
    id SERIAL PRIMARY KEY,
    store_id VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    sku_code VARCHAR(32) NOT NULL,
    sku_name VARCHAR(64) NOT NULL,
    category VARCHAR(32) NOT NULL,
    stock_qty NUMERIC(10, 2) NOT NULL,
    unit VARCHAR(16) NOT NULL,
    avg_daily_usage NUMERIC(10, 2) NOT NULL,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (store_id, sku_code)
);

CREATE TABLE work_orders (
    order_id VARCHAR(32) PRIMARY KEY,
    store_id VARCHAR(16) NOT NULL REFERENCES stores(store_id),
    region_id VARCHAR(16) NOT NULL,
    order_type VARCHAR(32) NOT NULL,
    priority VARCHAR(16) NOT NULL,
    title VARCHAR(128) NOT NULL,
    detail TEXT NOT NULL,
    created_by_role VARCHAR(32) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT '已提交',
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_stores_region ON stores(region_id);
CREATE INDEX idx_daily_sales_store_date ON daily_sales(store_id, biz_date);
CREATE INDEX idx_inventory_store ON store_inventory(store_id);
CREATE INDEX idx_work_orders_region ON work_orders(region_id);
"""

STORES = [
    ("ZZ-001", "郑州正弘城店", "HN-ZZ", "郑州大区", "郑州", "A级核心商圈", "2023-05-01", "张伟"),
    ("ZZ-002", "郑州二七广场店", "HN-ZZ", "郑州大区", "郑州", "A级核心商圈", "2022-08-18", "赵磊"),
    ("ZZ-003", "郑州大学城店", "HN-ZZ", "郑州大区", "郑州", "C级校园", "2024-03-10", "周洁"),
    ("ZZ-004", "郑州国贸360店", "HN-ZZ", "郑州大区", "郑州", "A级核心商圈", "2023-11-11", "孙涛"),
    ("ZZ-005", "郑州经开万达店", "HN-ZZ", "郑州大区", "郑州", "B级社区", "2024-06-20", "陈晨"),
    ("LY-001", "洛阳泉舜购物中心店", "HN-LY", "洛阳大区", "洛阳", "A级核心商圈", "2023-04-01", "马超"),
    ("LY-002", "洛阳王府井店", "HN-LY", "洛阳大区", "洛阳", "B级社区", "2024-01-15", "吴静"),
    ("LY-003", "洛阳理工学院店", "HN-LY", "洛阳大区", "洛阳", "C级校园", "2024-09-01", "林峰"),
    ("SH-001", "上海人民广场店", "SH-HD", "上海华东大区", "上海", "A级核心商圈", "2022-06-01", "黄明"),
    ("SH-002", "上海五角场店", "SH-HD", "上海华东大区", "上海", "A级核心商圈", "2023-02-14", "徐婷"),
    ("SH-003", "上海徐家汇店", "SH-HD", "上海华东大区", "上海", "A级核心商圈", "2023-07-01", "郭阳"),
    ("SH-004", "上海张江高科店", "SH-HD", "上海华东大区", "上海", "B级社区", "2024-04-12", "何琳"),
]

# 基础日均营收基准（元），方便展示各区域梯度与异常下滑
BASE_REVENUE: dict[str, float] = {
    "ZZ-001": 6800.0,
    "ZZ-002": 6200.0,
    "ZZ-003": 4200.0,  # 故意设计近7天下滑 ~22%
    "ZZ-004": 5900.0,
    "ZZ-005": 4600.0,
    "LY-001": 4900.0,
    "LY-002": 3950.0,
    "LY-003": 3600.0,
    "SH-001": 9600.0,  # 全公司最高，用于测试店长越权拦截
    "SH-002": 8200.0,
    "SH-003": 7800.0,
    "SH-004": 6100.0,
}

SKUS = [
    ("SKU-LM01", "四川安岳鲜柠檬", "鲜果冷藏", "kg"),
    ("SKU-SY02", "特调冰糖果糖浆", "糖浆基底", "桶"),
    ("SKU-ML03", "定制厚乳基底", "乳品冷藏", "盒"),
    ("SKU-TP04", "快煮黑糖风味珍珠", "小料干货", "包"),
    ("SKU-TE05", "茉莉绿茶原叶茶包", "茶叶基底", "袋"),
]

# 故意埋入的库存预警与充裕邻店样本：(store_id, sku_code) -> (stock_qty, avg_daily_usage)
SPECIAL_INVENTORY: dict[tuple[str, str], tuple[float, float]] = {
    # 郑州大区红色紧急（DOS < 1.5 天）
    ("ZZ-001", "SKU-LM01"): (18.0, 16.0),   # DOS = 1.13 天（红色紧急）
    ("ZZ-003", "SKU-SY02"): (4.2, 3.5),     # DOS = 1.20 天（红色紧急）
    # 郑州大区黄色预警（1.5 <= DOS < 3.0）
    ("ZZ-002", "SKU-ML03"): (28.0, 12.5),   # DOS = 2.24 天（黄色预警）
    ("ZZ-005", "SKU-TP04"): (19.0, 8.0),    # DOS = 2.38 天（黄色预警）
    # 郑州大区充裕邻店（DOS > 5.0，适合作为同城调拨调出方）
    ("ZZ-004", "SKU-LM01"): (95.0, 14.0),   # DOS = 6.79 天
    ("ZZ-001", "SKU-SY02"): (32.0, 5.0),    # DOS = 6.40 天
    # 洛阳大区红色预警（用于验证郑州督导查不到洛阳，总部能查到）
    ("LY-001", "SKU-LM01"): (11.0, 9.5),    # DOS = 1.16 天（红色紧急）
    # 上海大区黄色预警
    ("SH-002", "SKU-ML03"): (34.0, 16.0),   # DOS = 2.13 天（黄色预警）
}

TOP_SKUS = ["冰鲜柠檬水", "黑糖珍珠奶茶", "茉莉鲜柠绿茶", "四季春厚乳茶"]


def seed_database() -> None:
    settings = get_settings()
    engine = create_engine(settings.database_url, pool_pre_ping=True)
    rng = random.Random(20261226)

    with engine.begin() as conn:
        conn.execute(text(DDL_SQL))

        # 1. 插入门店
        for row in STORES:
            conn.execute(
                text(
                    """
                    INSERT INTO stores (
                        store_id, store_name, region_id, region_name,
                        city, store_tier, open_date, manager_name
                    ) VALUES (
                        :store_id, :store_name, :region_id, :region_name,
                        :city, :store_tier, :open_date, :manager_name
                    )
                    """
                ),
                {
                    "store_id": row[0],
                    "store_name": row[1],
                    "region_id": row[2],
                    "region_name": row[3],
                    "city": row[4],
                    "store_tier": row[5],
                    "open_date": row[6],
                    "manager_name": row[7],
                },
            )

        # 2. 生成近 30 天日经营流水（2026-11-27 至 2026-12-26）
        end_date = date(2026, 12, 26)
        sales_rows = []
        for store in STORES:
            store_id = store[0]
            base_rev = BASE_REVENUE[store_id]
            for offset in range(29, -1, -1):
                biz_day = end_date - timedelta(days=offset)
                # 周末客流提升 ~18%
                weekend_factor = 1.18 if biz_day.weekday() >= 5 else 1.0
                # ZZ-003 近 7 天刻意模拟经营下滑 ~22% 且退单率偏高
                anomaly_factor = 0.78 if (store_id == "ZZ-003" and offset < 7) else 1.0
                noise = rng.uniform(0.92, 1.08)

                revenue = round(base_rev * weekend_factor * anomaly_factor * noise, 2)
                avg_ticket = round(rng.uniform(10.5, 13.8), 2)
                order_count = max(80, int(round(revenue / avg_ticket)))
                cup_count = int(round(order_count * rng.uniform(1.35, 1.65)))
                if store_id == "ZZ-003" and offset < 7:
                    refund_count = int(round(order_count * rng.uniform(0.038, 0.052)))
                else:
                    refund_count = int(round(order_count * rng.uniform(0.004, 0.012)))
                top_sku = rng.choices(TOP_SKUS, weights=[45, 25, 18, 12], k=1)[0]

                sales_rows.append(
                    {
                        "store_id": store_id,
                        "biz_date": biz_day,
                        "order_count": order_count,
                        "cup_count": cup_count,
                        "revenue": revenue,
                        "avg_ticket": round(revenue / order_count, 2),
                        "refund_count": refund_count,
                        "top_sku": top_sku,
                    }
                )

        conn.execute(
            text(
                """
                INSERT INTO daily_sales (
                    store_id, biz_date, order_count, cup_count,
                    revenue, avg_ticket, refund_count, top_sku
                ) VALUES (
                    :store_id, :biz_date, :order_count, :cup_count,
                    :revenue, :avg_ticket, :refund_count, :top_sku
                )
                """
            ),
            sales_rows,
        )

        # 3. 生成原料库存（全门店 × 5 核心 SKU）
        inv_rows = []
        now_ts = datetime(2026, 12, 26, 18, 0, 0)
        for store in STORES:
            store_id = store[0]
            scale = BASE_REVENUE[store_id] / 5500.0
            for sku_code, sku_name, category, unit in SKUS:
                if (store_id, sku_code) in SPECIAL_INVENTORY:
                    stock_qty, avg_daily_usage = SPECIAL_INVENTORY[(store_id, sku_code)]
                else:
                    if sku_code == "SKU-LM01":
                        avg_daily_usage = round(12.0 * scale * rng.uniform(0.9, 1.1), 2)
                    elif sku_code == "SKU-SY02":
                        avg_daily_usage = round(4.5 * scale * rng.uniform(0.9, 1.1), 2)
                    elif sku_code == "SKU-ML03":
                        avg_daily_usage = round(11.0 * scale * rng.uniform(0.9, 1.1), 2)
                    elif sku_code == "SKU-TP04":
                        avg_daily_usage = round(8.5 * scale * rng.uniform(0.9, 1.1), 2)
                    else:
                        avg_daily_usage = round(6.0 * scale * rng.uniform(0.9, 1.1), 2)
                    # 健康水位 DOS 4.2 ~ 6.8 天
                    dos_days = rng.uniform(4.2, 6.8)
                    stock_qty = round(avg_daily_usage * dos_days, 2)

                inv_rows.append(
                    {
                        "store_id": store_id,
                        "sku_code": sku_code,
                        "sku_name": sku_name,
                        "category": category,
                        "stock_qty": stock_qty,
                        "unit": unit,
                        "avg_daily_usage": avg_daily_usage,
                        "updated_at": now_ts,
                    }
                )

        conn.execute(
            text(
                """
                INSERT INTO store_inventory (
                    store_id, sku_code, sku_name, category,
                    stock_qty, unit, avg_daily_usage, updated_at
                ) VALUES (
                    :store_id, :sku_code, :sku_name, :category,
                    :stock_qty, :unit, :avg_daily_usage, :updated_at
                )
                """
            ),
            inv_rows,
        )

        # 4. 插入 3 条历史示例工单
        sample_orders = [
            {
                "order_id": "WO-20261224-001",
                "store_id": "ZZ-002",
                "region_id": "HN-ZZ",
                "order_type": "设备报障",
                "priority": "高",
                "title": "商用制冰机持续报 E03 进水超时",
                "detail": "店长已核查进水阀全开并重启 2 次，仍报 E03，请求郑州工程师 4 小时内上门检修。",
                "created_by_role": "store_manager",
                "status": "已完成",
                "created_at": datetime(2026, 12, 24, 10, 30, 0),
            },
            {
                "order_id": "WO-20261225-002",
                "store_id": "ZZ-003",
                "region_id": "HN-ZZ",
                "order_type": "督导整改",
                "priority": "中",
                "title": "近7日营收下滑超20%且退单率偏高专项诊断",
                "detail": "区域督导现场核查发现高峰期出杯慢且果糖浆临近预警线，要求7日内优化排班并复检。",
                "created_by_role": "regional_supervisor",
                "status": "处理中",
                "created_at": datetime(2026, 12, 25, 15, 20, 0),
            },
            {
                "order_id": "WO-20261225-003",
                "store_id": "SH-001",
                "region_id": "SH-HD",
                "order_type": "紧急调拨",
                "priority": "高",
                "title": "圣诞周末鲜柠檬补货加急直配",
                "detail": "上海人民广场店周末大促消耗翻倍，已通过华东中心仓 4 小时冷链直达补足 60kg SKU-LM01。",
                "created_by_role": "hq_ops",
                "status": "已完成",
                "created_at": datetime(2026, 12, 25, 11, 0, 0),
            },
        ]
        conn.execute(
            text(
                """
                INSERT INTO work_orders (
                    order_id, store_id, region_id, order_type, priority,
                    title, detail, created_by_role, status, created_at
                ) VALUES (
                    :order_id, :store_id, :region_id, :order_type, :priority,
                    :title, :detail, :created_by_role, :status, :created_at
                )
                """
            ),
            sample_orders,
        )

    # 校验统计输出
    with engine.connect() as conn:
        counts = {}
        for tbl in ("stores", "daily_sales", "store_inventory", "work_orders"):
            counts[tbl] = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar_one()

        alerts = conn.execute(
            text(
                """
                SELECT s.region_id, s.store_id, s.store_name, i.sku_code, i.sku_name,
                       i.stock_qty, i.avg_daily_usage,
                       ROUND(i.stock_qty / NULLIF(i.avg_daily_usage, 0), 2) AS dos_days
                FROM store_inventory i
                JOIN stores s ON s.store_id = i.store_id
                WHERE i.stock_qty / NULLIF(i.avg_daily_usage, 0) < 3.0
                ORDER BY dos_days ASC
                """
            )
        ).fetchall()

    print("PostgreSQL 仿真业务库初始化完成！表记录统计：", counts)
    print("\n当前全量低库存预警样本（DOS < 3.0 天）：")
    for a in alerts:
        level = "红色紧急" if float(a.dos_days) < 1.5 else "黄色预警"
        print(
            f"  [{level}] {a.region_id} | {a.store_id} {a.store_name} | "
            f"{a.sku_code} {a.sku_name} | 库存={a.stock_qty} 日耗={a.avg_daily_usage} DOS={a.dos_days}天"
        )


if __name__ == "__main__":
    seed_database()
