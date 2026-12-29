"""Generate accounts, daily internet usage, products, transactions, and subscriptions."""

from __future__ import annotations

import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "crm.sqlite"
SEED = 42
ACCOUNT_COUNT = 100
PRODUCT_COUNT = 100
MIN_TRANSACTIONS = 1000
START = date(2022, 1, 1)
END = date(2026, 12, 22)
TYPES = ("retail", "healthcare", "enterprise")
REGIONS = ("west", "east", "north", "south")

COMPANY_STEMS = [
    "Alder", "Bright", "Cedar", "Dawn", "Elm", "Fair", "Glen", "Harbor", "Iron", "Jade",
    "Keel", "Lumen", "Maple", "North", "Oak", "Pine", "Quartz", "River", "Summit", "True",
    "Umber", "Vivid", "West", "Yale", "Zenith", "Amber", "Brook", "Cliff", "Delta", "Eagle",
    "Frost", "Grove", "Haven", "Ivory", "Jewel", "Knight", "Lake", "Meadow", "Noble", "Olive",
]
COMPANY_ENDS = {
    "retail": ["Mart", "Outlet", "Goods", "Market", "Supply", "Bazaar", "Stores", "Retail"],
    "healthcare": ["Health", "Clinic", "Care", "Medical", "Labs", "Wellness", "Pharma", "Dental"],
    "enterprise": ["Systems", "Industries", "Holdings", "Logistics", "Networks", "Dynamics", "Works", "Group"],
}
PRODUCT_FAMILIES = {
    "retail": ["POS Connect", "Store WiFi", "Inventory Link", "Loyalty Hub", "Shelf Sense"],
    "healthcare": ["Clinic VPN", "Chart Sync", "Imaging Pipe", "Ward WiFi", "Claim Bridge"],
    "enterprise": ["Branch Mesh", "Cloud Direct", "SOC Relay", "Campus Fiber", "Zero Trust Edge"],
}
PLAN_SPECS = [
    ("retail-basic", "Retail Basic", "retail", 49.0, 200, "business-hours"),
    ("retail-plus", "Retail Plus", "retail", 99.0, 600, "priority"),
    ("retail-premium", "Retail Premium", "retail", 179.0, 1500, "24x7"),
    ("health-basic", "Care Basic", "healthcare", 129.0, 400, "priority"),
    ("health-plus", "Care Plus", "healthcare", 249.0, 1200, "24x7"),
    ("health-premium", "Care Premium", "healthcare", 399.0, 3000, "24x7 dedicated"),
    ("ent-basic", "Enterprise Basic", "enterprise", 299.0, 2000, "priority"),
    ("ent-plus", "Enterprise Plus", "enterprise", 599.0, 6000, "24x7"),
    ("ent-premium", "Enterprise Premium", "enterprise", 999.0, 15000, "24x7 dedicated"),
]


def _daterange(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def _account_types(rng: random.Random) -> list[str]:
    counts = {"retail": 34, "healthcare": 33, "enterprise": 33}
    values = [name for name, count in counts.items() for _ in range(count)]
    rng.shuffle(values)
    return values


def _company_name(rng: random.Random, account_type: str, used: set[str]) -> str:
    for _ in range(500):
        name = f"{rng.choice(COMPANY_STEMS)} {rng.choice(COMPANY_ENDS[account_type])}"
        if name not in used:
            used.add(name)
            return name
    raise RuntimeError("Could not allocate unique company names")


def generate(path: Path = DB_PATH) -> Path:
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE accounts (
            account_id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            account_type TEXT NOT NULL,
            region TEXT NOT NULL,
            created_on TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE daily_usage (
            account_id TEXT NOT NULL,
            usage_date TEXT NOT NULL,
            usage_gb REAL NOT NULL,
            PRIMARY KEY (account_id, usage_date)
        );
        CREATE TABLE products (
            product_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            product_type TEXT NOT NULL,
            category TEXT NOT NULL,
            monthly_cost REAL NOT NULL,
            included_gb INTEGER NOT NULL,
            support_tier TEXT NOT NULL,
            features TEXT NOT NULL
        );
        CREATE TABLE transactions (
            transaction_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            amount REAL NOT NULL,
            purchased_on TEXT NOT NULL
        );
        CREATE TABLE subscription_plans (
            plan_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            account_type TEXT NOT NULL,
            monthly_price REAL NOT NULL,
            included_gb INTEGER NOT NULL,
            support_tier TEXT NOT NULL
        );
        CREATE TABLE subscriptions (
            subscription_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            plan_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            started_on TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE quotes (
            quote_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            plan_id TEXT,
            quantity INTEGER NOT NULL,
            amount REAL NOT NULL,
            created_on TEXT NOT NULL,
            status TEXT NOT NULL
        );
        """
    )

    used_names: set[str] = set()
    accounts = []
    for index, account_type in enumerate(_account_types(rng), start=1):
        accounts.append(
            {
                "account_id": f"A{index:03d}",
                "name": _company_name(rng, account_type, used_names),
                "account_type": account_type,
                "region": rng.choice(REGIONS),
                "created_on": START.isoformat(),
                "status": "active",
            }
        )
    conn.executemany(
        "INSERT INTO accounts VALUES (:account_id, :name, :account_type, :region, :created_on, :status)",
        accounts,
    )

    days = list(_daterange(START, END))
    usage_rows = []
    base_by_type = {"retail": 18.0, "healthcare": 42.0, "enterprise": 95.0}
    for account in accounts:
        base = base_by_type[account["account_type"]] * rng.uniform(0.75, 1.35)
        growth = rng.uniform(0.00005, 0.00025)
        for offset, day in enumerate(days):
            weekday = 0.72 if day.weekday() >= 5 else 1.0
            seasonal = 1.0 + 0.12 * np.sin(2 * np.pi * day.timetuple().tm_yday / 365.0)
            noise = float(np_rng.normal(0, base * 0.08))
            usage = max(0.5, (base * weekday * seasonal * (1 + growth * offset)) + noise)
            usage_rows.append((account["account_id"], day.isoformat(), round(usage, 3)))
    conn.executemany("INSERT INTO daily_usage VALUES (?, ?, ?)", usage_rows)

    products = []
    type_cycle = [TYPES[i % 3] for i in range(PRODUCT_COUNT)]
    rng.shuffle(type_cycle)
    for index, product_type in enumerate(type_cycle, start=1):
        family = PRODUCT_FAMILIES[product_type][(index - 1) % 5]
        products.append(
            {
                "product_id": f"P{index:03d}",
                "name": f"{family} {index:03d}",
                "product_type": product_type,
                "category": family,
                "monthly_cost": round({"retail": 39, "healthcare": 89, "enterprise": 199}[product_type] * rng.uniform(0.8, 1.8), 2),
                "included_gb": int({"retail": 250, "healthcare": 800, "enterprise": 2500}[product_type] * rng.uniform(0.7, 1.6)),
                "support_tier": rng.choice(["business-hours", "priority", "24x7"]),
                "features": json.dumps(
                    {
                        "managed_wifi": rng.choice([True, False]),
                        "static_ip": rng.choice([True, False]),
                        "lte_backup": product_type != "retail" or rng.choice([True, False]),
                        "analytics": rng.choice([True, False]),
                    }
                ),
            }
        )
    conn.executemany(
        "INSERT INTO products VALUES (:product_id, :name, :product_type, :category, :monthly_cost, :included_gb, :support_tier, :features)",
        products,
    )

    products_by_type = {name: [item for item in products if item["product_type"] == name] for name in TYPES}
    transactions = []
    txn_id = 1
    while len(transactions) < MIN_TRANSACTIONS:
        account = rng.choice(accounts)
        pool = products_by_type[account["account_type"]]
        if rng.random() < 0.12:
            pool = products
        product = rng.choice(pool)
        quantity = rng.randint(1, 4)
        purchased = START + timedelta(days=rng.randint(0, (END - START).days))
        transactions.append(
            (
                f"T{txn_id:04d}",
                account["account_id"],
                product["product_id"],
                quantity,
                round(product["monthly_cost"] * quantity, 2),
                purchased.isoformat(),
            )
        )
        txn_id += 1
    conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?)", transactions)

    conn.executemany(
        "INSERT INTO subscription_plans VALUES (?, ?, ?, ?, ?, ?)",
        PLAN_SPECS,
    )
    plans_by_type = {name: [plan for plan in PLAN_SPECS if plan[2] == name] for name in TYPES}
    subscriptions = []
    for index, account in enumerate(accounts, start=1):
        plan = rng.choice(plans_by_type[account["account_type"]])
        product = rng.choice(products_by_type[account["account_type"]])
        subscriptions.append(
            (
                f"S{index:03d}",
                account["account_id"],
                plan[0],
                product["product_id"],
                START.isoformat(),
                "active",
            )
        )
    conn.executemany("INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?, ?)", subscriptions)

    conn.commit()
    counts = {
        "accounts": conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0],
        "daily_usage": conn.execute("SELECT COUNT(*) FROM daily_usage").fetchone()[0],
        "products": conn.execute("SELECT COUNT(*) FROM products").fetchone()[0],
        "transactions": conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0],
        "plans": conn.execute("SELECT COUNT(*) FROM subscription_plans").fetchone()[0],
        "subscriptions": conn.execute("SELECT COUNT(*) FROM subscriptions").fetchone()[0],
    }
    conn.close()
    print(f"Wrote {path}")
    for key, value in counts.items():
        print(f"{key}: {value}")
    return path


if __name__ == "__main__":
    generate()
