import pandas as pd
from pathlib import Path
import re

# ========= 1. 讀檔 =========
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
sample_path = f"{DATA_DIR}/crime_sample_20000_with_laws.csv"
law_files = {
    "中華民國刑法": f"{DATA_DIR}/刑法_整理後.csv",
    "毒品危害防制條例": f"{DATA_DIR}/毒品危害防制條例_整理後.csv",
    "兒童及少年性剝削防制條例": f"{DATA_DIR}/兒少性剝削防制條例_整理後.csv",
    "槍砲彈藥刀械管制條例": f"{DATA_DIR}/槍砲彈藥刀械管制條例_整理後.csv",
}

df = pd.read_csv(sample_path, dtype=str).fillna("")

# ========= 2. 建立各法律的查詢字典 =========
# 格式: {法律名稱: {條號: 可易科罰金}}
law_dicts = {}

for law_name, file_path in law_files.items():
    law_df = pd.read_csv(file_path, dtype=str).fillna("")

    law_df["法"] = law_df["法"].astype(str).str.strip()
    law_df["可易科罰金"] = law_df["可易科罰金"].astype(str).str.strip()

    mapping = (
        law_df.drop_duplicates(subset=["法"])
              .set_index("法")["可易科罰金"]
              .to_dict()
    )

    law_dicts[law_name] = mapping

# ========= 3. 拆條號 =========
def parse_articles(article_str):
    """
    例如:
    '38 40.2 47 51 55 59' -> ['38', '40.2', '47', '51', '55', '59']
    '0' -> []
    '' -> []
    """
    s = str(article_str).strip()
    if s == "" or s == "0":
        return []

    articles = re.split(r"\s+", s)
    articles = [a.strip() for a in articles if a.strip() and a.strip() != "0"]
    return articles

# ========= 4. 判斷每一列 =========
def judge_commutable(row, law_dicts, law_order):
    """
    規則：
    - 依序檢查四部法律
    - 拆出每個條號逐一比對
    - 如果條號查不到 => 跳過
    - 如果有任何查到的條號，其可易科罰金 == 0 => 回傳 0
    - 否則回傳 1
    """
    for law_name in law_order:
        articles = parse_articles(row.get(law_name, ""))
        mapping = law_dicts[law_name]

        for article in articles:
            # 查不到就跳過
            if article not in mapping:
                continue

            # 只要有一條是 0，整列就是 0
            if str(mapping[article]) == "0":
                return 0

    return 1

law_order = [
    "中華民國刑法",
    "毒品危害防制條例",
    "兒童及少年性剝削防制條例",
    "槍砲彈藥刀械管制條例"
]

# ========= 5. 新增欄位 =========
df["可易科罰金"] = df.apply(
    lambda row: judge_commutable(row, law_dicts, law_order),
    axis=1
)

# ========= 6. 輸出 =========
output_path = f"{DATA_DIR}/crime_sample_20000_with_laws_marked.csv"
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"完成，已輸出到: {output_path}")
print(df[["中華民國刑法", "毒品危害防制條例", "兒童及少年性剝削防制條例", "槍砲彈藥刀械管制條例", "可易科罰金"]].head())