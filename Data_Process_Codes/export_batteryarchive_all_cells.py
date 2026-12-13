import re
import json
import pandas as pd
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout


DASHBOARD_URL = "https://database.batteryarchive.org/public/dashboards/dG5C30gXNzH77rMeApZ4lIOrjy0m7pencFScWFA5"

OUT_XLSX = "dataset_info.xlsx"

def looks_like_cell_list(payload: dict) -> bool:
    """
    Redash 常见返回结构中，真正的数据通常在 data.rows / query_result.data.rows 等位置。
    我们用“是否包含 cell_id/Cell ID/ah/cathode 等列”来判断是否是 cell list。
    """
    def extract_rows_and_cols(obj):

        candidates = []
        if isinstance(obj, dict):

            qr = obj.get("query_result")
            if isinstance(qr, dict):
                data = qr.get("data", {})
                rows = data.get("rows")
                cols = data.get("columns")
                candidates.append((rows, cols))

            data = obj.get("data")
            if isinstance(data, dict):
                candidates.append((data.get("rows"), data.get("columns")))
        return candidates

    for rows, cols in extract_rows_and_cols(payload):
        if isinstance(rows, list) and len(rows) > 0:

            if isinstance(rows[0], dict):
                keys = set(k.lower() for k in rows[0].keys())
                if ("cell id" in keys) or ("cell_id" in keys) or ("cellid" in keys):
                    return True

                if ("cathode" in keys) and ("ah" in keys):
                    return True
    return False

def extract_rows(payload: dict) -> list[dict]:

    if isinstance(payload, dict):
        if isinstance(payload.get("query_result"), dict):
            data = payload["query_result"].get("data", {})
            rows = data.get("rows")
            if isinstance(rows, list):
                return rows
        if isinstance(payload.get("data"), dict):
            rows = payload["data"].get("rows")
            if isinstance(rows, list):
                return rows
    return []

def main():
    captured = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        def on_response(resp):
            try:
                ct = resp.headers.get("content-type", "")
                if "application/json" not in ct:
                    return
                data = resp.json()
                if looks_like_cell_list(data):
                    captured.append(data)
            except Exception:
                return

        page.on("response", on_response)

        page.goto(DASHBOARD_URL, wait_until="networkidle", timeout=120_000)


        try:
            page.wait_for_timeout(10_000)
        except PWTimeout:
            pass

        browser.close()

    if not captured:
        raise RuntimeError(
            "未捕获到 cell list 的 JSON 返回。可能原因：页面加载策略变化/需要更长等待/接口非 JSON。\n"
            "建议：用浏览器开发者工具 Network 里确认表格请求的返回类型，并把请求 URL 发我。"
        )


    best = max(captured, key=lambda d: len(extract_rows(d)))
    rows = extract_rows(best)

    df = pd.DataFrame(rows)



    if "Cell ID" not in df.columns and "cell_id" in df.columns:
        df.rename(columns={"cell_id": "Cell ID"}, inplace=True)



    if "ah" in df.columns:
        df.rename(columns={"ah": "Ah (标称容量/标况容量)"}, inplace=True)
    elif "Ah" in df.columns:
        df.rename(columns={"Ah": "Ah (标称容量/标况容量)"}, inplace=True)



    key_order = [c for c in ["Cell ID", "Ah (标称容量/标况容量)"] if c in df.columns]
    remaining = [c for c in df.columns if c not in key_order]
    df = df[key_order + remaining]


    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="cells")

    print(f"OK: 导出 {len(df)} 条电芯样本到 {OUT_XLSX}")

if __name__ == "__main__":
    main()
