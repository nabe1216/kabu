#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EDINET DB の REST API の「形」だけを確かめる（点検キット v0.5 の下見。2026年12月10日に追加）。

- キーは環境変数 EDINETDB_API_KEY（GitHub の Secrets）。ないときは、キーなし（EDINET DB の Anonymous 枠。
  1日100回・IP ごと）で、キーなしで使える所だけを試す（使えない所は 401 が返る）。
- このリポジトリは公開なので、記録（ログ）には数字の中身を出さない。出すのは、状態コード・回数の残り・
  項目名（キー）・行の数・年度の並び・検索の総数だけ。EDINET DB のデータはファイルにも残さない。
- 使う回数：13回前後（無料は1日100回。MCP と合算）。v0.7 の下見（開示の一覧・株式併合の年の配当・保険会社の売上）を12月10日に足した。
"""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://edinetdb.jp/v1"
KEY = os.environ.get("EDINETDB_API_KEY", "").strip()
CODE = os.environ.get("PROBE_EDINET_CODE", "E02144").strip() or "E02144"
SEC = os.environ.get("PROBE_SEC_CODES", "7203,8058,8309,8750").strip() or "7203,8058,8309,8750"


def get(path, params=None):
    q = urllib.parse.urlencode(params or {}, doseq=True)
    url = BASE + path + ("?" + q if q else "")
    headers = {"User-Agent": "kohaito-kit-probe/0.7", "Accept": "application/json"}
    if KEY:
        headers["X-API-Key"] = KEY
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()
    except Exception as e:                                   # つながらない等
        return None, {}, str(e).encode()


def shape(o, depth=0, maxd=4):
    """値を出さずに、形（キー・型・長さ）だけを返す。"""
    if depth >= maxd:
        return type(o).__name__
    if isinstance(o, dict):
        return {k: shape(v, depth + 1, maxd) for k, v in o.items()}
    if isinstance(o, list):
        if not o:
            return "list[0]"
        keys = set()
        for x in o[:50]:
            if isinstance(x, dict):
                keys.update(x.keys())
        if keys:
            first = next((x for x in o if isinstance(x, dict)), {})
            sub = {k: shape(first.get(k), depth + 2, maxd) for k in sorted(keys)}
            return {f"list[{len(o)}] of dict": sub}
        return f"list[{len(o)}] of {type(o[0]).__name__}"
    return type(o).__name__


def show(label, path, params=None, extra=None):
    st, h, body = get(path, params)
    hk = {k.lower(): v for k, v in h.items()}
    print(f"\n### {label}")
    print(f"GET {path} {sorted((params or {}).keys())} → {st}  大きさ {len(body):,} バイト"
          f"  X-Unit-Cost={hk.get('x-unit-cost')}  X-RateLimit-Remaining={hk.get('x-ratelimit-remaining')}")
    try:
        obj = json.loads(body)
    except ValueError:
        print("（JSON ではない応答）", body[:200].decode("utf-8", "replace") if st and st >= 400 else "")
        return None
    if st and st >= 400:
        print("エラーの応答：", json.dumps(obj, ensure_ascii=False)[:400])
        return None
    print(json.dumps(shape(obj), ensure_ascii=False, indent=1)[:6000])
    if extra:
        extra(obj)
    return obj


def years_of(rows):
    ys = []
    for r in rows or []:
        if isinstance(r, dict):
            ys.append(r.get("fiscal_year", r.get("fiscalYear")))
    return ys


def rows_of(o):
    rows = o.get("data") if isinstance(o, dict) else o
    if isinstance(o, dict) and not isinstance(rows, list):
        rows = next((v for v in o.values() if isinstance(v, list)), [])
    return [r for r in (rows or []) if isinstance(r, dict)]


def presence(rows, words):
    """項目名に words のどれかを含む項目について、値が入っている年度だけを出す（値そのものは出さない）。"""
    out = {}
    for r in rows:
        y = r.get("fiscal_year", r.get("fiscalYear"))
        for k, v in r.items():
            if any(w in k.lower() for w in words):
                out.setdefault(k, [])
                if v not in (None, "", 0):
                    out[k].append(y)
    for k in sorted(out):
        print(f"  {k}: 値のある年度 {out[k]}")


def codes_of(o):
    m = {}
    for c in rows_of(o) or (o.get("companies") if isinstance(o, dict) else []) or []:
        if isinstance(c, dict):
            sc = str(c.get("sec_code") or c.get("secCode") or "")[:4]
            ec = c.get("edinet_code") or c.get("edinetCode")
            if sc and ec:
                m[sc] = ec
    return m


def main():
    if not KEY:
        print("EDINETDB_API_KEY が登録されていません。キーなし（Anonymous 枠）で、使える所だけ試します。")
        show("会社の検索（キー不要）", "/search", {"q": "7203"})
    show("回数の残り", "/usage", None, lambda o: print("plan:", o.get("plan"), o.get("plan_label"),
                                                     "daily_limit:", o.get("daily_limit"), "monthly_limit:", o.get("monthly_limit")))
    comp = show("証券コードで引く（50社まで）", "/companies", {"sec_code": SEC})

    def fin_extra(o):
        rows = o.get("data") if isinstance(o, dict) else o
        if isinstance(o, dict) and not isinstance(rows, list):
            rows = next((v for v in o.values() if isinstance(v, list)), [])
        print("行の数:", len(rows or []), " 年度:", years_of(rows))
    show("決算データ（年次・years=10）", f"/companies/{CODE}/financials", {"years": 10, "include_nulls": "true"}, fin_extra)
    show("決算データ（年次・years を付けない）", f"/companies/{CODE}/financials", {}, fin_extra)
    def earn_extra(o):
        rows = rows_of(o)
        print("行の数:", len(rows), " 期と四半期:",
              [(r.get("fiscal_year", r.get("fiscalYear")), r.get("quarter"), r.get("period_end") or r.get("periodEnd"))
               for r in rows])
    show("決算短信（limit=5。キット v0.7 の取り方）", f"/companies/{CODE}/earnings", {"limit": 5}, earn_extra)

    def tb_extra(o):
        secs = o.get("sections") if isinstance(o, dict) else None
        if isinstance(secs, list):
            for s in secs:
                if isinstance(s, dict):
                    print("section:", s.get("section") or s.get("key") or s.get("name"), " 文字数:", len(str(s.get("content") or "")))
        elif isinstance(secs, dict):
            for k, v in secs.items():
                print("section:", k, " 文字数:", len(str(v.get("content") if isinstance(v, dict) else v)))
    show("配当政策の文（full=true）", f"/companies/{CODE}/text-blocks", {"sections": "dividend-policy", "full": "true"}, tb_extra)

    def scr_extra(o):
        cs = o.get("companies") or o.get("data") or o.get("results") or []
        print("total:", o.get("total"), " 返った社数:", len(cs), " paging:", o.get("paging"))
        if cs and isinstance(cs[0], dict):
            cr = cs[0].get("conditionResults") or cs[0].get("condition_results")
            if cr:
                print("条件ごとの年度:", [(x.get("metric"), x.get("fiscalYears") or x.get("fiscal_years")) for x in cr])
    big = -1e12
    show("一括の検索（予想 DOE・500社）", "/screener",
         {"conditions": json.dumps([{"metric": "forecast-doe", "operator": "gte", "value": -1e6}]), "market": "prime", "limit": 500}, scr_extra)
    conds = [{"metric": "doe", "operator": "gte", "value": -1e6, "years_ago": i} for i in range(10)]
    conds += [{"metric": "net-assets", "operator": "gte", "value": big, "years_ago": i} for i in range(10)]
    show("一括の検索（DOE・純資産の10年分 years_ago）", "/screener",
         {"conditions": json.dumps(conds), "market": "prime", "limit": 5}, scr_extra)
    conds = [{"metric": m, "operator": "gte", "value": -1e6} for m in ("bps", "payout-ratio", "equity-ratio")]
    show("一括の検索（1株純資産・配当性向・自己資本比率）", "/screener",
         {"conditions": json.dumps(conds), "market": "prime", "limit": 5}, scr_extra)

    # キット v0.7 の下見：開示の一覧（差分の取り直し）・株式併合の年の配当の項目・保険会社の売上の項目
    import datetime as _dt
    since = (_dt.date.today() - _dt.timedelta(days=2)).isoformat()

    def ev_extra(o):
        if isinstance(o, dict):
            rows = o.get("events") or o.get("data") or []
        else:
            rows = o if isinstance(o, list) else []
        print("件数:", len(rows), " total:", o.get("total") if isinstance(o, dict) else None,
              " 種類:", sorted({str(r.get("event_type")) for r in rows if isinstance(r, dict)}))
        keys = sorted({k for r in rows if isinstance(r, dict) for k in r})
        print("行の項目:", keys)
    show("開示の一覧（detected_since・limit=5）", "/events",
         {"detected_since": since + "T00:00:00Z", "limit": 5}, ev_extra)
    show("開示の一覧（種類で絞る・limit=5）", "/events",
         {"since": since, "event_type": "earnings_summary", "limit": 5}, ev_extra)

    m = codes_of(comp) if comp else {}
    print("\n証券コード → EDINET コード:", m)
    for sc, label, words in (("8309", "株式併合の年（2017年）の配当の項目", ("divid", "dps")),
                             ("8750", "保険会社の売上の項目", ("revenue", "sales", "income", "premium"))):
        ec = m.get(sc)
        if not ec:
            print(f"\n### {label}：{sc} の EDINET コードが分からないので飛ばす（PROBE_SEC_CODES に {sc} を入れる）")
            continue
        o = show(f"{label}（{sc}）", f"/companies/{ec}/financials", {"years": 10, "include_nulls": "true"})
        if o:
            presence(rows_of(o), words)
    return 0


if __name__ == "__main__":
    sys.exit(main())
