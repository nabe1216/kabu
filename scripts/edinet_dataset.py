#!/usr/bin/env python3
"""
点検キット用の「決算データの一覧」を、EDINET（金融庁）の有価証券報告書から作る（2026年12月8日に追加）。

ねらい：読む人が証券会社の検索結果（CSV）を渡すだけで、過去10年の配当・利益などの条件を判定できるようにする。
        そのための会社ごとの過去の数字を、ここで月1回まとめて作る。J-Quants の値は使わない（配れるのは EDINET の値だけ）。

2つの仕事に分けてある。
  fetch：EDINET API で、対象の会社の有価証券報告書（過去10年ぶん）と最新の半期報告書を探し、
         XBRL を CSV にしたもの（type=5）から、判定に使いそうな数字の行だけを抜いて控える（edinet_cache/facts/<コード>.json.gz）。
         1回で終わらなければ、次の実行で続きから取る（取った書類は取り直さない）。
  build：控えから、会社ごとの並び（配当・株数・利益など）を組み立てて data/kit_dataset.json に出す。通信はしない。
         組み立ての決まりを直したときは、build だけやり直せばよい。

出典：EDINET（金融庁）。公共データ利用規約（第1.0版）に従い、結果のファイルに出典と、加工したことを書く。
API の利用規約に合わせ、1秒に1回より速くは呼ばない。

使い方：
  EDINET_API_KEY=… python scripts/edinet_dataset.py fetch [--codes 7203,8058] [--max-docs 0] [--max-minutes 320] [--years 10]
  python scripts/edinet_dataset.py build [--report]
  python scripts/edinet_dataset.py --selftest      （作り物のデータで、読み取りと組み立てを確かめる。キー不要）
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import re
import sys
import time
import unicodedata
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edinet_policy import JST, KeyError_, _decode, http_get, target_codes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LISTS = ROOT / 'edinet_cache' / 'lists_ds'        # 書類一覧の控え（Actions のキャッシュ。リポジトリには入れない）
FACTS = ROOT / 'edinet_cache' / 'facts'           # 会社ごとの、抜き出した行の控え
OUT = ROOT / 'data' / 'kit_dataset.json'
POLICY = ROOT / 'data' / 'dividend_policy.json'
RESULTS = ROOT / 'data' / 'results.json'
EXTRACT_VERSION = 1                                # 抜き出す行の決まりを変えたら上げる（全部を取り直す）
SOURCE_NOTE = ('出典：金融庁 EDINET 閲覧（提出）サイトに提出された有価証券報告書・半期報告書（公共データ利用規約 第1.0版）。'
               '点検キットが、判定に使う数字を抜き出して並べ直した。値は各社が載せたとおりで、分割・併合の直しは入れていない')

DOC_ANNUAL, DOC_SEMI = '120', '160'               # 有価証券報告書／半期報告書
KEEP_TYPES = (DOC_ANNUAL, '130', DOC_SEMI, '170')  # 訂正（130・170）は一覧に残すだけ（今は読まない）

# 抜き出す行：要素名（「:」のあと）がこれに当たるもの。文章（長い値）は捨てる
KEEP = re.compile(
    r'(SummaryOfBusinessResults$|Dividend|IssuedShares|TreasuryS|OwnName|NumberOfShares|DEI$|'
    r'^(OperatingIncome|OperatingProfitLoss|OperatingProfit|BusinessProfit|OperatingRevenue1|NetSales|Revenue|OrdinaryIncome|'
    r'ProfitLoss|ProfitLossAttributableToOwnersOfParent|NetAssets|Assets|EquityAttributableToOwnersOfParent|TreasuryStock)'
    r'(IFRS|USGAAP)?$)')
MAX_VALUE_LEN = 80
DUMP_CODES: list[str] = []   # build --report で中身を書き出す会社（組み立ての決まりを直すとき用）
MAX_FACTS_PER_DOC = 2500


# ---------------------------------------------------------------------------
# 取る（fetch）
# ---------------------------------------------------------------------------
def day_list(d: date, key: str, today: date) -> list[dict]:
    """その日に出た書類のうち、有価証券報告書・半期報告書（と訂正）。7日より前の日は控えを使う。"""
    LISTS.mkdir(parents=True, exist_ok=True)
    f = LISTS / f'{d.isoformat()}.json'
    if f.exists() and (today - d).days > 7:
        try:
            return json.loads(f.read_text(encoding='utf-8'))
        except Exception:
            pass
    js = http_get('documents.json', {'date': d.isoformat(), 'type': 2}, key)
    meta = (js or {}).get('metadata', {})
    if str(meta.get('status', '200')) in ('401', '403'):
        raise KeyError_(meta)
    rows = [{k: r.get(k) for k in ('docID', 'edinetCode', 'secCode', 'filerName', 'docTypeCode', 'ordinanceCode', 'formCode',
                                   'submitDateTime', 'periodStart', 'periodEnd', 'csvFlag', 'xbrlFlag', 'withdrawalStatus', 'parentDocID')}
            for r in (js or {}).get('results') or [] if r.get('docTypeCode') in KEEP_TYPES and r.get('secCode')]
    f.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    return rows


def extract_facts(data: bytes) -> tuple[list[list], str]:
    """type=5 の ZIP から、会社の本文の CSV（jpcrp…）を読み、KEEP に当たる行だけを [要素名, コンテキスト, 値, 単位] で返す。"""
    out, used = [], ''
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.csv') and 'jpaud' not in n.lower()]
        names.sort(key=lambda n: (0 if 'jpcrp' in n.lower() else 1, n))
        for name in names:
            txt = _decode(z.read(name))
            first = txt.split('\n', 1)[0]
            delim = '\t' if first.count('\t') >= first.count(',') else ','
            ei = ci = vi = ui = None
            for row in csv.reader(io.StringIO(txt), delimiter=delim):
                if not row:
                    continue
                if ei is None:
                    cells = [c.strip() for c in row]
                    if '要素ID' in cells and '値' in cells:
                        ei, ci, vi = cells.index('要素ID'), cells.index('コンテキストID'), cells.index('値')
                        ui = cells.index('ユニットID') if 'ユニットID' in cells else None
                    continue
                if len(row) <= max(ei, ci, vi):
                    continue
                el, val = row[ei].strip(), row[vi].strip()
                local = el.split(':', 1)[-1]
                if not KEEP.search(local) or len(val) > MAX_VALUE_LEN or val == '':
                    continue
                out.append([el, row[ci].strip(), val, (row[ui].strip() if ui is not None and ui < len(row) else '')])
                if len(out) >= MAX_FACTS_PER_DOC:
                    break
            if out:
                used = name
                break                                    # 本文の CSV は1つ（jpcrp…）。見つかったら、ほかは読まない
    return out, used


def load_facts(code: str) -> dict:
    f = FACTS / f'{code}.json.gz'
    if not f.exists():
        return {'code': code, 'version': EXTRACT_VERSION, 'docs': {}}
    try:
        js = json.loads(gzip.decompress(f.read_bytes()).decode('utf-8'))
        if js.get('version') == EXTRACT_VERSION:
            return js
    except Exception:
        pass
    return {'code': code, 'version': EXTRACT_VERSION, 'docs': {}}


def save_facts(js: dict) -> None:
    FACTS.mkdir(parents=True, exist_ok=True)
    (FACTS / f"{js['code']}.json.gz").write_bytes(gzip.compress(json.dumps(js, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), 6))


def priority_order(codes: dict[str, str]) -> list[str]:
    """先に取る順：本番の判定で利回り3％以上の会社 → そのほか。途中で止まっても、使う会社から埋まるようにする。"""
    hi = set()
    try:
        for s in json.loads(RESULTS.read_text(encoding='utf-8')).get('stocks', []):
            if (s.get('current_yield') or 0) >= 2.5:
                hi.add(str(s['code'])[:4].upper())
    except Exception:
        pass
    return sorted(codes, key=lambda c: (0 if c in hi else 1, c))


def cmd_fetch(a) -> int:
    key = os.environ.get('EDINET_API_KEY', '').strip()
    if not key:
        print('EDINET の API キー（GitHub の Secrets の EDINET_API_KEY）が登録されていません。何もせずに終わります。')
        return 0
    today = datetime.now(JST).date()
    codes = target_codes()
    if a.codes:
        want = {c.strip().upper()[:4] for c in a.codes.split(',') if c.strip()}
        codes = {c: n for c, n in codes.items() if c in want} or {c: '' for c in want}
    days = min(int(a.years * 365.25) + 5, 3650)          # 書類一覧 API は、10年より前の日付を受け付けない
    print(f'対象 {len(codes)}社。{days}日（約{a.years}年）さかのぼって、有価証券報告書と半期報告書を探します')
    t0 = time.time()
    by_code: dict[str, list[dict]] = {}
    try:
        for i in range(days + 1):
            d = today - timedelta(days=i)
            for r in day_list(d, key, today):
                c = str(r['secCode'])[:4].upper()
                if c in codes and str(r.get('withdrawalStatus') or '0') == '0' and r.get('docTypeCode') in (DOC_ANNUAL, DOC_SEMI):
                    by_code.setdefault(c, []).append(r)
            if i and i % 365 == 0:
                print(f'  {i}日分の一覧を見た（{(time.time() - t0) / 60:.0f}分）')
            if (time.time() - t0) / 60 > a.max_minutes:
                print(f'一覧を見るだけで時間（{a.max_minutes:.0f}分）になった。控えは残っているので、もう一度動かすと続きから進む')
                return 0
    except KeyError_ as e:
        print(f'EDINET が API キーを受け付けませんでした（{e}）。GitHub の Secrets の EDINET_API_KEY を確かめてください。')
        return 2
    print(f'一覧を見終わった（{(time.time() - t0) / 60:.0f}分）。書類が見つかった会社 {len(by_code)}社')

    n_read = n_skip = n_fail = 0
    stopped = False
    for c in priority_order(codes):
        docs = by_code.get(c) or []
        # 有価証券報告書：決算期ごとに、いちばん新しく出たもの1つ。半期報告書：いちばん新しい1つだけ
        annual: dict[str, dict] = {}
        for r in docs:
            if r['docTypeCode'] == DOC_ANNUAL and r.get('periodEnd'):
                p = r['periodEnd']
                if p not in annual or (r.get('submitDateTime') or '') > (annual[p].get('submitDateTime') or ''):
                    annual[p] = r
        semis = sorted([r for r in docs if r['docTypeCode'] == DOC_SEMI and r.get('periodEnd')], key=lambda r: (r['periodEnd'], r.get('submitDateTime') or ''))
        want = sorted(annual.values(), key=lambda r: r['periodEnd'], reverse=True)[:a.years + 1] + semis[-1:]
        js = load_facts(c)
        changed = False
        for r in want:
            if r['docID'] in js['docs']:
                n_skip += 1
                continue
            if (a.max_docs and n_read >= a.max_docs) or (time.time() - t0) / 60 > a.max_minutes:
                stopped = True
                break
            meta = {k: r.get(k) for k in ('docTypeCode', 'periodStart', 'periodEnd', 'formCode', 'filerName', 'edinetCode')}
            meta['submitted'] = (r.get('submitDateTime') or '')[:10]
            facts, used = [], ''
            try:
                if str(r.get('csvFlag')) == '1':
                    z = http_get(f'documents/{r["docID"]}', {'type': 5}, key, binary=True)
                    if z:
                        facts, used = extract_facts(z)
            except KeyError_ as e:
                print(f'EDINET が API キーを受け付けませんでした（{e}）。')
                return 2
            except (zipfile.BadZipFile, RuntimeError) as e:
                print(f'  {c} {r.get("filerName")} {r["docID"]}：読めなかった（{e}）')
                n_fail += 1
            meta['file'] = used.rsplit('/', 1)[-1][:60]
            js['docs'][r['docID']] = {'meta': meta, 'facts': facts}
            js['name'] = codes.get(c) or r.get('filerName')
            changed = True
            n_read += 1
            if n_read % 200 == 0:
                print(f'  {n_read}件の書類を読んだ（{(time.time() - t0) / 60:.0f}分）')
        if changed:
            save_facts(js)
        if stopped:
            break
    left = sum(1 for c in codes if not (FACTS / f'{c}.json.gz').exists())
    print(f'\n今回読んだ書類 {n_read}件／すでに取ってあった {n_skip}件／読めなかった {n_fail}件／まだ1件も取れていない会社 {left}社')
    if stopped:
        print(f'時間（{a.max_minutes:.0f}分）か上限で打ち切った。もう一度動かすと続きから取る')
    return 0


# ---------------------------------------------------------------------------
# 組み立てる（build）
# ---------------------------------------------------------------------------
YEARS = ['CurrentYear', 'Prior1Year', 'Prior2Year', 'Prior3Year', 'Prior4Year']
NONCON = '_NonConsolidatedMember'


def num(v):
    try:
        x = float(str(v).replace(',', ''))
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def norm_name(s) -> str:
    """会社名を比べやすくする（全角・半角、空白、「株式会社」「(株)」「自己保有株式」、かっこを取る）。"""
    s = unicodedata.normalize('NFKC', str(s or ''))
    s = re.sub(r'\s', '', s)
    s = re.sub(r'株式会社|\(株\)|自己保有株式|[()\[\]【】「」]', '', s)
    return s.lower()


class Doc:
    """1つの書類から抜き出した行を、（要素名の「:」のあと, コンテキスト）で引けるようにしたもの。"""

    def __init__(self, meta: dict, facts: list[list]):
        self.meta = meta
        self.map: dict[tuple[str, str], str] = {}
        self.rows = facts
        for el, ctx, val, *_ in facts:
            self.map.setdefault((el.split(':', 1)[-1], ctx), val)
        # 連結の決算を作っている会社か（DEI の「連結決算の有無」。なければ、主要な経営指標に連結の欄があるか）
        dei = next((v for (nm, _), v in self.map.items() if nm == 'WhetherConsolidatedFinancialStatementsArePreparedDEI'), None)
        if dei is not None:
            self.consolidated = str(dei).strip().lower() == 'true'
        else:
            self.consolidated = any(nm.endswith('SummaryOfBusinessResults') and ctx in ('CurrentYearDuration', 'CurrentYearInstant')
                                    for nm, ctx in self.map)
        # 書類の期末。半期報告書の一覧の periodEnd は事業年度の末日なので、DEI の「当会計期間終了日」（中間期の末日）を使う
        self.end = meta.get('periodEnd') or ''
        if meta.get('docTypeCode') in (DOC_SEMI, '170'):
            pe = next((str(v) for (nm, _), v in self.map.items() if nm == 'CurrentPeriodEndDateDEI'), '')
            if re.fullmatch(r'\d{4}-\d{2}-\d{2}', pe):
                self.end = pe
            elif re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(meta.get('periodStart') or '')):
                ps = meta['periodStart']
                y, m = int(ps[:4]), int(ps[5:7]) + 6
                y, m = (y + 1, m - 12) if m > 12 else (y, m)
                self.end = (date(y, m, 1) - timedelta(days=1)).isoformat()

    def get(self, names, year='CurrentYear', kind='Duration', prefer='con'):
        """コンテキスト（連結＝メンバーなし／個別＝_NonConsolidatedMember）ごとに、names の順に探す。
        prefer='con'：連結の会社は連結の値だけ（個別の値で代わりにしない。IFRS の会社で、個別の日本基準の値を拾ってしまうのを防ぐ）。
        prefer='non'：個別を先に見る（1株配当・発行済株式数は、提出会社の欄に載る）。"""
        con, non = f'{year}{kind}', f'{year}{kind}{NONCON}'
        if prefer == 'non':
            ctxs = [non, con]
        elif self.consolidated:
            ctxs = [con]
        else:
            ctxs = [con, non]
        names = [names] if isinstance(names, str) else names
        for ctx in ctxs:
            for nm in names:
                v = num(self.map.get((nm, ctx)))
                if v is not None:
                    return v
        return None

    def find(self, pattern, ctx_prefix):
        """要素名が pattern に当たり、コンテキストが ctx_prefix で始まる行の (要素名, コンテキスト, 値)。"""
        rx = re.compile(pattern)
        return [(el.split(':', 1)[-1], ctx, num(val)) for el, ctx, val, *_ in self.rows
                if rx.search(el.split(':', 1)[-1]) and ctx.startswith(ctx_prefix) and num(val) is not None]


REV = ['NetSalesSummaryOfBusinessResults', 'RevenueIFRSSummaryOfBusinessResults', 'RevenuesUSGAAPSummaryOfBusinessResults',
       'OperatingRevenue1SummaryOfBusinessResults', 'OperatingRevenue2SummaryOfBusinessResults', 'OrdinaryIncomeSummaryOfBusinessResults',
       'NetSalesIFRSSummaryOfBusinessResults', 'RevenueSummaryOfBusinessResults', 'GrossOperatingRevenueSummaryOfBusinessResults']
REV_RX = re.compile(r'^(NetSales|Revenue|OperatingRevenue|GrossOperatingRevenue|OrdinaryRevenue)\w*SummaryOfBusinessResults$')
NI = ['ProfitLossAttributableToOwnersOfParentSummaryOfBusinessResults', 'ProfitLossAttributableToOwnersOfParentIFRSSummaryOfBusinessResults',
      'NetIncomeLossAttributableToOwnersOfParentUSGAAPSummaryOfBusinessResults', 'NetIncomeLossSummaryOfBusinessResults']
EPS = ['BasicEarningsLossPerShareSummaryOfBusinessResults', 'BasicEarningsLossPerShareIFRSSummaryOfBusinessResults',
       'BasicEarningsLossPerShareUSGAAPSummaryOfBusinessResults']
BPS = ['NetAssetsPerShareSummaryOfBusinessResults', 'EquityToAssetPerShareIFRSSummaryOfBusinessResults',
       'EquityAttributableToOwnersOfParentPerShareIFRSSummaryOfBusinessResults', 'EquityAttributableToOwnersOfParentPerShareUSGAAPSummaryOfBusinessResults']
EQR = ['EquityToAssetRatioSummaryOfBusinessResults', 'RatioOfOwnersEquityToGrossAssetsIFRSSummaryOfBusinessResults',
       'EquityToAssetRatioIFRSSummaryOfBusinessResults', 'EquityToAssetRatioUSGAAPSummaryOfBusinessResults']
NAS = ['NetAssetsSummaryOfBusinessResults', 'EquityAttributableToOwnersOfParentIFRSSummaryOfBusinessResults',
       'EquityAttributableToOwnersOfParentUSGAAPSummaryOfBusinessResults', 'TotalEquityIFRSSummaryOfBusinessResults']
OPI = ['OperatingIncome', 'OperatingProfitLossIFRS', 'OperatingIncomeLossUSGAAPSummaryOfBusinessResults', 'OperatingProfitLossIFRSSummaryOfBusinessResults',
       'OperatingIncomeIFRS', 'OperatingProfitIFRS', 'OperatingProfitLoss']
DPS, DPS_INT = 'DividendPaidPerShareSummaryOfBusinessResults', 'InterimDividendPaidPerShareSummaryOfBusinessResults'
SHARES = 'TotalNumberOfIssuedSharesSummaryOfBusinessResults'
WHOLE = [1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 20, 25, 50, 100, 1 / 2, 1 / 5, 1 / 10]


def shift_year(iso: str, n: int) -> str:
    """決算期の末日（YYYY-MM-DD）を n 年前にする（うるう年の2月29日は28日に）。"""
    y, m, d = int(iso[:4]), int(iso[5:7]), int(iso[8:10])
    if m == 2 and d == 29:
        d = 28
    return f'{y - n:04d}-{m:02d}-{d:02d}'


def snap_whole(r: float, tol: float = 0.015):
    for k in WHOLE:
        if abs(r / k - 1.0) <= tol:
            return float(k)
    return None


def assemble(code: str, js: dict, today: date) -> tuple[dict | None, dict]:
    """1社ぶんの控えから、一覧の1社ぶんを作る。返り値 (会社のデータ, 作るときに気づいたことの数え)。"""
    stat = Counter()
    docs = [Doc(v['meta'], v['facts']) for v in js.get('docs', {}).values()]
    # 有価証券報告書は内国会社の様式（formCode 03…）だけ。同じ証券コードで、別の様式（09A000 など）の報告書が出ていることがある
    annual = sorted([d for d in docs if d.meta.get('docTypeCode') == DOC_ANNUAL and d.end and d.rows
                     and str(d.meta.get('formCode') or '03').startswith('03')], key=lambda d: d.end)
    semi = sorted([d for d in docs if d.meta.get('docTypeCode') == DOC_SEMI and d.end and d.rows], key=lambda d: d.end)
    if not annual:
        return None, Counter({'有価証券報告書の数字がない': 1})
    own = {d.end: d for d in annual}                       # その決算期の、もとの有価証券報告書
    # 決算期の並び：もとの報告書がある期 ＋ いちばん古い報告書の「前の4期」（配当と株数だけ使う）
    oldest = annual[0]
    periods = sorted(set(own) | {shift_year(oldest.end, n) for n in range(1, 5)})[-11:]

    def series(fn):
        return [fn(p) for p in periods]

    def from_own(names, kind='Duration', prefer='con'):
        return lambda p: own[p].get(names, 'CurrentYear', kind, prefer) if p in own else None

    def own_or_old(names, kind, prefer):
        """もとの報告書の値。なければ、あとの報告書の「n期前」の欄（配当・株数のように、あとから直さない数字に使う）。"""
        def f(p):
            if p in own:
                v = own[p].get(names, 'CurrentYear', kind, prefer)
                if v is not None:
                    return v
            for d in annual:                              # 古い報告書から順に、その期が「n期前」に当たる欄を探す
                for n in range(1, 5):
                    if d.end > p and shift_year(d.end, n) == p:
                        v = d.get(names, YEARS[n], kind, prefer)
                        if v is not None:
                            return v
            return None
        return f

    dps = series(own_or_old(DPS, 'Duration', 'non'))
    dps_int = series(own_or_old(DPS_INT, 'Duration', 'non'))
    shares = series(own_or_old(SHARES, 'Instant', 'non'))
    net_assets = series(own_or_old(NAS, 'Instant', 'con'))
    def rev_of(p):
        if p not in own:
            return None
        v = own[p].get(REV)
        if v is None:                                      # 会社独自の名前（完成工事高など）：連結の欄の「売上・収益」の形の名前
            d = own[p]
            ctxs = ['CurrentYearDuration'] if d.consolidated else ['CurrentYearDuration', 'CurrentYearDuration' + NONCON]
            for ctx in ctxs:
                v = next((num(val) for (nm, cx), val in d.map.items() if cx == ctx and REV_RX.search(nm) and num(val) is not None), None)
                if v is not None:
                    break
        return v
    revenue = series(rev_of)
    ni = series(from_own(NI))
    op = series(from_own(OPI))
    for i, p in enumerate(periods):                       # 営業利益：その期の報告書になければ、次の期の報告書の「前期」の欄
        if op[i] is None:
            nxt = next((d for d in annual if shift_year(d.end, 1) == p), None)
            if nxt:
                op[i] = nxt.get(OPI, 'Prior1Year', 'Duration', 'con')
    eps = series(from_own(EPS))
    bps = series(from_own(BPS, 'Instant'))
    eqr = series(from_own(EQR, 'Instant'))

    # 配当金の総額：【配当政策】の「基準日が当事業年度に属する剰余金の配当」の表。決議ごとの行（中間・期末など）を足す。
    # 実際の書類では、コンテキストは「FilingDateInstant_Row1Member」のように提出日の時点になっている
    # （2026年12月10日、全社の控えの要素名の数えで確かめた。それまでは「CurrentYear…」で探していて、1件も拾えていなかった）
    def div_total(p):
        if p not in own:
            return None
        rows = {}
        for _, ctx, v in own[p].find(r'TotalAmountOfDividends', ''):
            if ctx.startswith(('FilingDate', 'CurrentYear')) and v is not None and v > 0:
                rows.setdefault(ctx, v)
        if any('NonConsolidated' not in c for c in rows):  # 同じ表が個別の印つきでも載っていたら、印なしだけ使う
            rows = {c: v for c, v in rows.items() if 'NonConsolidated' not in c}
        if not rows:
            stat['配当金の総額が見つからない期'] += 1
            return None
        plain = [v for c, v in rows.items() if '_' not in c]   # 行の印（Row1Member など）のない値
        member = [v for c, v in rows.items() if '_' in c]
        if plain and member:
            s = sum(member)
            if any(abs(x - s) <= max(1.0, s * 0.005) for x in plain):  # 印のない値が「計」の行
                stat['配当金の総額：計の行があった期'] += 1
                return s
            stat['配当金の総額：行の形が読めない期'] += 1      # どれが「計」か分からないときは、空欄にする（まちがった値より安全）
            return None
        return sum(member or plain)

    # 期末の自己株式数：【自己株式等】の表のうち、持ち主が自社の行。相互保有株式（ほかの会社が持つ分）は配当を受け取るので入れない
    def treasury(p):
        if p not in own:
            return None
        d = own[p]
        me = norm_name(d.meta.get('filerName'))
        names = {ctx: norm_name(val) for el, ctx, val, *_ in d.rows
                 if el.split(':', 1)[-1] == 'NameOfShareholderTreasurySharesEtc' and ctx.startswith('CurrentYearInstant')}
        mine = [c for c, nm in names.items() if len(me) >= 2 and nm == me]
        if not mine and len(me) >= 4:
            mine = [c for c, nm in names.items() if nm and (me in nm or (len(nm) >= 4 and nm in me))]
        if mine:
            vals = []
            for c in mine:
                v = num(d.map.get(('TotalNumberOfSharesHeldTreasurySharesEtc', c)))
                if v is None:
                    v = num(d.map.get(('NumberOfSharesHeldInOwnNameTreasurySharesEtc', c)))
                if v is not None:
                    vals.append(v)
            if vals:
                stat['自己株式数：自社の行を使った期'] += 1
                return sum(vals)
        rows = d.find(r'(NumberOfSharesHeldInOwnName|TreasurySharesNumberOfShares|NumberOfTreasuryS)', 'CurrentYear')
        rows = [r for r in rows if 'Instant' in r[1]] or rows
        if not rows:
            stat['自己株式数が見つからない期'] += 1
            return None
        stat['自己株式数：自社の行が分からず、いちばん大きい値を使った期'] += 1
        return max(v for _, _, v in rows)

    tot, tre = series(div_total), series(treasury)
    # 桁の確かめ：配当金の総額を「1株配当 ×（発行済株式数 − 自己株式数）」と比べ、20倍より大きいか50分の1より小さければ、
    # 書類の桁の付け方がおかしいとみて空欄にする（分割の年のずれ（数倍）は残す）。2026年12月10日の全社の突き合わせで、
    # 7,069期のうち ±3％以内が95％。桁が大きく外れたのは2期（100万倍・1,289倍）だけだった
    for i in range(len(periods)):
        dv, sh, t = dps[i], shares[i], tot[i]
        if None not in (dv, sh, t) and dv > 0 and sh > 0:
            base = dv * (sh - (tre[i] or 0))
            if base > 0 and not (0.02 <= t / base <= 20):
                stat['配当金の総額：1株配当と桁が合わず空欄にした期'] += 1
                tot[i] = None

    # 分割・併合の比の手がかり：次の期の報告書が、前の期の1株利益・1株純資産を直しているか（もとの値 ÷ 直した値）
    k_hint = [None] * len(periods)                        # k_hint[i]：期 i-1 → 期 i の報告書のあいだに反映された分割・併合の比
    for i in range(1, len(periods)):
        a, b = own.get(periods[i - 1]), own.get(periods[i])
        if not a or not b:
            continue
        r = []
        for names, kind in ((EPS, 'Duration'), (BPS, 'Instant')):
            o, n = a.get(names, 'CurrentYear', kind), b.get(names, 'Prior1Year', kind)
            if o and n and o > 0 and n > 0:
                r.append(o / n)
        if not r:
            continue
        ks = {(snap_whole(x) if abs(x - 1.0) > 0.02 else 1.0) for x in r}
        if len(ks) == 1 and None not in ks:
            k_hint[i] = ks.pop()
        else:
            stat['1株利益の直しが、きりのよい比でない'] += 1

    # 直近の本決算のあとの株数：最新の報告書の「提出日現在」の発行済株式数。半期報告書があれば、その期末の発行済株式数
    latest = annual[-1]
    filed = latest.find(r'NumberOfIssuedShares.*(FilingDate|AsOfFilingDate)|AsOfFilingDate.*IssuedShares', 'FilingDate')
    shares_latest = max((v for _, _, v in filed), default=None)
    eq_latest, eq_asof = (eqr[-1] if eqr else None), (latest.end + '（本決算）')
    if semi and semi[-1].end > latest.end:
        s = semi[-1]
        # 中間期の連結の欄だけ（セグメントなどの印のついた欄・前の期の欄は使わない）
        v = next((num(val) for el, ctx, val, *_ in s.rows if el.split(':', 1)[-1] in EQR and ctx in ('InterimInstant', 'CurrentYearInstant')
                  and num(val) is not None), None)
        if v is None and not s.consolidated:
            v = next((num(val) for el, ctx, val, *_ in s.rows if el.split(':', 1)[-1] in EQR
                      and ctx in ('InterimInstant' + NONCON, 'CurrentYearInstant' + NONCON) and num(val) is not None), None)
        if v is not None:
            eq_latest, eq_asof = v, s.end + '（中間決算）'
        ss = [v for _, ctx, v in s.find(r'IssuedShares', '') if 'Prior' not in ctx and v and v > 0]
        if ss:
            shares_latest = max(ss)
    try:
        asof = date.fromisoformat(eq_asof[:10])
        eq_is_latest = (today - asof).days <= 135        # 次の四半期の決算短信が、まだ出ていない時期か
    except ValueError:
        eq_is_latest = False

    eq_pct = (round(eq_latest * 100.0, 4) if eq_latest is not None and abs(eq_latest) <= 1.5 else eq_latest)
    if eq_pct is not None and not (0.0 < eq_pct <= 100.0):     # ％にして0〜100に入らない値は、欄の取り違えとみて空欄にする
        stat['自己資本比率：0〜100％に入らず空欄にした会社'] += 1
        eq_pct = None

    def last5(v):
        w = [x for x in v if x is not None]
        return w[-5:]

    if all(v is None for v in dps):
        stat['1株配当が1期も読めない'] += 1
    out = {
        'name': js.get('name') or latest.meta.get('filerName'), 'edinet_code': latest.meta.get('edinetCode'),
        'years': [int(p[:4]) for p in periods], 'periods': periods,
        'dps_raw': dps, 'dps_interim_raw': dps_int, 'div_total': tot, 'shares_fye': shares, 'treasury_fye': tre, 'net_assets': net_assets,
        'split_hint': k_hint, 'shares_latest': shares_latest,
        'revenue': last5(revenue), 'op': last5(op), 'ni': last5(ni),
        'eps': eps[-1] if eps else None, 'bps': bps[-1] if bps else None,
        'equity_ratio': eq_pct,
        'equity_asof': eq_asof, 'equity_latest': eq_is_latest, 'fin_unit': 'yen',
        'filings': len(annual), 'latest_filed': latest.meta.get('submitted'),
    }
    return out, stat


def cmd_build(a) -> int:
    today = datetime.now(JST).date()
    files = sorted(FACTS.glob('*.json.gz')) if FACTS.exists() else []
    if not files:
        print('抜き出した行の控え（edinet_cache/facts）がありません。先に fetch を動かしてください。')
        return 0
    policy = {}
    if POLICY.exists():
        try:
            policy = json.loads(POLICY.read_text(encoding='utf-8')).get('companies', {})
        except Exception:
            pass
    companies, stats, names = {}, Counter(), Counter()
    shapes, miss_div, miss_tre, miss_div_y, miss_tre_y = Counter(), Counter(), Counter(), Counter(), Counter()
    miss_bps, miss_op = Counter(), Counter()
    ratios, odd = [], []
    shape = lambda ctx: re.sub(r'\d+', '#', ctx)
    for f in files:
        js = json.loads(gzip.decompress(f.read_bytes()).decode('utf-8'))
        code = js['code']
        out, st = assemble(code, js, today)
        stats.update(st)
        if out is None:
            continue
        p = policy.get(code) or {}
        if p.get('text') or p.get('phrase'):
            out['policy'] = {k: p.get(k) for k in ('progressive', 'phrase', 'flags', 'submitted') if k in p}
        companies[code] = out
        if a.report:                                       # どんな要素名が載っているか（配当・株数・自己株式のまわり）
            for v in js['docs'].values():
                for el, ctx, val, *_ in v['facts']:
                    loc = el.split(':', 1)[-1]
                    if re.search(r'TotalAmountOfDividends|OwnName|TreasuryS|IssuedShares|OperatingIncome|OperatingProfit', loc):
                        names[(loc, re.sub(r'_.*', '_…', ctx) if '_' in ctx else ctx)] += 1
                    if 'TotalAmountOfDividends' in loc:
                        shapes[(loc, shape(ctx))] += 1
            # 拾えなかった期に、どんな要素名が載っていたか。と、配当金の総額と「1株配当 ×（発行済株式数 − 自己株式数）」の突き合わせ
            ann = {v['meta'].get('periodEnd'): v['facts'] for v in js['docs'].values() if v['meta'].get('docTypeCode') == DOC_ANNUAL and v.get('facts')}
            lastp = out['periods'][-1]
            if lastp in ann:                                 # 直近の期で1株純資産・営業利益が拾えなかった会社に、どんな名前が載っていたか
                if out['bps'] is None:
                    for el, ctx, *_ in ann[lastp]:
                        loc = el.split(':', 1)[-1]
                        if 'PerShare' in loc and ctx == 'CurrentYearInstant':
                            miss_bps[loc] += 1
                if not out['op'] or out['op'][-1] is None:
                    for el, ctx, *_ in ann[lastp]:
                        loc = el.split(':', 1)[-1]
                        if re.search(r'(Operating|Business|Core)(Profit|Income)', loc) and ctx == 'CurrentYearDuration':
                            miss_op[loc] += 1
            for i, per in enumerate(out['periods']):
                if per not in ann:
                    continue
                if out['div_total'][i] is None:
                    miss_div_y[per[:4]] += 1
                    for el, ctx, *_ in ann[per]:
                        loc = el.split(':', 1)[-1]
                        if 'Dividend' in loc and not loc.endswith('SummaryOfBusinessResults'):
                            miss_div[(loc, shape(ctx))] += 1
                if out['treasury_fye'][i] is None:
                    miss_tre_y[per[:4]] += 1
                    for el, ctx, *_ in ann[per]:
                        loc = el.split(':', 1)[-1]
                        if re.search(r'Treasury|OwnName', loc):
                            miss_tre[(loc, shape(ctx))] += 1
                dv, sh, tr, tot = out['dps_raw'][i], out['shares_fye'][i], out['treasury_fye'][i], out['div_total'][i]
                if None not in (dv, sh, tot) and dv > 0 and sh > 0 and dv * (sh - (tr or 0)) > 0:
                    r = tot / (dv * (sh - (tr or 0)))
                    ratios.append(r)
                    if abs(r - 1.0) > 0.10:
                        odd.append((abs(math.log(r)), code, per, round(r, 3)))
    out = {'_meta': {'built': today.isoformat(), 'source': SOURCE_NOTE, 'extract_version': EXTRACT_VERSION, 'companies': len(companies)},
           'companies': companies}
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    n = len(companies) or 1
    cov = lambda key, last=False: sum(1 for c in companies.values() if (c[key][-1] is not None if last else any(v is not None for v in c[key])))
    print(f'会社 {len(companies)}社を {OUT.relative_to(ROOT)} に出した（{OUT.stat().st_size / 1e6:.1f}MB）')
    print('そろい具合（直近の期に値がある会社の割合）：' + '、'.join(
        f'{lab} {cov(k, True) * 100 // n}％' for lab, k in (('1株配当', 'dps_raw'), ('中間配当', 'dps_interim_raw'), ('配当金の総額', 'div_total'),
                                                         ('発行済株式数', 'shares_fye'), ('自己株式数', 'treasury_fye'), ('純資産', 'net_assets'))))
    print('そろい具合（そのほか）：' + '、'.join(
        f'{lab} {sum(1 for c in companies.values() if ok(c)) * 100 // n}％' for lab, ok in (
            ('売上5期', lambda c: len(c['revenue']) >= 5), ('営業利益5期', lambda c: len(c['op']) >= 5), ('純利益5期', lambda c: len(c['ni']) >= 5),
            ('1株利益', lambda c: c['eps'] is not None), ('1株純資産', lambda c: c['bps'] is not None), ('自己資本比率', lambda c: c['equity_ratio'] is not None),
            ('提出日の株数', lambda c: c['shares_latest'] is not None), ('配当10期以上', lambda c: sum(1 for v in c['dps_raw'] if v is not None) >= 10),
            ('分割の手がかりあり', lambda c: any(k not in (None, 1.0) for k in c['split_hint'])))))
    if stats:
        print('気づいたこと：' + '、'.join(f'{k} {v}' for k, v in stats.most_common()))
    if a.report:
        if ratios:
            rs, m = sorted(ratios), len(ratios)
            far = Counter(snap_whole(r) or 'そのほか' for r in rs if abs(r - 1.0) > 0.10)
            print(f'\n突き合わせ：配当金の総額 ÷（1株配当 ×（発行済株式数 − 自己株式数））　{m}期、まん中 {rs[m // 2]:.3f}、'
                  f'±3％以内 {sum(1 for r in rs if abs(r - 1) <= 0.03) * 100 // m}％、±10％以内 {sum(1 for r in rs if abs(r - 1) <= 0.10) * 100 // m}％')
            print('  10％より外れた期の比：' + '、'.join(f'{k} が {v}期' for k, v in far.most_common(8)))
            print('  外れの大きい例：' + '、'.join(f'{c} {p} {r}' for _, c, p, r in sorted(odd, reverse=True)[:12]))
        print('\n直近の期の1株純資産が拾えなかった会社の、1株あたりの要素名（連結の欄）')
        for loc, c in miss_bps.most_common(10):
            print(f'  {c:6d}  {loc}')
        print('\n直近の期の営業利益が拾えなかった会社の、利益の要素名（連結の欄）')
        for loc, c in miss_op.most_common(15):
            print(f'  {c:6d}  {loc}')
        for code in DUMP_CODES:                            # 組み立ての決まりを直すための、数社の中身の書き出し
            f = FACTS / f'{code}.json.gz'
            if not f.exists():
                continue
            js = json.loads(gzip.decompress(f.read_bytes()).decode('utf-8'))
            docs = sorted(js['docs'].values(), key=lambda v: (v['meta'].get('submitted') or ''))
            print(f'\n--- {code} の書類：' + '、'.join(f"{v['meta'].get('docTypeCode')}/{v['meta'].get('formCode')}/{v['meta'].get('periodStart')}〜{v['meta'].get('periodEnd')}/{v['meta'].get('submitted')}" for v in docs[-4:]))
            last = [v for v in docs if v['meta'].get('docTypeCode') == DOC_ANNUAL][-1:]
            for v in last:
                seen = set()
                for el, ctx, val, *_ in v['facts']:
                    loc = el.split(':', 1)[-1]
                    if re.search(r'PerShare|Operating|BusinessProfit|CoreProfit|Revenue|Sales|OrdinaryIncome|Consolidated.*DEI|PeriodEndDateDEI', loc) \
                            and ctx.startswith(('CurrentYear', 'FilingDate')) and 'Member' not in ctx.replace('_NonConsolidatedMember', '') and (el, ctx) not in seen:
                        seen.add((el, ctx))
                        print(f'    {el} [{ctx}] {str(val)[:20]}')
        print('\n配当金の総額の行のコンテキスト（数字は # にした。多い順）')
        for (loc, ctx), c in shapes.most_common(12):
            print(f'  {c:6d}  {loc}  [{ctx}]')
        print('\n配当金の総額が拾えなかった期：年ごと ' + '、'.join(f'{y} {v}' for y, v in sorted(miss_div_y.items())))
        for (loc, ctx), c in miss_div.most_common(12):
            print(f'  {c:6d}  {loc}  [{ctx}]')
        print('\n自己株式数が拾えなかった期：年ごと ' + '、'.join(f'{y} {v}' for y, v in sorted(miss_tre_y.items())))
        for (loc, ctx), c in miss_tre.most_common(12):
            print(f'  {c:6d}  {loc}  [{ctx}]')
        print('\n載っていた要素名（配当金の総額・自己株式・株数・営業利益のまわり。多い順）')
        for (loc, ctx), c in names.most_common(60):
            print(f'  {c:6d}  {loc}  [{ctx}]')
    return 0


# ---------------------------------------------------------------------------
# 確かめ（作り物のデータ。キー不要）
# ---------------------------------------------------------------------------
def _fake_zip(rows: list[tuple]) -> bytes:
    head = ['要素ID', '項目名', 'コンテキストID', '相対年度', '連結・個別', '期間・時点', 'ユニットID', '単位', '値']
    buf = io.StringIO()
    w = csv.writer(buf, delimiter='\t', quoting=csv.QUOTE_ALL, lineterminator='\r\n')
    w.writerow(head)
    for el, ctx, val in rows:
        w.writerow([el, 'ラベル', ctx, '当期', 'その他', '期間', 'JPY', '円', val])
    z = io.BytesIO()
    with zipfile.ZipFile(z, 'w') as zz:
        zz.writestr('XBRL_TO_CSV/jpaud-aar-cn-001_E00000-000_2026-03-31_01_2026-06-25.csv', '﻿"要素ID"\t"値"\r\n'.encode('utf-16'))
        zz.writestr('XBRL_TO_CSV/jpcrp030000-asr-001_E00000-000_2026-03-31_01_2026-06-25.csv', buf.getvalue().encode('utf-16'))
    return z.getvalue()


def selftest() -> int:
    ok, ng = 0, []

    def check(name, got, want):
        nonlocal ok
        if got == want:
            ok += 1
        else:
            ng.append(f'{name}：{got!r}（正しくは {want!r}）')

    S, C = 'jpcrp_cor:', 'SummaryOfBusinessResults'

    def filing(end, dps, dps_int, shares, eps, bps, prior_eps=None, prior_bps=None, tot=None, treas=None, op=None, prior=None, filed_shares=None,
               tot_plain=None, named=False, cross=None):
        rows = [(f'{S}DividendPaidPerShare{C}', 'CurrentYearDuration_NonConsolidatedMember', dps),
                (f'{S}InterimDividendPaidPerShare{C}', 'CurrentYearDuration_NonConsolidatedMember', dps_int),
                (f'{S}TotalNumberOfIssuedShares{C}', 'CurrentYearInstant_NonConsolidatedMember', shares),
                (f'{S}BasicEarningsLossPerShare{C}', 'CurrentYearDuration', eps), (f'{S}NetAssetsPerShare{C}', 'CurrentYearInstant', bps),
                (f'{S}NetSales{C}', 'CurrentYearDuration', 1000), (f'{S}ProfitLossAttributableToOwnersOfParent{C}', 'CurrentYearDuration', 100),
                (f'{S}EquityToAssetRatio{C}', 'CurrentYearInstant', '0.612'), (f'{S}NetAssets{C}', 'CurrentYearInstant', 5000),
                ('jpdei_cor:SecurityCodeDEI', 'FilingDateInstant', '10010'),
                (f'{S}BusinessPolicyTextBlock', 'FilingDateInstant', 'あ' * 500)]
        if prior_eps is not None:
            rows += [(f'{S}BasicEarningsLossPerShare{C}', 'Prior1YearDuration', prior_eps), (f'{S}NetAssetsPerShare{C}', 'Prior1YearInstant', prior_bps)]
        if tot:                                            # 実際の書類と同じく、提出日の時点の表（行ごとに Row1Member…）
            rows += [(f'{S}TotalAmountOfDividendsDividendsOfSurplus', f'FilingDateInstant_Row{i + 1}Member', t) for i, t in enumerate(tot)]
            rows += [(f'{S}ResolutionDateDividendsOfSurplus', f'FilingDateInstant_Row{i + 1}Member', f'{end[:4]}-0{5 + i}-15') for i in range(len(tot))]
        if tot_plain is not None:
            rows.append((f'{S}TotalAmountOfDividendsDividendsOfSurplus', 'FilingDateInstant', tot_plain))
        if treas is not None:
            rows.append((f'{S}NumberOfSharesHeldInOwnNameTreasurySharesEtc', 'CurrentYearInstant_Row1Member', treas))
            if named:
                rows += [(f'{S}NameOfShareholderTreasurySharesEtc', 'CurrentYearInstant_Row1Member', '（自己保有株式）あおば工業株式会社'),
                         (f'{S}TotalNumberOfSharesHeldTreasurySharesEtc', 'CurrentYearInstant_Row1Member', treas)]
        if cross is not None:                              # 相互保有株式の行（ほかの会社が持つ分。自己株式には入れない）
            rows += [(f'{S}NumberOfSharesHeldInOwnNameTreasurySharesEtc', 'CurrentYearInstant_Row2Member', cross),
                     (f'{S}NameOfShareholderTreasurySharesEtc', 'CurrentYearInstant_Row2Member', 'みどり商事株式会社')]
        if op is not None:
            rows += [('jppfs_cor:OperatingIncome', 'CurrentYearDuration', op[0]), ('jppfs_cor:OperatingIncome', 'Prior1YearDuration', op[1])]
        if filed_shares:
            rows.append((f'{S}NumberOfIssuedSharesAsOfFilingDateIssuedSharesTotalNumberOfSharesEtc', 'FilingDateInstant_OrdinaryShareMember', filed_shares))
        for n, (d, s) in enumerate(prior or [], 1):
            rows += [(f'{S}DividendPaidPerShare{C}', f'{YEARS[n]}Duration_NonConsolidatedMember', d),
                     (f'{S}TotalNumberOfIssuedShares{C}', f'{YEARS[n]}Instant_NonConsolidatedMember', s)]
        facts, used = extract_facts(_fake_zip(rows))
        return {'meta': {'docTypeCode': DOC_ANNUAL, 'periodEnd': end, 'filerName': 'あおば工業株式会社', 'edinetCode': 'E00000', 'submitted': end[:4] + '-06-25'}, 'facts': facts}, used

    d24, used = filing('2024-03-31', 100, 50, 1000000, 300, 3000, tot=[50000000, 49000000], treas=20000, op=(150, 140),
                       prior=[(90, 1000000), (80, 1000000)], named=True, cross=50000)
    check('本文の CSV（jpcrp…）を選ぶ', used.startswith('XBRL_TO_CSV/jpcrp030000'), True)
    check('文章の行は捨てる', any('TextBlock' in f[0] for f in d24['facts']), False)
    check('数字の行は残る', sum(1 for f in d24['facts'] if f[0].endswith(':' + DPS)), 3)
    # 2025年3月期：期の途中で 1→2 の分割。前の期の1株利益 300 → 150 に直してある
    d25, _ = filing('2025-03-31', 80, 50, 2000000, 160, 1600, prior_eps=150, prior_bps=1500, tot=[50000000, 58800000], treas=40000, op=(160, 150))
    d26, _ = filing('2026-03-31', 62, 30, 2000000, 170, 1700, prior_eps=160, prior_bps=1600, tot=[58800000, 62720000], treas=40000, op=(170, 160),
                    filed_shares=2000000, tot_plain=121520000, named=True)
    js = {'code': '1001', 'name': 'あおば工業', 'version': EXTRACT_VERSION, 'docs': {'A': d24, 'B': d25, 'C': d26}}
    out, st = assemble('1001', js, date(2026, 7, 1))
    check('決算期の並び（もとの3期＋いちばん古い報告書の前の2期）', out['periods'][-5:], ['2022-03-31', '2023-03-31', '2024-03-31', '2025-03-31', '2026-03-31'])
    check('1株配当（古い期は、いちばん古い報告書の「n期前」の欄）', out['dps_raw'][-5:], [80.0, 90.0, 100.0, 80.0, 62.0])
    check('中間配当', out['dps_interim_raw'][-3:], [50.0, 50.0, 30.0])
    check('発行済株式数', out['shares_fye'][-4:], [1000000.0, 1000000.0, 2000000.0, 2000000.0])
    check('配当金の総額（提出日の時点の表の行を足す。「計」の行があっても二重に足さない）', out['div_total'][-3:], [99000000.0, 108800000.0, 121520000.0])
    check('自己株式数（自社の行。相互保有株式の 50000 は入れない。名前がない年は、いちばん大きい値）', out['treasury_fye'][-3:], [20000.0, 40000.0, 40000.0])
    check('自己株式数の拾い方の数え', (st['自己株式数：自社の行を使った期'], st['自己株式数：自社の行が分からず、いちばん大きい値を使った期']), (2, 1))
    check('norm_name', (norm_name('（自己保有株式）　あおば工業株式会社'), norm_name('㈱あおば工業')), ('あおば工業', 'あおば工業'))
    dx, _ = filing('2026-03-31', 62, 30, 2000000, 170, 1700, tot=[58800000, 62720000], tot_plain=1000)
    ox, sx = assemble('1002', {'code': '1002', 'version': EXTRACT_VERSION, 'docs': {'X': dx}}, date(2026, 7, 1))
    check('配当金の総額：どれが「計」か分からない表は空欄にする', (ox['div_total'][-1], sx['配当金の総額：行の形が読めない期']), (None, 1))
    # IFRS の会社：連結の値（IFRS）を使い、個別の日本基準の値（1株利益 90・売上 800・営業利益 5）で代わりにしない
    def doc_from(rows, meta):
        return {'meta': meta, 'facts': extract_facts(_fake_zip(rows))[0]}
    ifrs = doc_from([(f'{S}DividendPaidPerShare{C}', 'CurrentYearDuration_NonConsolidatedMember', 100),
                     (f'{S}TotalNumberOfIssuedShares{C}', 'CurrentYearInstant_NonConsolidatedMember', 1000000),
                     ('jpdei_cor:WhetherConsolidatedFinancialStatementsArePreparedDEI', 'FilingDateInstant', 'true'),
                     (f'{S}BasicEarningsLossPerShareIFRS{C}', 'CurrentYearDuration', 250), (f'{S}BasicEarningsLossPerShare{C}', 'CurrentYearDuration_NonConsolidatedMember', 90),
                     (f'{S}RevenueIFRS{C}', 'CurrentYearDuration', 5000), (f'{S}NetSales{C}', 'CurrentYearDuration_NonConsolidatedMember', 800),
                     ('jppfs_cor:OperatingIncome', 'CurrentYearDuration_NonConsolidatedMember', 5)],
                    {'docTypeCode': DOC_ANNUAL, 'periodEnd': '2026-03-31', 'filerName': 'いろは電機株式会社', 'edinetCode': 'E00001', 'submitted': '2026-06-20'})
    semi = doc_from([('jpdei_cor:CurrentPeriodEndDateDEI', 'FilingDateInstant', '2026-09-30'), (f'{S}EquityToAssetRatio{C}', 'InterimInstant', '0.55')],
                    {'docTypeCode': DOC_SEMI, 'periodStart': '2026-04-01', 'periodEnd': '2027-03-31', 'submitted': '2026-11-12'})
    oi, _ = assemble('1004', {'code': '1004', 'version': EXTRACT_VERSION, 'docs': {'I': ifrs, 'H': semi}}, date(2026, 12, 10))
    check('IFRS の会社：連結の1株利益・売上を使い、連結にない営業利益は空にする', (oi['eps'], oi['revenue'], oi['op']), (250.0, [5000.0], []))
    check('半期報告書の自己資本比率の日付は中間期の末日（一覧の periodEnd の事業年度末ではない）',
          (oi['equity_ratio'], oi['equity_asof'], oi['equity_latest']), (55.0, '2026-09-30（中間決算）', True))
    semi2 = doc_from([(f'{S}EquityToAssetRatio{C}', 'InterimInstant', '0.55')],
                     {'docTypeCode': DOC_SEMI, 'periodStart': '2026-01-01', 'periodEnd': '2026-12-31', 'submitted': '2026-08-12'})
    oi2, _ = assemble('1004', {'code': '1004', 'version': EXTRACT_VERSION, 'docs': {'I': ifrs, 'H': semi2}}, date(2026, 12, 10))
    check('DEI がなければ期間の始まりから6か月で中間期の末日を出し、135日を過ぎたら直近とみなさない', (oi2['equity_asof'], oi2['equity_latest']),
          ('2026-06-30（中間決算）', False))
    cons = doc_from([(f'{S}DividendPaidPerShare{C}', 'CurrentYearDuration_NonConsolidatedMember', 110),
                     ('jpdei_cor:WhetherConsolidatedFinancialStatementsArePreparedDEI', 'FilingDateInstant', 'true'),
                     ('jpcrp030000-asr_E00227-000:NetSalesOfCompletedConstructionContractsSummaryOfBusinessResults', 'CurrentYearDuration', 154884),
                     ('jpcrp030000-asr_E00227-000:NetSalesOfCompletedConstructionContractsSummaryOfBusinessResults', 'CurrentYearDuration_NonConsolidatedMember', 100000)],
                    {'docTypeCode': DOC_ANNUAL, 'formCode': '030000', 'periodEnd': '2026-03-31', 'filerName': 'うみかぜ空調株式会社', 'submitted': '2026-06-25'})
    other = doc_from([(f'{S}DividendPaidPerShare{C}', 'CurrentYearDuration_NonConsolidatedMember', 1)],
                     {'docTypeCode': DOC_ANNUAL, 'formCode': '09A000', 'periodEnd': '2026-05-31', 'filerName': 'べつの信託', 'submitted': '2026-08-28'})
    oc, _ = assemble('1005', {'code': '1005', 'version': EXTRACT_VERSION, 'docs': {'K': cons, 'O': other}}, date(2026, 12, 10))
    check('会社独自の売上の名前（完成工事高）を連結の欄で拾い、内国会社の様式でない有報は使わない', (oc['revenue'], oc['periods'][-1], oc['dps_raw'][-1]),
          ([154884.0], '2026-03-31', 110.0))
    dy, _ = filing('2026-03-31', 62, 30, 2000000, 170, 1700, tot=[58800000 * 10**6, 62720000 * 10**6], treas=40000)
    oy, sy = assemble('1003', {'code': '1003', 'version': EXTRACT_VERSION, 'docs': {'Y': dy}}, date(2026, 7, 1))
    check('配当金の総額：1株配当と桁が合わない（100万倍）ときは空欄にする', (oy['div_total'][-1], sy['配当金の総額：1株配当と桁が合わず空欄にした期']), (None, 1))
    check('分割の比の手がかり（前の期の1株利益の直しから）', out['split_hint'][-3:], [None, 2.0, 1.0])
    check('営業利益（その期の報告書の値）', out['op'][-3:], [150.0, 160.0, 170.0])
    check('自己資本比率は％にする', (out['equity_ratio'], out['equity_asof'], out['equity_latest']), (61.2, '2026-03-31（本決算）', True))
    check('提出日の株数', out['shares_latest'], 2000000.0)
    check('直近の1株利益・1株純資産', (out['eps'], out['bps']), (170.0, 1700.0))
    # 点検キットの判定に通す（キットが手元にあるときだけ）
    kit = os.environ.get('KIT_DIR')
    if kit and os.path.isdir(kit):
        sys.path.insert(0, kit)
        import judge as J
        c = dict(out, code='1001', industry='機械', keeper=False, leader=False, price=2000, forecast_dps=64)
        c['factor_hint'] = None
        r = J.judge(c)
        check('キット：期の途中の分割をまたいで、減配なしと読む（100円 → 分割後 80円＝中間50÷2＋期末55 → 62円）', r['conds']['①減配なし'][0], '○')
    print(f'確かめ {ok + len(ng)}件：通った {ok}／食い違い {len(ng)}')
    for x in ng:
        print('  ✗', x)
    return 1 if ng else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', choices=['fetch', 'build'])
    ap.add_argument('--codes', default='', help='この銘柄だけ（カンマ区切り）')
    ap.add_argument('--years', type=int, default=10, help='さかのぼる年数（書類一覧 API は10年まで）')
    ap.add_argument('--max-docs', type=int, default=0, help='読む書類の上限（0＝上限なし）')
    ap.add_argument('--max-minutes', type=float, default=320.0, help='この分数で打ち切って保存する（次の実行で続きから）')
    ap.add_argument('--report', action='store_true', help='build：載っていた要素名の数えを出す（組み立ての決まりを直すとき用）')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == 'fetch':
        return cmd_fetch(a)
    if a.cmd == 'build':
        return cmd_build(a)
    ap.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())
