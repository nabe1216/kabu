#!/usr/bin/env bash
# 20年分（J-Quants プレミアムで取ったデータ）の「非公開の控え」を置く・戻す（2026年12月19日に追加）。
#
# なぜ要るか：GitHub のキャッシュは、もともと一時置き場（7日使わない・全体で10GBを超えると消える）。
#   11月30日ごろに一度消えた。プランを下げたあとに消えると、取り直しにまたプレミアムが要る。
# どこに置くか：このリポジトリの「下書きのリリース」。下書きは、書き込みの権限がある人（＝持ち主）にしか見えない
#   （GitHub の決まり：Only users with write access to the repository can view drafts of releases）。
#   キャッシュと違って、期限で消えることはない。新しい鍵や合言葉は作らない（実行のたびに GitHub が渡す鍵だけを使う）。
# 決まり：このリリースは絶対に公開（Publish release）しない。公開すると J-Quants のデータを外に出すことになる。
#   J-Quants の代表から、プランを下げたあとも検証に使ってよいと文面で了解済み（2026年11月14日）。
#
# 使い方：long_vault.sh put <ファイル>   … ファイルを控えに置く（新しい2つだけ残す）
#         long_vault.sh get <ファイル>   … いちばん新しい控えを、ファイルに戻す
#         long_vault.sh selftest         … 小さな作り物のファイルで、置く・戻す・消すを試す（別の下書きを使い、最後に消す）
set -euo pipefail

R="${GITHUB_REPOSITORY:?GITHUB_REPOSITORY がありません}"
: "${GH_TOKEN:?GH_TOKEN がありません}"
TAG="${VAULT_TAG:-long-vault}"
NAME="${VAULT_NAME:-非公開の控え（20年分・J-Quants）※公開しないこと}"
KEEP="${VAULT_KEEP:-2}"

release_id() {
  gh api --paginate "repos/$R/releases?per_page=100" \
    --jq ".[] | select(.draft == true and .tag_name == \"$TAG\") | .id" | head -n1
}

ensure_draft() {
  local id
  id="$(release_id || true)"
  if [ -z "$id" ]; then
    id="$(gh api -X POST "repos/$R/releases" \
      -f tag_name="$TAG" -f name="$NAME" -F draft=true \
      -f body="J-Quants プレミアムで取った20年分の控えです（J-Quants の代表の了解のもと、検証用に保管）。下書きのまま置いておくこと。公開（Publish release）は絶対に押さない。" \
      --jq .id)"
  fi
  if [ "$(gh api "repos/$R/releases/$id" --jq .draft)" != "true" ]; then
    echo "::error::控えのリリースが下書きになっていません。何もせずに止めます。"
    exit 1
  fi
  echo "$id"
}

put() {
  local f="$1" id ts out sha size up aid
  [ -s "$f" ] || { echo "::error::控えにするファイルがありません: $f"; exit 1; }
  id="$(ensure_draft)"
  ts="$(date -u +%Y%m%d-%H%M%S)"
  out="$(mktemp -d)/long-$ts.pkl.gz"
  gzip -1 -c "$f" > "$out"
  sha="$(sha256sum "$out" | cut -d' ' -f1)"
  size="$(stat -c %s "$out")"
  up="$(gh api "repos/$R/releases/$id" --jq .upload_url)"; up="${up%%\{*}"
  curl -sS --fail-with-body -X POST \
    -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/vnd.github+json" \
    -H "Content-Type: application/gzip" --data-binary @"$out" \
    "$up?name=$(basename "$out")&label=sha256-$sha" -o "$out.json"
  aid="$(jq -r .id "$out.json")"
  if [ "$(jq -r .size "$out.json")" != "$size" ] || [ "$(jq -r .state "$out.json")" != "uploaded" ]; then
    echo "::error::控えの送信が最後まで済みませんでした。"
    exit 1
  fi
  # 読み戻して、中身が同じかを確かめる
  curl -sSL --fail -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/octet-stream" \
    "https://api.github.com/repos/$R/releases/assets/$aid" -o "$out.back"
  if [ "$(sha256sum "$out.back" | cut -d' ' -f1)" != "$sha" ]; then
    echo "::error::控えを読み戻したら、中身が違いました。"
    exit 1
  fi
  echo "非公開の控えを置きました：$(basename "$out")（圧縮して $(numfmt --to=iec "$size")、sha256 $sha）。読み戻して同じことも確かめました。"
  rm -f "$out" "$out.back" "$out.json"
  # 新しい KEEP 個だけ残す（いま置いたものが確かめ済みなので、古いものを消してよい）
  local old n=0
  old="$(gh api "repos/$R/releases/$id/assets?per_page=100" --jq "sort_by(.created_at) | reverse | .[$KEEP:][] | .id")"
  for a in $old; do gh api -X DELETE "repos/$R/releases/assets/$a" && n=$((n+1)); done
  echo "古い控えを ${n} 個整理しました（新しい ${KEEP} 個は残しています）。"
}

get() {
  local f="$1" id line aid lab tmp
  id="$(release_id || true)"
  [ -n "$id" ] || { echo "非公開の控えがありません。"; exit 2; }
  line="$(gh api "repos/$R/releases/$id/assets?per_page=100" \
    --jq 'sort_by(.created_at) | reverse | .[0] // empty | "\(.id) \(.label // "")"')"
  [ -n "$line" ] || { echo "非公開の控えがありません。"; exit 2; }
  aid="${line%% *}"; lab="${line#* }"
  tmp="$(mktemp -d)/v.gz"
  curl -sSL --fail -H "Authorization: Bearer $GH_TOKEN" -H "Accept: application/octet-stream" \
    "https://api.github.com/repos/$R/releases/assets/$aid" -o "$tmp"
  if [[ "$lab" == sha256-* ]] && [ "$(sha256sum "$tmp" | cut -d' ' -f1)" != "${lab#sha256-}" ]; then
    echo "::error::控えの中身が、置いたときの記録と違います。"
    exit 1
  fi
  mkdir -p "$(dirname "$f")"
  gunzip -c "$tmp" > "$f.tmp" && mv "$f.tmp" "$f"
  rm -f "$tmp"
  echo "非公開の控えから戻しました：$(du -h "$f" | cut -f1)"
}

selftest() {
  export VAULT_TAG="long-vault-selftest" VAULT_NAME="控えの試し（すぐ消す）" VAULT_KEEP=1
  TAG="$VAULT_TAG"; NAME="$VAULT_NAME"; KEEP=1
  local d; d="$(mktemp -d)"
  head -c 3000000 /dev/urandom > "$d/a.bin"
  put "$d/a.bin"
  get "$d/b.bin"
  cmp "$d/a.bin" "$d/b.bin" && echo "置いた中身と戻した中身は同じでした。"
  local id; id="$(release_id)"
  gh api -X DELETE "repos/$R/releases/$id" && echo "試しの下書きを消しました。"
}

case "${1:-}" in
  put) put "${2:?ファイルを指定してください}" ;;
  get) get "${2:?ファイルを指定してください}" ;;
  selftest) selftest ;;
  *) echo "使い方: $0 put|get <ファイル> / $0 selftest"; exit 1 ;;
esac
