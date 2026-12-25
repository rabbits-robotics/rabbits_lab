"""config/wheeled_biped.yaml の寸法を、ブラウザで見る図（HTML）にする。

図は YAML の値から描くので、YAML を変えたら、もう一度動かす。ページの上で値を変えても、YAML は変わらない。
"""

import argparse
import json
import pathlib
import re
import sys
import webbrowser

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import fivebar_leg

TEMPLATE_PATH = pathlib.Path(__file__).with_name("dimensions_template.html")
OUTPUT_PATH = ROOT / "out" / "dimensions.html"


def read_comments(text):
    """YAML の行末のコメントを、「節.項目」（節が無ければ「項目」）で引ける形にする。"""
    comments, section = {}, ""
    for line in text.splitlines():
        match = re.match(r"( *)(\w+):([^#]*)(?:#\s*(.*))?$", line)
        if not match:
            continue
        indent, key, value, comment = match.groups()
        if not indent:
            section = "" if value.strip() else key
        name = f"{section}.{key}" if indent else key
        comments[name] = comment or ""
    return comments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true", help="ファイルを作るだけで、ブラウザを開かない")
    args = parser.parse_args()

    config = fivebar_leg.load_config()
    comments = read_comments(fivebar_leg.CONFIG_PATH.read_text(encoding="utf-8"))
    data = json.dumps({"config": config, "comments": comments}, ensure_ascii=False).replace("<", "\\u003c")
    page = TEMPLATE_PATH.read_text(encoding="utf-8").replace("__DATA__", data)
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(page, encoding="utf-8", newline="\n")
    print(f"{OUTPUT_PATH.relative_to(ROOT)} を作った")
    if not args.no_open:
        webbrowser.open(OUTPUT_PATH.as_uri())


if __name__ == "__main__":
    main()
