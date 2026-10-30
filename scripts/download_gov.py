"""Add official German government pages (make-it-in-germany.com etc.) to the corpus; main text via BeautifulSoup."""
import json, requests
from bs4 import BeautifulSoup
URLS = ["https://www.make-it-in-germany.com/de/visum-aufenthalt/arten/chancenkarte",
"https://www.make-it-in-germany.com/de/visum-aufenthalt/arten/blaue-karte-eu",
"https://www.make-it-in-germany.com/de/visum-aufenthalt/arten/fachkraefte-berufsausbildung",
"https://www.make-it-in-germany.com/de/leben-in-deutschland/wohnen/anmeldung",
"https://www.make-it-in-germany.com/de/visum-aufenthalt/arten/arbeitsplatzsuche",
"https://www.make-it-in-germany.com/de/arbeiten-in-deutschland/steuern"]
c = json.load(open("data/raw/corpus.json"))
for u in URLS:
    r = requests.get(u, headers={"User-Agent":"Mozilla/5.0"}, timeout=30)
    if r.status_code!=200: print("FAIL",r.status_code,u); continue
    s = BeautifulSoup(r.text,"html.parser")
    main = s.find("main") or s.body
    for t in main(["script","style","nav","footer","form"]): t.decompose()
    lines=[l.strip() for l in main.get_text("\n").split("\n") if len(l.strip())>40]
    text="\n".join(dict.fromkeys(lines))
    title=(s.title.string or u).strip()
    print(r.status_code,len(text),title)
    if len(text)>500: c.append({"title":title,"url":u,"revid":None,"text":text})
json.dump(c, open("data/raw/corpus.json","w"), ensure_ascii=False, indent=1); print("docs",len(c))
