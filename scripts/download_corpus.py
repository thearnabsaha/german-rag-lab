"""Download German Wikipedia articles on administrative/immigration/tax topics (plain text via MediaWiki API)."""
import json, requests, pathlib
TITLES = ["Chancenkarte","Blaue Karte EU","Aufenthaltstitel (Deutschland)","Niederlassungserlaubnis","Visum","Schengen-Visum",
"Meldepflicht (Deutschland)","Einwohnermeldeamt","Steuer-Identifikationsnummer","Einkommensteuer (Deutschland)","Lohnsteuer (Deutschland)",
"Steuerklasse (Deutschland)","Umsatzsteuer (Deutschland)","Bundesamt für Migration und Flüchtlinge","Auswärtiges Amt","Ausländerbehörde",
"Fachkräfteeinwanderungsgesetz","Aufenthaltsgesetz","Einbürgerung","Staatsangehörigkeitsgesetz","Integrationskurs","Rundfunkbeitrag",
"Kindergeld (Deutschland)","Elterngeld","Gesetzliche Krankenversicherung","Rentenversicherung (Deutschland)","Sozialversicherungsnummer",
"Bürgergeld","Personalausweis (Deutschland)","Reisepass","Anerkennung ausländischer Berufsqualifikationen","Finanzamt","Kirchensteuer (Deutschland)","Solidaritätszuschlag"]
out = {}
for t in TITLES:
    r = requests.get("https://de.wikipedia.org/w/api.php", params=dict(action="query",prop="extracts|info",explaintext=1,titles=t,format="json",redirects=1,inprop="url"),
                     headers={"User-Agent":"german-rag-lab/0.1 (research)"}, timeout=30).json()
    for p in r["query"]["pages"].values():
        if "extract" in p and len(p["extract"])>500:
            out[p["title"]] = {"title":p["title"],"url":p.get("fullurl"),"revid":p.get("lastrevid"),"text":p["extract"]}
            print(p["title"], len(p["extract"]))
        else: print("MISSING", t)
json.dump(list(out.values()), open("data/raw/corpus.json","w"), ensure_ascii=False, indent=1)
print("docs", len(out))
